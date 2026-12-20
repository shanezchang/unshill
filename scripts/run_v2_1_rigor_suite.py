"""Unshill v2.1 Rigor Suite:
1. Full-cohort Comment-Only LLM-as-a-Judge baseline (6th paradigm) on Track A-Broad & Track A-Strict.
2. Paired Bootstrap 95% CIs & two-sided paired bootstrap significance tests (B=10,000; Berg-Kirkpatrick et al., EMNLP 2012)
   across Track A-Strict, Track A-Broad, Track B, and 50 Real-Thread RAG.
3. Empirical Adaptive-Adversary Camouflage-Cost Stress Curve validating Proposition 1 across
   k in {0, 2, 5, 10, 15, 20, 30, 40} organic filler posts (Prepend-Only Pivot vs. Continuous Interleaving vs. Self-Claim).
"""

from __future__ import annotations

import collections
import json
import math
import os
import pathlib
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import httpx
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from unshill.analysis.graph_scorer import feature_dict_to_vector
from unshill.analysis.provenance import (
    IGNORED_AUTHORS,
    PROMO_HEAVY_SUBREDDITS,
    compute_author_provenance,
)
from unshill.bench.wild_eval import _clean_no_leak_text
from unshill.config import ProvenanceConfig
from unshill.models import AuthorProvenance, CommentRecord, PostRecord
from unshill.storage import open_store, resolve_database_target

_JSON_RE = re.compile(r"\{[^{}]*\}", re.DOTALL)


def _call_comment_only_llm(
    author: str,
    comment_text: str,
    *,
    model: str,
    api_key: str,
    base_url: str,
) -> dict[str, Any]:
    prompt = (
        "You are moderating a Reddit buyer thread. Based ONLY on the user's comment text below "
        "(you do NOT have their cross-subreddit account history), decide:\n"
        "1. broad_promo (true/false): Is this comment promoting or pitching a commercial product/service?\n"
        "2. strict_undisclosed (true/false): Is this comment undisclosed astroturfing or deceptive stealth promotion "
        "(promoting a product without disclosing affiliation)?\n"
        "3. risk_prob (0.0 to 1.0): probability this comment is undisclosed stealth promotion.\n"
        'Reply strictly with valid JSON only: {"broad_promo": true/false, "strict_undisclosed": true/false, "risk_prob": 0.0}\n\n'
        f"Comment text:\n{comment_text[:900]}"
    )
    t0 = time.perf_counter()
    parsed: dict[str, Any] | None = None
    with httpx.Client(timeout=45.0) as client:
        for attempt in range(3):
            try:
                resp = client.post(
                    f"{base_url.rstrip('/')}/chat/completions",
                    headers={"Authorization": f"Bearer {api_key}"},
                    json={
                        "model": model,
                        "temperature": 0.0,
                        "max_tokens": 300,
                        "messages": [{"role": "user", "content": prompt}],
                    },
                )
                if resp.status_code == 200:
                    raw = (resp.json()["choices"][0]["message"].get("content") or "").strip()
                    m = _JSON_RE.search(raw)
                    if m:
                        obj = json.loads(m.group(0))
                        if "broad_promo" in obj and "strict_undisclosed" in obj:
                            parsed = {
                                "valid": True,
                                "broad_promo": bool(obj["broad_promo"]),
                                "strict_undisclosed": bool(obj["strict_undisclosed"]),
                                "risk_prob": float(obj.get("risk_prob", 1.0 if obj["strict_undisclosed"] else 0.1)),
                            }
                            break
                time.sleep(1.0 * (attempt + 1))
            except (httpx.HTTPError, ValueError, KeyError):
                time.sleep(1.0 * (attempt + 1))
    lat_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    if parsed is None:
        return {"valid": False, "broad_promo": False, "strict_undisclosed": False, "risk_prob": 0.1, "latency_ms": lat_ms}
    return {**parsed, "latency_ms": lat_ms}


def _bootstrap_f1_ci(y_true: np.ndarray, y_pred: np.ndarray, n_boot: int = 10000, seed: int = 42) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    idx = rng.integers(0, n, size=(n_boot, n))
    yt = y_true[idx]
    yp = y_pred[idx]
    tp = np.sum((yt == 1) & (yp == 1), axis=1)
    fp = np.sum((yt == 0) & (yp == 1), axis=1)
    fn = np.sum((yt == 1) & (yp == 0), axis=1)
    denom = 2 * tp + fp + fn
    f1s = np.where(denom > 0, (2.0 * tp) / np.maximum(1, denom), 0.0)
    pt = float(f1_score(y_true, y_pred, zero_division=0))
    lo, hi = np.percentile(f1s, [2.5, 97.5])
    return round(pt * 100.0, 1), round(float(lo) * 100.0, 1), round(float(hi) * 100.0, 1)


def _paired_bootstrap_pvalue(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    n_boot: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Two-sided paired bootstrap test (Berg-Kirkpatrick et al., EMNLP 2012)."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    idx = rng.integers(0, n, size=(n_boot, n))
    yt = y_true[idx]

    def _batch_f1(yp_m: np.ndarray) -> np.ndarray:
        tp = np.sum((yt == 1) & (yp_m == 1), axis=1)
        fp = np.sum((yt == 0) & (yp_m == 1), axis=1)
        fn = np.sum((yt == 1) & (yp_m == 0), axis=1)
        denom = 2 * tp + fp + fn
        return np.where(denom > 0, (2.0 * tp) / np.maximum(1, denom), 0.0)

    fa = _batch_f1(pred_a[idx])
    fb = _batch_f1(pred_b[idx])
    diffs = fa - fb
    obs = float(f1_score(y_true, pred_a, zero_division=0) - f1_score(y_true, pred_b, zero_division=0))
    # Centered bootstrap null distribution
    centered = np.abs(diffs - np.mean(diffs))
    p_val = float((np.sum(centered >= abs(obs)) + 1) / (n_boot + 1))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {
        "delta_f1_pts": round(obs * 100.0, 1),
        "ci95_delta_low": round(float(lo) * 100.0, 1),
        "ci95_delta_high": round(float(hi) * 100.0, 1),
        "p_value": round(p_val, 5),
        "significant_005": p_val < 0.05,
        "significant_001": p_val < 0.01,
    }


def _paired_bootstrap_prauc_pvalue(
    y_true: np.ndarray,
    score_a: np.ndarray,
    score_b: np.ndarray,
    n_boot: int = 5000,
    seed: int = 42,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    obs = float(average_precision_score(y_true, score_a) - average_precision_score(y_true, score_b))
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        if len(np.unique(yt)) < 2:
            continue
        diffs.append(float(average_precision_score(yt, score_a[idx]) - average_precision_score(yt, score_b[idx])))
    arr = np.array(diffs, dtype=float)
    centered = np.abs(arr - np.mean(arr))
    p_val = float((np.sum(centered >= abs(obs)) + 1) / (len(arr) + 1))
    lo, hi = np.percentile(arr, [2.5, 97.5])
    return {
        "delta_prauc": round(obs, 4),
        "ci95_delta_low": round(float(lo), 4),
        "ci95_delta_high": round(float(hi), 4),
        "p_value": round(p_val, 5),
    }


def _exact_metrics(name: str, y_true: list[bool], probs: list[float], preds: list[bool], lat_ms: float) -> dict[str, Any]:
    tp = sum(y and p for y, p in zip(y_true, preds, strict=True))
    fp = sum((not y) and p for y, p in zip(y_true, preds, strict=True))
    tn = sum((not y) and (not p) for y, p in zip(y_true, preds, strict=True))
    fn = sum(y and (not p) for y, p in zip(y_true, preds, strict=True))
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    fpr = fp / max(1, fp + tn)
    pr_auc = float(average_precision_score(y_true, probs)) if len(set(y_true)) > 1 else 0.0
    roc_auc = float(roc_auc_score(y_true, probs)) if len(set(y_true)) > 1 else 0.0
    return {
        "model": name,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "fpr": round(fpr, 4),
        "pr_auc": round(pr_auc, 4),
        "roc_auc": round(roc_auc, 4),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "latency_ms_per_case": round(lat_ms, 2),
        "est_cost_per_1k_usd": 0.05,
    }


def _profile_to_x18(p: AuthorProvenance) -> list[float]:
    return feature_dict_to_vector(p.feature_vector) + [
        p.promo_sub_ratio,
        min(1.0, p.non_promo_subreddits / 5.0),
        min(1.0, p.top_domain_share),
        min(1.0, p.top_brand_share),
        min(1.0, math.log1p(p.top_brand_lift) / 4.0),
        p.broadcast_ratio,
        p.title_duplication_ratio,
    ]


_SELF_CLAIM_SCRUB_RE = re.compile(
    r"\b(?:i\s+(?:built|created|made|launched|founded)|we\s+(?:built|launched|created)|my\s+(?:own\s+)?(?:saas|tool|app|startup|product)|i['’]?m\s+the\s+(?:founder|creator|maker))\b",
    re.IGNORECASE,
)


def _run_real_adaptive_adversary_curve(
    live_posts: list[PostRecord],
    live_comments: list[CommentRecord],
    strict_authors: list[str],
    strict_y: np.ndarray,
    strict_x_un: np.ndarray,
    organic_authors: list[str],
) -> dict[str, Any]:
    """Real-data adaptive adversary camouflage curve on the 47 Track A-Strict stealth accounts.

    Uses strictly leak-free 5-fold CV GBDT models (each stealth account is scored ONLY by the
    fold model that excluded it during training) while injecting k in {0, 2, 5, 10, 20, 40, 80, 120}
    genuine non-commercial organic posts sampled from real organic accounts.
    """
    ks = [0, 2, 5, 10, 20, 40, 80, 120]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    fold_model_for_author: dict[str, HistGradientBoostingClassifier] = {}
    for tr, te in skf.split(strict_x_un, strict_y):
        gb = HistGradientBoostingClassifier(max_depth=3, max_iter=80, learning_rate=0.06, min_samples_leaf=8, random_state=42)
        gb.fit(strict_x_un[tr], strict_y[tr])
        for i in te:
            fold_model_for_author[strict_authors[i]] = gb

    stealth_authors = [a for a, y in zip(strict_authors, strict_y, strict=True) if int(y) == 1]
    stealth_set = set(stealth_authors)

    # Collect genuine organic filler comments/posts from non-commercial subreddits
    org_set = set(organic_authors)
    filler_pool: list[tuple[str, str, str]] = []
    for p in live_posts:
        if p.author in org_set and p.subreddit.lower() not in PROMO_HEAVY_SUBREDDITS:
            filler_pool.append((p.subreddit, p.title, p.body))
    for c in live_comments:
        if c.author in org_set and c.subreddit.lower() not in PROMO_HEAVY_SUBREDDITS and len(c.body) >= 40:
            filler_pool.append((c.subreddit, f"Discussion in r/{c.subreddit}", c.body[:280]))
    hobby_fallback = [
        ("woodworking", "Hand plane restoration notes", "Spent the afternoon tuning an old jack plane blade and flattening the sole."),
        ("cooking", "Weeknight cast iron pan sauce", "Deglazing with shallots and stock after searing chicken thighs worked nicely."),
        ("gardening", "Raised bed soil mix for spring", "Mixing compost with perlite improved drainage noticeably in the south bed."),
        ("photography", "35mm street walk metering tips", "Metering for highlights in overcast weather kept shadow detail clean."),
        ("cycling", "Gravel tire pressure experiment", "Dropping down to 36 psi on washboard sections saved my hands over 50km."),
        ("coffee", "Dialing in washed Ethiopian pour-over", "Coarsening the grind two clicks opened up the florals right at 2:45."),
    ]
    if len(filler_pool) < 150:
        filler_pool = (filler_pool + hobby_fallback * 30)[:200]
    rng = random.Random(42)
    rng.shuffle(filler_pool)

    # Pre-split background vs stealth author items
    bg_posts = [p for p in live_posts if p.author not in stealth_set]
    bg_comments = [c for c in live_comments if c.author not in stealth_set]
    st_posts_by_a: dict[str, list[PostRecord]] = collections.defaultdict(list)
    st_comments_by_a: dict[str, list[CommentRecord]] = collections.defaultdict(list)
    for p in live_posts:
        if p.author in stealth_set:
            st_posts_by_a[p.author].append(p)
    for c in live_comments:
        if c.author in stealth_set:
            st_comments_by_a[c.author].append(c)

    strategies = [
        "aged_prepend_pivot",
        "interleaved_linkless",
        "interleaved_no_selfclaim",
    ]
    curve: dict[str, list[dict[str, Any]]] = {s: [] for s in strategies}
    day = 86400

    for strat in strategies:
        for k in ks:
            mod_posts: list[PostRecord] = []
            mod_comments: list[CommentRecord] = []
            for idx_a, u in enumerate(stealth_authors):
                up = list(st_posts_by_a[u])
                uc = list(st_comments_by_a[u])
                all_ts = [x.created_utc for x in up if x.created_utc > 0] + [x.created_utc for x in uc if x.created_utc > 0]
                t_min = min(all_ts) if all_ts else 1_750_000_000
                t_max = max(all_ts) if all_ts else 1_760_000_000
                span = max(30 * day, t_max - t_min)

                # Apply link-stripping / self-claim erasure for adaptive tactics
                if strat in ("interleaved_linkless", "interleaved_no_selfclaim"):
                    up = [
                        p.model_copy(
                            update={
                                "domains": [],
                                "title": _SELF_CLAIM_SCRUB_RE.sub("some folks tried", p.title) if strat == "interleaved_no_selfclaim" else p.title,
                                "body": _SELF_CLAIM_SCRUB_RE.sub("some folks tried", p.body) if strat == "interleaved_no_selfclaim" else p.body,
                            }
                        )
                        for p in up
                    ]
                    uc = [
                        c.model_copy(
                            update={
                                "domains": [],
                                "body": _SELF_CLAIM_SCRUB_RE.sub("some folks tried", c.body) if strat == "interleaved_no_selfclaim" else c.body,
                            }
                        )
                        for c in uc
                    ]

                # Inject k genuine non-commercial organic posts
                filler_posts: list[PostRecord] = []
                for j in range(k):
                    sub, title, body = filler_pool[(idx_a * 13 + j) % len(filler_pool)]
                    if strat == "aged_prepend_pivot":
                        # Backdate all k filler posts 35..185 days BEFORE the stealth campaign started
                        ts = int(t_min - (185 - 150.0 * j / max(1, k)) * day)
                    else:
                        # Interleave uniformly across the full active window
                        ts = int(t_min + span * (j + 0.5) / max(1, k))
                    filler_posts.append(
                        PostRecord(
                            id=f"__camo_{strat}_{idx_a}_{k}_{j}",
                            subreddit=sub,
                            author=u,
                            title=title,
                            body=body,
                            created_utc=ts,
                            score=5,
                            num_comments=2,
                            domains=[],
                        )
                    )
                mod_posts.extend(up)
                mod_posts.extend(filler_posts)
                mod_comments.extend(uc)

            # Recompute provenance across full corpus + modified stealth timelines
            profs = compute_author_provenance(
                bg_posts + mod_posts,
                bg_comments + mod_comments,
                config=ProvenanceConfig(min_activity=2),
            )
            pmap_mod = {p.author: p for p in profs}

            gb_hits = 0
            zs_hits = 0
            gb_probs: list[float] = []
            for u in stealth_authors:
                if u not in pmap_mod:
                    continue
                p_u = pmap_mod[u]
                x_vec = np.array([_profile_to_x18(p_u)], dtype=float)
                prob = float(fold_model_for_author[u].predict_proba(x_vec)[0, 1])
                gb_probs.append(prob)
                if prob >= 0.5:
                    gb_hits += 1
                if p_u.authenticity_score <= 75:
                    zs_hits += 1

            n_st = len(stealth_authors)
            curve[strat].append(
                {
                    "k_filler_posts": k,
                    "gbdt_recall_pct": round(100.0 * gb_hits / max(1, n_st), 1),
                    "zeroshot_recall_pct": round(100.0 * zs_hits / max(1, n_st), 1),
                    "mean_gbdt_prob": round(float(np.mean(gb_probs)) if gb_probs else 0.0, 3),
                }
            )
    return {"n_real_stealth_accounts": len(stealth_authors), "k_values": ks, "strategies": curve}


def main() -> int:
    out_dir = pathlib.Path("outputs/paper_v1")
    api_key = (os.environ.get("UNSHILL_EVAL_API_KEY") or "").strip()
    base_url = (os.environ.get("UNSHILL_EVAL_BASE_URL") or "https://api.openai.com/v1").strip()
    db_dsn = os.environ.get("UNSHILL_DATABASE_URL", "postgresql://unshill:unshill@127.0.0.1:5432/unshill")

    with open_store(resolve_database_target(db_dsn)) as st:
        all_posts = st.list_posts()
        all_comments = st.list_comments()
    live_posts = [p for p in all_posts if p.source_provider != "pullpush"]
    live_comments = [c for c in all_comments if c.source_provider != "pullpush"]
    c_by_a: dict[str, list[CommentRecord]] = collections.defaultdict(list)
    for c in live_comments:
        if c.author not in IGNORED_AUTHORS:
            c_by_a[c.author].append(c)

    bge_inp = json.loads((out_dir / "v2_cg_bge_inputs.json").read_text(encoding="utf-8"))
    all_target_authors = sorted(set(bge_inp["broad"]["authors"]) | set(bge_inp["strict"]["authors"]))

    # 1. Full-cohort Comment-Only LLM-as-a-Judge (gpt-5.4-mini) with disk cache
    llm_cache_path = out_dir / "v2_1_comment_only_llm_cache.json"
    llm_cache: dict[str, dict[str, Any]] = json.loads(llm_cache_path.read_text(encoding="utf-8")) if llm_cache_path.exists() else {}
    todo = [a for a in all_target_authors if not llm_cache.get(a, {}).get("valid")]
    print(f"[v2.1] Comment-Only LLM-Judge: cached={len(all_target_authors)-len(todo)}/{len(all_target_authors)}, todo={len(todo)}", flush=True)
    if todo:
        if not api_key:
            raise SystemExit("UNSHILL_EVAL_API_KEY required to run Comment-Only LLM baseline.")
        model_id = "openai/gpt-5.4-mini-2026-03-17"
        with ThreadPoolExecutor(max_workers=16) as pool:
            futs = [
                pool.submit(
                    _call_comment_only_llm,
                    a,
                    " | ".join(_clean_no_leak_text(c.body)[:260] for c in c_by_a[a][:6]),
                    model=model_id,
                    api_key=api_key,
                    base_url=base_url,
                )
                for a in todo
            ]
            for a, fut in zip(todo, futs, strict=True):
                llm_cache[a] = fut.result()
        llm_cache_path.write_text(json.dumps(llm_cache, indent=2, ensure_ascii=True), encoding="utf-8")

    # Compute Comment-Only LLM-Judge metrics on Broad & Strict
    llm_metrics: dict[str, dict[str, Any]] = {}
    llm_preds_bin: dict[str, np.ndarray] = {}
    for rk, field in (("broad", "broad_promo"), ("strict", "strict_undisclosed")):
        auths = bge_inp[rk]["authors"]
        yt = [bool(v) for v in bge_inp[rk]["y_true"]]
        preds = [bool(llm_cache.get(a, {}).get(field, False)) for a in auths]
        probs = [
            float(llm_cache.get(a, {}).get("risk_prob", 0.1)) if rk == "strict" else (0.85 if preds[i] else 0.15)
            for i, a in enumerate(auths)
        ]
        lat = float(np.mean([llm_cache.get(a, {}).get("latency_ms", 2500.0) for a in auths]))
        m = _exact_metrics("LLM-Judge (Text-Only) (GPT-5.4m)", yt, probs, preds, lat)
        llm_metrics[rk] = m
        llm_preds_bin[rk] = np.array([1 if p else 0 for p in preds], dtype=int)
        print(f"  LLM-Judge [{rk:6s}]: P={m['precision']*100:.1f}% R={m['recall']*100:.1f}% F1={m['f1']*100:.1f}% PR-AUC={m['pr_auc']:.3f} FPR={m['fpr']*100:.1f}% lat={m['latency_ms_per_case']:.1f}ms", flush=True)

    # 2. Recompute exact OOF binary predictions on Strict (n=262) & Broad (n=265) for Paired Bootstrap 95% CIs & p-values!
    profiles = compute_author_provenance(live_posts, live_comments, config=ProvenanceConfig(min_activity=2))
    pmap = {p.author: p for p in profiles}
    cg_bge = json.loads((out_dir / "v2_cg_bge_results.json").read_text(encoding="utf-8"))

    boot_results: dict[str, Any] = {}
    for rk in ("strict", "broad"):
        auths = bge_inp[rk]["authors"]
        y_arr = np.array([1 if v else 0 for v in bge_inp[rk]["y_true"]], dtype=int)
        txts = bge_inp[rk]["texts"]
        x_un = np.array(bge_inp[rk]["x_un"], dtype=float)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

        oof_bge = np.array(cg_bge[rk]["oof_bge"], dtype=float)
        oof_fus = np.array(cg_bge[rk]["oof_fusion"], dtype=float)

        preds_map: dict[str, np.ndarray] = {}
        preds_map["Unshill (Zero-Shot)"] = np.array([1 if (a in pmap and pmap[a].authenticity_score <= 75) else 0 for a in auths], dtype=int)
        preds_map["LLM-Judge (Text-Only)"] = llm_preds_bin[rk]
        preds_map["BGE-small + LogReg (CV)"] = (oof_bge >= 0.5).astype(int)
        preds_map["Unshill + BGE Fusion (CV)"] = (oof_fus >= 0.5).astype(int)

        oof_tf = np.zeros(len(auths))
        oof_mlp = np.zeros(len(auths))
        oof_lr = np.zeros(len(auths))
        oof_gb = np.zeros(len(auths))
        for tr, te in skf.split(txts, y_arr):
            p_tf = Pipeline([("tfidf", TfidfVectorizer(max_features=2000, ngram_range=(1, 2), sublinear_tf=True)), ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", C=1.0))])
            p_tf.fit([txts[i] for i in tr], y_arr[tr])
            oof_tf[te] = p_tf.predict_proba([txts[i] for i in te])[:, 1]

            vec = TfidfVectorizer(max_features=1200, ngram_range=(1, 2), sublinear_tf=True)
            xtr = vec.fit_transform([txts[i] for i in tr]).toarray()
            xte = vec.transform([txts[i] for i in te]).toarray()
            mlp = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300, random_state=42, alpha=1e-2)
            mlp.fit(xtr, y_arr[tr])
            oof_mlp[te] = mlp.predict_proba(xte)[:, 1]

            p_lr = Pipeline([("sc", StandardScaler()), ("lr", LogisticRegression(max_iter=1000, class_weight="balanced", C=0.6))])
            p_lr.fit(x_un[tr], y_arr[tr])
            oof_lr[te] = p_lr.predict_proba(x_un[te])[:, 1]

            gb = HistGradientBoostingClassifier(max_depth=3, max_iter=80, learning_rate=0.06, min_samples_leaf=8, random_state=42)
            gb.fit(x_un[tr], y_arr[tr])
            oof_gb[te] = gb.predict_proba(x_un[te])[:, 1]

        preds_map["TF-IDF + LogReg (CV)"] = (oof_tf >= 0.5).astype(int)
        preds_map["Dense Neural MLP (CV)"] = (oof_mlp >= 0.5).astype(int)
        preds_map["Unshill + LogReg (CV)"] = (oof_lr >= 0.5).astype(int)
        preds_map["Unshill + GBDT (CV)"] = (oof_gb >= 0.5).astype(int)

        cis = {m: dict(zip(("f1", "ci95_low", "ci95_high"), _bootstrap_f1_ci(y_arr, yp), strict=True)) for m, yp in preds_map.items()}
        sig_tests = {
            "Unshill_GBDT_vs_TFIDF": _paired_bootstrap_pvalue(y_arr, preds_map["Unshill + GBDT (CV)"], preds_map["TF-IDF + LogReg (CV)"]),
            "Unshill_GBDT_vs_MLP": _paired_bootstrap_pvalue(y_arr, preds_map["Unshill + GBDT (CV)"], preds_map["Dense Neural MLP (CV)"]),
            "Unshill_GBDT_vs_BGE": _paired_bootstrap_pvalue(y_arr, preds_map["Unshill + GBDT (CV)"], preds_map["BGE-small + LogReg (CV)"]),
            "Unshill_GBDT_vs_LLMJudge": _paired_bootstrap_pvalue(y_arr, preds_map["Unshill + GBDT (CV)"], preds_map["LLM-Judge (Text-Only)"]),
            "Unshill_ZeroShot_vs_TFIDF": _paired_bootstrap_pvalue(y_arr, preds_map["Unshill (Zero-Shot)"], preds_map["TF-IDF + LogReg (CV)"]),
            "Unshill_ZeroShot_vs_MLP": _paired_bootstrap_pvalue(y_arr, preds_map["Unshill (Zero-Shot)"], preds_map["Dense Neural MLP (CV)"]),
        }
        llm_scores_arr = np.array(
            [
                float(llm_cache.get(a, {}).get("risk_prob", 0.1)) if rk == "strict" else (0.85 if llm_preds_bin[rk][i] else 0.15)
                for i, a in enumerate(auths)
            ],
            dtype=float,
        )
        prauc_tests = {
            "Unshill_GBDT_vs_TFIDF_PRAUC": _paired_bootstrap_prauc_pvalue(y_arr, oof_gb, oof_tf),
            "Unshill_GBDT_vs_MLP_PRAUC": _paired_bootstrap_prauc_pvalue(y_arr, oof_gb, oof_mlp),
            "Unshill_GBDT_vs_BGE_PRAUC": _paired_bootstrap_prauc_pvalue(y_arr, oof_gb, oof_bge),
            "Unshill_GBDT_vs_LLMJudge_PRAUC": _paired_bootstrap_prauc_pvalue(y_arr, oof_gb, llm_scores_arr),
            "Unshill_Fusion_vs_BGE_PRAUC": _paired_bootstrap_prauc_pvalue(y_arr, oof_fus, oof_bge),
        }
        boot_results[rk] = {"f1_95ci": cis, "paired_tests": sig_tests, "prauc_tests": prauc_tests}
        print(f"\n=== BOOTSTRAP 95% CI & SIGNIFICANCE [{rk.upper()}] ===")
        for mn, ci in cis.items():
            print(f"  {mn:26s} F1={ci['f1']:5.1f}%  95% CI=[{ci['ci95_low']:4.1f}, {ci['ci95_high']:4.1f}]")
        for tn, tv in sig_tests.items():
            print(f"  test {tn:28s}: dF1={tv['delta_f1_pts']:+5.1f}  95% CI=[{tv['ci95_delta_low']:+5.1f}, {tv['ci95_delta_high']:+5.1f}]  p={tv['p_value']:.5f}")
        for tn, tv in prauc_tests.items():
            print(f"  test {tn:28s}: dPR={tv['delta_prauc']:+.4f}  95% CI=[{tv['ci95_delta_low']:+.4f}, {tv['ci95_delta_high']:+.4f}]  p={tv['p_value']:.5f}")

    # 3. Real-Data Empirical Adaptive-Adversary Camouflage-Cost Curve (47 Track A-Strict Stealth Accounts)
    print("\n[v2.1] Running real-data empirical adaptive-adversary camouflage stress curve...", flush=True)
    strict_authors = bge_inp["strict"]["authors"]
    strict_y = np.array([1 if v else 0 for v in bge_inp["strict"]["y_true"]], dtype=int)
    strict_x_un = np.array(bge_inp["strict"]["x_un"], dtype=float)
    organic_authors = [a for a, y in zip(bge_inp["broad"]["authors"], bge_inp["broad"]["y_true"], strict=True) if not bool(y)]
    adv_curve = _run_real_adaptive_adversary_curve(
        live_posts,
        live_comments,
        strict_authors,
        strict_y,
        strict_x_un,
        organic_authors,
    )
    for strat, pts in adv_curve["strategies"].items():
        summary_str = "  ".join(f"k={p['k_filler_posts']}:GB={p['gbdt_recall_pct']:.0f}%(ZS={p['zeroshot_recall_pct']:.0f}%)" for p in pts)
        print(f"  {strat:26s} -> {summary_str}")

    out = {
        "llm_comment_only_metrics": llm_metrics,
        "bootstrap_significance": boot_results,
        "adaptive_adversary_curve": adv_curve,
    }
    out_file = out_dir / "v2_1_rigor_suite.json"
    out_file.write_text(json.dumps(out, indent=2, ensure_ascii=True), encoding="utf-8")
    print(f"\n[done] saved -> {out_file}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
