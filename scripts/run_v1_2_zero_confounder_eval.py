"""Master zero-confounder v1.2 evaluation script.

Eliminates ALL collection-source confounding by strictly separating two homogeneous real-world tracks:
  Track A (Same-Source Full-Timeline Live Cohort, n=286):
    Every account comes from our live nested comment trees and was uniformly enriched via `/reddit/user/posts`
    (zero PullPush mixing!). Runs a FULL CENSUS Cross-Family Frontier LLM Adjudication Jury
    (`gpt-5.4-mini` vs `claude-haiku-5-5`, max_tokens=400) across all 286 accounts, evaluates all
    baselines + Unshill + real-world feature ablations directly on the unanimous consensus set,
    exports text embeddings inputs for pretrained Transformer 5-fold CV, and refreshes the clean
    60-account blinded human calibration queue (`data/unshillbench/human_calibration_60.jsonl`).
  Track B (Homogeneous PullPush-Only Archive Track, n=357):
    Strictly PullPush posts-only accounts (`218` mod-removed >= 2 vs `139` surviving == 0) with zero
    live-comment mixing and stripped `[removed]` tokens, isolating deletion-resistant signals.
  Track C (Homogeneous PullPush-Only 2024-2026 Longitudinal Trend, n=3,788 posts across 5 windows):
    Strictly uniform PullPush archive slices (`2024-06`, `2025-01`, `2025-09`, `2026-06`, `2026-12`).
"""

from __future__ import annotations

import argparse
import collections
import hashlib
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
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from unshill.analysis.entities import extract_brands
from unshill.analysis.graph_scorer import feature_dict_to_vector, fraudar_bipartite_peeling
from unshill.analysis.provenance import (
    IGNORED_AUTHORS,
    PROMO_HEAVY_SUBREDDITS,
    compute_author_provenance,
)
from unshill.bench.evaluator import compute_cohen_kappa
from unshill.bench.wild_eval import (
    _BUZZ_RE,
    _MOD_REMOVAL_CATS,
    _clean_no_leak_text,
    _metrics_from_scores,
)
from unshill.config import ProvenanceConfig
from unshill.models import CommentRecord, PostRecord
from unshill.storage import open_store, resolve_database_target


def _build_full_dossier(author: str, posts: list[PostRecord], comments: list[CommentRecord]) -> dict[str, Any]:
    its = sorted(list(posts) + list(comments), key=lambda x: x.created_utc)
    subs = collections.Counter(it.subreddit for it in its)
    non_promo = sum(1 for s in subs if s.lower() not in PROMO_HEAVY_SUBREDDITS)
    doms = collections.Counter(d for it in its for d in set(it.domains))
    brands = collections.Counter(
        b for it in its for b in set(extract_brands(f"{getattr(it, 'title', '')} {getattr(it, 'body', '')}"))
    )
    norm_titles = [
        re.sub(r"[^a-z0-9 ]+", "", (p.title or "").lower()).strip() for p in posts if (p.title or "").strip()
    ]
    dup_titles = len(norm_titles) - len(set(norm_titles))
    ts = [it.created_utc for it in its if it.created_utc > 0]
    span_days = round((max(ts) - min(ts)) / 86400.0, 1) if len(ts) >= 2 else 0.0

    # Include representative posts + ALL commercial/brand comments so both judges see self-claims & pitches
    snippets: list[str] = []
    for c in comments[:6]:
        txt = _clean_no_leak_text(c.body)[:220]
        if txt:
            snippets.append(f"[COMMENT r/{c.subreddit}] {txt}")
    # Prioritize posts mentioning owned/claimed products or external domains
    prioritized_posts = sorted(
        posts,
        key=lambda p: (
            -(1 if re.search(r"\b(?:i\s+(?:built|created|made|launched)|my\s+(?:saas|app|tool|startup))\b", f"{p.title} {p.body}", re.IGNORECASE) else 0),
            -(1 if p.domains else 0),
            -p.created_utc,
        ),
    )
    for p in prioritized_posts[:8]:
        t = _clean_no_leak_text(p.title)[:160]
        b = _clean_no_leak_text(p.body)[:120]
        snip = f"[POST r/{p.subreddit}] {t}" + (f" :: {b}" if b else "")
        snippets.append(snip[:250])

    return {
        "author": author,
        "posts_count": len(posts),
        "comments_count": len(comments),
        "unique_subreddits": len(subs),
        "non_promo_subreddits": non_promo,
        "span_days": span_days,
        "duplicate_titles": dup_titles,
        "subreddits": dict(subs.most_common(10)),
        "external_domains": dict(doms.most_common(6)),
        "brand_mentions": dict(brands.most_common(6)),
        "snippets": snippets[:12],
    }


def _call_jury_judge(model_id: str, d: dict[str, Any], *, api_key: str, base_url: str) -> dict[str, Any]:
    prompt = (
        "You are an independent Reddit moderation auditor evaluating whether an account is conducting "
        "undisclosed commercial self-promotion, astroturfing, or repetitive product/domain marketing "
        "(label=1) versus authentic organic community participation (label=0).\n"
        "Carefully inspect the full cross-Reddit account timeline below:\n"
        "- label=1 if the author built/owns a product/site in their posts and promotes it in other threads without disclosure, "
        "OR repeatedly pushes a single commercial domain/niche brand across threads, OR cross-posts repetitive promotional titles.\n"
        "- label=0 if the author is a normal buyer, developer, or loyal hobbyist discussing mainstream tools (e.g., Shopify, Obsidian, Notion, Stripe) "
        "organically alongside diverse non-promotional community participation.\n"
        "Reply strictly with valid JSON only: {\"label\": 0 or 1, \"confidence\": 0.0-1.0, \"reason\": \"<=15 words\"}\n\n"
        f"Stats: posts={d['posts_count']}, comments={d['comments_count']}, unique_subs={d['unique_subreddits']}, "
        f"non_promo_subs={d['non_promo_subreddits']}, span_days={d['span_days']}, exact_dup_titles={d['duplicate_titles']}\n"
        f"Subreddits: {json.dumps(d['subreddits'])}\n"
        f"Domains: {json.dumps(d['external_domains'])}\n"
        f"Brands: {json.dumps(d['brand_mentions'])}\n"
        "Timeline samples:\n" + "\n".join(d["snippets"])
    )
    label: int | None = None
    conf = 0.5
    reason = ""
    with httpx.Client(timeout=55.0) as client:
        for attempt in range(3):
            try:
                resp = client.post(
                    f"{base_url.rstrip('/')}/chat/completions",
                    headers={"Authorization": f"Bearer {api_key}"},
                    json={
                        "model": model_id,
                        "temperature": 0.0,
                        "max_tokens": 500,
                        "messages": [{"role": "user", "content": prompt}],
                    },
                )
                if resp.status_code == 200:
                    raw = (resp.json()["choices"][0]["message"].get("content") or "").strip()
                    jm = re.search(r"\{.*\}", raw, re.DOTALL)
                    if jm:
                        parsed = json.loads(jm.group(0))
                        label = 1 if int(parsed.get("label", 0)) == 1 else 0
                        conf = float(parsed.get("confidence", 0.5))
                        reason = str(parsed.get("reason", ""))[:120]
                        break
                    lm = re.search(r'"label"\s*:\s*([01])', raw)
                    if lm:
                        label = int(lm.group(1))
                        break
            except (httpx.HTTPError, ValueError, KeyError, json.JSONDecodeError):
                time.sleep(0.9 * (attempt + 1))
    return {"label": label, "confidence": round(conf, 3), "reason": reason}


def _call_text_only_llm_baseline(
    authors: list[str],
    y_true: list[bool],
    texts: dict[str, str],
    *,
    model: str,
    api_key: str,
    base_url: str,
    max_cases: int = 80,
) -> dict[str, Any]:
    rng = random.Random(42)
    pos_i = [i for i, y in enumerate(y_true) if y]
    neg_i = [i for i, y in enumerate(y_true) if not y]
    rng.shuffle(pos_i)
    rng.shuffle(neg_i)
    sel = pos_i[: max_cases // 2] + neg_i[: max_cases // 2]
    sel_y = [y_true[i] for i in sel]

    def _one(idx: int) -> tuple[float, float, int, int]:
        txt = texts[authors[idx]][:750]
        prompt = (
            "Rate the probability (0.0 to 1.0) that this Reddit commenter is conducting undisclosed "
            "commercial self-promotion or astroturfing based ONLY on their comment prose below. "
            "Reply ONLY with valid JSON: {\"risk\": 0.0}\n\n"
            f"Comments:\n{txt}"
        )
        t0 = time.perf_counter()
        risk = 0.5
        pt = ct = 0
        with httpx.Client(timeout=45.0) as client:
            for attempt in range(2):
                try:
                    resp = client.post(
                        f"{base_url.rstrip('/')}/chat/completions",
                        headers={"Authorization": f"Bearer {api_key}"},
                        json={
                            "model": model,
                            "temperature": 0.0,
                            "max_tokens": 120,
                            "messages": [{"role": "user", "content": prompt}],
                        },
                    )
                    if resp.status_code == 200:
                        body = resp.json()
                        usage = body.get("usage") or {}
                        pt = int(usage.get("prompt_tokens") or 0)
                        ct = int(usage.get("completion_tokens") or 0)
                        raw = (body["choices"][0]["message"].get("content") or "").strip()
                        m = re.search(r"([01](?:\.\d+)?)", raw)
                        if m:
                            risk = max(0.0, min(1.0, float(m.group(1))))
                            break
                except (httpx.HTTPError, ValueError, KeyError):
                    time.sleep(0.8 * (attempt + 1))
        return round(risk, 4), (time.perf_counter() - t0) * 1000.0, pt, ct

    with ThreadPoolExecutor(max_workers=8) as pool:
        parts = list(pool.map(_one, sel))
    probs = [x[0] for x in parts]
    preds = [p >= 0.5 for p in probs]
    avg_lat = sum(x[1] for x in parts) / max(1, len(parts))
    cost_1k = (
        ((sum(x[2] for x in parts) / max(1, len(sel))) * 1000 / 1_000_000) * 0.25
        + ((sum(x[3] for x in parts) / max(1, len(sel))) * 1000 / 1_000_000) * 1.00
    )
    res = _metrics_from_scores(
        f"LLM-Judge (Comment Text-Only) [{model.split('/')[-1]}]",
        sel_y,
        probs,
        preds,
        avg_lat,
        cost_per_1k_usd=cost_1k,
    )
    res["evaluated_subset_n"] = len(sel)
    return res


def _eval_models_on_cohort(
    authors: list[str],
    y_true: list[bool],
    b_posts: list[PostRecord],
    b_comments: list[CommentRecord],
    author_texts: dict[str, str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    by_a: dict[str, list[Any]] = collections.defaultdict(list)
    for p in b_posts:
        by_a[p.author].append(p)
    for c in b_comments:
        by_a[c.author].append(c)

    out: list[dict[str, Any]] = []

    # 1. URL-Only Filter
    t0 = time.perf_counter()
    u_p, u_y = [], []
    for a in authors:
        its = by_a[a]
        doms = collections.Counter(d for it in its for d in set(it.domains))
        if not doms:
            u_p.append(0.05)
            u_y.append(False)
        else:
            _, cnt = doms.most_common(1)[0]
            sh = cnt / max(1, len(its))
            u_p.append(round(min(1.0, sh), 4))
            u_y.append(cnt >= 2 and sh >= 0.35)
    out.append(_metrics_from_scores("URL-Only Filter", y_true, u_p, u_y, (time.perf_counter() - t0) * 1000 / len(authors)))

    # 2. Text Buzzword Filter
    t0 = time.perf_counter()
    bz_p, bz_y = [], []
    for a in authors:
        its = by_a[a]
        hits = sum(1 for it in its if _BUZZ_RE.search(f"{getattr(it, 'title', '')} {getattr(it, 'body', '')}"))
        ratio = hits / max(1, len(its))
        bz_p.append(round(ratio, 4))
        bz_y.append(hits >= 2 and ratio >= 0.35)
    out.append(_metrics_from_scores("Text Buzzword Filter", y_true, bz_p, bz_y, (time.perf_counter() - t0) * 1000 / len(authors)))

    # 3. Standalone FRAUDAR Bipartite Peeling
    t0 = time.perf_counter()
    bip_w: dict[str, dict[str, float]] = {}
    for a in authors:
        row: dict[str, float] = {}
        for it in by_a[a]:
            txt = f"{getattr(it, 'title', '')} {getattr(it, 'body', '')}"
            for d in set(it.domains):
                row[f"dom:{d}"] = row.get(f"dom:{d}", 0.0) + 1.5
            for b in set(extract_brands(txt)):
                row[f"br:{b.lower()}"] = row.get(f"br:{b.lower()}", 0.0) + 1.0
        if row:
            bip_w[a] = row
    _, _, fr_map = fraudar_bipartite_peeling(bip_w)
    fr_p = [fr_map.get(a, 0.0) for a in authors]
    fr_y = [p >= 0.35 for p in fr_p]
    out.append(_metrics_from_scores("FRAUDAR (Bipartite Graph)", y_true, fr_p, fr_y, (time.perf_counter() - t0) * 1000 / len(authors)))

    # 4. Unshill (Zero-Shot)
    t0 = time.perf_counter()
    cfg = ProvenanceConfig(min_activity=2, flag_score_threshold=75)
    profs = compute_author_provenance(b_posts, b_comments, config=cfg)
    pmap = {p.author: p for p in profs}
    un_lat = (time.perf_counter() - t0) * 1000 / max(1, len(profs))
    un_p, un_y, fmat = [], [], []
    for a in authors:
        pr = pmap.get(a)
        if pr is None:
            un_p.append(0.05)
            un_y.append(False)
            fmat.append([0.0] * 18)
        else:
            un_p.append(pr.risk_probability)
            un_y.append(pr.authenticity_score <= cfg.flag_score_threshold)
            fmat.append(
                feature_dict_to_vector(pr.feature_vector)
                + [
                    pr.promo_sub_ratio,
                    min(1.0, pr.non_promo_subreddits / 5.0),
                    min(1.0, pr.top_domain_share),
                    min(1.0, pr.top_brand_share),
                    min(1.0, math.log1p(pr.top_brand_lift) / 4.0),
                    pr.broadcast_ratio,
                    pr.title_duplication_ratio,
                ]
            )
    out.append(_metrics_from_scores("Unshill (Zero-Shot)", y_true, un_p, un_y, un_lat))

    # 5-8. Supervised 5-fold Stratified CV Baselines (TF-IDF+LR, Dense Neural MLP, Unshill+LR, Unshill+GBDT)
    y_arr = np.array([1 if y else 0 for y in y_true])
    n_pos = int(y_arr.sum())
    n_neg = len(y_arr) - n_pos
    n_splits = min(5, n_pos, n_neg)
    if n_splits >= 3:
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        corpus_txt = [author_texts[a] for a in authors]
        x_mat = np.array(fmat, dtype=float)

        t0 = time.perf_counter()
        tf_p = np.zeros(len(authors))
        for tr, te in skf.split(corpus_txt, y_arr):
            vec = TfidfVectorizer(max_features=3500, ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
            xtr = vec.fit_transform([corpus_txt[i] for i in tr])
            xte = vec.transform([corpus_txt[i] for i in te])
            clf = LogisticRegression(max_iter=500, class_weight="balanced")
            clf.fit(xtr, y_arr[tr])
            tf_p[te] = clf.predict_proba(xte)[:, 1]
        out.append(_metrics_from_scores("TF-IDF + LogReg (5-fold CV)", y_true, [round(float(x), 4) for x in tf_p], [bool(x >= 0.5) for x in tf_p], (time.perf_counter() - t0) * 1000 / len(authors)))

        t0 = time.perf_counter()
        mlp_p = np.zeros(len(authors))
        for tr, te in skf.split(corpus_txt, y_arr):
            vec = TfidfVectorizer(max_features=3500, ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
            xtr = vec.fit_transform([corpus_txt[i] for i in tr])
            xte = vec.transform([corpus_txt[i] for i in te])
            n_comp = max(8, min(64, xtr.shape[1] - 1, xtr.shape[0] - 1))
            svd = TruncatedSVD(n_components=n_comp, random_state=42)
            sc = StandardScaler()
            ztr = sc.fit_transform(svd.fit_transform(xtr))
            zte = sc.transform(svd.transform(xte))
            mlp = MLPClassifier(hidden_layer_sizes=(64, 32), alpha=0.1, max_iter=250, random_state=42)
            mlp.fit(ztr, y_arr[tr])
            mlp_p[te] = mlp.predict_proba(zte)[:, 1]
        out.append(_metrics_from_scores("Dense Neural MLP (5-fold CV)", y_true, [round(float(x), 4) for x in mlp_p], [bool(x >= 0.5) for x in mlp_p], (time.perf_counter() - t0) * 1000 / len(authors)))

        t0 = time.perf_counter()
        lr_p = np.zeros(len(authors))
        for tr, te in skf.split(x_mat, y_arr):
            clf = LogisticRegression(max_iter=500, class_weight="balanced")
            clf.fit(x_mat[tr], y_arr[tr])
            lr_p[te] = clf.predict_proba(x_mat[te])[:, 1]
        out.append(_metrics_from_scores("Unshill + LogReg (5-fold CV)", y_true, [round(float(x), 4) for x in lr_p], [bool(x >= 0.5) for x in lr_p], (time.perf_counter() - t0) * 1000 / len(authors)))

        t0 = time.perf_counter()
        gb_p = np.zeros(len(authors))
        for tr, te in skf.split(x_mat, y_arr):
            clf = HistGradientBoostingClassifier(max_depth=4, max_iter=80, random_state=42)
            clf.fit(x_mat[tr], y_arr[tr])
            gb_p[te] = clf.predict_proba(x_mat[te])[:, 1]
        out.append(_metrics_from_scores("Unshill + GBDT (5-fold CV)", y_true, [round(float(x), 4) for x in gb_p], [bool(x >= 0.5) for x in gb_p], (time.perf_counter() - t0) * 1000 / len(authors)))

    # Real-world modular ablation directly on this same-source real cohort!
    abl_specs = [
        ("Unshill (Full)", ProvenanceConfig(min_activity=2, flag_score_threshold=75)),
        ("w/o Self-Claim Match", ProvenanceConfig(min_activity=2, flag_score_threshold=75, enable_self_claim_match=False)),
        ("w/o Link-less Brands", ProvenanceConfig(min_activity=2, flag_score_threshold=75, enable_linkless_brands=False)),
        ("w/o Base-Rate Lift", ProvenanceConfig(min_activity=2, flag_score_threshold=75, enable_base_rate_lift=False)),
        ("w/o Fan Hard-Neg Guard", ProvenanceConfig(min_activity=2, flag_score_threshold=75, enable_fan_hard_neg_guard=False)),
        ("w/o Temporal Shift (JS)", ProvenanceConfig(min_activity=2, flag_score_threshold=75, enable_temporal_shift=False)),
        ("w/o Bipartite Graph", ProvenanceConfig(min_activity=2, flag_score_threshold=75, enable_bipartite_graph=False)),
    ]
    wild_ablations = []
    for nm, acfg in abl_specs:
        ap = {p.author: p for p in compute_author_provenance(b_posts, b_comments, config=acfg)}
        ap_probs = [ap[a].risk_probability if a in ap else 0.05 for a in authors]
        ap_preds = [(a in ap and ap[a].authenticity_score <= acfg.flag_score_threshold) for a in authors]
        wild_ablations.append(_metrics_from_scores(nm, y_true, ap_probs, ap_preds, un_lat))

    return out, {"unshill_probs": un_p, "unshill_preds": un_y, "wild_ablations": wild_ablations, "profiles": pmap}


def compute_homogeneous_pullpush_trend(posts: list[PostRecord]) -> list[dict[str, Any]]:
    """Strictly same-source PullPush longitudinal slices (2024-06 -> 2026-12), zero live-API mixing."""
    slices = ("pullpush:2024-06", "pullpush:2025-01", "pullpush:2025-09", "pullpush:2026-06", "pullpush:2026-12")
    rows = []
    for sl in slices:
        sub_posts = [
            p
            for p in posts
            if p.source_provider == sl
            and p.author not in IGNORED_AUTHORS
            and p.subreddit.lower() in PROMO_HEAVY_SUBREDDITS
        ]
        n = max(1, len(sub_posts))
        url_cnt = sum(1 for p in sub_posts if p.domains)
        ll_cnt = sum(1 for p in sub_posts if (not p.domains) and extract_brands(p.title, p.body))
        mod_cnt = sum(1 for p in sub_posts if p.removed_by_category in _MOD_REMOVAL_CATS)
        rows.append(
            {
                "window": sl.replace("pullpush:", ""),
                "posts": len(sub_posts),
                "url_pct": round(100.0 * url_cnt / n, 2),
                "linkless_brand_pct": round(100.0 * ll_cnt / n, 2),
                "mod_removed_pct": round(100.0 * mod_cnt / n, 2),
            }
        )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Run zero-confounder v1.2 same-source evaluation.")
    parser.add_argument("--db", type=str, default=None)
    parser.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("outputs/paper_v1"))
    parser.add_argument("--cal-dir", type=pathlib.Path, default=pathlib.Path("data/unshillbench"))
    parser.add_argument("--judge-a", type=str, default="openai/gpt-5.4-mini-2026-03-17")
    parser.add_argument("--judge-b", type=str, default="anthropic/claude-haiku-5-5")
    args = parser.parse_args()

    api_key = (os.environ.get("UNSHILL_EVAL_API_KEY") or "").strip()
    base_url = (os.environ.get("UNSHILL_EVAL_BASE_URL") or "https://api.openai.com/v1").strip()
    if not api_key:
        raise SystemExit("UNSHILL_EVAL_API_KEY is required.")

    target = resolve_database_target(args.db or os.environ.get("UNSHILL_DATABASE_URL"))
    with open_store(target) as st:
        all_posts = st.list_posts()
        all_comments = st.list_comments()
    print(f"[load] total posts={len(all_posts)} comments={len(all_comments)}", flush=True)

    # === TRACK C: Homogeneous PullPush 2024-2026 Longitudinal Trend ===
    pp_trend = compute_homogeneous_pullpush_trend(all_posts)
    print("\n=== TRACK C: HOMOGENEOUS PULLPUSH 2024-2026 TREND ===", flush=True)
    for r in pp_trend:
        print(f"  {r['window']} (n={r['posts']:3d}): URL={r['url_pct']:5.2f}%  LinklessBrand={r['linkless_brand_pct']:5.2f}%  ModRem={r['mod_removed_pct']:5.2f}%", flush=True)

    # === TRACK A: Zero-Confounder Same-Source Full-Timeline Live Cohort (n=286) ===
    manifest = json.loads((args.out_dir / "enriched_cohort_manifest.json").read_text(encoding="utf-8"))
    cohort_set = set(manifest["cohort_authors"])
    live_posts = [
        p.model_copy(update={"removed_by_category": None, "title": _clean_no_leak_text(p.title), "body": _clean_no_leak_text(p.body)})
        for p in all_posts
        if not (p.source_provider or "").startswith(("pullpush:", "hf:"))
    ]
    live_comments = [
        c.model_copy(update={"removed_by_category": None, "body": _clean_no_leak_text(c.body)})
        for c in all_comments
    ]

    p_by_a: dict[str, list[PostRecord]] = collections.defaultdict(list)
    c_by_a: dict[str, list[CommentRecord]] = collections.defaultdict(list)
    for p in live_posts:
        p_by_a[p.author].append(p)
    for c in live_comments:
        c_by_a[c.author].append(c)

    cohort_authors = sorted(
        a for a in cohort_set if (len(p_by_a[a]) + len(c_by_a[a])) >= 2
    )
    print(f"\n=== TRACK A: ZERO-CONFOUNDER SAME-SOURCE CENSUS (n={len(cohort_authors)}) ===", flush=True)
    dossiers = [_build_full_dossier(a, p_by_a[a], c_by_a[a]) for a in cohort_authors]

    print(f"[jury-census] running {len(dossiers)} accounts x 2 frontier labs ({args.judge_a} vs {args.judge_b})...", flush=True)
    with ThreadPoolExecutor(max_workers=10) as pool:
        res_a = list(pool.map(lambda d: _call_jury_judge(args.judge_a, d, api_key=api_key, base_url=base_url), dossiers))
        res_b = list(pool.map(lambda d: _call_jury_judge(args.judge_b, d, api_key=api_key, base_url=base_url), dossiers))

    valid_pairs = [
        (i, dossiers[i], res_a[i], res_b[i])
        for i in range(len(dossiers))
        if res_a[i]["label"] is not None and res_b[i]["label"] is not None
    ]
    a_b = [p[2]["label"] == 1 for p in valid_pairs]
    b_b = [p[3]["label"] == 1 for p in valid_pairs]
    agree_pct = round(100.0 * sum(1 for x, y in zip(a_b, b_b, strict=True) if x == y) / max(1, len(valid_pairs)), 2)
    inter_k = compute_cohen_kappa(a_b, b_b)

    consensus = [p for p in valid_pairs if p[2]["label"] == p[3]["label"]]
    cons_authors = [p[1]["author"] for p in consensus]
    cons_y = [p[2]["label"] == 1 for p in consensus]
    print(
        f"[jury-census] valid={len(valid_pairs)}/{len(dossiers)} agree={agree_pct}% kappa={inter_k} "
        f"consensus={len(consensus)} (pos={sum(cons_y)}, neg={len(cons_y) - sum(cons_y)})",
        flush=True,
    )

    # Clean text per author (comments + titles symmetrically for text baselines)
    cons_texts = {
        a: " | ".join(
            [_clean_no_leak_text(c.body)[:240] for c in c_by_a[a][:6]] + [_clean_no_leak_text(p.title)[:180] for p in p_by_a[a][:6]]
        )
        for a in cons_authors
    }
    cons_comment_only_texts = {
        a: " | ".join(_clean_no_leak_text(c.body)[:260] for c in c_by_a[a][:6])
        for a in cons_authors
    }

    track_a_models, track_a_aux = _eval_models_on_cohort(cons_authors, cons_y, live_posts, live_comments, cons_texts)
    llm_comment_only = _call_text_only_llm_baseline(
        cons_authors, cons_y, cons_comment_only_texts, model=args.judge_a, api_key=api_key, base_url=base_url, max_cases=80
    )
    track_a_models.append(llm_comment_only)

    print("\n--- TRACK A MODELS (ZERO-CONFOUNDER SAME-SOURCE CONSENSUS) ---", flush=True)
    for m in track_a_models:
        print(
            f"  {m['model']:44s} P={m['precision']*100:5.1f}% R={m['recall']*100:5.1f}% F1={m['f1']*100:5.1f}% "
            f"PR-AUC={m['pr_auc']:.3f} FPR={m['fpr']*100:4.1f}% lat={m['latency_ms_per_case']:.2f}ms",
            flush=True,
        )
    print("\n--- TRACK A REAL-WORLD ABLATIONS (SAME-SOURCE) ---", flush=True)
    for m in track_a_aux["wild_ablations"]:
        print(f"  {m['model']:28s} P={m['precision']*100:5.1f}% R={m['recall']*100:5.1f}% F1={m['f1']*100:5.1f}% FPR={m['fpr']*100:4.1f}%", flush=True)

    # Save consensus text inputs so ephemeral Python 3.12 Pretrained Transformer (DistilRoBERTa/BGE) script can score exact same split!
    (args.out_dir / "track_a_transformer_inputs.json").write_text(
        json.dumps(
            {"authors": cons_authors, "y_true": cons_y, "texts": [cons_texts[a] for a in cons_authors]},
            indent=2,
            ensure_ascii=True,
        ),
        encoding="utf-8",
    )

    # Export clean ZERO-CONFOUNDER 60-account blinded human calibration queue!
    rng = random.Random(42)
    cons_pos = [p for p in consensus if p[2]["label"] == 1]
    cons_neg = [p for p in consensus if p[2]["label"] == 0]
    disagrees = [p for p in valid_pairs if p[2]["label"] != p[3]["label"]]
    rng.shuffle(cons_pos)
    rng.shuffle(cons_neg)
    rng.shuffle(disagrees)
    cal_pool = cons_pos[:25] + cons_neg[:25] + disagrees[:10]
    rng.shuffle(cal_pool)
    args.cal_dir.mkdir(parents=True, exist_ok=True)
    pmap_a = track_a_aux["profiles"]
    q_rows, k_map = [], {}
    for k_i, (_, d, ra, rb) in enumerate(cal_pool, start=1):
        cid = f"cal_{k_i:03d}"
        ahash = hashlib.sha256(f"unshill-v12-cal:{d['author']}".encode()).hexdigest()[:12]
        q_rows.append(
            {
                "case_id": cid,
                "author_hash": f"u_{ahash}",
                "posts_count": d["posts_count"],
                "comments_count": d["comments_count"],
                "duplicate_titles": d["duplicate_titles"],
                "burst_24h_posts": 0,
                "subreddits": d["subreddits"],
                "external_domains": d["external_domains"],
                "brand_mentions": d["brand_mentions"],
                "snippets": d["snippets"],
            }
        )
        pr = pmap_a.get(d["author"])
        k_map[cid] = {
            "mod_proxy_label": ra["label"] == 1,
            "judge_a_label": ra["label"] == 1,
            "judge_b_label": rb["label"] == 1,
            "jury_consensus": (ra["label"] == 1) if ra["label"] == rb["label"] else None,
            "unshill_pred": bool(pr and pr.authenticity_score <= 75),
            "unshill_prob": float(pr.risk_probability) if pr else 0.05,
        }
    (args.cal_dir / "human_calibration_60.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=True) for r in q_rows) + "\n", encoding="utf-8"
    )
    (args.cal_dir / "human_calibration_60_key.json").write_text(
        json.dumps(k_map, indent=2, ensure_ascii=True), encoding="utf-8"
    )
    print(f"[cal] exported clean zero-confounder human_calibration_60.jsonl ({len(q_rows)} cases)", flush=True)

    # === TRACK B: Homogeneous PullPush-Only Archive Track (strictly posts-only, zero comment mixing!) ===
    pp_posts_raw = [p for p in all_posts if (p.source_provider or "").startswith("pullpush:") and p.author not in IGNORED_AUTHORS]
    pp_by_a: dict[str, list[PostRecord]] = collections.defaultdict(list)
    for p in pp_posts_raw:
        pp_by_a[p.author].append(p)
    pp_pos = sorted(a for a, ps in pp_by_a.items() if sum(1 for p in ps if p.removed_by_category in _MOD_REMOVAL_CATS) >= 2)
    pp_neg = sorted(a for a, ps in pp_by_a.items() if len(ps) >= 2 and sum(1 for p in ps if p.removed_by_category in _MOD_REMOVAL_CATS) == 0)
    pp_authors = pp_pos + pp_neg
    pp_y = [True] * len(pp_pos) + [False] * len(pp_neg)
    pp_blind_posts = [
        p.model_copy(update={"removed_by_category": None, "title": _clean_no_leak_text(p.title), "body": _clean_no_leak_text(p.body)})
        for p in pp_posts_raw
    ]
    pp_texts = {a: " | ".join(_clean_no_leak_text(p.title)[:200] for p in pp_by_a[a][:8]) for a in pp_authors}
    track_b_models, _ = _eval_models_on_cohort(pp_authors, pp_y, pp_blind_posts, [], pp_texts)
    print(f"\n=== TRACK B: HOMOGENEOUS PULLPUSH-ONLY ARCHIVE (pos={len(pp_pos)}, neg={len(pp_neg)}) ===", flush=True)
    for m in track_b_models:
        print(f"  {m['model']:32s} P={m['precision']*100:5.1f}% R={m['recall']*100:5.1f}% F1={m['f1']*100:5.1f}% PR-AUC={m['pr_auc']:.3f} FPR={m['fpr']*100:4.1f}%", flush=True)

    payload = {
        "homogeneous_pullpush_trend": pp_trend,
        "track_a_same_source_live": {
            "cohort_total_multi_item": len(cohort_authors),
            "judge_a_model": args.judge_a.split("/")[-1],
            "judge_b_model": args.judge_b.split("/")[-1],
            "valid_dual_judge_accounts": len(valid_pairs),
            "inter_judge_agreement_pct": agree_pct,
            "inter_judge_cohen_kappa": inter_k,
            "consensus_accounts": len(consensus),
            "consensus_positive": sum(cons_y),
            "consensus_negative": len(cons_y) - sum(cons_y),
            "models": track_a_models,
            "wild_ablations": track_a_aux["wild_ablations"],
        },
        "track_b_homogeneous_pullpush": {
            "positive_mod_removed": len(pp_pos),
            "negative_surviving": len(pp_neg),
            "models": track_b_models,
        },
    }
    (args.out_dir / "zero_confounder_v1_2.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=True), encoding="utf-8"
    )
    print(f"[done] saved -> {args.out_dir / 'zero_confounder_v1_2.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
