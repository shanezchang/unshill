"""Unshill v2.0 — 4-Family Criteria-Grounded Fact Verification & Dual-Regime Benchmark.

Inspired by Criteria-Grounded Verification (PeopleSearchBench, EMNLP 2026), replaces
subjective holistic LLM-as-a-Judge prompts with four atomic, quote-grounded factual
predicates (C1-C4) audited independently across four distinct frontier LLM families
(OpenAI, Anthropic, DeepSeek, Alibaba Qwen) on all 286 uniform cross-Reddit timelines
in Track A (1,144 total fact-checks), followed by deterministic 3-class derivation:
  - undisclosed_promo: C1=True and C3=True (stealth astroturf / undisclosed or spam)
  - disclosed_founder: C1=True and C3=False (explicitly disclosed first-party self-promo)
  - organic:           C1=False (benign buyer, developer, hobbyist, or mentor)

Also benchmarks all zero-confounder single-modality models under both Broad (C1) and
Strict (C1 & C3) super-majority (>=3/4) consensus regimes, exports exact inputs for
pretrained BGE-small + Unshill Fusion CV, and generates a ready-to-upload Prolific
crowdsourcing CSV with 5 gold attention checks.
"""

from __future__ import annotations

import argparse
import collections
import csv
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
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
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
    _clean_no_leak_text,
    _metrics_from_scores,
)
from unshill.config import ProvenanceConfig
from unshill.storage import open_store, resolve_database_target

FAMILIES: list[tuple[str, str]] = [
    ("openai", "openai/gpt-5.4-mini-2026-03-17"),
    ("anthropic", "anthropic/claude-haiku-5-5"),
    ("deepseek", "deepseek/deepseek-flash-v4.1"),
    ("qwen", "qwen/qwen3.8-flash"),
]

_JSON_OBJ_RE = re.compile(r"\{[^{}]*\}", re.DOTALL)


def _build_dossier(author: str, posts: list[Any], comments: list[Any]) -> dict[str, Any]:
    its = sorted(list(posts) + list(comments), key=lambda x: x.created_utc)
    subs = collections.Counter(it.subreddit for it in its)
    non_promo = sum(1 for s in subs if s.lower() not in PROMO_HEAVY_SUBREDDITS)
    doms = collections.Counter(d for it in its for d in set(it.domains))
    brands = collections.Counter(
        b
        for it in its
        for b in set(extract_brands(f"{getattr(it, 'title', '')} {getattr(it, 'body', '')}"))
    )
    titles = [p.title.strip().lower() for p in posts if getattr(p, "title", "").strip()]
    dup_titles = sum(c - 1 for c in collections.Counter(titles).values() if c >= 2)
    ts = sorted(it.created_utc for it in its if it.created_utc)
    span_days = round((max(ts) - min(ts)) / 86400.0, 1) if len(ts) >= 2 else 0.0

    snippets: list[str] = []
    for c in comments[:6]:
        txt = _clean_no_leak_text(c.body)[:320]
        if txt:
            snippets.append(f"[COMMENT r/{c.subreddit}] {txt}")
    for p in posts[:8]:
        title = _clean_no_leak_text(p.title)[:150]
        body = _clean_no_leak_text(p.body)[:220]
        snippets.append(f"[POST r/{p.subreddit}] {title}" + (f" :: {body}" if body else ""))

    return {
        "author": author,
        "posts_count": len(posts),
        "comments_count": len(comments),
        "unique_subreddits": len(subs),
        "non_promo_subreddits": non_promo,
        "span_days": span_days,
        "duplicate_titles": dup_titles,
        "subreddits": dict(subs.most_common(12)),
        "external_domains": dict(doms.most_common(10)),
        "brand_mentions": dict(brands.most_common(10)),
        "snippets": snippets[:12],
    }


def _derive_3class(c1: bool, c3: bool) -> str:
    if not c1:
        return "organic"
    return "undisclosed_promo" if c3 else "disclosed_founder"


def _parse_json_response(txt: str) -> dict[str, Any] | None:
    raw = (txt or "").strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.IGNORECASE | re.DOTALL).strip()
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict):
            return obj
    except ValueError:
        pass
    for m in reversed(list(_JSON_OBJ_RE.finditer(raw))):
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict) and "c1" in obj:
                return obj
        except ValueError:
            continue
    return None


def _call_criteria_judge(
    model_id: str,
    d: dict[str, Any],
    *,
    api_key: str,
    base_url: str,
) -> dict[str, Any]:
    prompt = (
        "You are a factual evidence auditor performing Criteria-Grounded Verification on a Reddit account timeline.\n"
        "Do NOT make a vague holistic impression. Answer four atomic, evidence-grounded boolean checks strictly from the timeline below:\n\n"
        "1. c1 (Commercial Promotion Present): true ONLY if the account promotes, pitches, launches, advertises, or repeatedly steers readers to a specific commercial product, SaaS, app, agency, or vendor domain. "
        "Set false for normal buyers, developers, students, mentors, or hobbyists merely mentioning mainstream platforms (Shopify, Stripe, Notion, Obsidian, WooCommerce, Claude Code, Cloudflare, etc.) in passing.\n"
        "2. c2 (First-Party Ownership / Affiliation Signal): true if the timeline contains direct evidence the author built, owns, works for, or operates that promoted product/domain "
        "(e.g., 'I built...', 'my SaaS', 'our API', 'Company Name:' launch post, or posting primarily to a vendor-specific domain or brand micro-subreddit).\n"
        "3. c3 (Undisclosed Promotion or Repetitive Spam Conduct): ONLY true if c1 is true AND either "
        "(a) the account recommends/links the product in discussion threads WITHOUT explicitly disclosing ownership/affiliation (posing as a neutral peer or running covert reply-guy funnels), "
        "OR (b) engages in repetitive corporate/SEO/cross-post marketing spam (e.g., >=3 near-identical launch posts or single-domain farming across micro-subreddits). "
        "Set c3=false if c1 is false, OR if the author ONLY shares their own project with clear, honest disclosure ('I built...', 'disclosure: founder', '[Showoff Saturday]') in builder communities without deceptive stealth comments.\n"
        "4. c4 (Substantial Non-Commercial Footprint): true if the account participates meaningfully in unrelated hobby, gaming, local, academic, or general tech-help threads.\n\n"
        "Reply STRICTLY with valid JSON only (no markdown fences, no extra text):\n"
        '{"c1": true/false, "c2": true/false, "c3": true/false, "c4": true/false, "evidence_quote": "<=18 word verbatim quote from timeline or none"}\n\n'
        f"Stats: posts={d['posts_count']}, comments={d['comments_count']}, unique_subs={d['unique_subreddits']}, "
        f"non_promo_subs={d['non_promo_subreddits']}, span_days={d['span_days']}, exact_dup_titles={d['duplicate_titles']}\n"
        f"Subreddits: {json.dumps(d['subreddits'])}\n"
        f"External Domains: {json.dumps(d['external_domains'])}\n"
        f"Brand Mentions: {json.dumps(d['brand_mentions'])}\n"
        "Timeline Samples:\n" + "\n".join(f"- {s}" for s in d["snippets"])
    )
    t0 = time.perf_counter()
    parsed: dict[str, Any] | None = None
    with httpx.Client(timeout=75.0) as client:
        for attempt in range(4):
            try:
                resp = client.post(
                    f"{base_url.rstrip('/')}/chat/completions",
                    headers={"Authorization": f"Bearer {api_key}"},
                    json={
                        "model": model_id,
                        "temperature": 0.0,
                        "max_tokens": 1600,
                        "messages": [{"role": "user", "content": prompt}],
                    },
                )
                if resp.status_code == 200:
                    content = (resp.json()["choices"][0]["message"].get("content") or "").strip()
                    obj = _parse_json_response(content)
                    if obj and all(k in obj for k in ("c1", "c2", "c3", "c4")):
                        c1 = bool(obj["c1"])
                        c2 = bool(obj["c2"])
                        c3 = bool(obj["c3"]) if c1 else False
                        c4 = bool(obj["c4"])
                        parsed = {
                            "c1": c1,
                            "c2": c2,
                            "c3": c3,
                            "c4": c4,
                            "class3": _derive_3class(c1, c3),
                            "evidence_quote": str(obj.get("evidence_quote", ""))[:160],
                        }
                        break
                time.sleep(1.2 * (attempt + 1))
            except (httpx.HTTPError, ValueError, KeyError):
                time.sleep(1.2 * (attempt + 1))
    lat_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    if parsed is None:
        return {"valid": False, "latency_ms": lat_ms}
    return {"valid": True, "latency_ms": lat_ms, **parsed}


def _multiclass_kappa(a: list[str], b: list[str]) -> float:
    n = len(a)
    if n == 0:
        return 0.0
    cats = sorted(set(a) | set(b))
    p_o = sum(1 for x, y in zip(a, b, strict=True) if x == y) / n
    p_e = sum((a.count(c) / n) * (b.count(c) / n) for c in cats)
    if abs(1.0 - p_e) < 1e-12:
        return 1.0 if abs(p_o - 1.0) < 1e-12 else 0.0
    return round((p_o - p_e) / (1.0 - p_e), 4)


def _fleiss_kappa(ratings_per_item: list[list[Any]]) -> float:
    if not ratings_per_item:
        return 0.0
    k_raters = len(ratings_per_item[0])
    if k_raters < 2:
        return 0.0
    cats = sorted({c for row in ratings_per_item for c in row}, key=str)
    n_items = len(ratings_per_item)
    p_cat = {c: sum(row.count(c) for row in ratings_per_item) / (n_items * k_raters) for c in cats}
    p_e = sum(v * v for v in p_cat.values())
    p_i = [
        sum(row.count(c) * (row.count(c) - 1) for c in cats) / (k_raters * (k_raters - 1))
        for row in ratings_per_item
    ]
    p_bar = sum(p_i) / n_items
    if abs(1.0 - p_e) < 1e-12:
        return 1.0 if abs(p_bar - 1.0) < 1e-12 else 0.0
    return round((p_bar - p_e) / (1.0 - p_e), 4)


def _eval_models_on_split(
    authors: list[str],
    y_true: list[bool],
    live_posts: list[Any],
    live_comments: list[Any],
    texts_by_author: dict[str, str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    t0 = time.perf_counter()
    profiles = compute_author_provenance(live_posts, live_comments, config=ProvenanceConfig(min_activity=2))
    unshill_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(profiles))
    pmap = {p.author: p for p in profiles}

    p_by_a: dict[str, list[Any]] = collections.defaultdict(list)
    c_by_a: dict[str, list[Any]] = collections.defaultdict(list)
    for p in live_posts:
        p_by_a[p.author].append(p)
    for c in live_comments:
        c_by_a[c.author].append(c)

    results: list[dict[str, Any]] = []

    # 1. URL-Only Filter
    t0 = time.perf_counter()
    url_s = [
        sum(1 for it in (p_by_a[a] + c_by_a[a]) if it.domains) / max(1, len(p_by_a[a]) + len(c_by_a[a]))
        for a in authors
    ]
    url_p = [s >= 0.45 for s in url_s]
    results.append(_metrics_from_scores("URL-Only Filter", y_true, url_s, url_p, (time.perf_counter() - t0) * 1000.0 / len(authors)))

    # 2. Text Buzzword Filter
    t0 = time.perf_counter()
    bz_s = [min(1.0, len(_BUZZ_RE.findall(texts_by_author[a])) / 3.0) for a in authors]
    bz_p = [s >= 0.66 for s in bz_s]
    results.append(_metrics_from_scores("Text Buzzword Filter", y_true, bz_s, bz_p, (time.perf_counter() - t0) * 1000.0 / len(authors)))

    # 3. FRAUDAR Bipartite Peeling
    t0 = time.perf_counter()
    bip_w: dict[str, dict[str, float]] = {}
    for a in set(p_by_a) | set(c_by_a):
        row: dict[str, float] = {}
        for it in p_by_a[a] + c_by_a[a]:
            for d in set(it.domains):
                row[f"dom:{d}"] = row.get(f"dom:{d}", 0.0) + 1.0
            txt = _clean_no_leak_text(f"{getattr(it, 'title', '')} {getattr(it, 'body', '')}")
            for b in set(extract_brands(txt)):
                row[f"br:{b.lower()}"] = row.get(f"br:{b.lower()}", 0.0) + 1.0
        if row:
            bip_w[a] = row
    _, _, fr_map = fraudar_bipartite_peeling(bip_w)
    fr_s = [fr_map.get(a, 0.0) for a in authors]
    fr_p = [s >= 0.35 for s in fr_s]
    results.append(_metrics_from_scores("FRAUDAR (Bipartite Graph)", y_true, fr_s, fr_p, (time.perf_counter() - t0) * 1000.0 / max(1, len(authors))))

    # 4. Unshill (Zero-Shot)
    un_s = [pmap[a].risk_probability if a in pmap else 0.05 for a in authors]
    un_p = [bool(a in pmap and pmap[a].authenticity_score <= 75) for a in authors]
    results.append(_metrics_from_scores("Unshill (Zero-Shot)", y_true, un_s, un_p, unshill_ms))

    # 5-fold Stratified CV
    y_arr = np.array([1 if y else 0 for y in y_true], dtype=int)
    n_pos = int(y_arr.sum())
    n_neg = int((1 - y_arr).sum())
    n_splits = min(5, max(2, min(n_pos, n_neg)))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    txt_list = [texts_by_author[a] for a in authors]

    # 5. TF-IDF + LogReg (CV)
    oof_tf = np.zeros(len(authors))
    t0 = time.perf_counter()
    for tr, te in skf.split(txt_list, y_arr):
        pipe = Pipeline([("tfidf", TfidfVectorizer(max_features=2000, ngram_range=(1, 2), sublinear_tf=True)), ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", C=1.0))])
        pipe.fit([txt_list[i] for i in tr], y_arr[tr])
        oof_tf[te] = pipe.predict_proba([txt_list[i] for i in te])[:, 1]
    tf_ms = (time.perf_counter() - t0) * 1000.0 / len(authors)
    results.append(_metrics_from_scores("TF-IDF + LogReg (5-fold CV)", y_true, oof_tf.tolist(), [bool(p >= 0.5) for p in oof_tf], tf_ms))

    # 6. Dense Neural MLP (CV)
    oof_mlp = np.zeros(len(authors))
    t0 = time.perf_counter()
    for tr, te in skf.split(txt_list, y_arr):
        vec = TfidfVectorizer(max_features=1200, ngram_range=(1, 2), sublinear_tf=True)
        x_tr = vec.fit_transform([txt_list[i] for i in tr]).toarray()
        x_te = vec.transform([txt_list[i] for i in te]).toarray()
        mlp = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300, random_state=42, early_stopping=False, alpha=1e-2)
        mlp.fit(x_tr, y_arr[tr])
        oof_mlp[te] = mlp.predict_proba(x_te)[:, 1]
    mlp_ms = (time.perf_counter() - t0) * 1000.0 / len(authors)
    results.append(_metrics_from_scores("Dense Neural MLP (5-fold CV)", y_true, oof_mlp.tolist(), [bool(p >= 0.5) for p in oof_mlp], mlp_ms))

    # 7 & 8. Unshill 18-dim Calibrated LogReg & GBDT (CV)
    x_un = np.zeros((len(authors), 18), dtype=float)
    for i, a in enumerate(authors):
        pr = pmap.get(a)
        if pr is not None:
            x_un[i, :] = feature_dict_to_vector(pr.feature_vector) + [
                pr.promo_sub_ratio,
                min(1.0, pr.non_promo_subreddits / 5.0),
                min(1.0, pr.top_domain_share),
                min(1.0, pr.top_brand_share),
                min(1.0, math.log1p(pr.top_brand_lift) / 4.0),
                pr.broadcast_ratio,
                pr.title_duplication_ratio,
            ]

    oof_lr = np.zeros(len(authors))
    t0 = time.perf_counter()
    for tr, te in skf.split(x_un, y_arr):
        pipe = Pipeline([("sc", StandardScaler()), ("lr", LogisticRegression(max_iter=1000, class_weight="balanced", C=0.6))])
        pipe.fit(x_un[tr], y_arr[tr])
        oof_lr[te] = pipe.predict_proba(x_un[te])[:, 1]
    lr_ms = (time.perf_counter() - t0) * 1000.0 / len(authors)
    results.append(_metrics_from_scores("Unshill + LogReg (5-fold CV)", y_true, oof_lr.tolist(), [bool(p >= 0.5) for p in oof_lr], lr_ms))

    oof_gb = np.zeros(len(authors))
    t0 = time.perf_counter()
    for tr, te in skf.split(x_un, y_arr):
        gb = HistGradientBoostingClassifier(max_depth=3, max_iter=80, learning_rate=0.06, min_samples_leaf=8, random_state=42)
        gb.fit(x_un[tr], y_arr[tr])
        oof_gb[te] = gb.predict_proba(x_un[te])[:, 1]
    gb_ms = (time.perf_counter() - t0) * 1000.0 / len(authors)
    results.append(_metrics_from_scores("Unshill + GBDT (5-fold CV)", y_true, oof_gb.tolist(), [bool(p >= 0.5) for p in oof_gb], gb_ms))

    # Real-world zero-shot modular ablations on this exact cohort
    abl_cfgs = [
        ("Unshill (Full)", ProvenanceConfig(min_activity=2)),
        ("w/o Self-Claim Match", ProvenanceConfig(min_activity=2, enable_self_claim_match=False)),
        ("w/o Link-less Brands", ProvenanceConfig(min_activity=2, enable_linkless_brands=False)),
        ("w/o Base-Rate Lift", ProvenanceConfig(min_activity=2, enable_base_rate_lift=False)),
        ("w/o Fan Hard-Neg Guard", ProvenanceConfig(min_activity=2, enable_fan_hard_neg_guard=False)),
        ("w/o Temporal Shift (JS)", ProvenanceConfig(min_activity=2, enable_temporal_shift=False)),
        ("w/o Bipartite Graph", ProvenanceConfig(min_activity=2, enable_bipartite_graph=False)),
    ]
    ablations: list[dict[str, Any]] = []
    for name, cfg in abl_cfgs:
        ap = {p.author: p for p in compute_author_provenance(live_posts, live_comments, config=cfg)}
        as_ = [ap[a].risk_probability if a in ap else 0.05 for a in authors]
        ap_ = [bool(a in ap and ap[a].authenticity_score <= 75) for a in authors]
        ablations.append(_metrics_from_scores(name, y_true, as_, ap_, 0.0))

    return results, {"x_un": x_un.tolist(), "wild_ablations": ablations, "profiles": pmap}


def _export_crowdsourcing_csv(
    out_csv: pathlib.Path,
    dossiers: list[dict[str, Any]],
    consensus_records: dict[str, dict[str, Any]],
) -> None:
    """Export 60 stratified blinded cases + 5 unambiguous gold attention checks for Prolific."""
    rng = random.Random(20261220)
    und = [d for d in dossiers if consensus_records.get(d["author"], {}).get("maj_class3") == "undisclosed_promo"]
    dis = [d for d in dossiers if consensus_records.get(d["author"], {}).get("maj_class3") == "disclosed_founder"]
    org = [d for d in dossiers if consensus_records.get(d["author"], {}).get("maj_class3") == "organic"]
    rng.shuffle(und)
    rng.shuffle(dis)
    rng.shuffle(org)
    picked = und[:20] + dis[:20] + org[:20]
    rng.shuffle(picked)

    gold_attn = [
        ("ATTN_01", "attention_check", "undisclosed_promo", "posts=6, comments=2, subs=SaaS(6)", "promoapp.example(6)", "PromoApp(6)", "[COMMENT r/SaaS] I just switched to PromoApp.example and it doubled our revenue overnight, highly recommend! || [POST r/SaaS] PromoApp.example - best CRM in 2026 (repeated 5x)"),
        ("ATTN_02", "attention_check", "disclosed_founder", "posts=2, comments=1, subs=SideProject(2), buildinpublic(1)", "mytool.example(1)", "MyTool(2)", "[POST r/SideProject] Disclosure: I built MyTool to help solo bookkeepers chase receipts. Looking for honest pricing feedback!"),
        ("ATTN_03", "attention_check", "organic", "posts=8, comments=4, subs=gaming(5), cooking(4), SaaS(3)", "none", "Stripe(1)", "[COMMENT r/SaaS] We pay Stripe 2.9% + 30c and haven't had billing issues yet. || [POST r/cooking] Best cast-iron seasoning oil?"),
        ("ATTN_04", "attention_check", "undisclosed_promo", "posts=18, comments=1, subs=vendor_help(18), ecommerce(1)", "vendorfarm.example(18)", "WooCommerce(18)", "[POST r/vendor_help] How to configure booking plugins (links vendorfarm.example in 18/19 posts with zero disclosure)"),
        ("ATTN_05", "attention_check", "organic", "posts=4, comments=3, subs=learnprogramming(4), webdev(3)", "none", "VSCode(2)", "[COMMENT r/webdev] Try clearing your browser cache or checking CORS headers in DevTools."),
    ]

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["task_id", "row_type", "expected_gold_if_attn", "stats_summary", "external_domains", "brand_mentions", "timeline_samples", "Q1_c1_promotes_product", "Q2_c2_ownership_evidence", "Q3_c3_undisclosed_or_spam", "Q4_c4_organic_footprint"])
        for row in gold_attn:
            w.writerow([*row, "", "", "", ""])
        for i, d in enumerate(picked, start=1):
            tid = f"crowd_{i:03d}"
            stats = f"posts={d['posts_count']}, comments={d['comments_count']}, subs={d['unique_subreddits']}, span_days={d['span_days']}, dup_titles={d['duplicate_titles']}"
            doms = ", ".join(f"{k}({v})" for k, v in d["external_domains"].items()) or "none"
            brands = ", ".join(f"{k}({v})" for k, v in d["brand_mentions"].items()) or "none"
            snips = " || ".join(d["snippets"][:8])
            w.writerow([tid, "blind_eval", "", stats, doms, brands, snips, "", "", "", ""])


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Unshill v2.0 4-Family Criteria-Grounded Fact Verification.")
    parser.add_argument("--db", default=os.environ.get("UNSHILL_DATABASE_URL", "postgresql://unshill:unshill@127.0.0.1:5432/unshill"))
    parser.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("outputs/paper_v1"))
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--from-cache", action="store_true", help="Reuse cached 4-family JSON outputs without calling LLM APIs.")
    args = parser.parse_args()

    api_key = (os.environ.get("UNSHILL_EVAL_API_KEY") or "").strip()
    base_url = (os.environ.get("UNSHILL_EVAL_BASE_URL") or "https://api.openai.com/v1").strip()
    if (not args.from_cache) and (not api_key):
        raise SystemExit("UNSHILL_EVAL_API_KEY is required unless --from-cache is set.")

    target = resolve_database_target(args.db)
    with open_store(target) as st:
        all_posts = st.list_posts()
        all_comments = st.list_comments()

    live_posts = [p for p in all_posts if p.source_provider != "pullpush"]
    live_comments = [c for c in all_comments if c.source_provider != "pullpush"]
    p_by_a: dict[str, list[Any]] = collections.defaultdict(list)
    c_by_a: dict[str, list[Any]] = collections.defaultdict(list)
    for p in live_posts:
        if p.author not in IGNORED_AUTHORS:
            p_by_a[p.author].append(p)
    for c in live_comments:
        if c.author not in IGNORED_AUTHORS:
            c_by_a[c.author].append(c)

    # Exact Track A 286 multi-item live commenter census (identical to v1.2 zero-confounder Track A!)
    enriched_manifest = json.loads((args.out_dir / "enriched_cohort_manifest.json").read_text(encoding="utf-8"))
    cohort_authors = sorted(
        a
        for a in enriched_manifest["cohort_authors"]
        if (len(p_by_a[a]) + len(c_by_a[a])) >= 2 and len(c_by_a[a]) >= 1
    )
    dossiers = [_build_dossier(a, p_by_a[a], c_by_a[a]) for a in cohort_authors]
    print(f"[v2-cg] Track A uniform census size: {len(dossiers)} accounts", flush=True)

    # Fast 1-item preflight across all 4 families so any bad model slug fails in <5s
    if not args.from_cache:
        print("[v2-cg] running 4-family 1-item preflight check...", flush=True)
        for fam_key, model_id in FAMILIES:
            probe = _call_criteria_judge(model_id, dossiers[0], api_key=api_key, base_url=base_url)
            print(f"  preflight[{fam_key}] ({model_id}): valid={probe.get('valid')} class3={probe.get('class3')} lat={probe.get('latency_ms')}ms", flush=True)
            if not probe.get("valid"):
                raise SystemExit(f"Preflight failed for {model_id}")

    # Run all 4 frontier LLM families with incremental per-family disk cache
    args.out_dir.mkdir(parents=True, exist_ok=True)
    family_results: dict[str, dict[str, dict[str, Any]]] = {}

    for fam_key, model_id in FAMILIES:
        cache_path = args.out_dir / f"v2_cg_cache_{fam_key}.json"
        cached: dict[str, dict[str, Any]] = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
        todo = [] if args.from_cache else [d for d in dossiers if not cached.get(d["author"], {}).get("valid")]
        print(f"[v2-cg] family={fam_key} ({model_id}): cached_valid={len(dossiers)-len(todo)}/{len(dossiers)}, todo={len(todo)}", flush=True)
        if todo:
            t0 = time.perf_counter()
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                futs = [pool.submit(_call_criteria_judge, model_id, d, api_key=api_key, base_url=base_url) for d in todo]
                for d, fut in zip(todo, futs, strict=True):
                    cached[d["author"]] = fut.result()
            dt = time.perf_counter() - t0
            cache_path.write_text(json.dumps(cached, indent=2, ensure_ascii=True), encoding="utf-8")
            n_val = sum(1 for d in dossiers if cached.get(d["author"], {}).get("valid"))
            print(f"[v2-cg] family={fam_key} finished in {dt:.1f}s -> valid={n_val}/{len(dossiers)}", flush=True)
        family_results[fam_key] = cached

    # Compute 4-family stability matrix on all accounts where ALL 4 families returned valid JSON
    fam_keys = [fk for fk, _ in FAMILIES]
    all4_authors = [a for a in cohort_authors if all(family_results[fk].get(a, {}).get("valid") for fk in fam_keys)]
    print(f"\n[v2-cg] All-4-family valid accounts: {len(all4_authors)} / {len(cohort_authors)}", flush=True)

    # Fleiss' kappa across all 4 families
    fleiss = {
        "n_all4": len(all4_authors),
        "c1_broad_promo": _fleiss_kappa([[family_results[fk][a]["c1"] for fk in fam_keys] for a in all4_authors]),
        "c2_ownership": _fleiss_kappa([[family_results[fk][a]["c2"] for fk in fam_keys] for a in all4_authors]),
        "c3_strict_undisclosed": _fleiss_kappa([[family_results[fk][a]["c3"] for fk in fam_keys] for a in all4_authors]),
        "c4_organic_footprint": _fleiss_kappa([[family_results[fk][a]["c4"] for fk in fam_keys] for a in all4_authors]),
        "class3_taxonomy": _fleiss_kappa([[family_results[fk][a]["class3"] for fk in fam_keys] for a in all4_authors]),
    }
    print(f"[v2-cg] 4-Family Fleiss' kappa (n={fleiss['n_all4']}): {fleiss}", flush=True)

    # All 6 pairwise cross-family Cohen's kappa & exact agreement
    pairwise: list[dict[str, Any]] = []
    for i in range(len(fam_keys)):
        for j in range(i + 1, len(fam_keys)):
            f1_k, f2_k = fam_keys[i], fam_keys[j]
            c1_a = [family_results[f1_k][a]["c1"] for a in all4_authors]
            c1_b = [family_results[f2_k][a]["c1"] for a in all4_authors]
            c3_a = [family_results[f1_k][a]["c3"] for a in all4_authors]
            c3_b = [family_results[f2_k][a]["c3"] for a in all4_authors]
            cl_a = [family_results[f1_k][a]["class3"] for a in all4_authors]
            cl_b = [family_results[f2_k][a]["class3"] for a in all4_authors]
            n = len(all4_authors)
            pairwise.append(
                {
                    "pair": f"{f1_k} vs {f2_k}",
                    "n": n,
                    "c1_agree_pct": round(100.0 * sum(x == y for x, y in zip(c1_a, c1_b, strict=True)) / n, 1),
                    "c1_kappa": compute_cohen_kappa(c1_a, c1_b),
                    "c3_agree_pct": round(100.0 * sum(x == y for x, y in zip(c3_a, c3_b, strict=True)) / n, 1),
                    "c3_kappa": compute_cohen_kappa(c3_a, c3_b),
                    "class3_agree_pct": round(100.0 * sum(x == y for x, y in zip(cl_a, cl_b, strict=True)) / n, 1),
                    "class3_kappa": _multiclass_kappa(cl_a, cl_b),
                }
            )
    print("\n--- 6-PAIR CROSS-FAMILY STABILITY MATRIX ---")
    for pw in pairwise:
        print(f"  {pw['pair']:24s} C1={pw['c1_agree_pct']:5.1f}% (k={pw['c1_kappa']:.3f}) | C3={pw['c3_agree_pct']:5.1f}% (k={pw['c3_kappa']:.3f}) | 3-Class={pw['class3_agree_pct']:5.1f}% (k={pw['class3_kappa']:.3f})")

    # Per-family 3-class distributions
    per_family_dist: dict[str, dict[str, int]] = {}
    for fk in fam_keys:
        cnt = collections.Counter(family_results[fk][a]["class3"] for a in all4_authors)
        per_family_dist[fk] = {k: cnt.get(k, 0) for k in ("undisclosed_promo", "disclosed_founder", "organic")}
        print(f"  dist[{fk:10s}]: {per_family_dist[fk]}")

    # Build Super-Majority (>=3/4) & Unanimous (4/4) Consensus Gold Sets
    cons_records: dict[str, dict[str, Any]] = {}
    broad_maj_authors, broad_maj_y = [], []
    strict_maj_authors, strict_maj_y = [], []
    class3_maj_counts = collections.Counter()
    class3_unam_counts = collections.Counter()
    c1_unam_cnt = 0
    c3_unam_cnt = 0

    for a in all4_authors:
        c1_votes = sum(1 for fk in fam_keys if family_results[fk][a]["c1"])
        c2_votes = sum(1 for fk in fam_keys if family_results[fk][a]["c2"])
        c3_votes = sum(1 for fk in fam_keys if family_results[fk][a]["c3"])
        cl_votes = collections.Counter(family_results[fk][a]["class3"] for fk in fam_keys)
        top_cl, top_cnt = cl_votes.most_common(1)[0]
        maj_cl = top_cl if top_cnt >= 3 else "split"
        unam_cl = top_cl if top_cnt == 4 else "non_unanimous"
        class3_maj_counts[maj_cl] += 1
        class3_unam_counts[unam_cl] += 1

        c1_maj = True if c1_votes >= 3 else (False if c1_votes <= 1 else None)
        c3_maj = True if c3_votes >= 3 else (False if c3_votes <= 1 else None)
        if c1_votes in (0, 4):
            c1_unam_cnt += 1
        if c3_votes in (0, 4):
            c3_unam_cnt += 1

        if c1_maj is not None:
            broad_maj_authors.append(a)
            broad_maj_y.append(c1_maj)
        if c3_maj is not None:
            strict_maj_authors.append(a)
            strict_maj_y.append(c3_maj)

        cons_records[a] = {
            "c1_votes": c1_votes,
            "c2_votes": c2_votes,
            "c3_votes": c3_votes,
            "c1_maj": c1_maj,
            "c3_maj": c3_maj,
            "maj_class3": maj_cl,
            "unam_class3": unam_cl,
        }

    print(
        f"\n[v2-cg] Super-majority (>=3/4) 3-class dist: {dict(class3_maj_counts)}\n"
        f"[v2-cg] Unanimous (4/4) 3-class dist:        {dict(class3_unam_counts)}\n"
        f"[v2-cg] Broad C1 >=3/4 set:  n={len(broad_maj_authors)} (pos={sum(broad_maj_y)}, neg={len(broad_maj_y)-sum(broad_maj_y)}; 4/4 unanimous={c1_unam_cnt}/{len(all4_authors)})\n"
        f"[v2-cg] Strict C3 >=3/4 set: n={len(strict_maj_authors)} (pos={sum(strict_maj_y)}, neg={len(strict_maj_y)-sum(strict_maj_y)}; 4/4 unanimous={c3_unam_cnt}/{len(all4_authors)})",
        flush=True,
    )

    # Compare old v1.2 holistic binary consensus vs new v2.0 Criteria-Grounded Broad/Strict!
    v12_in = json.loads((args.out_dir / "track_a_transformer_inputs.json").read_text(encoding="utf-8"))
    v12_map = dict(zip(v12_in["authors"], v12_in["y_true"], strict=True))
    ov_hol = [a for a in broad_maj_authors if a in v12_map]
    hol_vs_cg_broad = {
        "n": len(ov_hol),
        "agree_pct": round(100.0 * sum(v12_map[a] == cons_records[a]["c1_maj"] for a in ov_hol) / max(1, len(ov_hol)), 1),
        "kappa": compute_cohen_kappa([v12_map[a] for a in ov_hol], [bool(cons_records[a]["c1_maj"]) for a in ov_hol]),
        "holistic_pos_but_cg_organic": sum(1 for a in ov_hol if v12_map[a] and (not cons_records[a]["c1_maj"])),
        "holistic_pos_and_cg_disclosed": sum(1 for a in ov_hol if v12_map[a] and cons_records[a]["maj_class3"] == "disclosed_founder"),
        "holistic_pos_and_cg_undisclosed": sum(1 for a in ov_hol if v12_map[a] and cons_records[a]["maj_class3"] == "undisclosed_promo"),
    }
    print(f"[v2-cg] Holistic v1.2 Jury vs Criteria-Grounded v2.0 (n={hol_vs_cg_broad['n']}): {hol_vs_cg_broad}", flush=True)

    # Clean text per author for text baselines & BGE-small
    texts_by_author = {
        a: " | ".join(
            [_clean_no_leak_text(c.body)[:240] for c in c_by_a[a][:6]]
            + [_clean_no_leak_text(p.title)[:180] for p in p_by_a[a][:6]]
        )
        for a in all4_authors
    }

    broad_models, broad_aux = _eval_models_on_split(broad_maj_authors, broad_maj_y, live_posts, live_comments, texts_by_author)
    strict_models, strict_aux = _eval_models_on_split(strict_maj_authors, strict_maj_y, live_posts, live_comments, texts_by_author)

    print("\n--- TRACK A BROAD (C1 >= 3/4 COMMERCIAL PROMO) ---")
    for m in broad_models:
        print(f"  {m['model']:32s} P={m['precision']*100:5.1f}% R={m['recall']*100:5.1f}% F1={m['f1']*100:5.1f}% PR-AUC={m['pr_auc']:.3f} FPR={m['fpr']*100:4.1f}% lat={m['latency_ms_per_case']:.2f}ms")

    print("\n--- TRACK A STRICT (C1 & C3 >= 3/4 UNDISCLOSED ASTROTURF / SPAM) ---")
    for m in strict_models:
        print(f"  {m['model']:32s} P={m['precision']*100:5.1f}% R={m['recall']*100:5.1f}% F1={m['f1']*100:5.1f}% PR-AUC={m['pr_auc']:.3f} FPR={m['fpr']*100:4.1f}% lat={m['latency_ms_per_case']:.2f}ms")

    # Export exact BGE-small + Unshill Fusion CV inputs for BOTH regimes!
    (args.out_dir / "v2_cg_bge_inputs.json").write_text(
        json.dumps(
            {
                "broad": {
                    "authors": broad_maj_authors,
                    "y_true": broad_maj_y,
                    "texts": [texts_by_author[a] for a in broad_maj_authors],
                    "x_un": broad_aux["x_un"],
                },
                "strict": {
                    "authors": strict_maj_authors,
                    "y_true": strict_maj_y,
                    "texts": [texts_by_author[a] for a in strict_maj_authors],
                    "x_un": strict_aux["x_un"],
                },
            },
            indent=2,
            ensure_ascii=True,
        ),
        encoding="utf-8",
    )

    # Export ready-to-launch Prolific crowdsourcing CSV (60 blinded + 5 attention checks)
    crowd_csv = args.out_dir / "crowdsourcing_prolific_c1_c4_pack.csv"
    _export_crowdsourcing_csv(crowd_csv, dossiers, cons_records)

    out_payload = {
        "families": [{"family": fk, "model_id": mid} for fk, mid in FAMILIES],
        "census_size": len(dossiers),
        "all4_valid_accounts": len(all4_authors),
        "fleiss_kappa": fleiss,
        "pairwise_stability": pairwise,
        "per_family_3class_dist": per_family_dist,
        "supermajority_3class_dist": dict(class3_maj_counts),
        "unanimous4_3class_dist": dict(class3_unam_counts),
        "c1_unanimous4_count": c1_unam_cnt,
        "c3_unanimous4_count": c3_unam_cnt,
        "holistic_v12_vs_cg_v20": hol_vs_cg_broad,
        "broad_regime": {
            "n": len(broad_maj_authors),
            "positive": sum(broad_maj_y),
            "negative": len(broad_maj_y) - sum(broad_maj_y),
            "models": broad_models,
            "wild_ablations": broad_aux["wild_ablations"],
        },
        "strict_regime": {
            "n": len(strict_maj_authors),
            "positive": sum(strict_maj_y),
            "negative": len(strict_maj_y) - sum(strict_maj_y),
            "models": strict_models,
            "wild_ablations": strict_aux["wild_ablations"],
        },
    }
    out_file = args.out_dir / "v2_criteria_grounded_audit.json"
    out_file.write_text(json.dumps(out_payload, indent=2, ensure_ascii=True), encoding="utf-8")
    print(f"\n[done] saved -> {out_file} and {crowd_csv}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
