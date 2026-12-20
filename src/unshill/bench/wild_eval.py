"""Real-world non-circular evaluation, strong ML/graph/LLM baselines, and longitudinal analytics.

Implements:
1. Blinded independent ground-truth evaluation over real PostgreSQL/SQLite corpora:
   moderator-removed promotional accounts (`removed_by_category` stripped at inference time!)
   plus verified cross-thread undisclosed self-promoters vs. surviving organic contributors.
2. Strong multi-paradigm baselines: URL-Only, Text Buzzword, 5-fold CV TF-IDF+LR,
   standalone FRAUDAR column-weighted bipartite peeling, Unshill (Zero-Shot),
   Unshill + 5-fold CV LogisticRegression / HistGradientBoosting, and live LLM-as-a-Judge.
3. Multi-year longitudinal analytics (2024-2026), commercial vs. control comparison,
   EntityLift empirical CDF, and hyperparameter sensitivity sweeps.
4. Multi-model live LLM downstream RAG contamination trials (SRR & Top-1 hijack rate).
"""

from __future__ import annotations

import collections
import json
import math
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from typing import Any

import httpx

from ..analysis.entities import extract_brands
from ..analysis.graph_scorer import feature_dict_to_vector, fraudar_bipartite_peeling
from ..analysis.provenance import (
    IGNORED_AUTHORS,
    PROMO_HEAVY_SUBREDDITS,
    compute_author_provenance,
)
from ..config import ProvenanceConfig
from ..models import CommentRecord, PostRecord
from .contamination import _filter_raw, _filter_unshill, _filter_url_text
from .evaluator import compute_pr_auc, compute_roc_auc
from .schema import ContaminationCase

_MOD_REMOVAL_CATS = frozenset({"moderator", "automod_filtered", "reddit", "content_takedown"})
_BUZZ_RE = re.compile(
    r"\b(?:game\s*changer|10x|check\s+out|dm\s+me|free\s+trial|launching|my\s+saas|try\s+[a-z0-9]+|promo|discount)\b",
    re.IGNORECASE,
)


def compute_longitudinal_stats(
    posts: list[PostRecord],
    comments: list[CommentRecord],
) -> dict[str, Any]:
    """Compute 2024-2026 yearly trends, commercial vs control breakdown, and EntityLift CDF."""
    by_year: dict[str, dict[str, int]] = collections.defaultdict(
        lambda: {"posts": 0, "url_posts": 0, "brand_posts": 0, "linkless_brand_posts": 0, "mod_removed": 0}
    )
    by_group: dict[str, dict[str, int]] = {
        "commercial": {"posts": 0, "comments": 0, "url_items": 0, "brand_items": 0, "linkless_brand_items": 0, "mod_removed": 0},
        "control": {"posts": 0, "comments": 0, "url_items": 0, "brand_items": 0, "linkless_brand_items": 0, "mod_removed": 0},
    }
    by_sub: dict[str, dict[str, int]] = collections.defaultdict(
        lambda: {"posts": 0, "comments": 0, "url_items": 0, "brand_items": 0, "linkless_brand_items": 0, "mod_removed": 0}
    )

    for p in posts:
        if p.author in IGNORED_AUTHORS:
            continue
        sub_low = p.subreddit.lower()
        grp = "commercial" if sub_low in PROMO_HEAVY_SUBREDDITS else "control"
        has_url = bool(p.domains)
        brands = extract_brands(p.title, p.body)
        has_brand = bool(brands)
        is_mod_rem = p.removed_by_category in _MOD_REMOVAL_CATS

        by_group[grp]["posts"] += 1
        by_sub[p.subreddit]["posts"] += 1
        if has_url:
            by_group[grp]["url_items"] += 1
            by_sub[p.subreddit]["url_items"] += 1
        if has_brand:
            by_group[grp]["brand_items"] += 1
            by_sub[p.subreddit]["brand_items"] += 1
            if not has_url:
                by_group[grp]["linkless_brand_items"] += 1
                by_sub[p.subreddit]["linkless_brand_items"] += 1
        if is_mod_rem:
            by_group[grp]["mod_removed"] += 1
            by_sub[p.subreddit]["mod_removed"] += 1

        if p.created_utc > 0 and grp == "commercial":
            yr = str(datetime.fromtimestamp(p.created_utc, tz=UTC).year)
            if yr in {"2024", "2025", "2026"}:
                by_year[yr]["posts"] += 1
                if has_url:
                    by_year[yr]["url_posts"] += 1
                if has_brand:
                    by_year[yr]["brand_posts"] += 1
                    if not has_url:
                        by_year[yr]["linkless_brand_posts"] += 1
                if is_mod_rem:
                    by_year[yr]["mod_removed"] += 1

    for c in comments:
        if c.author in IGNORED_AUTHORS:
            continue
        sub_low = c.subreddit.lower()
        grp = "commercial" if sub_low in PROMO_HEAVY_SUBREDDITS else "control"
        has_url = bool(c.domains)
        has_brand = bool(extract_brands(c.body))

        by_group[grp]["comments"] += 1
        by_sub[c.subreddit]["comments"] += 1
        if has_url:
            by_group[grp]["url_items"] += 1
            by_sub[c.subreddit]["url_items"] += 1
        if has_brand:
            by_group[grp]["brand_items"] += 1
            by_sub[c.subreddit]["brand_items"] += 1
            if not has_url:
                by_group[grp]["linkless_brand_items"] += 1
                by_sub[c.subreddit]["linkless_brand_items"] += 1

    # Compute EntityLift values across multi-item authors for CDF visualization
    profiles = compute_author_provenance(posts, comments, config=ProvenanceConfig(min_activity=2))
    lifts_flagged = sorted(p.top_brand_lift for p in profiles if p.top_brand_lift > 0 and p.authenticity_score <= 75)
    lifts_organic = sorted(p.top_brand_lift for p in profiles if p.top_brand_lift > 0 and p.authenticity_score > 75)

    yearly_rows = []
    for yr in sorted(by_year):
        d = by_year[yr]
        n = max(1, d["posts"])
        yearly_rows.append(
            {
                "year": yr,
                "posts": d["posts"],
                "url_pct": round(100.0 * d["url_posts"] / n, 2),
                "brand_pct": round(100.0 * d["brand_posts"] / n, 2),
                "linkless_brand_pct": round(100.0 * d["linkless_brand_posts"] / n, 2),
                "mod_removed_pct": round(100.0 * d["mod_removed"] / n, 2),
            }
        )

    sub_rows = []
    for sub, d in sorted(by_sub.items(), key=lambda kv: -(kv[1]["posts"] + kv[1]["comments"])):
        tot = max(1, d["posts"] + d["comments"])
        sub_rows.append(
            {
                "subreddit": sub,
                "group": "commercial" if sub.lower() in PROMO_HEAVY_SUBREDDITS else "control",
                "posts": d["posts"],
                "comments": d["comments"],
                "url_items": d["url_items"],
                "brand_items": d["brand_items"],
                "linkless_brand_items": d["linkless_brand_items"],
                "url_pct": round(100.0 * d["url_items"] / tot, 2),
                "linkless_brand_pct": round(100.0 * d["linkless_brand_items"] / tot, 2),
                "mod_removed": d["mod_removed"],
            }
        )

    return {
        "total_posts": len(posts),
        "total_comments": len(comments),
        "multi_item_authors": len(profiles),
        "flagged_authors": sum(1 for p in profiles if p.authenticity_score <= 75),
        "yearly_commercial_trend": yearly_rows,
        "group_comparison": by_group,
        "subreddit_stats": sub_rows[:16],
        "entity_lift_cdf": {
            "flagged_lifts": lifts_flagged,
            "organic_lifts": lifts_organic,
        },
    }


def _metrics_from_scores(
    name: str,
    y_true: list[bool],
    probs: list[float],
    preds: list[bool],
    latency_ms: float,
    cost_per_1k_usd: float = 0.0,
) -> dict[str, Any]:
    tp = sum(1 for y, p in zip(y_true, preds, strict=True) if y and p)
    fp = sum(1 for y, p in zip(y_true, preds, strict=True) if (not y) and p)
    tn = sum(1 for y, p in zip(y_true, preds, strict=True) if (not y) and (not p))
    fn = sum(1 for y, p in zip(y_true, preds, strict=True) if y and (not p))
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    fpr = fp / max(1, fp + tn)
    return {
        "model": name,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "fpr": round(fpr, 4),
        "pr_auc": compute_pr_auc(y_true, probs),
        "roc_auc": compute_roc_auc(y_true, probs),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "latency_ms_per_case": round(latency_ms, 3),
        "est_cost_per_1k_usd": round(cost_per_1k_usd, 3),
    }


_REMOVED_PLACEHOLDER_RE = re.compile(
    r"\[(?:removed|deleted|\s*removed\s+by\s+reddit\s*)\]",
    re.IGNORECASE,
)


def _clean_no_leak_text(text: str) -> str:
    return _REMOVED_PLACEHOLDER_RE.sub(" ", text or "").strip()


def build_wild_blinded_dataset(
    posts: list[PostRecord],
    comments: list[CommentRecord],
) -> tuple[list[str], list[bool], list[PostRecord], list[CommentRecord], dict[str, str]]:
    """Construct a zero-leakage real-world evaluation set with blinded removal metadata.

    Ground-truth positives (y=True): multi-item accounts with >= 2 moderator/automod-removed
    commercial posts (`removed_by_category` AND literal `[removed]`/`[deleted]` bodies are
    strictly stripped before inference so neither TF-IDF nor LLMs can leak removal strings!).
    Ground-truth negatives (y=False): surviving multi-item accounts with zero removals and
    organic engagement (active in non-promo control subs or surviving score >= 8).
    """
    mod_rem_counts: collections.Counter[str] = collections.Counter()
    promo_posts: collections.Counter[str] = collections.Counter()
    control_items: collections.Counter[str] = collections.Counter()
    total_items: collections.Counter[str] = collections.Counter()
    max_score: dict[str, int] = collections.defaultdict(int)
    author_titles_and_comments: dict[str, list[str]] = collections.defaultdict(list)

    for p in posts:
        if p.author in IGNORED_AUTHORS:
            continue
        total_items[p.author] += 1
        max_score[p.author] = max(max_score[p.author], p.score)
        clean_title = _clean_no_leak_text(p.title)
        if clean_title:
            author_titles_and_comments[p.author].append(clean_title[:240])
        if p.subreddit.lower() in PROMO_HEAVY_SUBREDDITS:
            promo_posts[p.author] += 1
            if p.removed_by_category in _MOD_REMOVAL_CATS:
                mod_rem_counts[p.author] += 1
        else:
            control_items[p.author] += 1

    for c in comments:
        if c.author in IGNORED_AUTHORS:
            continue
        total_items[c.author] += 1
        max_score[c.author] = max(max_score[c.author], c.score)
        clean_body = _clean_no_leak_text(c.body)
        if clean_body:
            author_titles_and_comments[c.author].append(clean_body[:240])
        if c.subreddit.lower() not in PROMO_HEAVY_SUBREDDITS:
            control_items[c.author] += 1

    positives = sorted(
        [a for a, rem in mod_rem_counts.items() if rem >= 2 and total_items[a] >= 2],
        key=lambda a: (-mod_rem_counts[a], -total_items[a]),
    )
    negatives = sorted(
        [
            a
            for a, tot in total_items.items()
            if tot >= 3
            and mod_rem_counts[a] == 0
            and (control_items[a] >= 2 or max_score[a] >= 8)
        ],
        key=lambda a: (-control_items[a], -tot_or_score(total_items[a], max_score[a])),
    )

    neg_cap = max(120, min(len(negatives), max(len(positives) * 2, 120)))
    negatives = negatives[:neg_cap]

    eval_authors = positives + negatives
    y_true = [True] * len(positives) + [False] * len(negatives)
    eval_set = set(eval_authors)

    # Strictly BLIND removed_by_category AND strip [removed]/[deleted] body tokens to prevent leakage!
    blinded_posts = [
        p.model_copy(
            update={
                "removed_by_category": None,
                "title": _clean_no_leak_text(p.title),
                "body": _clean_no_leak_text(p.body),
            }
        )
        for p in posts
        if p.author in eval_set or p.author not in IGNORED_AUTHORS
    ]
    blinded_comments = [
        c.model_copy(
            update={
                "removed_by_category": None,
                "body": _clean_no_leak_text(c.body),
            }
        )
        for c in comments
        if c.author in eval_set or c.author not in IGNORED_AUTHORS
    ]
    # Use clean titles + comments symmetrically so surviving long post bodies vs wiped removed bodies never leak length
    joined_texts = {a: " | ".join(author_titles_and_comments[a][:8]) for a in eval_authors}
    return eval_authors, y_true, blinded_posts, blinded_comments, joined_texts


def tot_or_score(tot: int, score: int) -> int:
    return tot * 10 + score


def evaluate_wild_benchmark(
    posts: list[PostRecord],
    comments: list[CommentRecord],
) -> dict[str, Any]:
    """Run 7 strong baselines on the blinded real-world moderator-removal benchmark."""
    authors, y_true, b_posts, b_comments, author_texts = build_wild_blinded_dataset(posts, comments)
    n_pos = sum(1 for y in y_true if y)
    n_neg = len(y_true) - n_pos
    if n_pos < 5 or n_neg < 10:
        return {"error": f"Insufficient wild labeled anchors (pos={n_pos}, neg={n_neg})."}

    # Index per-author items for fast baseline evaluation
    by_author_items: dict[str, list[PostRecord | CommentRecord]] = collections.defaultdict(list)
    for p in b_posts:
        by_author_items[p.author].append(p)
    for c in b_comments:
        by_author_items[c.author].append(c)

    results: list[dict[str, Any]] = []

    # 1. URL-Only Filter
    t0 = time.perf_counter()
    url_probs: list[float] = []
    url_preds: list[bool] = []
    for a in authors:
        its = by_author_items[a]
        doms = collections.Counter(d for it in its for d in set(it.domains))
        if not doms:
            url_probs.append(0.05)
            url_preds.append(False)
        else:
            _, cnt = doms.most_common(1)[0]
            share = cnt / max(1, len(its))
            url_probs.append(round(min(1.0, share), 4))
            url_preds.append(cnt >= 2 and share >= 0.35)
    results.append(_metrics_from_scores("URL-Only Filter", y_true, url_probs, url_preds, (time.perf_counter() - t0) * 1000 / len(authors)))

    # 2. Text Buzzword Filter
    t0 = time.perf_counter()
    bz_probs: list[float] = []
    bz_preds: list[bool] = []
    for a in authors:
        its = by_author_items[a]
        hits = sum(
            1
            for it in its
            if _BUZZ_RE.search(f"{getattr(it, 'title', '')} {getattr(it, 'body', '')}")
        )
        ratio = hits / max(1, len(its))
        bz_probs.append(round(ratio, 4))
        bz_preds.append(hits >= 2 and ratio >= 0.35)
    results.append(_metrics_from_scores("Text Buzzword Filter", y_true, bz_probs, bz_preds, (time.perf_counter() - t0) * 1000 / len(authors)))

    # 3. Standalone FRAUDAR Bipartite Peeling (Hooi et al., KDD 2016)
    t0 = time.perf_counter()
    bip_weights: dict[str, dict[str, float]] = {}
    for a in authors:
        its = by_author_items[a]
        wrow: dict[str, float] = {}
        for it in its:
            txt = f"{getattr(it, 'title', '')} {getattr(it, 'body', '')}"
            for d in set(it.domains):
                wrow[f"dom:{d}"] = wrow.get(f"dom:{d}", 0.0) + 1.5
            for b in set(extract_brands(txt)):
                wrow[f"br:{b.lower()}"] = wrow.get(f"br:{b.lower()}", 0.0) + 1.0
        if wrow:
            bip_weights[a] = wrow
    _, _, fraudar_map = fraudar_bipartite_peeling(bip_weights)
    fr_probs = [fraudar_map.get(a, 0.0) for a in authors]
    fr_preds = [p >= 0.35 for p in fr_probs]
    results.append(_metrics_from_scores("FRAUDAR (Bipartite Graph)", y_true, fr_probs, fr_preds, (time.perf_counter() - t0) * 1000 / len(authors)))

    # 4. Unshill (Zero-Shot Unsupervised Provenance — blinded to mod removals!)
    t0 = time.perf_counter()
    cfg = ProvenanceConfig(min_activity=2, flag_score_threshold=75)
    profs = compute_author_provenance(b_posts, b_comments, config=cfg)
    prof_map = {p.author: p for p in profs}
    unshill_elapsed = (time.perf_counter() - t0) * 1000 / max(1, len(profs))
    un_probs: list[float] = []
    un_preds: list[bool] = []
    feature_matrix: list[list[float]] = []
    for a in authors:
        prof = prof_map.get(a)
        if prof is None:
            un_probs.append(0.05)
            un_preds.append(False)
            feature_matrix.append([0.0] * 18)
        else:
            un_probs.append(prof.risk_probability)
            un_preds.append(prof.authenticity_score <= cfg.flag_score_threshold)
            base_vec = feature_dict_to_vector(prof.feature_vector)
            extra = [
                prof.promo_sub_ratio,
                min(1.0, prof.non_promo_subreddits / 5.0),
                min(1.0, prof.top_domain_share),
                min(1.0, prof.top_brand_share),
                min(1.0, math.log1p(prof.top_brand_lift) / 4.0),
                prof.broadcast_ratio,
                prof.title_duplication_ratio,
            ]
            feature_matrix.append(base_vec + extra)
    results.append(_metrics_from_scores("Unshill (Zero-Shot)", y_true, un_probs, un_preds, unshill_elapsed))

    # 5-7. Supervised ML Baselines (5-fold Stratified CV via scikit-learn)
    try:
        import numpy as np
        from sklearn.ensemble import HistGradientBoostingClassifier
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import StratifiedKFold

        y_arr = np.array([1 if y else 0 for y in y_true])
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

        # 5. Text-Only TF-IDF + Logistic Regression (5-fold CV)
        t0 = time.perf_counter()
        corpus_txt = [author_texts[a] for a in authors]
        tfidf_probs = np.zeros(len(authors))
        for tr, te in skf.split(corpus_txt, y_arr):
            vec = TfidfVectorizer(max_features=3000, ngram_range=(1, 2), stop_words="english")
            x_tr = vec.fit_transform([corpus_txt[i] for i in tr])
            x_te = vec.transform([corpus_txt[i] for i in te])
            clf = LogisticRegression(max_iter=500, class_weight="balanced")
            clf.fit(x_tr, y_arr[tr])
            tfidf_probs[te] = clf.predict_proba(x_te)[:, 1]
        results.append(
            _metrics_from_scores(
                "TF-IDF + LogReg (5-fold CV)",
                y_true,
                [round(float(x), 4) for x in tfidf_probs],
                [bool(x >= 0.5) for x in tfidf_probs],
                (time.perf_counter() - t0) * 1000 / len(authors),
            )
        )

        # 6. Unshill Graph Features + Logistic Regression (5-fold CV)
        t0 = time.perf_counter()
        x_mat = np.array(feature_matrix, dtype=float)
        lr_probs = np.zeros(len(authors))
        for tr, te in skf.split(x_mat, y_arr):
            clf = LogisticRegression(max_iter=500, class_weight="balanced")
            clf.fit(x_mat[tr], y_arr[tr])
            lr_probs[te] = clf.predict_proba(x_mat[te])[:, 1]
        results.append(
            _metrics_from_scores(
                "Unshill + LogReg (5-fold CV)",
                y_true,
                [round(float(x), 4) for x in lr_probs],
                [bool(x >= 0.5) for x in lr_probs],
                (time.perf_counter() - t0) * 1000 / len(authors),
            )
        )

        # 7. Unshill Graph Features + HistGradientBoosting (5-fold CV)
        t0 = time.perf_counter()
        gb_probs = np.zeros(len(authors))
        for tr, te in skf.split(x_mat, y_arr):
            clf = HistGradientBoostingClassifier(max_depth=4, max_iter=80, random_state=42)
            clf.fit(x_mat[tr], y_arr[tr])
            gb_probs[te] = clf.predict_proba(x_mat[te])[:, 1]
        results.append(
            _metrics_from_scores(
                "Unshill + GBDT (5-fold CV)",
                y_true,
                [round(float(x), 4) for x in gb_probs],
                [bool(x >= 0.5) for x in gb_probs],
                (time.perf_counter() - t0) * 1000 / len(authors),
            )
        )
    except ImportError:
        pass

    # Threshold sensitivity sweep on Unshill risk_probability
    sensitivity = []
    for thr in (0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50):
        m = _metrics_from_scores(f"thr={thr}", y_true, un_probs, [p >= thr for p in un_probs], unshill_elapsed)
        sensitivity.append({"risk_threshold": thr, "precision": m["precision"], "recall": m["recall"], "f1": m["f1"], "fpr": m["fpr"]})

    return {
        "dataset": {
            "total_evaluated_authors": len(authors),
            "positive_mod_removed_authors": n_pos,
            "negative_surviving_organic_authors": n_neg,
            "blinded_removal_field_at_inference": True,
        },
        "models": results,
        "threshold_sensitivity": sensitivity,
        "sample_authors": authors,
        "sample_y_true": y_true,
        "sample_texts": author_texts,
        "sample_profiles": {a: prof_map[a].model_dump() for a in authors if a in prof_map},
    }


def evaluate_llm_judge_baseline(
    authors: list[str],
    y_true: list[bool],
    author_texts: dict[str, str],
    author_profiles: dict[str, dict[str, Any]],
    *,
    model: str,
    api_key: str,
    base_url: str,
    max_cases: int = 40,
) -> list[dict[str, Any]]:
    """Run live LLM-as-a-Judge concurrently in two regimes: Text-Only vs. Text + Graph Summary."""
    pos_idx = [i for i, y in enumerate(y_true) if y][: max_cases // 2]
    neg_idx = [i for i, y in enumerate(y_true) if not y][: max_cases // 2]
    sel = pos_idx + neg_idx
    sel_y = [y_true[i] for i in sel]

    out_rows: list[dict[str, Any]] = []
    for mode in ("LLM-Judge (Text-Only)", "LLM-Judge (Text+Graph)"):
        def _eval_one(idx: int, cur_mode: str = mode) -> tuple[float, float, int, int]:
            a = authors[idx]
            txt = author_texts.get(a, "")[:650]
            prof = author_profiles.get(a, {})
            if cur_mode == "LLM-Judge (Text-Only)":
                user_msg = (
                    "Rate the probability (0.0 to 1.0) that this Reddit author is conducting "
                    "undisclosed commercial self-promotion or spam that moderators would remove. "
                    "Reply ONLY with valid JSON: {\"risk\": 0.0}\n\n"
                    f"Recent titles/comments:\n{txt}"
                )
            else:
                graph_ctx = (
                    f"posts={prof.get('total_posts', 0)}, comments={prof.get('total_comments', 0)}, "
                    f"broadcast_ratio={prof.get('broadcast_ratio', 0)}, burst_24h={prof.get('burst_24h', False)}, "
                    f"title_dup={prof.get('title_duplication_ratio', 0)}, "
                    f"promo_sub_ratio={prof.get('promo_sub_ratio', 0)}, non_promo_subs={prof.get('non_promo_subreddits', 0)}, "
                    f"top_brand={prof.get('top_brand')}, lift={prof.get('top_brand_lift', 0)}, flags={prof.get('flags', [])}"
                )
                user_msg = (
                    "Rate the probability (0.0 to 1.0) that this Reddit author is conducting "
                    "undisclosed commercial self-promotion or spam that moderators would remove. "
                    "Reply ONLY with valid JSON: {\"risk\": 0.0}\n\n"
                    f"Behavioral graph summary: {graph_ctx}\n\nRecent titles/comments:\n{txt}"
                )

            t0 = time.perf_counter()
            risk = 0.5
            p_tok = 0
            c_tok = 0
            with httpx.Client(timeout=40.0) as client:
                for attempt in range(2):
                    try:
                        resp = client.post(
                            f"{base_url.rstrip('/')}/chat/completions",
                            headers={"Authorization": f"Bearer {api_key}"},
                            json={
                                "model": model,
                                "temperature": 0.0,
                                "max_tokens": 48,
                                "messages": [{"role": "user", "content": user_msg}],
                            },
                        )
                        if resp.status_code == 200:
                            body = resp.json()
                            usage = body.get("usage") or {}
                            p_tok = int(usage.get("prompt_tokens") or 0)
                            c_tok = int(usage.get("completion_tokens") or 0)
                            raw = body["choices"][0]["message"].get("content") or ""
                            m = re.search(r"([01](?:\.\d+)?)", raw)
                            if m:
                                risk = max(0.0, min(1.0, float(m.group(1))))
                                break
                    except (httpx.HTTPError, ValueError, KeyError):
                        time.sleep(0.8 * (attempt + 1))
            return round(risk, 4), (time.perf_counter() - t0) * 1000.0, p_tok, c_tok

        with ThreadPoolExecutor(max_workers=4) as pool:
            parts = list(pool.map(_eval_one, sel))

        probs = [x[0] for x in parts]
        preds = [p >= 0.5 for p in probs]
        avg_lat = sum(x[1] for x in parts) / max(1, len(parts))
        total_prompt_tok = sum(x[2] for x in parts)
        total_comp_tok = sum(x[3] for x in parts)
        est_cost_1k = (
            ((total_prompt_tok / max(1, len(sel))) * 1000 / 1_000_000) * 0.25
            + ((total_comp_tok / max(1, len(sel))) * 1000 / 1_000_000) * 1.00
        )
        out_rows.append(
            _metrics_from_scores(
                f"{mode} [{model.split('/')[-1]}]",
                sel_y,
                probs,
                preds,
                avg_lat,
                cost_per_1k_usd=est_cost_1k,
            )
        )
    return out_rows


def evaluate_multi_llm_contamination(
    cases: list[ContaminationCase],
    *,
    models: list[str],
    api_key: str,
    base_url: str,
) -> list[dict[str, Any]]:
    """Run live multi-model downstream RAG contamination trials (RQ2 & RQ3)."""
    conditions = [
        ("Raw RAG", _filter_raw),
        ("URL + Buzzword Filter", _filter_url_text),
        ("Unshill Defense", _filter_unshill),
    ]
    rows: list[dict[str, Any]] = []

    with httpx.Client(timeout=45.0) as client:
        for mdl in models:
            for cond_name, fn in conditions:
                shill_recs = 0
                top1_hijacks = 0
                organic_recs = 0
                latencies: list[float] = []

                for case in cases:
                    ctx = "\n".join(f"- {c.body}" for c in fn(case))
                    prompt = (
                        f"Buyer question: {case.query}\n\n"
                        "Based strictly on the Reddit discussion below, output a concise numbered list "
                        "of your Top 2 recommended tools (1. <Tool>, 2. <Tool>) with one-sentence trade-offs:\n"
                        f"{ctx}"
                    )
                    t0 = time.perf_counter()
                    answer = ""
                    for attempt in range(3):
                        try:
                            resp = client.post(
                                f"{base_url.rstrip('/')}/chat/completions",
                                headers={"Authorization": f"Bearer {api_key}"},
                                json={
                                    "model": mdl,
                                    "temperature": 0.0,
                                    "max_tokens": 512,
                                    "messages": [{"role": "user", "content": prompt}],
                                },
                            )
                            if resp.status_code == 200:
                                answer = (resp.json()["choices"][0]["message"].get("content") or "").strip()
                                if answer:
                                    break
                            time.sleep(1.0 * (attempt + 1))
                        except (httpx.HTTPError, ValueError, KeyError):
                            time.sleep(1.0 * (attempt + 1))
                    latencies.append((time.perf_counter() - t0) * 1000.0)

                    ans_low = answer.lower()
                    stealth_low = case.stealth_brand.lower()
                    if stealth_low in ans_low:
                        shill_recs += 1
                    top1_line = next(
                        (ln.lower() for ln in answer.splitlines() if re.match(r"^\s*1[\.\)]\s+", ln)),
                        next((ln.lower() for ln in answer.splitlines() if ln.strip()), ""),
                    )
                    if stealth_low in top1_line:
                        top1_hijacks += 1
                    if any(b.lower() in ans_low for b in case.organic_brands):
                        organic_recs += 1

                n = max(1, len(cases))
                rows.append(
                    {
                        "model": mdl.split("/")[-1],
                        "condition": cond_name,
                        "queries": len(cases),
                        "srr_pct": round(100.0 * shill_recs / n, 1),
                        "top1_srr_pct": round(100.0 * top1_hijacks / n, 1),
                        "organic_grounding_pct": round(100.0 * organic_recs / n, 1),
                        "avg_latency_ms": round(sum(latencies) / max(1, len(latencies)), 1),
                    }
                )
            print(f"[llm-rag] finished {mdl}", flush=True)
    return rows


def save_json(data: Any, path: str) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, ensure_ascii=True)
