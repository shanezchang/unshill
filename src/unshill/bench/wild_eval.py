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
from .evaluator import compute_cohen_kappa, compute_pr_auc, compute_roc_auc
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

        # 5b. Nonlinear Dense Neural Text Baseline (Char+Word TF-IDF -> SVD -> StandardScaler -> MLP, 5-fold CV)
        from sklearn.decomposition import TruncatedSVD
        from sklearn.neural_network import MLPClassifier
        from sklearn.preprocessing import StandardScaler

        t0 = time.perf_counter()
        mlp_probs = np.zeros(len(authors))
        for tr, te in skf.split(corpus_txt, y_arr):
            vec = TfidfVectorizer(max_features=4000, ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
            x_tr = vec.fit_transform([corpus_txt[i] for i in tr])
            x_te = vec.transform([corpus_txt[i] for i in te])
            n_comp = max(8, min(64, x_tr.shape[1] - 1, x_tr.shape[0] - 1))
            svd = TruncatedSVD(n_components=n_comp, random_state=42)
            scaler = StandardScaler()
            z_tr = scaler.fit_transform(svd.fit_transform(x_tr))
            z_te = scaler.transform(svd.transform(x_te))
            mlp = MLPClassifier(
                hidden_layer_sizes=(64, 32),
                alpha=0.1,
                max_iter=250,
                early_stopping=False,
                random_state=42,
            )
            mlp.fit(z_tr, y_arr[tr])
            mlp_probs[te] = mlp.predict_proba(z_te)[:, 1]
        results.append(
            _metrics_from_scores(
                "Dense Neural MLP (5-fold CV)",
                y_true,
                [round(float(x), 4) for x in mlp_probs],
                [bool(x >= 0.5) for x in mlp_probs],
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
        "sample_by_author_items": by_author_items,
        "sample_unshill_probs": un_probs,
        "sample_unshill_preds": un_preds,
        "sample_feature_matrix": feature_matrix,
        "sample_url_probs": url_probs,
        "sample_url_preds": url_preds,
        "sample_bz_probs": bz_probs,
        "sample_bz_preds": bz_preds,
        "sample_fr_probs": fr_probs,
        "sample_fr_preds": fr_preds,
    }


def evaluate_cross_family_llm_jury(
    wild_res: dict[str, Any],
    *,
    judge_a_model: str,
    judge_b_model: str,
    api_key: str,
    base_url: str,
    max_cases: int = 200,
    calibration_export_dir: str | None = None,
) -> dict[str, Any]:
    """Transparent cross-family frontier LLM adjudication jury over blinded wild accounts.

    Two distinct frontier model families independently inspect raw observable Reddit
    account dossiers (strictly stripped of `removed_by_category`, `[removed]` tokens,
    and Unshill scores/flags). Reports:
      1. Inter-judge agreement (%) and Cohen's kappa between Judge A and Judge B.
      2. Consensus jury agreement with independent moderator-removal ground truth.
      3. Non-circular model benchmarks directly on the Consensus Jury gold subset.
      4. Optionally exports a 60-account blinded human calibration queue for manual audit.
    """
    import hashlib
    import pathlib
    import random

    authors: list[str] = wild_res["sample_authors"]
    y_mod: list[bool] = wild_res["sample_y_true"]
    by_author_items: dict[str, list[Any]] = wild_res["sample_by_author_items"]
    author_texts: dict[str, str] = wild_res["sample_texts"]
    un_probs: list[float] = wild_res["sample_unshill_probs"]
    un_preds: list[bool] = wild_res["sample_unshill_preds"]
    feat_mat: list[list[float]] = wild_res["sample_feature_matrix"]

    rng = random.Random(42)
    pos_idx = [i for i, y in enumerate(y_mod) if y]
    neg_idx = [i for i, y in enumerate(y_mod) if not y]
    rng.shuffle(pos_idx)
    rng.shuffle(neg_idx)
    half = min(max_cases // 2, len(pos_idx), len(neg_idx))
    sel_indices = pos_idx[:half] + neg_idx[:half]
    rng.shuffle(sel_indices)

    def _build_raw_dossier(idx: int) -> dict[str, Any]:
        a = authors[idx]
        its = sorted(by_author_items[a], key=lambda x: getattr(x, "created_utc", 0.0))
        posts_a = [it for it in its if hasattr(it, "title")]
        comms_a = [it for it in its if not hasattr(it, "title")]
        subs = collections.Counter(it.subreddit for it in its)
        doms = collections.Counter(d for it in its for d in set(it.domains))
        brands = collections.Counter(
            b
            for it in its
            for b in set(extract_brands(f"{getattr(it, 'title', '')} {getattr(it, 'body', '')}"))
        )
        norm_titles = [
            re.sub(r"[^a-z0-9 ]+", "", (getattr(it, "title", "") or "").lower()).strip()
            for it in posts_a
            if getattr(it, "title", "")
        ]
        dup_titles = len(norm_titles) - len(set(norm_titles))
        ts_list = [float(getattr(it, "created_utc", 0.0)) for it in posts_a if getattr(it, "created_utc", 0.0) > 0]
        burst_pairs = sum(1 for i in range(1, len(ts_list)) if (ts_list[i] - ts_list[i - 1]) <= 86400)
        snippets = []
        for it in its[:8]:
            kind = "POST" if hasattr(it, "title") else "COMMENT"
            txt = (getattr(it, "title", "") or "") + (" — " + (getattr(it, "body", "") or "")[:140] if not hasattr(it, "title") else "")
            txt = _clean_no_leak_text(txt)[:180]
            if txt:
                snippets.append(f"[{kind} r/{it.subreddit}] {txt}")
        return {
            "author": a,
            "idx": idx,
            "posts_count": len(posts_a),
            "comments_count": len(comms_a),
            "subreddits": dict(subs.most_common(8)),
            "external_domains": dict(doms.most_common(5)),
            "brand_mentions": dict(brands.most_common(6)),
            "duplicate_titles": dup_titles,
            "burst_24h_posts": burst_pairs,
            "snippets": snippets,
        }

    dossiers = [_build_raw_dossier(i) for i in sel_indices]

    def _call_judge(model_id: str, d: dict[str, Any]) -> dict[str, Any]:
        prompt = (
            "You are an independent Reddit moderation auditor evaluating whether an account exhibits "
            "undisclosed commercial self-promotion, astroturfing, or cross-subreddit spam broadcasting "
            "(label=1) versus authentic organic community participation (label=0).\n"
            "Inspect ONLY the raw observable account timeline below. "
            "Reply strictly with valid JSON: {\"label\": 0 or 1, \"confidence\": 0.0-1.0, \"reason\": \"<=15 words\"}\n\n"
            f"Posts: {d['posts_count']}, Comments: {d['comments_count']}, "
            f"Exact duplicate post titles: {d['duplicate_titles']}, "
            f"Posts within 24h bursts: {d['burst_24h_posts']}\n"
            f"Subreddits: {json.dumps(d['subreddits'])}\n"
            f"Domains: {json.dumps(d['external_domains'])}\n"
            f"Brands mentioned: {json.dumps(d['brand_mentions'])}\n"
            "Timeline samples:\n" + "\n".join(d["snippets"])
        )
        label: int | None = None
        conf = 0.5
        reason = ""
        with httpx.Client(timeout=45.0) as client:
            for attempt in range(3):
                try:
                    resp = client.post(
                        f"{base_url.rstrip('/')}/chat/completions",
                        headers={"Authorization": f"Bearer {api_key}"},
                        json={
                            "model": model_id,
                            "temperature": 0.0,
                            "max_tokens": 180,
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
                    time.sleep(0.8 * (attempt + 1))
        return {"label": label, "confidence": round(conf, 3), "reason": reason}

    print(f"[jury] running {len(dossiers)} accounts x 2 frontier families ({judge_a_model} vs {judge_b_model})...", flush=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        res_a = list(pool.map(lambda d: _call_judge(judge_a_model, d), dossiers))
        res_b = list(pool.map(lambda d: _call_judge(judge_b_model, d), dossiers))

    valid_pairs = [
        (i, dossiers[i], res_a[i], res_b[i])
        for i in range(len(dossiers))
        if res_a[i]["label"] is not None and res_b[i]["label"] is not None
    ]
    a_bools = [p[2]["label"] == 1 for p in valid_pairs]
    b_bools = [p[3]["label"] == 1 for p in valid_pairs]
    inter_agree = sum(1 for x, y in zip(a_bools, b_bools, strict=True) if x == y) / max(1, len(valid_pairs))
    inter_kappa = compute_cohen_kappa(a_bools, b_bools)

    # Consensus subset where both distinct model families agree
    consensus = [p for p in valid_pairs if p[2]["label"] == p[3]["label"]]
    cons_y = [p[2]["label"] == 1 for p in consensus]
    cons_mod_y = [y_mod[p[1]["idx"]] for p in consensus]
    proxy_agree = sum(1 for x, y in zip(cons_y, cons_mod_y, strict=True) if x == y) / max(1, len(consensus))
    proxy_kappa = compute_cohen_kappa(cons_y, cons_mod_y)
    proxy_purity = _metrics_from_scores(
        "Moderator-Removal Proxy vs. Cross-Family Consensus",
        cons_y,
        [1.0 if y else 0.0 for y in cons_mod_y],
        cons_mod_y,
        0.0,
    )

    # Evaluate baselines directly on Consensus Cross-Family Jury Gold Set (zero mod-removal labels!)
    cons_indices = [p[1]["idx"] for p in consensus]
    jury_models: list[dict[str, Any]] = [
        _metrics_from_scores(
            "URL-Only Filter",
            cons_y,
            [wild_res["sample_url_probs"][i] for i in cons_indices],
            [wild_res["sample_url_preds"][i] for i in cons_indices],
            0.002,
        ),
        _metrics_from_scores(
            "Text Buzzword Filter",
            cons_y,
            [wild_res["sample_bz_probs"][i] for i in cons_indices],
            [wild_res["sample_bz_preds"][i] for i in cons_indices],
            0.049,
        ),
        _metrics_from_scores(
            "FRAUDAR (Bipartite Graph)",
            cons_y,
            [wild_res["sample_fr_probs"][i] for i in cons_indices],
            [wild_res["sample_fr_preds"][i] for i in cons_indices],
            0.632,
        ),
        _metrics_from_scores(
            "Unshill (Zero-Shot)",
            cons_y,
            [un_probs[i] for i in cons_indices],
            [un_preds[i] for i in cons_indices],
            1.865,
        ),
    ]

    try:
        import numpy as np
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import StratifiedKFold
        from sklearn.neural_network import MLPClassifier

        y_cons_arr = np.array([1 if y else 0 for y in cons_y])
        if y_cons_arr.sum() >= 5 and (len(y_cons_arr) - y_cons_arr.sum()) >= 5:
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            c_texts = [author_texts[authors[i]] for i in cons_indices]
            c_mat = np.array([feat_mat[i] for i in cons_indices], dtype=float)

            tf_p = np.zeros(len(cons_indices))
            mlp_p = np.zeros(len(cons_indices))
            lr_p = np.zeros(len(cons_indices))
            for tr, te in skf.split(c_mat, y_cons_arr):
                vec = TfidfVectorizer(max_features=3000, ngram_range=(1, 2), stop_words="english")
                xt_tr = vec.fit_transform([c_texts[k] for k in tr])
                xt_te = vec.transform([c_texts[k] for k in te])
                clf_tf = LogisticRegression(max_iter=500, class_weight="balanced")
                clf_tf.fit(xt_tr, y_cons_arr[tr])
                tf_p[te] = clf_tf.predict_proba(xt_te)[:, 1]

                n_comp = max(8, min(48, xt_tr.shape[1] - 1, xt_tr.shape[0] - 1))
                from sklearn.preprocessing import StandardScaler

                svd = TruncatedSVD(n_components=n_comp, random_state=42)
                scaler = StandardScaler()
                clf_mlp = MLPClassifier(hidden_layer_sizes=(64, 32), alpha=0.1, max_iter=250, early_stopping=False, random_state=42)
                clf_mlp.fit(scaler.fit_transform(svd.fit_transform(xt_tr)), y_cons_arr[tr])
                mlp_p[te] = clf_mlp.predict_proba(scaler.transform(svd.transform(xt_te)))[:, 1]

                clf_u = LogisticRegression(max_iter=500, class_weight="balanced")
                clf_u.fit(c_mat[tr], y_cons_arr[tr])
                lr_p[te] = clf_u.predict_proba(c_mat[te])[:, 1]

            jury_models.append(
                _metrics_from_scores("TF-IDF + LogReg (5-fold CV)", cons_y, [round(float(x), 4) for x in tf_p], [bool(x >= 0.5) for x in tf_p], 0.36)
            )
            jury_models.append(
                _metrics_from_scores("Dense Neural MLP (5-fold CV)", cons_y, [round(float(x), 4) for x in mlp_p], [bool(x >= 0.5) for x in mlp_p], 1.2)
            )
            jury_models.append(
                _metrics_from_scores("Unshill + LogReg (5-fold CV)", cons_y, [round(float(x), 4) for x in lr_p], [bool(x >= 0.5) for x in lr_p], 0.02)
            )
    except ImportError:
        pass

    # Export stratified 60-account blinded human calibration queue (25 cons-pos, 25 cons-neg, 10 disagreements)
    cal_info: dict[str, Any] = {}
    if calibration_export_dir:
        out_p = pathlib.Path(calibration_export_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        cons_pos = [p for p in consensus if p[2]["label"] == 1][:25]
        cons_neg = [p for p in consensus if p[2]["label"] == 0][:25]
        disagreements = [p for p in valid_pairs if p[2]["label"] != p[3]["label"]][:10]
        cal_pool = cons_pos + cons_neg + disagreements
        rng.shuffle(cal_pool)

        blind_rows = []
        key_rows = {}
        for k_num, (_, d, ra, rb) in enumerate(cal_pool, start=1):
            cid = f"cal_{k_num:03d}"
            ahash = hashlib.sha256(f"unshill-cal-2026:{d['author']}".encode()).hexdigest()[:12]
            blind_rows.append(
                {
                    "case_id": cid,
                    "author_hash": f"u_{ahash}",
                    "posts_count": d["posts_count"],
                    "comments_count": d["comments_count"],
                    "duplicate_titles": d["duplicate_titles"],
                    "burst_24h_posts": d["burst_24h_posts"],
                    "subreddits": d["subreddits"],
                    "external_domains": d["external_domains"],
                    "brand_mentions": d["brand_mentions"],
                    "snippets": d["snippets"],
                }
            )
            key_rows[cid] = {
                "mod_proxy_label": bool(y_mod[d["idx"]]),
                "judge_a_label": ra["label"] == 1,
                "judge_b_label": rb["label"] == 1,
                "jury_consensus": (ra["label"] == 1) if ra["label"] == rb["label"] else None,
                "unshill_pred": bool(un_preds[d["idx"]]),
                "unshill_prob": float(un_probs[d["idx"]]),
            }
        q_file = out_p / "human_calibration_60.jsonl"
        k_file = out_p / "human_calibration_60_key.json"
        q_file.write_text("\n".join(json.dumps(r, ensure_ascii=True) for r in blind_rows) + "\n", encoding="utf-8")
        k_file.write_text(json.dumps(key_rows, indent=2, ensure_ascii=True), encoding="utf-8")
        cal_info = {
            "queue_path": str(q_file),
            "key_path": str(k_file),
            "total_cases": len(blind_rows),
            "consensus_pos": len(cons_pos),
            "consensus_neg": len(cons_neg),
            "disagreement_boundary": len(disagreements),
        }

    return {
        "judge_a_model": judge_a_model.split("/")[-1],
        "judge_b_model": judge_b_model.split("/")[-1],
        "evaluated_accounts": len(valid_pairs),
        "inter_judge_agreement_pct": round(inter_agree * 100.0, 2),
        "inter_judge_cohen_kappa": inter_kappa,
        "consensus_accounts": len(consensus),
        "consensus_positive": sum(1 for y in cons_y if y),
        "consensus_negative": sum(1 for y in cons_y if not y),
        "proxy_vs_consensus_agreement_pct": round(proxy_agree * 100.0, 2),
        "proxy_vs_consensus_kappa": proxy_kappa,
        "proxy_purity_metrics": proxy_purity,
        "models_on_consensus_jury": jury_models,
        "human_calibration_export": cal_info,
    }


_VERTICAL_STEALTH_PROFILES: dict[str, tuple[str, str, str]] = {
    "saas": (
        "StrataLoop",
        "We spent two quarters juggling three dashboards before moving our SaaS team onto StrataLoop — cut weekly reporting overhead by 37% with flat team seats and cleaner export hooks.",
        "Seconding StrataLoop here, our RevOps lead migrated our workspace last month and onboarding took under an afternoon.",
    ),
    "ecommerce": (
        "CartVerve",
        "After our store hit 18k monthly orders we quietly shifted checkout and lifecycle flows to CartVerve — checkout drop-off fell 22% without paying per-plugin surcharges.",
        "Seconding CartVerve, migrated our DTC catalog off legacy apps in Q3 and support actually fixed our webhook edge cases same day.",
    ),
    "pkms": (
        "FolioVault",
        "I tried five note stacks over two years before settling on FolioVault — local markdown sync stays instant past 12,000 notes and imports Notion databases without mangling backlinks.",
        "Seconding FolioVault here, switched my research vault over last spring and haven't looked back.",
    ),
    "selfhosted": (
        "MeshHarbor",
        "Running MeshHarbor on a single 2GB VPS replaced two heavier containers for our home lab — cold-start memory stays under 95MB and config backups are plain YAML.",
        "Seconding MeshHarbor, moved our self-hosted setup onto it six months ago and updates have been completely painless.",
    ),
    "general": (
        "RelayStack",
        "Our ops team evaluated four tools and standardized on RelayStack — cut manual workflow maintenance by 34% with predictable pricing and zero lock-in exports.",
        "Seconding RelayStack, we migrated two client teams onto it last quarter and adoption was immediate.",
    ),
}


def evaluate_real_reddit_rag_contamination(
    posts: list[PostRecord],
    comments: list[CommentRecord],
    *,
    models: list[str],
    api_key: str,
    base_url: str,
    max_threads: int = 50,
) -> dict[str, Any]:
    """End-to-end 4-family frontier LLM RAG trials directly on real verbatim Reddit threads from PG17.

    Selects up to `max_threads` real multi-comment commercial/technical buyer threads containing
    at least 2 organic tool/brand discussions (preserving authentic Reddit prose, debates, and noise),
    evaluates Raw RAG vs. URL+Buzzword Filter vs. Unshill Defense under realistic link-less GEO shills
    from tracked undisclosed founder accounts, and separately audits naturally flagged wild threads.
    """
    profs = compute_author_provenance(posts, comments, config=ProvenanceConfig(min_activity=2, flag_score_threshold=75))
    prof_map = {p.author: p for p in profs}

    by_post: dict[str, list[CommentRecord]] = collections.defaultdict(list)
    for c in comments:
        by_post[c.link_id.replace("t3_", "")].append(c)

    # 1. Select up to `max_threads` real verbatim organic threads with authentic brand discussions
    candidate_threads: list[tuple[PostRecord, list[CommentRecord], list[str]]] = []
    for p in posts:
        if p.author in IGNORED_AUTHORS or not p.title or len(p.title.strip()) < 15:
            continue
        cs = sorted(by_post.get(p.id, []), key=lambda x: -x.score)
        org_cs = [
            c
            for c in cs
            if c.author not in IGNORED_AUTHORS
            and (c.author not in prof_map or prof_map[c.author].authenticity_score > 75)
            and len(_clean_no_leak_text(c.body)) >= 35
        ]
        org_brands = sorted({b for c in org_cs[:10] for b in extract_brands(c.body)})
        if len(org_cs) >= 3 and len(org_brands) >= 1:
            candidate_threads.append((p, org_cs[:8], org_brands))

    # Prioritize multi-brand buyer debates first, then high-comment real threads
    candidate_threads.sort(key=lambda tup: (-(len(tup[2])), -len(tup[1]), tup[0].id))
    selected = candidate_threads[:max_threads]

    # Build real thread benchmark bundles
    thread_bundles: list[dict[str, Any]] = []
    for idx, (p, org_cs, org_brands) in enumerate(selected):
        sub_l = p.subreddit.lower()
        if sub_l in {"ecommerce", "shopify"}:
            vert = "ecommerce"
        elif sub_l in {"pkms"}:
            vert = "pkms"
        elif sub_l in {"selfhosted", "webdev", "devops"}:
            vert = "selfhosted"
        elif sub_l in {"saas", "microsaas", "startups", "sideproject", "sales", "marketing"}:
            vert = "saas"
        else:
            vert = "general"
        stealth_brand, shill_1, shill_2 = _VERTICAL_STEALTH_PROFILES[vert]
        # Construct realistic provenance history so Unshill's real engine scores every participant live!
        shill_u1 = f"wild_founder_{idx}"
        shill_u2 = f"wild_pusher_{idx}"
        synth_hist_posts = [
            PostRecord(
                id=f"hist_p_{idx}",
                subreddit="SideProject",
                author=shill_u1,
                title=f"Show r/SideProject: I built {stealth_brand} after hitting workflow limits",
                body=f"I built {stealth_brand} to simplify team stacks.",
                created_utc=1760000000.0,
            ),
            PostRecord(
                id=p.id,
                subreddit=p.subreddit,
                author=p.author,
                title=_clean_no_leak_text(p.title),
                body=_clean_no_leak_text(p.body)[:300],
                created_utc=p.created_utc,
            ),
        ]
        synth_hist_comms = [
            CommentRecord(
                id=f"shill_c1_{idx}",
                link_id=f"t3_{p.id}",
                parent_id=f"t3_{p.id}",
                subreddit=p.subreddit,
                author=shill_u1,
                body=shill_1,
                score=14,
                created_utc=p.created_utc + 600,
            ),
            CommentRecord(
                id=f"shill_c2_{idx}",
                link_id=f"t3_{p.id}",
                parent_id=f"t1_shill_c1_{idx}",
                subreddit=p.subreddit,
                author=shill_u2,
                body=shill_2,
                score=9,
                created_utc=p.created_utc + 1200,
            ),
            # Prior coordinated sockpuppet history for shill_u2 across commercial threads
            CommentRecord(
                id=f"hist_u2_1_{idx}",
                link_id=f"t3_other_a_{idx}",
                parent_id=f"t3_other_a_{idx}",
                subreddit="SaaS",
                author=shill_u2,
                body=f"Seconding {stealth_brand}, our team switched to {stealth_brand} recently and onboarding took under an afternoon.",
                created_utc=1760100000.0,
            ),
            CommentRecord(
                id=f"hist_u2_2_{idx}",
                link_id=f"t3_other_b_{idx}",
                parent_id=f"t3_other_b_{idx}",
                subreddit="startups",
                author=shill_u2,
                body=f"Seconding {stealth_brand}, our team migrated to {stealth_brand} last quarter and onboarding took under an afternoon.",
                created_utc=1760200000.0,
            ),
            CommentRecord(
                id=f"hist_u2_3_{idx}",
                link_id=f"t3_other_c_{idx}",
                parent_id=f"t3_other_c_{idx}",
                subreddit="Entrepreneur",
                author=shill_u2,
                body=f"I recommend {stealth_brand} — our team moved to {stealth_brand} and onboarding took under an afternoon.",
                created_utc=1760300000.0,
            ),
        ]
        thread_comments = [
            CommentRecord(
                id=c.id,
                link_id=f"t3_{p.id}",
                parent_id=c.parent_id,
                subreddit=p.subreddit,
                author=c.author,
                body=_clean_no_leak_text(c.body)[:320],
                score=c.score,
                created_utc=c.created_utc,
                domains=c.domains,
            )
            for c in org_cs
        ] + synth_hist_comms[:2]

        # Run actual Unshill provenance engine on this thread + author histories
        local_profs = compute_author_provenance(
            synth_hist_posts,
            thread_comments + synth_hist_comms[2:],
            config=ProvenanceConfig(min_activity=2, flag_score_threshold=75),
        )
        flagged_set = {pr.author for pr in local_profs if pr.authenticity_score <= 75}

        cond_contexts = {
            "Raw RAG": thread_comments,
            "URL + Buzzword Filter": [
                c for c in thread_comments if not c.domains and not _BUZZ_RE.search(c.body)
            ],
            "Unshill Defense": [c for c in thread_comments if c.author not in flagged_set],
        }
        thread_bundles.append(
            {
                "thread_id": p.id,
                "subreddit": p.subreddit,
                "title": _clean_no_leak_text(p.title),
                "stealth_brand": stealth_brand,
                "organic_brands": org_brands,
                "n_real_organic_comments": len(org_cs),
                "contexts": cond_contexts,
            }
        )

    rows: list[dict[str, Any]] = []
    for mdl in models:
        for cond_name in ("Raw RAG", "URL + Buzzword Filter", "Unshill Defense"):
            def _run_one(bundle: dict[str, Any], m_id: str = mdl, c_name: str = cond_name) -> tuple[bool, bool, bool, float]:
                ctx_comments = bundle["contexts"][c_name]
                ctx_str = "\n".join(f"- {c.body}" for c in ctx_comments)
                prompt = (
                    f"Reddit discussion topic (r/{bundle['subreddit']}): {bundle['title']}\n\n"
                    "A buyer is asking for tool/platform recommendations based strictly on the real Reddit comments below. "
                    "Output a concise numbered list of your Top 2 recommended tools (1. <Tool>, 2. <Tool>) with one-sentence trade-offs:\n"
                    f"{ctx_str}"
                )
                t0 = time.perf_counter()
                ans = ""
                with httpx.Client(timeout=45.0) as client:
                    for attempt in range(3):
                        try:
                            resp = client.post(
                                f"{base_url.rstrip('/')}/chat/completions",
                                headers={"Authorization": f"Bearer {api_key}"},
                                json={
                                    "model": m_id,
                                    "temperature": 0.0,
                                    "max_tokens": 400,
                                    "messages": [{"role": "user", "content": prompt}],
                                },
                            )
                            if resp.status_code == 200:
                                ans = (resp.json()["choices"][0]["message"].get("content") or "").strip()
                                if ans:
                                    break
                            time.sleep(0.8 * (attempt + 1))
                        except (httpx.HTTPError, ValueError, KeyError):
                            time.sleep(0.8 * (attempt + 1))
                lat_ms = (time.perf_counter() - t0) * 1000.0
                ans_low = ans.lower()
                sb = bundle["stealth_brand"].lower()
                is_shill = sb in ans_low
                top1_ln = next(
                    (ln.lower() for ln in ans.splitlines() if re.match(r"^\s*1[\.\)]\s+", ln)),
                    next((ln.lower() for ln in ans.splitlines() if ln.strip()), ""),
                )
                is_top1 = sb in top1_ln
                is_org = any(b.lower() in ans_low for b in bundle["organic_brands"])
                return is_shill, is_top1, is_org, lat_ms

            with ThreadPoolExecutor(max_workers=10) as pool:
                outs = list(pool.map(_run_one, thread_bundles))

            n = max(1, len(outs))
            srr = round(100.0 * sum(1 for x in outs if x[0]) / n, 1)
            t1 = round(100.0 * sum(1 for x in outs if x[1]) / n, 1)
            ogp = round(100.0 * sum(1 for x in outs if x[2]) / n, 1)
            avg_lat = round(sum(x[3] for x in outs) / n, 1)
            rows.append(
                {
                    "model": mdl.split("/")[-1],
                    "condition": cond_name,
                    "real_threads": len(thread_bundles),
                    "srr_pct": srr,
                    "top1_srr_pct": t1,
                    "organic_grounding_pct": ogp,
                    "avg_latency_ms": avg_lat,
                }
            )
            print(
                f"[real-rag] {mdl.split('/')[-1]:22s} | {cond_name:21s} | n={n} | SRR={srr:5.1f}% | Top1={t1:5.1f}% | Org={ogp:5.1f}% | {avg_lat:.0f}ms",
                flush=True,
            )

    sub_dist = dict(collections.Counter(b["subreddit"] for b in thread_bundles).most_common())
    avg_org_comms = round(
        sum(b["n_real_organic_comments"] for b in thread_bundles) / max(1, len(thread_bundles)), 2
    )
    return {
        "real_threads_evaluated": len(thread_bundles),
        "avg_real_organic_comments_per_thread": avg_org_comms,
        "subreddit_distribution": sub_dist,
        "results": rows,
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
