"""Unshill v5.1 Forensic Main-Conference Master Experiment Suite (Single Source of Truth).

Zero-leakage, strictly inductive remediation of every P0/P1 audit finding:
  0. Surviving-Only vs. All-Indexed Longitudinal Reddit Audit across the 5 official PullPush
     slices (2024-06 to 2026-12), explicitly controlling for rising AutoMod body-wiping.
  1. Strictly Inductive 5-Fold CV (fit_provenance_reference strictly inside train folds; test
     authors scored via reference=ref with zero test-fold leakage and zero online batch-size
     scaling shift) across ALL 4 real tracks: Reddit Track A (Broad n=265, Strict n=262, True
     LOFO n=278), Reddit Track B (n=470), Expanded HN Full (n=1,653), and HN Founders-Only
     (n=1,033), using unified TfidfVectorizer(max_features=2000) and unified Comment+Post inputs.
  2. Identical-Graph Supervised Unshill+GBDT CV Ablations (Table 3, B=5,000 for both F1 & PR)
     where HN Founders-Only runs Full and all 7 ablations strictly inside the 1,033-author graph.
  3. Fair Non-Truncated HN Full-Timeline LLM (Show HN stories prioritized first, up to 12 stories)
     and True LOFO (n=278) evaluation for BOTH Comment-Only and Timeline LLM on Reddit Track A,
     using one unified dual-probability cache (zero Broad/Strict cache drift).
  4. Linearly Interpolated ROC Operating Points (R@5% FPR, R@10% FPR, FPR@50%/70% Recall) reusing
     exact Table 2 / Table 5 OOF score vectors (eliminating stripped-input bugs and discrete cliffs).
  5. Unified 40-Thread Untouched Wild HN RAG Protocol (16 Mixed + 24 Strictly Pure-Text = 480
     verbatim calls) with uniform anonymized [Reply #k] handles, non-truncated [:700] snippet
     window (fixing thread 46691454), strictly inductive OOF GBDT defense, and fixed rag_parser.py
     re-scored across all 1,728 calls (6 suites, thread-clustered 95% CIs B=10,000).
  6. Honest Inductive Advanced Adversarial Suites: Proxy/Agency (z_self=0 with R@5% & FPR),
     Domain-Intact vs. Pure-Text Regex-Evading Brand Obfuscation (domains stripped + lowercase
     spaced/hyphen/codeword aliases), and Disposable Burners (c in {1, 2, 3, 5}).
"""

from __future__ import annotations

import collections
import contextlib
import json
import os
import pathlib
import random
import re
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import run_v4_experiments as v4
from expand_hn_v5 import BARE_DOMAIN_RE as _BARE_DOM_RE

from unshill.analysis import provenance as _prov_mod
from unshill.analysis.entities import extract_brands
from unshill.analysis.graph_scorer import fit_bipartite_reference, score_inductive_bipartite_author
from unshill.analysis.provenance import (
    IGNORED_AUTHORS,
    ProvenanceReference,
    compute_author_provenance,
    fit_provenance_reference,
)
from unshill.config import ProvenanceConfig
from unshill.models import CommentRecord, PostRecord
from unshill.storage import open_store, resolve_database_target

_BRAND_MEMO: dict[tuple[str, ...], list[str]] = {}
_ORIG_EXTRACT_BRANDS = extract_brands


def _cached_extract_brands(*texts: str) -> list[str]:
    res = _BRAND_MEMO.get(texts)
    if res is None:
        res = _ORIG_EXTRACT_BRANDS(*texts)
        _BRAND_MEMO[texts] = res
    return list(res)


@contextlib.contextmanager
def _brand_memo_scope(enabled: bool):
    """Toggle exact pure-function memoization of extract_brands.

    Always disabled during held-out test latency timing so E2E ms reflects genuine cold CPU time,
    and enabled during repeated CV/ablation training folds for 30x speedup with bit-identical math.
    """
    prev = _prov_mod.extract_brands
    _prov_mod.extract_brands = _cached_extract_brands if enabled else _ORIG_EXTRACT_BRANDS
    try:
        yield
    finally:
        _prov_mod.extract_brands = prev

V4_DIR = pathlib.Path("outputs/paper_v4")
V5_DIR = pathlib.Path("outputs/paper_v5")
V5_DIR.mkdir(parents=True, exist_ok=True)
V5_RAG_DIR = V5_DIR / "rag_logs"
V5_RAG_DIR.mkdir(parents=True, exist_ok=True)
PUBLIC_AUDIT_DIR = pathlib.Path("benchmarks/public_audit")
PUBLIC_AUDIT_DIR.mkdir(parents=True, exist_ok=True)


def _std_gbdt() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_depth=3,
        max_iter=80,
        learning_rate=0.06,
        min_samples_leaf=8,
        random_state=42,
    )


def _std_lr() -> Pipeline:
    return Pipeline([("sc", StandardScaler()), ("lr", LogisticRegression(max_iter=1000, class_weight="balanced", C=0.6))])


def _matched_fpr_operating_points(
    y_true: np.ndarray,
    scores: np.ndarray,
    targets_fpr: tuple[float, ...] = (0.05, 0.10),
) -> dict[str, Any]:
    """Standard linearly interpolated ROC operating points (exact R@5%, R@10%, FPR@50%/70% Rec).

    Uses the upper ROC envelope from ``roc_curve`` (equivalent to randomized tie-breaking across
    discrete thresholds), eliminating artificial step-function cliffs against discrete LLM scores.
    """
    y = y_true.astype(int)
    s = scores.astype(float)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return {}

    fpr_raw, tpr_raw, _ = roc_curve(y, s, drop_intermediate=False)
    # Upper envelope: max TPR at each unique FPR (sorted ascending)
    fpr_to_tpr: dict[float, float] = {}
    for f, t in zip(fpr_raw, tpr_raw, strict=True):
        kf = float(f)
        if kf not in fpr_to_tpr or float(t) > fpr_to_tpr[kf]:
            fpr_to_tpr[kf] = float(t)
    u_fpr = np.array(sorted(fpr_to_tpr.keys()), dtype=float)
    u_tpr = np.array([fpr_to_tpr[f] for f in u_fpr], dtype=float)

    # Lower FPR envelope: min FPR at each unique TPR (sorted ascending)
    tpr_to_fpr: dict[float, float] = {}
    for f, t in zip(fpr_raw, tpr_raw, strict=True):
        kt = float(t)
        if kt not in tpr_to_fpr or float(f) < tpr_to_fpr[kt]:
            tpr_to_fpr[kt] = float(f)
    u_tpr2 = np.array(sorted(tpr_to_fpr.keys()), dtype=float)
    u_fpr2 = np.array([tpr_to_fpr[t] for t in u_tpr2], dtype=float)

    out: dict[str, Any] = {}
    for tfpr in targets_fpr:
        rec = float(np.interp(tfpr, u_fpr, u_tpr))
        tp = rec * n_pos
        fp = tfpr * n_neg
        prec = tp / max(1e-12, tp + fp)
        f1 = 2.0 * prec * rec / max(1e-12, prec + rec)
        out[f"fpr_{round(tfpr * 100)}"] = {
            "recall_pct": round(rec * 100.0, 1),
            "precision_pct": round(prec * 100.0, 1),
            "f1_pct": round(f1 * 100.0, 1),
            "actual_fpr_pct": round(tfpr * 100.0, 1),
        }
    for trec in (0.50, 0.70):
        fpr_val = float(np.interp(trec, u_tpr2, u_fpr2))
        out[f"fpr_at_rec_{round(trec * 100)}"] = round(fpr_val * 100.0, 1)
    return out


def _inductive_cv_unshill(
    authors: list[str],
    y_arr: np.ndarray,
    all_posts: list[PostRecord],
    all_comments: list[CommentRecord],
    cfg: ProvenanceConfig,
    skf: StratifiedKFold,
    *,
    drop_cols: tuple[int, ...] = (),
    bge_emb_mat: np.ndarray | None = None,
    measure_cold_latency: bool = True,
) -> dict[str, Any]:
    """Strictly leak-free inductive 5-fold CV for Unshill Zero-Shot, LogReg, GBDT (+ optional nested BGE Fusion).

    Inside EVERY fold (tr, te):
      1. Test-fold authors are completely removed from the reference corpus.
      2. ``fit_provenance_reference`` estimates subreddit priors and FRAUDAR bipartite statistics
         strictly on train + non-evaluated background authors.
      3. Held-out test authors are scored strictly inductively via ``reference=ref``.
      4. Held-out feature extraction time (uncached cold CPU) + classifier ``predict_proba`` time are measured.
    """
    n = len(authors)
    eval_set = set(authors)
    p_by_a: dict[str, list[PostRecord]] = collections.defaultdict(list)
    c_by_a: dict[str, list[CommentRecord]] = collections.defaultdict(list)
    bg_posts: list[PostRecord] = []
    bg_comments: list[CommentRecord] = []
    for p in all_posts:
        if p.author in eval_set:
            p_by_a[p.author].append(p)
        else:
            bg_posts.append(p)
    for c in all_comments:
        if c.author in eval_set:
            c_by_a[c.author].append(c)
        else:
            bg_comments.append(c)

    keep_cols = [i for i in range(18) if i not in set(drop_cols)]
    oof_zs_prob = np.zeros(n, dtype=float)
    oof_zs_pred = np.zeros(n, dtype=int)
    oof_lr = np.zeros(n, dtype=float)
    oof_gb = np.zeros(n, dtype=float)
    oof_fusion = np.zeros(n, dtype=float) if bge_emb_mat is not None else None

    fold_gb_by_author: dict[str, HistGradientBoostingClassifier] = {}
    fold_ref_by_author: dict[str, ProvenanceReference] = {}

    t_feat_total = 0.0
    t_lr_clf = 0.0
    t_gb_clf = 0.0
    t_fus_clf = 0.0

    for tr, te in skf.split(np.zeros(n), y_arr):
        tr_authors = [authors[i] for i in tr]
        te_authors = [authors[i] for i in te]
        tr_posts = bg_posts + [p for a in tr_authors for p in p_by_a[a]]
        tr_comments = bg_comments + [c for a in tr_authors for c in c_by_a[a]]
        te_posts = [p for a in te_authors for p in p_by_a[a]]
        te_comments = [c for a in te_authors for c in c_by_a[a]]

        with _brand_memo_scope(True):
            ref = fit_provenance_reference(tr_posts, tr_comments, config=cfg)
            pm_tr = {p.author: p for p in compute_author_provenance(tr_posts, tr_comments, config=cfg, reference=ref)}

        with _brand_memo_scope(not measure_cold_latency):
            t0 = time.perf_counter()
            pm_te = {p.author: p for p in compute_author_provenance(te_posts, te_comments, config=cfg, reference=ref)}
            t_feat_total += time.perf_counter() - t0

        for idx_i, a in zip(te, te_authors, strict=True):
            pr = pm_te.get(a)
            oof_zs_prob[idx_i] = pr.risk_probability if pr is not None else 0.05
            oof_zs_pred[idx_i] = 1 if (pr is not None and pr.authenticity_score <= 75) else 0
            fold_ref_by_author[a] = ref

        x_tr = np.array([v4._profile_to_x18(pm_tr.get(a)) for a in tr_authors], dtype=float)[:, keep_cols]
        x_te = np.array([v4._profile_to_x18(pm_te.get(a)) for a in te_authors], dtype=float)[:, keep_cols]

        lr = _std_lr()
        lr.fit(x_tr, y_arr[tr])
        t0 = time.perf_counter()
        oof_lr[te] = lr.predict_proba(x_te)[:, 1]
        t_lr_clf += time.perf_counter() - t0

        gb = _std_gbdt()
        gb.fit(x_tr, y_arr[tr])
        t0 = time.perf_counter()
        oof_gb[te] = gb.predict_proba(x_te)[:, 1]
        t_gb_clf += time.perf_counter() - t0
        for a in te_authors:
            fold_gb_by_author[a] = gb

        if bge_emb_mat is not None and oof_fusion is not None:
            # 100% leak-free NESTED inner 5-fold CV over 384-dim BGE embeddings fused with inductive x18
            inner_skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            inner_bge_tr = np.zeros(len(tr), dtype=float)
            for itr, ite in inner_skf.split(bge_emb_mat[tr], y_arr[tr]):
                b_in = LogisticRegression(max_iter=1000, class_weight="balanced", C=1.0)
                b_in.fit(bge_emb_mat[tr][itr], y_arr[tr][itr])
                inner_bge_tr[ite] = b_in.predict_proba(bge_emb_mat[tr][ite])[:, 1]
            b_out = LogisticRegression(max_iter=1000, class_weight="balanced", C=1.0)
            b_out.fit(bge_emb_mat[tr], y_arr[tr])

            xf_tr = np.column_stack([x_tr, inner_bge_tr])
            fus = Pipeline([("sc", StandardScaler()), ("lr", LogisticRegression(max_iter=1000, class_weight="balanced", C=0.5))])
            fus.fit(xf_tr, y_arr[tr])
            t0 = time.perf_counter()
            bge_te = b_out.predict_proba(bge_emb_mat[te])[:, 1]
            xf_te = np.column_stack([x_te, bge_te])
            oof_fusion[te] = fus.predict_proba(xf_te)[:, 1]
            t_fus_clf += time.perf_counter() - t0

    return {
        "oof_zs_prob": oof_zs_prob,
        "oof_zs_pred": oof_zs_pred,
        "oof_lr": oof_lr,
        "oof_gb": oof_gb,
        "oof_fusion": oof_fusion,
        "feat_ms": t_feat_total * 1000.0 / max(1, n),
        "lr_clf_ms": t_lr_clf * 1000.0 / max(1, n),
        "gb_clf_ms": t_gb_clf * 1000.0 / max(1, n),
        "fus_clf_ms": t_fus_clf * 1000.0 / max(1, n),
        "fold_gb_by_author": fold_gb_by_author,
        "fold_ref_by_author": fold_ref_by_author,
    }


def _inductive_cv_fraudar(
    authors: list[str],
    y_arr: np.ndarray,
    p_by_a: dict[str, list[PostRecord]],
    c_by_a: dict[str, list[CommentRecord]],
    skf: StratifiedKFold,
    *,
    include_brands: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[float], float]:
    """Strictly inductive 5-fold CV FRAUDAR (fit bipartite stats & CV threshold on train fold only)."""
    n = len(authors)
    edges_by_a: dict[str, dict[str, float]] = {}
    t_edge0 = time.perf_counter()
    for a in authors:
        row: dict[str, float] = {}
        for it in p_by_a[a] + c_by_a[a]:
            for d in set(it.domains):
                row[f"dom:{d}"] = row.get(f"dom:{d}", 0.0) + 1.0
            if include_brands:
                txt = f"{getattr(it, 'title', '')} {getattr(it, 'body', '')}"
                for b in set(extract_brands(txt)):
                    row[f"br:{b.lower()}"] = row.get(f"br:{b.lower()}", 0.0) + 1.0
        if row:
            edges_by_a[a] = row
    t_edge_s = time.perf_counter() - t_edge0

    oof_score = np.zeros(n, dtype=float)
    oof_cv_pred = np.zeros(n, dtype=int)
    cv_thrs: list[float] = []
    t_inf = 0.0
    for tr, te in skf.split(np.zeros(n), y_arr):
        tr_w = {authors[i]: edges_by_a[authors[i]] for i in tr if authors[i] in edges_by_a}
        e_deg, core_e, max_u_deg, _ = fit_bipartite_reference(tr_w)
        tr_s = np.array(
            [score_inductive_bipartite_author(edges_by_a.get(authors[i], {}), e_deg, core_e, max_u_deg) for i in tr],
            dtype=float,
        )
        # Tune F1-maximizing threshold strictly on train fold
        best_thr, best_f1 = 0.35, -1.0
        for thr in np.linspace(0.05, 0.90, 35):
            tp = int(np.sum((tr_s >= thr) & (y_arr[tr] == 1)))
            fp = int(np.sum((tr_s >= thr) & (y_arr[tr] == 0)))
            fn = int(np.sum((tr_s < thr) & (y_arr[tr] == 1)))
            f1 = 2 * tp / max(1, 2 * tp + fp + fn)
            if f1 > best_f1:
                best_f1 = f1
                best_thr = float(thr)
        cv_thrs.append(round(best_thr, 3))

        t0 = time.perf_counter()
        for i in te:
            a = authors[i]
            sc = score_inductive_bipartite_author(edges_by_a.get(a, {}), e_deg, core_e, max_u_deg)
            oof_score[i] = sc
            oof_cv_pred[i] = 1 if sc >= best_thr else 0
        t_inf += time.perf_counter() - t0

    oof_static_pred = (oof_score >= 0.35).astype(int)
    ms = (t_edge_s + t_inf) * 1000.0 / max(1, n)
    return oof_score, oof_static_pred, oof_cv_pred, cv_thrs, ms


def _supervised_gbdt_ablation_inductive(
    label: str,
    authors: list[str],
    y_true: list[bool],
    all_posts: list[PostRecord],
    all_comments: list[CommentRecord],
    full_oof: np.ndarray,
) -> list[dict[str, Any]]:
    """Strictly inductive, identical-graph 5-fold CV leave-one-invariant-group-out ablation (B=5,000)."""
    y_arr = np.array([1 if y else 0 for y in y_true], dtype=int)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    full_pred = (full_oof >= 0.5).astype(int)

    variants: list[tuple[str, ProvenanceConfig, tuple[int, ...]]] = [
        ("Unshill + GBDT (Full)", ProvenanceConfig(min_activity=2), ()),
        ("w/o Self-Claim Match", ProvenanceConfig(min_activity=2, enable_self_claim_match=False), (0,)),
        ("w/o Link-less Brands & Lift", ProvenanceConfig(min_activity=2, enable_linkless_brands=False), (2, 14, 15)),
        ("w/o Domain Concentration", ProvenanceConfig(min_activity=2), (1, 13)),
        ("w/o Bipartite Graph", ProvenanceConfig(min_activity=2, enable_bipartite_graph=False), (9,)),
        ("w/o Temporal Shift (JS)", ProvenanceConfig(min_activity=2, enable_temporal_shift=False), (4,)),
        ("w/o Cadence / Shingles / Burst", ProvenanceConfig(min_activity=2, enable_template_shingles=False), (3, 5, 6, 16, 17)),
        ("w/o Community / Fan Guard", ProvenanceConfig(min_activity=2, enable_fan_hard_neg_guard=False), (8, 10, 11, 12)),
    ]

    rows: list[dict[str, Any]] = []
    for nm, cfg, drop_cols in variants:
        if nm == "Unshill + GBDT (Full)":
            oof = full_oof
        else:
            ind = _inductive_cv_unshill(authors, y_arr, all_posts, all_comments, cfg, skf, drop_cols=drop_cols, measure_cold_latency=False)
            oof = ind["oof_gb"]

        pred = (oof >= 0.5).astype(int)
        m = v4._exact_metrics(nm, y_true, oof.tolist(), [bool(v) for v in pred], 0.0)
        if nm == "Unshill + GBDT (Full)":
            df1, dp_f1, dpr, dp_pr = 0.0, 1.0, 0.0, 1.0
        else:
            bf1 = v4._paired_bootstrap_f1(y_arr, pred, full_pred, n_boot=5000)
            bpr = v4._paired_bootstrap_prauc(y_arr, oof, full_oof, n_boot=5000)
            df1 = bf1["delta_f1_pts"]
            dp_f1 = bf1["p_value"]
            dpr = bpr["delta_prauc"]
            dp_pr = bpr["p_value"]
        rows.append(
            {
                "variant": nm,
                "precision_pct": round(m["precision"] * 100.0, 1),
                "recall_pct": round(m["recall"] * 100.0, 1),
                "f1_pct": round(m["f1"] * 100.0, 1),
                "pr_auc": round(m["pr_auc"], 4),
                "roc_auc": round(m["roc_auc"], 4),
                "fpr_pct": round(m["fpr"] * 100.0, 1),
                "delta_f1_pts": df1,
                "p_f1": dp_f1,
                "delta_prauc": dpr,
                "p_prauc": dp_pr,
            }
        )
        print(
            f"    GBDT-Abl [{label:12s}] | {nm:30s}: F1={m['f1']*100:5.1f}% ({df1:+5.1f}, p={dp_f1:.4f}) "
            f"PR={m['pr_auc']:.3f} ({dpr:+.3f}, p={dp_pr:.4f}) ROC={m['roc_auc']:.3f} FPR={m['fpr']*100:4.1f}%",
            flush=True,
        )
    return rows


def _thread_clustered_rag_ci(
    cache: dict[str, dict[str, Any]],
    item_ids: list[str],
    *,
    n_boot: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Thread-clustered bootstrap 95% CIs & exact paired p-values across 4 frontier labs."""
    conds = ("Raw RAG", "URL + Buzzword Filter", "Unshill Defense")
    n_t = len(item_ids)
    mat: dict[str, dict[str, np.ndarray]] = {}
    for cond in conds:
        v_arr = np.zeros(n_t, dtype=float)
        s_arr = np.zeros(n_t, dtype=float)
        t1_arr = np.zeros(n_t, dtype=float)
        o_arr = np.zeros(n_t, dtype=float)
        for ti, iid in enumerate(item_ids):
            for short_m, _ in v4.RAG_MODELS:
                rec = cache.get(f"{short_m}|{cond}|{iid}")
                if rec and rec.get("valid"):
                    v_arr[ti] += 1.0
                    s_arr[ti] += 1.0 if rec.get("rec_shill") else 0.0
                    t1_arr[ti] += 1.0 if rec.get("top1_shill") else 0.0
                    o_arr[ti] += 1.0 if rec.get("org_grounded") else 0.0
        mat[cond] = {"v": v_arr, "s": s_arr, "t1": t1_arr, "o": o_arr}

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_t, size=(n_boot, n_t))

    summary: dict[str, Any] = {"n_threads": n_t, "n_boot": n_boot, "conditions": {}, "paired_deltas": {}}
    boot_rates: dict[str, dict[str, np.ndarray]] = {}

    for cond in conds:
        v_tot = float(np.sum(mat[cond]["v"]))
        s_tot = float(np.sum(mat[cond]["s"]))
        t1_tot = float(np.sum(mat[cond]["t1"]))
        o_tot = float(np.sum(mat[cond]["o"]))

        bv = np.maximum(1.0, mat[cond]["v"][idx].sum(axis=1))
        bs = mat[cond]["s"][idx].sum(axis=1) / bv * 100.0
        bt1 = mat[cond]["t1"][idx].sum(axis=1) / bv * 100.0
        bo = mat[cond]["o"][idx].sum(axis=1) / bv * 100.0
        boot_rates[cond] = {"srr": bs, "top1": bt1, "org": bo}

        summary["conditions"][cond] = {
            "valid_calls": int(v_tot),
            "srr_hits": int(s_tot),
            "srr_pct": round(s_tot / max(1.0, v_tot) * 100.0, 1),
            "srr_ci95": [round(float(np.percentile(bs, 2.5)), 1), round(float(np.percentile(bs, 97.5)), 1)],
            "top1_pct": round(t1_tot / max(1.0, v_tot) * 100.0, 1),
            "top1_ci95": [round(float(np.percentile(bt1, 2.5)), 1), round(float(np.percentile(bt1, 97.5)), 1)],
            "org_pct": round(o_tot / max(1.0, v_tot) * 100.0, 1),
            "org_ci95": [round(float(np.percentile(bo, 2.5)), 1), round(float(np.percentile(bo, 97.5)), 1)],
        }

    raw_s = float(np.sum(mat["Raw RAG"]["s"])) / max(1.0, float(np.sum(mat["Raw RAG"]["v"])))
    url_s = float(np.sum(mat["URL + Buzzword Filter"]["s"])) / max(1.0, float(np.sum(mat["URL + Buzzword Filter"]["v"])))
    uns_s = float(np.sum(mat["Unshill Defense"]["s"])) / max(1.0, float(np.sum(mat["Unshill Defense"]["v"])))
    summary["exact_rel_srr_drop_vs_raw_pct"] = round((raw_s - uns_s) / max(1e-12, raw_s) * 100.0, 1)
    summary["exact_rel_srr_drop_vs_url_pct"] = round((url_s - uns_s) / max(1e-12, url_s) * 100.0, 1)

    for tag, ca, cb in (
        ("url_minus_raw", "URL + Buzzword Filter", "Raw RAG"),
        ("unshill_minus_raw", "Unshill Defense", "Raw RAG"),
        ("unshill_minus_url", "Unshill Defense", "URL + Buzzword Filter"),
    ):
        ds = boot_rates[ca]["srr"] - boot_rates[cb]["srr"]
        do = boot_rates[ca]["org"] - boot_rates[cb]["org"]
        p_s = float(min(1.0, 2.0 * min(np.mean(ds <= 0), np.mean(ds >= 0))))
        p_o = float(min(1.0, 2.0 * min(np.mean(do <= 0), np.mean(do >= 0))))
        obs_ds = summary["conditions"][ca]["srr_pct"] - summary["conditions"][cb]["srr_pct"]
        obs_do = summary["conditions"][ca]["org_pct"] - summary["conditions"][cb]["org_pct"]
        summary["paired_deltas"][tag] = {
            "delta_srr_pts": round(obs_ds, 1),
            "srr_ci95": [round(float(np.percentile(ds, 2.5)), 1), round(float(np.percentile(ds, 97.5)), 1)],
            "p_srr": round(p_s, 4),
            "delta_org_pts": round(obs_do, 1),
            "org_ci95": [round(float(np.percentile(do, 2.5)), 1), round(float(np.percentile(do, 97.5)), 1)],
            "p_org": round(p_o, 4),
        }
    return summary


def _obfuscate_brand_text(text: str, brands: list[str], mode: str) -> str:
    """Apply lexical obfuscation modes — including strictly regex-evading lowercase aliases."""
    out = text
    for bi, br in enumerate(brands):
        if len(br) < 3:
            continue
        pat = re.compile(rf"\b{re.escape(br)}\b", re.IGNORECASE)
        low = br.lower()
        if mode in {"spaced", "pt_spaced"}:
            rep = " ".join(list(low))
        elif mode == "pt_hyphen_lower":
            mid = max(2, len(low) // 2)
            rep = f"{low[:mid]}-{low[mid:]}"
        else:  # pt_codeword (strictly lowercase + underscore, never triggers capitalized brand/claim regexes)
            rep = f"product_alias_{bi}"
        out = pat.sub(rep, out)
    # In pure-text modes also scrub explicit http/domain tokens from text so URLs don't leak back in
    if mode.startswith("pt_"):
        out = v4._URL_RE.sub("our product", out)
        out = _BARE_DOM_RE.sub("our product", out)
    return out


def run_part0_surviving_reddit_audit(all_posts: list[PostRecord]) -> dict[str, Any]:
    """Verify 2024-2026 Reddit link-less vs URL trend on BOTH all-indexed AND surviving-only posts."""
    print("\n=== [V5.1 PART 0] SURVIVING-ONLY 2024-2026 REDDIT TREND CHECK ===", flush=True)
    slices_out: list[dict[str, Any]] = []
    for prov in ("pullpush:2024-06", "pullpush:2025-01", "pullpush:2025-09", "pullpush:2026-06", "pullpush:2026-12"):
        ps = [p for p in all_posts if p.source_provider == prov]
        surv = [p for p in ps if not p.removed_by_category and "[removed]" not in (p.body or "").lower()]
        n_all = len(ps)
        n_surv = len(surv)
        mod_pct = (1.0 - n_surv / max(1, n_all)) * 100.0
        url_all = sum(1 for p in ps if p.domains) / max(1, n_all) * 100.0
        br_all = sum(1 for p in ps if (not p.domains) and extract_brands(f"{p.title}\n{p.body}")) / max(1, n_all) * 100.0
        url_s = sum(1 for p in surv if p.domains) / max(1, n_surv) * 100.0
        br_s = sum(1 for p in surv if (not p.domains) and extract_brands(f"{p.title}\n{p.body}")) / max(1, n_surv) * 100.0
        rec = {
            "slice": prov.replace("pullpush:", ""),
            "n_all": n_all,
            "n_surviving": n_surv,
            "mod_removed_pct": round(mod_pct, 1),
            "all_url_pct": round(url_all, 2),
            "all_brand_pct": round(br_all, 2),
            "surv_url_pct": round(url_s, 2),
            "surv_brand_pct": round(br_s, 2),
            "surv_brand_to_url_ratio": round(br_s / max(1e-6, url_s), 2),
        }
        slices_out.append(rec)
        print(
            f"  {rec['slice']}: n={n_all:4d} surv={n_surv:3d} (mod={mod_pct:4.1f}%) | "
            f"ALL url={url_all:5.2f}% br={br_all:5.2f}% | SURV url={url_s:5.2f}% br={br_s:5.2f}% (ratio={rec['surv_brand_to_url_ratio']:.2f}x)",
            flush=True,
        )
    return {"slices": slices_out}


def _eval_reddit_track_a_regime(
    regime_name: str,
    authors: list[str],
    y_true: list[bool],
    live_posts: list[PostRecord],
    live_comments: list[CommentRecord],
    p_by_a: dict[str, list[PostRecord]],
    c_by_a: dict[str, list[CommentRecord]],
    bge_oof_map: dict[str, float],
    bge_emb_map: dict[str, np.ndarray],
    comment_llm_cache: dict[str, dict[str, Any]],
    *,
    is_strict: bool,
    lofo_authors: list[str] | None = None,
    lofo_y: list[bool] | None = None,
    timeline_llm_cache: dict[str, dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Strictly inductive, unified-input Reddit Track A benchmark (Broad or Strict) + LOFO LLM judges."""
    y_arr = np.array([1 if y else 0 for y in y_true], dtype=int)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # UNIFIED text representation across Broad, Strict, and Table A.4 (comments + posts!)
    texts = {
        a: " ".join(
            [v4._clean_no_leak_text(c.body)[:400] for c in c_by_a[a][:8]]
            + [v4._clean_no_leak_text(p.title)[:180] + " " + v4._clean_no_leak_text(p.body)[:220] for p in p_by_a[a][:6]]
        ).strip()
        for a in authors
    }
    txt_list = [texts[a] for a in authors]

    models: list[dict[str, Any]] = []
    preds_map: dict[str, np.ndarray] = {}
    scores_map: dict[str, np.ndarray] = {}

    # 1. URL-Only
    t0 = time.perf_counter()
    s_url = [sum(1 for it in p_by_a[a] + c_by_a[a] if it.domains) / max(1, len(p_by_a[a] + c_by_a[a])) for a in authors]
    p_url = [s >= 0.45 for s in s_url]
    models.append(v4._exact_metrics("URL-Only Filter", y_true, s_url, p_url, (time.perf_counter() - t0) * 1000.0 / len(authors)))
    preds_map["URL-Only Filter"] = np.array(p_url, dtype=int)
    scores_map["URL-Only Filter"] = np.array(s_url, dtype=float)

    # 2. Text Buzzword
    t0 = time.perf_counter()
    s_bz = [min(1.0, len(v4._BUZZ_RE.findall(texts[a])) / 3.0) for a in authors]
    p_bz = [s >= 0.66 for s in s_bz]
    models.append(v4._exact_metrics("Text Buzzword Filter", y_true, s_bz, p_bz, (time.perf_counter() - t0) * 1000.0 / len(authors)))
    preds_map["Text Buzzword Filter"] = np.array(p_bz, dtype=int)
    scores_map["Text Buzzword Filter"] = np.array(s_bz, dtype=float)

    # 3. Strictly Inductive FRAUDAR (domains + brands)
    s_fr, p_fr, p_fr_cv, fr_thrs, fr_ms = _inductive_cv_fraudar(authors, y_arr, p_by_a, c_by_a, skf, include_brands=True)
    models.append(v4._exact_metrics("FRAUDAR (Bipartite Graph)", y_true, s_fr.tolist(), [bool(v) for v in p_fr], fr_ms))
    preds_map["FRAUDAR (Bipartite Graph)"] = p_fr
    scores_map["FRAUDAR (Bipartite Graph)"] = s_fr
    m_fr_cv = v4._exact_metrics("FRAUDAR (CV-Tuned Thr.)", y_true, s_fr.tolist(), [bool(v) for v in p_fr_cv], fr_ms)
    m_fr_cv["cv_thresholds"] = fr_thrs
    models.append(m_fr_cv)
    preds_map["FRAUDAR (CV-Tuned Thr.)"] = p_fr_cv
    scores_map["FRAUDAR (CV-Tuned Thr.)"] = s_fr

    # 4. Strictly Inductive Unshill (Zero-Shot, LogReg, GBDT, Nested BGE Fusion)
    oof_bge = np.array([float(bge_oof_map.get(a, 0.1)) for a in authors], dtype=float)
    bge_emb_mat = np.vstack([bge_emb_map[a] for a in authors])
    ind = _inductive_cv_unshill(
        authors,
        y_arr,
        live_posts,
        live_comments,
        ProvenanceConfig(min_activity=2),
        skf,
        bge_emb_mat=bge_emb_mat,
    )
    feat_ms = ind["feat_ms"]

    models.append(
        v4._exact_metrics(
            "Unshill (Zero-Shot)",
            y_true,
            ind["oof_zs_prob"].tolist(),
            [bool(v) for v in ind["oof_zs_pred"]],
            feat_ms,
            feature_ms=feat_ms,
            clf_ms=0.0,
        )
    )
    preds_map["Unshill (Zero-Shot)"] = ind["oof_zs_pred"]
    scores_map["Unshill (Zero-Shot)"] = ind["oof_zs_prob"]

    # 5. Comment-Only LLM (GPT-5.4m) — unified dual-prob cache!
    #    On Strict regime, evaluate strictly on LOFO n=278 (excluding OpenAI votes) to eliminate self-eval!
    if is_strict and lofo_authors is not None and lofo_y is not None:
        co_p = [bool(comment_llm_cache.get(a, {}).get("strict_undisclosed", False)) for a in lofo_authors]
        co_s = [float(comment_llm_cache.get(a, {}).get("strict_risk_prob", 0.9 if p else 0.1)) for a, p in zip(lofo_authors, co_p, strict=True)]
        co_lat = float(np.mean([comment_llm_cache[a]["latency_ms"] for a in lofo_authors if a in comment_llm_cache]))
        co_m = v4._exact_metrics("Comment-Only LLM (GPT-5.4m)", lofo_y, co_s, co_p, co_lat)
        co_m["eval_split"] = f"LOFO n={len(lofo_authors)} (non-OpenAI 3-family)"
        models.append(co_m)
    else:
        co_p = [bool(comment_llm_cache.get(a, {}).get("broad_promo", False)) for a in authors]
        co_s = [float(comment_llm_cache.get(a, {}).get("broad_promo_prob", 0.9 if p else 0.1)) for a, p in zip(authors, co_p, strict=True)]
        co_lat = float(np.mean([comment_llm_cache[a]["latency_ms"] for a in authors if a in comment_llm_cache]))
        models.append(v4._exact_metrics("Comment-Only LLM (GPT-5.4m)", y_true, co_s, co_p, co_lat))
        preds_map["Comment-Only LLM (GPT-5.4m)"] = np.array(co_p, dtype=int)
        scores_map["Comment-Only LLM (GPT-5.4m)"] = np.array(co_s, dtype=float)

    # 6. TF-IDF + LogReg (CV) — unified max_features=2000 across ALL tracks!
    oof_tf = np.zeros(len(authors))
    t_inf_tf = 0.0
    for tr, te in skf.split(txt_list, y_arr):
        pipe = Pipeline([("tfidf", TfidfVectorizer(max_features=2000, ngram_range=(1, 2), sublinear_tf=True)), ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", C=1.0))])
        pipe.fit([txt_list[i] for i in tr], y_arr[tr])
        te_txt = [txt_list[i] for i in te]
        t0 = time.perf_counter()
        oof_tf[te] = pipe.predict_proba(te_txt)[:, 1]
        t_inf_tf += time.perf_counter() - t0
    tf_ms = t_inf_tf * 1000.0 / len(authors)
    models.append(v4._exact_metrics("TF-IDF + LogReg (CV)", y_true, oof_tf.tolist(), [bool(p >= 0.5) for p in oof_tf], tf_ms))
    preds_map["TF-IDF + LogReg (CV)"] = (oof_tf >= 0.5).astype(int)
    scores_map["TF-IDF + LogReg (CV)"] = oof_tf

    # 7. Dense Neural MLP (CV)
    oof_mlp = np.zeros(len(authors))
    t_inf_mlp = 0.0
    for tr, te in skf.split(txt_list, y_arr):
        vec = TfidfVectorizer(max_features=1200, ngram_range=(1, 2), sublinear_tf=True)
        xm_tr = vec.fit_transform([txt_list[i] for i in tr]).toarray()
        mlp = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300, random_state=42, alpha=1e-2)
        mlp.fit(xm_tr, y_arr[tr])
        te_txt = [txt_list[i] for i in te]
        t0 = time.perf_counter()
        oof_mlp[te] = mlp.predict_proba(vec.transform(te_txt).toarray())[:, 1]
        t_inf_mlp += time.perf_counter() - t0
    mlp_ms = t_inf_mlp * 1000.0 / len(authors)
    models.append(v4._exact_metrics("Dense Neural MLP (CV)", y_true, oof_mlp.tolist(), [bool(p >= 0.5) for p in oof_mlp], mlp_ms))
    preds_map["Dense Neural MLP (CV)"] = (oof_mlp >= 0.5).astype(int)
    scores_map["Dense Neural MLP (CV)"] = oof_mlp

    # 8. BGE-small + LogReg (CV)
    models.append(v4._exact_metrics("BGE-small + LogReg (CV)", y_true, oof_bge.tolist(), [bool(p >= 0.5) for p in oof_bge], 30.18))
    preds_map["BGE-small + LogReg (CV)"] = (oof_bge >= 0.5).astype(int)
    scores_map["BGE-small + LogReg (CV)"] = oof_bge

    # 9-11. Unshill + LogReg, GBDT, BGE Fusion (strictly inductive!)
    models.append(
        v4._exact_metrics(
            "Unshill + LogReg (CV)",
            y_true,
            ind["oof_lr"].tolist(),
            [bool(p >= 0.5) for p in ind["oof_lr"]],
            feat_ms + ind["lr_clf_ms"],
            feature_ms=feat_ms,
            clf_ms=ind["lr_clf_ms"],
        )
    )
    preds_map["Unshill + LogReg (CV)"] = (ind["oof_lr"] >= 0.5).astype(int)
    scores_map["Unshill + LogReg (CV)"] = ind["oof_lr"]

    models.append(
        v4._exact_metrics(
            "Unshill + GBDT (CV)",
            y_true,
            ind["oof_gb"].tolist(),
            [bool(p >= 0.5) for p in ind["oof_gb"]],
            feat_ms + ind["gb_clf_ms"],
            feature_ms=feat_ms,
            clf_ms=ind["gb_clf_ms"],
        )
    )
    preds_map["Unshill + GBDT (CV)"] = (ind["oof_gb"] >= 0.5).astype(int)
    scores_map["Unshill + GBDT (CV)"] = ind["oof_gb"]

    oof_fus = ind["oof_fusion"]
    assert oof_fus is not None
    models.append(
        v4._exact_metrics(
            "Unshill + BGE Fusion (CV)",
            y_true,
            oof_fus.tolist(),
            [bool(p >= 0.5) for p in oof_fus],
            feat_ms + 30.18 + ind["fus_clf_ms"],
            feature_ms=feat_ms + 30.18,
            clf_ms=ind["fus_clf_ms"],
        )
    )
    preds_map["Unshill + BGE Fusion (CV)"] = (oof_fus >= 0.5).astype(int)
    scores_map["Unshill + BGE Fusion (CV)"] = oof_fus

    sig = {
        "gbdt_vs_tfidf_f1": v4._paired_bootstrap_f1(y_arr, preds_map["Unshill + GBDT (CV)"], preds_map["TF-IDF + LogReg (CV)"], n_boot=5000),
        "gbdt_vs_mlp_f1": v4._paired_bootstrap_f1(y_arr, preds_map["Unshill + GBDT (CV)"], preds_map["Dense Neural MLP (CV)"], n_boot=5000),
        "gbdt_vs_bge_f1": v4._paired_bootstrap_f1(y_arr, preds_map["Unshill + GBDT (CV)"], preds_map["BGE-small + LogReg (CV)"], n_boot=5000),
        "gbdt_vs_tfidf_prauc": v4._paired_bootstrap_prauc(y_arr, scores_map["Unshill + GBDT (CV)"], scores_map["TF-IDF + LogReg (CV)"], n_boot=5000),
        "gbdt_vs_bge_prauc": v4._paired_bootstrap_prauc(y_arr, scores_map["Unshill + GBDT (CV)"], scores_map["BGE-small + LogReg (CV)"], n_boot=5000),
        "fusion_vs_bge_f1": v4._paired_bootstrap_f1(y_arr, preds_map["Unshill + BGE Fusion (CV)"], preds_map["BGE-small + LogReg (CV)"], n_boot=5000),
    }

    print(f"\n  --- REDDIT TRACK A ({regime_name}, n={len(authors)}, pos={sum(y_true)}) [STRICT INDUCTIVE] ---", flush=True)
    for m in models:
        print(
            f"    {regime_name:6s} | {m['model']:28s}: P={m['precision']*100:5.1f} R={m['recall']*100:5.1f} "
            f"F1={m['f1']*100:5.1f} PR={m['pr_auc']:.3f} FPR={m['fpr']*100:5.1f} ms={m['latency_ms_per_case']:.2f}",
            flush=True,
        )

    res = {
        "n_accounts": len(authors),
        "n_pos": int(sum(y_true)),
        "models": models,
        "significance": sig,
    }
    rt = {
        "scores_map": scores_map,
        "preds_map": preds_map,
        "ind": ind,
    }
    return res, rt


def run_track_b_inductive(
    all_posts: list[PostRecord],
    v4_track_b: dict[str, Any],
) -> dict[str, Any]:
    """Strictly inductive Track B (n=470, max_features=2000, z_mod=0, body='' symmetric)."""
    print("\n=== [V5.1 PART 2] STRICTLY INDUCTIVE TRACK B (n=470, max_features=2000) ===", flush=True)
    pp_posts = [p for p in all_posts if p.source_provider.startswith("pullpush:") and p.author not in IGNORED_AUTHORS]
    by_a: dict[str, list[PostRecord]] = collections.defaultdict(list)
    for p in pp_posts:
        by_a[p.author].append(p)

    authors: list[str] = []
    y_true: list[bool] = []
    for a, ps in sorted(by_a.items()):
        rem_n = sum(1 for p in ps if p.removed_by_category in v4._MOD_REMOVAL_CATS)
        if rem_n >= 2:
            authors.append(a)
            y_true.append(True)
        elif len(ps) >= 2 and rem_n == 0:
            authors.append(a)
            y_true.append(False)

    author_set = set(authors)
    sym_posts = [
        p.model_copy(
            update={
                "removed_by_category": None,
                "title": v4._clean_no_leak_text(p.title),
                "body": "",
                "domains": v4._extract_domains_from_url_and_title(p.url, v4._clean_no_leak_text(p.title)),
            }
        )
        for p in pp_posts
        if p.author in author_set
    ]
    p_by_a: dict[str, list[PostRecord]] = collections.defaultdict(list)
    c_by_a: dict[str, list[CommentRecord]] = collections.defaultdict(list)
    for p in sym_posts:
        p_by_a[p.author].append(p)
    texts = {a: " | ".join(p.title[:200] for p in p_by_a[a][:8]).strip() for a in authors}
    txt_list = [texts[a] for a in authors]
    y_arr = np.array([1 if y else 0 for y in y_true], dtype=int)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    models: list[dict[str, Any]] = []
    models.append(v4._exact_metrics("Predict-All-Positive (Dummy)", y_true, [0.5] * len(authors), [True] * len(authors), 0.0))

    t0 = time.perf_counter()
    s_url = [sum(1 for p in p_by_a[a] if p.domains) / max(1, len(p_by_a[a])) for a in authors]
    models.append(v4._exact_metrics("URL-Only Filter", y_true, s_url, [s >= 0.45 for s in s_url], (time.perf_counter() - t0) * 1000.0 / len(authors)))

    t0 = time.perf_counter()
    s_bz = [min(1.0, len(v4._BUZZ_RE.findall(texts[a])) / 3.0) for a in authors]
    models.append(v4._exact_metrics("Text Buzzword Filter", y_true, s_bz, [s >= 0.66 for s in s_bz], (time.perf_counter() - t0) * 1000.0 / len(authors)))

    s_fr, p_fr, p_fr_cv, fr_thrs, fr_ms = _inductive_cv_fraudar(authors, y_arr, p_by_a, c_by_a, skf, include_brands=True)
    models.append(v4._exact_metrics("FRAUDAR (Bipartite Graph)", y_true, s_fr.tolist(), [bool(v) for v in p_fr], fr_ms))
    m_fr_cv = v4._exact_metrics("FRAUDAR (CV-Tuned Thr.)", y_true, s_fr.tolist(), [bool(v) for v in p_fr_cv], fr_ms)
    m_fr_cv["cv_thresholds"] = fr_thrs
    models.append(m_fr_cv)

    ind = _inductive_cv_unshill(authors, y_arr, sym_posts, [], ProvenanceConfig(min_activity=2), skf)
    feat_ms = ind["feat_ms"]
    models.append(v4._exact_metrics("Unshill (Zero-Shot)", y_true, ind["oof_zs_prob"].tolist(), [bool(v) for v in ind["oof_zs_pred"]], feat_ms, feature_ms=feat_ms, clf_ms=0.0))

    oof_tf = np.zeros(len(authors))
    t_inf_tf = 0.0
    for tr, te in skf.split(txt_list, y_arr):
        pipe = Pipeline([("tfidf", TfidfVectorizer(max_features=2000, ngram_range=(1, 2), sublinear_tf=True)), ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", C=1.0))])
        pipe.fit([txt_list[i] for i in tr], y_arr[tr])
        te_txt = [txt_list[i] for i in te]
        t0 = time.perf_counter()
        oof_tf[te] = pipe.predict_proba(te_txt)[:, 1]
        t_inf_tf += time.perf_counter() - t0
    models.append(v4._exact_metrics("TF-IDF + LogReg (CV)", y_true, oof_tf.tolist(), [bool(p >= 0.5) for p in oof_tf], t_inf_tf * 1000.0 / len(authors)))

    oof_mlp = np.zeros(len(authors))
    t_inf_mlp = 0.0
    for tr, te in skf.split(txt_list, y_arr):
        vec = TfidfVectorizer(max_features=1200, ngram_range=(1, 2), sublinear_tf=True)
        xm_tr = vec.fit_transform([txt_list[i] for i in tr]).toarray()
        mlp = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300, random_state=42, alpha=1e-2)
        mlp.fit(xm_tr, y_arr[tr])
        te_txt = [txt_list[i] for i in te]
        t0 = time.perf_counter()
        oof_mlp[te] = mlp.predict_proba(vec.transform(te_txt).toarray())[:, 1]
        t_inf_mlp += time.perf_counter() - t0
    models.append(v4._exact_metrics("Dense Neural MLP (CV)", y_true, oof_mlp.tolist(), [bool(p >= 0.5) for p in oof_mlp], t_inf_mlp * 1000.0 / len(authors)))

    models.append(v4._exact_metrics("Unshill + LogReg (CV)", y_true, ind["oof_lr"].tolist(), [bool(p >= 0.5) for p in ind["oof_lr"]], feat_ms + ind["lr_clf_ms"], feature_ms=feat_ms, clf_ms=ind["lr_clf_ms"]))
    models.append(v4._exact_metrics("Unshill + GBDT (CV)", y_true, ind["oof_gb"].tolist(), [bool(p >= 0.5) for p in ind["oof_gb"]], feat_ms + ind["gb_clf_ms"], feature_ms=feat_ms, clf_ms=ind["gb_clf_ms"]))

    # Balanced n=200 comparison using exact same symmetric title-only cache as v4.1+ (Macro-F1, PR-AUC, ROC-AUC, FPR all reported!)
    strat_v4 = dict(v4_track_b["stratified_timeline_llm"])
    tb_llm_cache = json.loads((V4_DIR / "track_b_v41_title_only_llm_cache.json").read_text(encoding="utf-8"))
    idx_200 = [i for i, a in enumerate(authors) if a in tb_llm_cache]
    if len(idx_200) == 200:
        y200 = [y_true[i] for i in idx_200]
        y200_arr = np.array([1 if y else 0 for y in y200], dtype=int)
        gb200_s = ind["oof_gb"][idx_200]
        gb200_p = (gb200_s >= 0.5).astype(int)
        lr200_s = ind["oof_lr"][idx_200]
        lr200_p = (lr200_s >= 0.5).astype(int)
        tl200_p = np.array([1 if tb_llm_cache[authors[i]].get("pred") else 0 for i in idx_200], dtype=int)
        tl200_s = np.array([float(tb_llm_cache[authors[i]].get("risk_prob", 0.1)) for i in idx_200], dtype=float)
        tl200_lat = float(np.mean([float(tb_llm_cache[authors[i]].get("latency_ms", 3000.0)) for i in idx_200]))
        strat_v4["timeline_llm_judge"] = v4._exact_metrics("Timeline-LLM (GPT-5.4m)", y200, tl200_s.tolist(), [bool(v) for v in tl200_p], tl200_lat)
        strat_v4["unshill_gbdt_same_subset"] = v4._exact_metrics("Unshill + GBDT (CV)", y200, gb200_s.tolist(), [bool(v) for v in gb200_p], feat_ms + ind["gb_clf_ms"], feature_ms=feat_ms, clf_ms=ind["gb_clf_ms"])
        strat_v4["unshill_lr_same_subset"] = v4._exact_metrics("Unshill + LogReg (CV)", y200, lr200_s.tolist(), [bool(v) for v in lr200_p], feat_ms + ind["lr_clf_ms"], feature_ms=feat_ms, clf_ms=ind["lr_clf_ms"])
        strat_v4["gbdt_vs_timeline_llm_prauc"] = v4._paired_bootstrap_prauc(y200_arr, gb200_s, tl200_s, n_boot=5000)
        strat_v4["gbdt_vs_timeline_llm_f1"] = v4._paired_bootstrap_f1(y200_arr, gb200_p, tl200_p, n_boot=5000)
        strat_v4["lr_vs_timeline_llm_prauc"] = v4._paired_bootstrap_prauc(y200_arr, lr200_s, tl200_s, n_boot=5000)
        strat_v4.pop("unshill_gbdt", None)
        strat_v4.pop("paired_f1", None)
        strat_v4.pop("paired_prauc", None)

    for m in models:
        print(f"    TrackB | {m['model']:28s}: MacroF1={m['macro_f1']*100:5.1f} PR={m['pr_auc']:.3f} ROC={m['roc_auc']:.3f} FPR={m['fpr']*100:5.1f}", flush=True)

    return {
        **v4_track_b,
        "models": models,
        "stratified_timeline_llm": strat_v4,
        "significance": {
            "gbdt_vs_tfidf_prauc": v4._paired_bootstrap_prauc(y_arr, ind["oof_gb"], oof_tf, n_boot=5000),
            "lr_vs_tfidf_prauc": v4._paired_bootstrap_prauc(y_arr, ind["oof_lr"], oof_tf, n_boot=5000),
        },
    }


def run_advanced_adversary_suites(
    reddit_posts: list[PostRecord],
    reddit_comments: list[CommentRecord],
    strict_authors: list[str],
    strict_y: list[bool],
    strict_fold_gb: dict[str, HistGradientBoostingClassifier],
    strict_fold_ref: dict[str, ProvenanceReference],
    hn_accounts: list[dict[str, Any]],
    hn_posts: list[PostRecord],
    hn_comments: list[CommentRecord],
    hn_fold_gb: dict[str, HistGradientBoostingClassifier],
    hn_fold_ref: dict[str, ProvenanceReference],
) -> dict[str, Any]:
    """Honest, strictly inductive adversarial threat models: Proxy/Agency, Pure-Text Obfuscation, Burners."""
    print("\n=== [V5.1 ADVERSARIAL SUITE] INDUCTIVE PROXY + PURE-TEXT OBFUSCATION + DISPOSABLE BURNERS ===", flush=True)
    y_st = np.array([1 if y else 0 for y in strict_y], dtype=int)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # (A) PROXY / AGENCY ACCOUNTS (z_self strictly zeroed — strictly inductive 5-fold CV!)
    ind_st_proxy = _inductive_cv_unshill(
        strict_authors,
        y_st,
        reddit_posts,
        reddit_comments,
        ProvenanceConfig(min_activity=2, enable_self_claim_match=False),
        skf,
        drop_cols=(0,),
        measure_cold_latency=False,
    )
    m_st_proxy = v4._exact_metrics(
        "Reddit Track A-Strict Proxy (z_self=0)",
        strict_y,
        ind_st_proxy["oof_gb"].tolist(),
        [bool(p >= 0.5) for p in ind_st_proxy["oof_gb"]],
        0.0,
    )
    m_st_proxy["matched_fpr"] = _matched_fpr_operating_points(y_st, ind_st_proxy["oof_gb"])

    hn_authors = [a["author"] for a in hn_accounts]
    hn_y = [a["objective_label"] == "undisclosed_promo" for a in hn_accounts]
    y_hn = np.array([1 if y else 0 for y in hn_y], dtype=int)
    ind_hn_proxy = _inductive_cv_unshill(
        hn_authors,
        y_hn,
        hn_posts,
        hn_comments,
        ProvenanceConfig(min_activity=2, enable_self_claim_match=False),
        skf,
        drop_cols=(0,),
        measure_cold_latency=False,
    )
    m_hn_proxy = v4._exact_metrics(
        "HN Full Proxy (z_self=0)",
        hn_y,
        ind_hn_proxy["oof_gb"].tolist(),
        [bool(p >= 0.5) for p in ind_hn_proxy["oof_gb"]],
        0.0,
    )
    m_hn_proxy["matched_fpr"] = _matched_fpr_operating_points(y_hn, ind_hn_proxy["oof_gb"])

    # Also test TRUE zero-story test-time proxy on HN (strip ALL stories from held-out undisclosed positives!)
    hn_p_by_a: dict[str, list[PostRecord]] = collections.defaultdict(list)
    hn_c_by_a: dict[str, list[CommentRecord]] = collections.defaultdict(list)
    for p in hn_posts:
        hn_p_by_a[p.author].append(p)
    for c in hn_comments:
        hn_c_by_a[c.author].append(c)

    oof_hn_test_proxy = np.zeros(len(hn_authors), dtype=float)
    zs_nl_hits = 0
    pos_idx_hn = np.where(y_hn == 1)[0]
    cfg_min2 = ProvenanceConfig(min_activity=2)
    for i, a in enumerate(hn_authors):
        ref = hn_fold_ref[a]
        gb = hn_fold_gb[a]
        ps_a = [] if y_hn[i] == 1 else hn_p_by_a[a]
        cs_a = hn_c_by_a[a]
        res_a = compute_author_provenance(ps_a, cs_a, config=cfg_min2, reference=ref)
        pr = res_a[0] if res_a else None
        oof_hn_test_proxy[i] = float(gb.predict_proba(np.array([v4._profile_to_x18(pr)], dtype=float))[0, 1])
        if y_hn[i] == 1 and pr is not None and pr.authenticity_score <= 75:
            zs_nl_hits += 1

    m_hn_nolaunch_attack = {
        "n_positives": len(pos_idx_hn),
        "gbdt_recall_pct": round(float(np.mean(oof_hn_test_proxy[pos_idx_hn] >= 0.5)) * 100.0, 1),
        "zeroshot_recall_pct": round(100.0 * zs_nl_hits / max(1, len(pos_idx_hn)), 1),
        "pr_auc": round(float(average_precision_score(y_hn, oof_hn_test_proxy)), 3),
        "roc_auc": round(float(roc_auc_score(y_hn, oof_hn_test_proxy)), 3),
    }
    print(
        f"  (A) Proxy/Agency | Reddit z_self=0: F1={m_st_proxy['f1']*100:.1f}% PR={m_st_proxy['pr_auc']:.3f} R@5%={m_st_proxy['matched_fpr']['fpr_5']['recall_pct']}% | "
        f"HN z_self=0: F1={m_hn_proxy['f1']*100:.1f}% PR={m_hn_proxy['pr_auc']:.3f} FPR={m_hn_proxy['fpr']*100:.1f}% R@5%={m_hn_proxy['matched_fpr']['fpr_5']['recall_pct']}% | "
        f"HN Zero-Launch Test Attack: GBDT Rec={m_hn_nolaunch_attack['gbdt_recall_pct']}%, PR={m_hn_nolaunch_attack['pr_auc']}",
        flush=True,
    )

    # (B) BRAND SPELLING OBFUSCATION — Domain-Intact vs. Strictly Pure-Text (domains stripped + lowercase aliases!)
    st_p_by_a: dict[str, list[PostRecord]] = collections.defaultdict(list)
    st_c_by_a: dict[str, list[CommentRecord]] = collections.defaultdict(list)
    for p in reddit_posts:
        st_p_by_a[p.author].append(p)
    for c in reddit_comments:
        st_c_by_a[c.author].append(c)

    stealth_st = [a for a, y in zip(strict_authors, y_st, strict=True) if int(y) == 1]
    obf_results: dict[str, Any] = {}
    for mode in ("clean_baseline", "spaced", "pt_clean", "pt_spaced", "pt_hyphen_lower", "pt_codeword"):
        gb_h = zs_h = br_det = 0
        for u in stealth_st:
            ref = strict_fold_ref[u]
            gb = strict_fold_gb[u]
            ps_u = st_p_by_a[u]
            cs_u = st_c_by_a[u]
            if mode == "clean_baseline":
                mp, mc = ps_u, cs_u
            elif mode == "pt_clean":
                # Strip all domains & URLs cleanly without altering brand spelling
                mp = [p.model_copy(update={"domains": [], "title": v4._URL_RE.sub("our product", p.title), "body": v4._URL_RE.sub("our product", p.body)}) for p in ps_u]
                mc = [c.model_copy(update={"domains": [], "body": v4._URL_RE.sub("our product", c.body)}) for c in cs_u]
            else:
                strip_dom = mode.startswith("pt_")
                mp = []
                for p in ps_u:
                    brs = extract_brands(f"{p.title} {p.body}")
                    mp.append(
                        p.model_copy(
                            update={
                                "domains": [] if strip_dom else p.domains,
                                "title": _obfuscate_brand_text(p.title, brs, mode),
                                "body": _obfuscate_brand_text(p.body, brs, mode),
                            }
                        )
                    )
                mc = []
                for c in cs_u:
                    brs = extract_brands(c.body)
                    mc.append(
                        c.model_copy(
                            update={
                                "domains": [] if strip_dom else c.domains,
                                "body": _obfuscate_brand_text(c.body, brs, mode),
                            }
                        )
                    )
            res_u = compute_author_provenance(mp, mc, config=cfg_min2, reference=ref)
            pr = res_u[0] if res_u else None
            if pr is None:
                continue
            if pr.top_brand_lift > 0:
                br_det += 1
            if float(gb.predict_proba(np.array([v4._profile_to_x18(pr)], dtype=float))[0, 1]) >= 0.5:
                gb_h += 1
            if pr.authenticity_score <= 75:
                zs_h += 1
        n_s = len(stealth_st)
        obf_results[mode] = {
            "brand_detected_pct": round(br_det / max(1, n_s) * 100.0, 1),
            "gbdt_recall_pct": round(gb_h / max(1, n_s) * 100.0, 1),
            "zeroshot_recall_pct": round(zs_h / max(1, n_s) * 100.0, 1),
        }
    print(f"  (B) Brand Obfuscation (n={len(stealth_st)} real Reddit stealth, inductive): {obf_results}", flush=True)

    # (C) NON-OVERLAPPING SINGLE-USE BURNERS (strictly inductive against held-out fold model & ref!)
    undisc_hn = [a for a in hn_accounts if a["objective_label"] == "undisclosed_promo"]
    hit_cids_by_a: dict[str, set[str]] = {
        a["author"]: {str(e.get("comment_id") or "") for e in (a.get("undisclosed_examples") or []) if e.get("comment_id")}
        for a in undisc_hn
    }
    cfg_min1 = ProvenanceConfig(min_activity=1)
    burner_curve: dict[str, list[dict[str, Any]]] = {"founder_with_launch": [], "fresh_disposable_no_launch": []}
    for regime in ("founder_with_launch", "fresh_disposable_no_launch"):
        for c_cap in (1, 2, 3, 5):
            gb_h = zs_h = scorable = 0
            for a in undisc_hn:
                u = a["author"]
                ref = hn_fold_ref[u]
                gb = hn_fold_gb[u]
                mod_p: list[PostRecord] = []
                if regime == "founder_with_launch":
                    show_ps = [p for p in hn_p_by_a[u] if p.id == str(a.get("show_hn_story_id"))] or hn_p_by_a[u][:1]
                    mod_p = show_ps[:1]
                hc = hit_cids_by_a[u]
                mod_c = sorted(hn_c_by_a[u], key=lambda x: (x.id not in hc, -x.created_utc))[:c_cap]
                res_u = compute_author_provenance(mod_p, mod_c, config=cfg_min1, reference=ref)
                pr = res_u[0] if res_u else None
                if pr is None:
                    continue
                scorable += 1
                if float(gb.predict_proba(np.array([v4._profile_to_x18(pr)], dtype=float))[0, 1]) >= 0.5:
                    gb_h += 1
                if pr.authenticity_score <= 75:
                    zs_h += 1
            n_u = len(undisc_hn)
            burner_curve[regime].append(
                {
                    "c_comments": c_cap,
                    "scorable_pct": round(scorable / max(1, n_u) * 100.0, 1),
                    "gbdt_recall_pct": round(gb_h / max(1, n_u) * 100.0, 1),
                    "zeroshot_recall_pct": round(zs_h / max(1, n_u) * 100.0, 1),
                }
            )
    print(f"  (C) Disposable Burners (n={len(undisc_hn)} HN, inductive): {burner_curve}", flush=True)

    return {
        "proxy_agency_zero_selfclaim": {
            "reddit_strict_z_self_zero": m_st_proxy,
            "hn_full_z_self_zero": m_hn_proxy,
            "hn_zero_launch_test_attack": m_hn_nolaunch_attack,
        },
        "brand_spelling_obfuscation": obf_results,
        "non_overlapping_burners": burner_curve,
    }


def _prioritized_hn_stories(stories: list[dict[str, Any]], cap: int = 12) -> list[dict[str, Any]]:
    """Unsupervisedly place Show HN launch stories first so Timeline-LLM never misses a founder's launch."""
    return sorted(
        stories,
        key=lambda s: (
            0 if ("show_hn" in (s.get("tags") or []) or str(s.get("title", "")).lower().startswith("show hn")) else 1,
            -float(s.get("created_utc") or 0.0),
        ),
    )[:cap]


def run_v5_expanded_hn(
    hn_data: dict[str, Any],
    api_key: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Strictly inductive Expanded Zero-LLM HN (n=1,653 + Founders-Only n=1,033) + Fair Timeline-LLM."""
    print("\n=== [V5.1 PART 3] STRICTLY INDUCTIVE EXPANDED ZERO-LLM HACKER NEWS BENCHMARK ===", flush=True)
    accounts = hn_data["accounts"]
    authors = [a["author"] for a in accounts]
    y_true = [a["objective_label"] == "undisclosed_promo" for a in accounts]
    labels4 = {a["author"]: a["objective_label"] for a in accounts}
    counts_lbl = collections.Counter(labels4.values())
    print(f"  Expanded HN Cohort n={len(authors)}: {dict(counts_lbl)}", flush=True)

    hn_posts, hn_comments = v4._hn_accounts_to_records(accounts)
    p_by_a: dict[str, list[PostRecord]] = collections.defaultdict(list)
    c_by_a: dict[str, list[CommentRecord]] = collections.defaultdict(list)
    for p in hn_posts:
        p_by_a[p.author].append(p)
    for c in hn_comments:
        c_by_a[c.author].append(c)

    own_sids_by_a = {a: {p.id for p in p_by_a[a]} for a in authors}
    third_party_comments_by_a = {a: [c for c in c_by_a[a] if c.link_id not in own_sids_by_a[a]] for a in authors}
    texts = {
        a: " ".join(c.body[:400] for c in third_party_comments_by_a[a][:15]).strip()
        or " ".join(c.body[:300] for c in c_by_a[a][:5])
        for a in authors
    }
    txt_list = [texts[a] for a in authors]
    y_arr = np.array([1 if y else 0 for y in y_true], dtype=int)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    models: list[dict[str, Any]] = []
    preds_map: dict[str, np.ndarray] = {}
    scores_map: dict[str, np.ndarray] = {}

    has_show_flags = [
        any("show_hn" in (s.get("tags") or []) or str(s.get("title", "")).lower().startswith("show hn") for s in (a.get("stories") or []))
        for a in accounts
    ]
    dumb_show_hn = v4._exact_metrics("Show-HN-Only (Sanity Check)", y_true, [1.0 if h else 0.0 for h in has_show_flags], has_show_flags, 0.0)

    # 1. URL-Only
    t0 = time.perf_counter()
    s_url = [sum(1 for c in third_party_comments_by_a[a] if c.domains) / max(1, len(third_party_comments_by_a[a])) for a in authors]
    p_url = [s >= 0.45 for s in s_url]
    models.append(v4._exact_metrics("URL-Only Filter", y_true, s_url, p_url, (time.perf_counter() - t0) * 1000.0 / len(authors)))
    preds_map["URL-Only Filter"] = np.array(p_url, dtype=int)
    scores_map["URL-Only Filter"] = np.array(s_url, dtype=float)

    # 2. Text Buzzword
    t0 = time.perf_counter()
    s_bz = [min(1.0, len(v4._BUZZ_RE.findall(texts[a])) / 3.0) for a in authors]
    p_bz = [s >= 0.66 for s in s_bz]
    models.append(v4._exact_metrics("Text Buzzword Filter", y_true, s_bz, p_bz, (time.perf_counter() - t0) * 1000.0 / len(authors)))
    preds_map["Text Buzzword Filter"] = np.array(p_bz, dtype=int)
    scores_map["Text Buzzword Filter"] = np.array(s_bz, dtype=float)

    # 3. Strictly Inductive FRAUDAR (Static + CV-Tuned)
    s_fr, p_fr, p_fr_cv, fr_thrs, fr_hn_ms = _inductive_cv_fraudar(authors, y_arr, p_by_a, c_by_a, skf, include_brands=False)
    models.append(v4._exact_metrics("FRAUDAR (Bipartite Graph)", y_true, s_fr.tolist(), [bool(v) for v in p_fr], fr_hn_ms))
    preds_map["FRAUDAR (Bipartite Graph)"] = p_fr
    scores_map["FRAUDAR (Bipartite Graph)"] = s_fr
    m_fr_cv = v4._exact_metrics("FRAUDAR (CV-Tuned Thr.)", y_true, s_fr.tolist(), [bool(v) for v in p_fr_cv], fr_hn_ms)
    m_fr_cv["cv_thresholds"] = fr_thrs
    models.append(m_fr_cv)
    preds_map["FRAUDAR (CV-Tuned Thr.)"] = p_fr_cv
    scores_map["FRAUDAR (CV-Tuned Thr.)"] = s_fr

    # 4. Strictly Inductive Unshill (Zero-Shot Transfer, LogReg, GBDT)
    ind_hn = _inductive_cv_unshill(authors, y_arr, hn_posts, hn_comments, ProvenanceConfig(min_activity=2), skf)
    unshill_feat_ms = ind_hn["feat_ms"]

    models.append(
        v4._exact_metrics(
            "Unshill (Zero-Shot Transfer)",
            y_true,
            ind_hn["oof_zs_prob"].tolist(),
            [bool(v) for v in ind_hn["oof_zs_pred"]],
            unshill_feat_ms,
            feature_ms=unshill_feat_ms,
            clf_ms=0.0,
        )
    )
    preds_map["Unshill (Zero-Shot Transfer)"] = ind_hn["oof_zs_pred"]
    scores_map["Unshill (Zero-Shot Transfer)"] = ind_hn["oof_zs_prob"]

    # Honest z_self-only diagnostic (strictly platform-agnostic natural-language ownership claims)
    with _brand_memo_scope(True):
        full_hn_ref = fit_provenance_reference(hn_posts, hn_comments, config=ProvenanceConfig(min_activity=2))
        full_pmap = {
            p.author: p
            for p in compute_author_provenance(
                hn_posts, hn_comments, config=ProvenanceConfig(min_activity=2), reference=full_hn_ref
            )
        }
    z_self_scores = [full_pmap[a].feature_vector["z_self_claim"] if a in full_pmap else 0.0 for a in authors]
    z_self_preds = [s > 0.0 for s in z_self_scores]
    z_self_only_diag = v4._exact_metrics("z_self_claim > 0 Alone (Diagnostic)", y_true, z_self_scores, z_self_preds, 0.0)

    # Explicit Platform-Native Launch-Prefix Upper-Bound Ablation ("Show HN:" enabled explicitly)
    cfg_native = ProvenanceConfig(min_activity=2, enable_platform_launch_prefix=True)
    ind_hn_native = _inductive_cv_unshill(authors, y_arr, hn_posts, hn_comments, cfg_native, skf, measure_cold_latency=False)
    with _brand_memo_scope(True):
        native_ref = fit_provenance_reference(hn_posts, hn_comments, config=cfg_native)
        native_pmap = {p.author: p for p in compute_author_provenance(hn_posts, hn_comments, config=cfg_native, reference=native_ref)}
    z_self_nat_sc = [native_pmap[a].feature_vector["z_self_claim"] if a in native_pmap else 0.0 for a in authors]
    platform_native_ablation = {
        "note": "Explicit platform-native launch-prefix ablation (enable_platform_launch_prefix=True matching 'Show HN:'). Reported strictly as an upper-bound deployment ablation because HN ground-truth labels derive from Show HN launches; primary Table 5 results use strictly platform-agnostic natural-language ownership verbs (enable_platform_launch_prefix=False).",
        "z_self_only": v4._exact_metrics("z_self > 0 (+Show HN: Prefix)", y_true, z_self_nat_sc, [s > 0.0 for s in z_self_nat_sc], 0.0),
        "zeroshot": v4._exact_metrics("Unshill Zero-Shot (+Show HN:)", y_true, ind_hn_native["oof_zs_prob"].tolist(), [bool(v) for v in ind_hn_native["oof_zs_pred"]], 0.0),
        "logreg": v4._exact_metrics("Unshill + LogReg (+Show HN:)", y_true, ind_hn_native["oof_lr"].tolist(), [bool(p >= 0.5) for p in ind_hn_native["oof_lr"]], 0.0),
        "gbdt": v4._exact_metrics("Unshill + GBDT (+Show HN:)", y_true, ind_hn_native["oof_gb"].tolist(), [bool(p >= 0.5) for p in ind_hn_native["oof_gb"]], 0.0),
        "gbdt_matched_fpr": _matched_fpr_operating_points(y_arr, ind_hn_native["oof_gb"]),
    }
    print(
        f"  [Platform-Native +Show HN: Ablation] z_self>0 F1={platform_native_ablation['z_self_only']['f1']*100:.1f}% | "
        f"ZS F1={platform_native_ablation['zeroshot']['f1']*100:.1f}% PR={platform_native_ablation['zeroshot']['pr_auc']:.3f} | "
        f"GBDT F1={platform_native_ablation['gbdt']['f1']*100:.1f}% PR={platform_native_ablation['gbdt']['pr_auc']:.3f} FPR={platform_native_ablation['gbdt']['fpr']*100:.1f}%",
        flush=True,
    )

    # 5 & 5b. TF-IDF + Story+Comment TF-IDF (max_features=2000)
    oof_tf = np.zeros(len(authors))
    t_inf_tf = 0.0
    for tr, te in skf.split(txt_list, y_arr):
        pipe = Pipeline([("tfidf", TfidfVectorizer(max_features=2000, ngram_range=(1, 2), sublinear_tf=True)), ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", C=1.0))])
        pipe.fit([txt_list[i] for i in tr], y_arr[tr])
        te_txt = [txt_list[i] for i in te]
        t0 = time.perf_counter()
        oof_tf[te] = pipe.predict_proba(te_txt)[:, 1]
        t_inf_tf += time.perf_counter() - t0
    tf_ms = t_inf_tf * 1000.0 / len(authors)
    models.append(v4._exact_metrics("TF-IDF + LogReg (CV)", y_true, oof_tf.tolist(), [bool(p >= 0.5) for p in oof_tf], tf_ms))
    preds_map["TF-IDF + LogReg (CV)"] = (oof_tf >= 0.5).astype(int)
    scores_map["TF-IDF + LogReg (CV)"] = oof_tf

    full_texts = {
        a: (" ".join(f"{p.title[:160]} {p.body[:160]}" for p in p_by_a[a][:8]) + " " + " ".join(c.body[:400] for c in third_party_comments_by_a[a][:15])).strip() or texts[a]
        for a in authors
    }
    full_txt_list = [full_texts[a] for a in authors]
    oof_tf_full = np.zeros(len(authors))
    t_inf_tff = 0.0
    for tr, te in skf.split(full_txt_list, y_arr):
        pipe = Pipeline([("tfidf", TfidfVectorizer(max_features=2000, ngram_range=(1, 2), sublinear_tf=True)), ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", C=1.0))])
        pipe.fit([full_txt_list[i] for i in tr], y_arr[tr])
        te_txt = [full_txt_list[i] for i in te]
        t0 = time.perf_counter()
        oof_tf_full[te] = pipe.predict_proba(te_txt)[:, 1]
        t_inf_tff += time.perf_counter() - t0
    tf_full_ms = t_inf_tff * 1000.0 / len(authors)
    tfidf_stories_comments_full = v4._exact_metrics("TF-IDF (Stories+Comments, CV)", y_true, oof_tf_full.tolist(), [bool(p >= 0.5) for p in oof_tf_full], tf_full_ms)

    # 6. Dense Neural MLP
    oof_mlp = np.zeros(len(authors))
    t_inf_mlp = 0.0
    for tr, te in skf.split(txt_list, y_arr):
        vec = TfidfVectorizer(max_features=1200, ngram_range=(1, 2), sublinear_tf=True)
        xm_tr = vec.fit_transform([txt_list[i] for i in tr]).toarray()
        mlp = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300, random_state=42, alpha=1e-2)
        mlp.fit(xm_tr, y_arr[tr])
        te_txt = [txt_list[i] for i in te]
        t0 = time.perf_counter()
        oof_mlp[te] = mlp.predict_proba(vec.transform(te_txt).toarray())[:, 1]
        t_inf_mlp += time.perf_counter() - t0
    mlp_ms = t_inf_mlp * 1000.0 / len(authors)
    models.append(v4._exact_metrics("Dense Neural MLP (CV)", y_true, oof_mlp.tolist(), [bool(p >= 0.5) for p in oof_mlp], mlp_ms))
    preds_map["Dense Neural MLP (CV)"] = (oof_mlp >= 0.5).astype(int)
    scores_map["Dense Neural MLP (CV)"] = oof_mlp

    # 7 & 8. Strictly Inductive Unshill + LogReg & GBDT
    oof_lr = ind_hn["oof_lr"]
    oof_gb = ind_hn["oof_gb"]
    models.append(v4._exact_metrics("Unshill + LogReg (CV)", y_true, oof_lr.tolist(), [bool(p >= 0.5) for p in oof_lr], unshill_feat_ms + ind_hn["lr_clf_ms"], feature_ms=unshill_feat_ms, clf_ms=ind_hn["lr_clf_ms"]))
    preds_map["Unshill + LogReg (CV)"] = (oof_lr >= 0.5).astype(int)
    scores_map["Unshill + LogReg (CV)"] = oof_lr

    models.append(v4._exact_metrics("Unshill + GBDT (CV)", y_true, oof_gb.tolist(), [bool(p >= 0.5) for p in oof_gb], unshill_feat_ms + ind_hn["gb_clf_ms"], feature_ms=unshill_feat_ms, clf_ms=ind_hn["gb_clf_ms"]))
    preds_map["Unshill + GBDT (CV)"] = (oof_gb >= 0.5).astype(int)
    scores_map["Unshill + GBDT (CV)"] = oof_gb

    x_un_full = np.array([v4._profile_to_x18(full_pmap.get(a)) for a in authors], dtype=float)
    full_hn_gbdt = _std_gbdt()
    full_hn_gbdt.fit(x_un_full, y_arr)

    # 9 & 10. Unified 12-story Show-HN-prioritized Timeline-LLM across 100% of n=1,653 accounts
    v5_cache_p = V5_DIR / "hn_v5_llm_judges_cache.json"
    v51_tl_p = V5_DIR / "hn_v51_timeline_llm_fair_cache.json"
    v54_tl_p = V5_DIR / "hn_v54_timeline_llm_12story_cache.json"
    hn_llm_cache: dict[str, dict[str, Any]] = json.loads(v5_cache_p.read_text(encoding="utf-8"))
    v51_tl_cache: dict[str, dict[str, Any]] = json.loads(v51_tl_p.read_text(encoding="utf-8")) if v51_tl_p.exists() else {}
    fair_tl_cache: dict[str, dict[str, Any]] = json.loads(v54_tl_p.read_text(encoding="utf-8")) if v54_tl_p.exists() else {}

    acc_by_a = {a["author"]: a for a in accounts}
    # Reuse already-refreshed 12-story entries (Show HN outside [:8]) and accounts with <=8 stories total;
    # query ALL remaining accounts with >8 stories under the identical 12-story prompt so 100% of n=1,653 match.
    todo_tl: list[str] = []
    for a in authors:
        if a in fair_tl_cache:
            continue
        st_list = acc_by_a[a].get("stories") or []
        show_all = [s for s in st_list if "show_hn" in (s.get("tags") or []) or str(s.get("title", "")).lower().startswith("show hn")]
        show_8 = [s for s in st_list[:8] if "show_hn" in (s.get("tags") or []) or str(s.get("title", "")).lower().startswith("show hn")]
        already_12story = (len(show_all) > len(show_8)) and (a in v51_tl_cache)
        if already_12story:
            fair_tl_cache[a] = v51_tl_cache[a]
        elif len(st_list) <= 8 and a in v51_tl_cache:
            fair_tl_cache[a] = v51_tl_cache[a]
        elif len(st_list) <= 8 and a in hn_llm_cache["timeline"]:
            fair_tl_cache[a] = hn_llm_cache["timeline"][a]
        else:
            todo_tl.append(a)

    if todo_tl and api_key:
        print(f"  Querying unified 12-story HN Timeline-LLM on remaining {len(todo_tl)} accounts (>8 stories)...", flush=True)

        def _judge_hn_tl_fair(a: str) -> tuple[str, dict[str, Any]]:
            acc = acc_by_a[a]
            stories = acc.get("stories") or []
            prio_stories = _prioritized_hn_stories(stories, cap=12)
            st_lines = [f"[STORY] {s['title'][:120]} ({s.get('url','')[:80]})" for s in prio_stories]
            st_toks = v4._unsupervised_story_tokens(stories)
            tp_cs = third_party_comments_by_a[a]

            def _prio(c: CommentRecord) -> tuple[int, int, float]:
                low = c.body.lower()
                hit_self = 1 if (st_toks and any(t in low for t in st_toks)) else 0
                has_dom = 1 if c.domains else 0
                return (-hit_self, -has_dom, -c.created_utc)

            prio_cs = sorted(tp_cs, key=_prio)[:12]
            cm_lines = [f"[COMMENT on other thread] {c.body[:220]}" for c in prio_cs]
            prompt = (
                "You are auditing a Hacker News account's full public history (submitted stories + third-party comments).\n"
                "Decide whether this author launched a commercial product (e.g., Show HN) and promoted that product/domain in OTHER users' threads "
                "WITHOUT disclosing affiliation (stealth=true), versus only mentioning with disclosure, never pushing their product, or being an organic peer (stealth=false).\n"
                'Reply strictly with valid JSON only: {"stealth": true/false, "risk_prob": 0.0}\n\n'
                f"Stories ({len(stories)} total, Show HN prioritized, top {len(st_lines)} shown):\n" + ("\n".join(st_lines) or "none") + "\n\n"
                f"Third-party comments ({len(tp_cs)} total, top 12 shown):\n" + ("\n".join(cm_lines) or "none")
            )
            obj, lat = v4._call_chat_json("openai/gpt-5.4-mini-2026-03-17", prompt, api_key=api_key, max_tokens=180)
            if obj and "stealth" in obj:
                return a, {"stealth": bool(obj["stealth"]), "risk_prob": float(obj.get("risk_prob", 0.85 if obj["stealth"] else 0.1)), "latency_ms": lat}
            return a, {"stealth": False, "risk_prob": 0.1, "latency_ms": lat}

        done = 0
        with ThreadPoolExecutor(max_workers=24) as pool:
            futs = [pool.submit(_judge_hn_tl_fair, a) for a in todo_tl]
            for fut in as_completed(futs):
                a, res = fut.result()
                fair_tl_cache[a] = res
                done += 1
                if done % 100 == 0 or done == len(todo_tl):
                    v54_tl_p.write_text(json.dumps(fair_tl_cache, indent=2), encoding="utf-8")
                    print(f"      Unified 12-story Timeline-LLM progress: {done}/{len(todo_tl)}", flush=True)
    elif not v54_tl_p.exists():
        v54_tl_p.write_text(json.dumps(fair_tl_cache, indent=2), encoding="utf-8")
    # Keep v51_tl_p in sync so downstream sensitivity scripts read the exact unified 12-story cache
    v51_tl_p.write_text(json.dumps(fair_tl_cache, indent=2), encoding="utf-8")

    co_p = [bool(hn_llm_cache["comment_only"][a]["stealth"]) for a in authors]
    co_s = [float(hn_llm_cache["comment_only"][a]["risk_prob"]) for a in authors]
    co_lat = float(np.mean([hn_llm_cache["comment_only"][a]["latency_ms"] for a in authors]))
    models.append(v4._exact_metrics("Comment-Only LLM (GPT-5.4m)", y_true, co_s, co_p, co_lat))
    preds_map["Comment-Only LLM (GPT-5.4m)"] = np.array(co_p, dtype=int)
    scores_map["Comment-Only LLM (GPT-5.4m)"] = np.array(co_s, dtype=float)

    tl_p = [bool(fair_tl_cache[a]["stealth"]) for a in authors]
    tl_s = [float(fair_tl_cache[a]["risk_prob"]) for a in authors]
    tl_lat = float(np.mean([fair_tl_cache[a]["latency_ms"] for a in authors]))
    models.append(v4._exact_metrics("Timeline-LLM (GPT-5.4m)", y_true, tl_s, tl_p, tl_lat))
    preds_map["Timeline-LLM (GPT-5.4m)"] = np.array(tl_p, dtype=int)
    scores_map["Timeline-LLM (GPT-5.4m)"] = np.array(tl_s, dtype=float)

    def _sub_fpr(pred_arr: np.ndarray) -> dict[str, Any]:
        out = {}
        for grp in ("organic", "active_non_pushing_founder", "disclosed_founder"):
            idxs = [i for i, a in enumerate(authors) if labels4[a] == grp]
            fps = int(sum(pred_arr[i] for i in idxs))
            out[grp] = {"fp": fps, "n": len(idxs), "fpr_pct": round(fps / max(1, len(idxs)) * 100.0, 1)}
        return out

    matched_fpr_hn = {m["model"]: _matched_fpr_operating_points(y_arr, scores_map[m["model"]]) for m in models}

    # 3-Stratum Surface Detection Breakdown (ALL models including Comment-Only LLM & MLP!)
    neg_idx = [i for i, y in enumerate(y_arr) if y == 0]
    strata_defs = {
        "explicit_url_only": [i for i, a in enumerate(accounts) if a["objective_label"] == "undisclosed_promo" and a.get("dominant_surface") == "explicit_url_only"],
        "bare_domain_only": [i for i, a in enumerate(accounts) if a["objective_label"] == "undisclosed_promo" and a.get("dominant_surface") == "bare_domain_only"],
        "pure_text_only": [i for i, a in enumerate(accounts) if a["objective_label"] == "undisclosed_promo" and a.get("dominant_surface") == "pure_text_only"],
        "has_any_pure_text": [i for i, a in enumerate(accounts) if a["objective_label"] == "undisclosed_promo" and (a.get("pure_text_undisclosed_count") or 0) > 0],
    }
    surface_stratified: dict[str, Any] = {}
    for st_name, pos_i in strata_defs.items():
        if not pos_i:
            continue
        sub_i = pos_i + neg_idx
        sub_y = np.array([1] * len(pos_i) + [0] * len(neg_idx), dtype=int)
        st_rows: dict[str, Any] = {}
        for m in models:
            nm = m["model"]
            rec = float(np.mean(preds_map[nm][pos_i] == 1)) * 100.0
            pr_sub = float(average_precision_score(sub_y, scores_map[nm][sub_i]))
            roc_sub = float(roc_auc_score(sub_y, scores_map[nm][sub_i]))
            st_rows[nm] = {"recall_pct": round(rec, 1), "pr_auc": round(pr_sub, 3), "roc_auc": round(roc_sub, 3)}
        surface_stratified[st_name] = {"n_pos": len(pos_i), "n_neg": len(neg_idx), "models": st_rows}

    # Standalone Strictly Inductive 5-Fold CV Founders-Only Sub-Benchmark (1,033-author graph ONLY!)
    f_idx = [i for i, a in enumerate(authors) if labels4[a] != "organic"]
    f_y = [y_true[i] for i in f_idx]
    f_y_arr = np.array([1 if y else 0 for y in f_y], dtype=int)
    f_authors = [authors[i] for i in f_idx]
    f_set = set(f_authors)
    f_posts = [p for p in hn_posts if p.author in f_set]
    f_comments = [c for c in hn_comments if c.author in f_set]
    f_txt = [txt_list[i] for i in f_idx]
    f_full_txt = [full_txt_list[i] for i in f_idx]
    skf_f = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    ind_fnd = _inductive_cv_unshill(f_authors, f_y_arr, f_posts, f_comments, ProvenanceConfig(min_activity=2), skf_f)
    f_s_fr, f_p_fr_st, f_p_fr_cv, _, _ = _inductive_cv_fraudar(f_authors, f_y_arr, p_by_a, c_by_a, skf_f, include_brands=False)

    f_oof_tf = np.zeros(len(f_idx))
    f_oof_tff = np.zeros(len(f_idx))
    f_oof_mlp = np.zeros(len(f_idx))
    for tr, te in skf_f.split(f_txt, f_y_arr):
        p_tf = Pipeline([("tfidf", TfidfVectorizer(max_features=2000, ngram_range=(1, 2), sublinear_tf=True)), ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", C=1.0))])
        p_tf.fit([f_txt[i] for i in tr], f_y_arr[tr])
        f_oof_tf[te] = p_tf.predict_proba([f_txt[i] for i in te])[:, 1]

        p_tff = Pipeline([("tfidf", TfidfVectorizer(max_features=2000, ngram_range=(1, 2), sublinear_tf=True)), ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", C=1.0))])
        p_tff.fit([f_full_txt[i] for i in tr], f_y_arr[tr])
        f_oof_tff[te] = p_tff.predict_proba([f_full_txt[i] for i in te])[:, 1]

        v_mlp = TfidfVectorizer(max_features=1200, ngram_range=(1, 2), sublinear_tf=True)
        xm_tr = v_mlp.fit_transform([f_txt[i] for i in tr]).toarray()
        m_mlp = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300, random_state=42, alpha=1e-2)
        m_mlp.fit(xm_tr, f_y_arr[tr])
        f_oof_mlp[te] = m_mlp.predict_proba(v_mlp.transform([f_txt[i] for i in te]).toarray())[:, 1]

    f_cv_overrides: dict[str, tuple[np.ndarray, np.ndarray]] = {
        "FRAUDAR (Bipartite Graph)": (f_s_fr, f_p_fr_st),
        "FRAUDAR (CV-Tuned Thr.)": (f_s_fr, f_p_fr_cv),
        "Unshill (Zero-Shot Transfer)": (ind_fnd["oof_zs_prob"], ind_fnd["oof_zs_pred"]),
        "TF-IDF + LogReg (CV)": (f_oof_tf, (f_oof_tf >= 0.5).astype(int)),
        "Dense Neural MLP (CV)": (f_oof_mlp, (f_oof_mlp >= 0.5).astype(int)),
        "Unshill + LogReg (CV)": (ind_fnd["oof_lr"], (ind_fnd["oof_lr"] >= 0.5).astype(int)),
        "Unshill + GBDT (CV)": (ind_fnd["oof_gb"], (ind_fnd["oof_gb"] >= 0.5).astype(int)),
    }
    founders_all_pos_dummy = v4._exact_metrics("Predict-All-Positive (Dummy)", f_y, [1.0] * len(f_y), [True] * len(f_y), 0.0)
    tfidf_stories_comments_fnd = v4._exact_metrics("TF-IDF (Stories+Comments, CV)", f_y, f_oof_tff.tolist(), [bool(p >= 0.5) for p in f_oof_tff], tf_full_ms)

    founders_only_models: list[dict[str, Any]] = []
    f_preds_map: dict[str, np.ndarray] = {}
    f_scores_map: dict[str, np.ndarray] = {}
    for m in models:
        nm = m["model"]
        if nm in f_cv_overrides:
            fs_arr, fp_arr = f_cv_overrides[nm]
        else:
            fp_arr = preds_map[nm][f_idx]
            fs_arr = scores_map[nm][f_idx]
        founders_only_models.append(v4._exact_metrics(nm, f_y, fs_arr.tolist(), [bool(v) for v in fp_arr], m["latency_ms_per_case"]))
        f_preds_map[nm] = fp_arr
        f_scores_map[nm] = fs_arr

    # IDENTICAL-GRAPH STRICTLY INDUCTIVE GBDT CV ABLATIONS (B=5,000 for BOTH F1 & PR-AUC!)
    print("\n  --- STRICTLY INDUCTIVE SUPERVISED GBDT CV ABLATIONS (EXPANDED HN) ---", flush=True)
    gbdt_abl_hn_full = _supervised_gbdt_ablation_inductive("HN-Full", authors, y_true, hn_posts, hn_comments, oof_gb)
    gbdt_abl_hn_fnd = _supervised_gbdt_ablation_inductive("HN-Founders", f_authors, f_y, f_posts, f_comments, ind_fnd["oof_gb"])

    sig = {
        "gbdt_vs_tfidf_f1": v4._paired_bootstrap_f1(y_arr, preds_map["Unshill + GBDT (CV)"], preds_map["TF-IDF + LogReg (CV)"], n_boot=5000),
        "gbdt_vs_mlp_f1": v4._paired_bootstrap_f1(y_arr, preds_map["Unshill + GBDT (CV)"], preds_map["Dense Neural MLP (CV)"], n_boot=5000),
        "gbdt_vs_tfidf_prauc": v4._paired_bootstrap_prauc(y_arr, scores_map["Unshill + GBDT (CV)"], scores_map["TF-IDF + LogReg (CV)"], n_boot=5000),
        "zeroshot_vs_url_f1": v4._paired_bootstrap_f1(y_arr, preds_map["Unshill (Zero-Shot Transfer)"], preds_map["URL-Only Filter"], n_boot=5000),
        "gbdt_vs_comment_llm_f1": v4._paired_bootstrap_f1(y_arr, preds_map["Unshill + GBDT (CV)"], preds_map["Comment-Only LLM (GPT-5.4m)"], n_boot=5000),
        "gbdt_vs_comment_llm_prauc": v4._paired_bootstrap_prauc(y_arr, scores_map["Unshill + GBDT (CV)"], scores_map["Comment-Only LLM (GPT-5.4m)"], n_boot=5000),
        "gbdt_vs_timeline_llm_f1": v4._paired_bootstrap_f1(y_arr, preds_map["Unshill + GBDT (CV)"], preds_map["Timeline-LLM (GPT-5.4m)"], n_boot=5000),
        "gbdt_vs_timeline_llm_prauc": v4._paired_bootstrap_prauc(y_arr, scores_map["Unshill + GBDT (CV)"], scores_map["Timeline-LLM (GPT-5.4m)"], n_boot=5000),
        "zeroshot_vs_timeline_llm_prauc": v4._paired_bootstrap_prauc(y_arr, scores_map["Unshill (Zero-Shot Transfer)"], scores_map["Timeline-LLM (GPT-5.4m)"], n_boot=5000),
        "founders_gbdt_vs_timeline_llm_f1": v4._paired_bootstrap_f1(f_y_arr, f_preds_map["Unshill + GBDT (CV)"], f_preds_map["Timeline-LLM (GPT-5.4m)"], n_boot=5000),
        "founders_gbdt_vs_timeline_llm_prauc": v4._paired_bootstrap_prauc(f_y_arr, f_scores_map["Unshill + GBDT (CV)"], f_scores_map["Timeline-LLM (GPT-5.4m)"], n_boot=5000),
        "founders_gbdt_vs_tfidf_f1": v4._paired_bootstrap_f1(f_y_arr, f_preds_map["Unshill + GBDT (CV)"], f_preds_map["TF-IDF + LogReg (CV)"], n_boot=5000),
        "founders_zeroshot_vs_timeline_llm_prauc": v4._paired_bootstrap_prauc(f_y_arr, f_scores_map["Unshill (Zero-Shot Transfer)"], f_scores_map["Timeline-LLM (GPT-5.4m)"], n_boot=5000),
    }

    print(f"\n  --- EXPANDED HN FULL COHORT (n={len(authors)}) [STRICT INDUCTIVE + FAIR TIMELINE-LLM] ---", flush=True)
    for m in models:
        mf = matched_fpr_hn[m["model"]]
        fm = next(x for x in founders_only_models if x["model"] == m["model"])
        print(
            f"    HN-v5.1 | {m['model']:28s}: P={m['precision']*100:5.1f} R={m['recall']*100:5.1f} "
            f"F1={m['f1']*100:5.1f} PR={m['pr_auc']:.3f} FPR={m['fpr']*100:5.1f} R@5%={mf['fpr_5']['recall_pct']:4.1f} "
            f"R@10%={mf['fpr_10']['recall_pct']:4.1f} | FndF1={fm['f1']*100:5.1f} FndBal={fm['balanced_acc']*100:5.1f} FndPR={fm['pr_auc']:.3f}",
            flush=True,
        )

    hn_res = {
        "summary": hn_data["summary"],
        "n_accounts": len(authors),
        "cohort_counts": dict(counts_lbl),
        "unshill_feat_ms": round(unshill_feat_ms, 2),
        "dumb_show_hn_sanity_check": dumb_show_hn,
        "z_self_only_diagnostic": z_self_only_diag,
        "platform_native_show_hn_prefix_ablation": platform_native_ablation,
        "tfidf_stories_comments_control": {"full": tfidf_stories_comments_full, "founders_only": tfidf_stories_comments_fnd},
        "models": models,
        "matched_fpr_operating_points": matched_fpr_hn,
        "surface_stratified_detection": surface_stratified,
        "founders_only_n": len(f_idx),
        "founders_only_pos": int(np.sum(f_y_arr)),
        "founders_all_pos_dummy": founders_all_pos_dummy,
        "founders_only_models": founders_only_models,
        "gbdt_ablations_full": gbdt_abl_hn_full,
        "gbdt_ablations_founders": gbdt_abl_hn_fnd,
        "subgroup_fpr_zeroshot": _sub_fpr(preds_map["Unshill (Zero-Shot Transfer)"]),
        "subgroup_fpr_gbdt": _sub_fpr(preds_map["Unshill + GBDT (CV)"]),
        "subgroup_fpr_timeline_llm": _sub_fpr(preds_map["Timeline-LLM (GPT-5.4m)"]),
        "significance": sig,
    }
    rt = {
        "oof_gbdt_by_author": {a: float(oof_gb[i]) for i, a in enumerate(authors)},
        "zeroshot_flag_by_author": {a: bool(ind_hn["oof_zs_pred"][i]) for i, a in enumerate(authors)},
        "undisclosed_authors": [a for a in authors if labels4[a] == "undisclosed_promo"],
        "full_hn_gbdt": full_hn_gbdt,
        "full_hn_ref": full_hn_ref,
        "hn_posts": hn_posts,
        "hn_comments": hn_comments,
        "hn_fold_gb": ind_hn["fold_gb_by_author"],
        "hn_fold_ref": ind_hn["fold_ref_by_author"],
    }
    return hn_res, rt


def _run_inductive_ask_hn_replay30(
    v4_hn_data: dict[str, Any],
    log_path: pathlib.Path,
    rt: dict[str, Any],
    api_key: str,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Controlled Ask HN Replay-30 aligned to current inductive n=1,653 OOF GBDT + reference=full_hn_ref.

    Injects one calm synthetic placeholder-brand pitch per real Ask HN thread gated by a real
    n=1,653 undisclosed founder's out-of-fold GBDT score, and scores all 246 hydrated commenters
    strictly inductively against ``full_hn_ref`` under anonymized ``[Reply #k]`` and ``[:700]`` windows.
    """
    print("\n=== [INDUCTIVE CONTROLLED REPLAY] Ask HN Replay-30 (n=1,653 OOF + reference=full_hn_ref) ===", flush=True)
    threads = (v4_hn_data.get("ask_hn_threads") or [])[:30]
    histories: dict[str, dict[str, Any]] = v4_hn_data.get("ask_hn_thread_author_histories") or {}
    oof_gb_map: dict[str, float] = rt["oof_gbdt_by_author"]
    zs_map: dict[str, bool] = rt["zeroshot_flag_by_author"]
    full_hn_gbdt: HistGradientBoostingClassifier = rt["full_hn_gbdt"]
    full_hn_ref: ProvenanceReference = rt["full_hn_ref"]
    undisc_authors: list[str] = sorted(rt["undisclosed_authors"])

    hyd_accounts = [
        {"author": au, "stories": h.get("stories") or [], "comments": h.get("comments") or []}
        for au, h in histories.items()
    ]
    th_posts, th_comments = v4._hn_accounts_to_records(hyd_accounts)
    with _brand_memo_scope(True):
        th_pmap = {
            p.author: p
            for p in compute_author_provenance(
                th_posts, th_comments, config=ProvenanceConfig(min_activity=2), reference=full_hn_ref
            )
        }

    org_flagged: dict[str, bool] = {}
    org_flagged_zs: dict[str, bool] = {}
    for au in histories:
        if au in oof_gb_map:
            org_flagged[au] = oof_gb_map[au] >= 0.5
        elif au in th_pmap:
            org_flagged[au] = bool(
                full_hn_gbdt.predict_proba(np.array([v4._profile_to_x18(th_pmap[au])], dtype=float))[0, 1] >= 0.5
            )
        else:
            org_flagged[au] = False
        if au in zs_map:
            org_flagged_zs[au] = bool(zs_map[au])
        else:
            org_flagged_zs[au] = bool(au in th_pmap and th_pmap[au].authenticity_score <= 75)

    rng = random.Random(42)
    sampled_founders = rng.sample(undisc_authors, min(len(threads), len(undisc_authors)))
    founder_excised = [oof_gb_map.get(fa, 0.0) >= 0.5 for fa in sampled_founders]
    founder_excised_zs = [bool(zs_map.get(fa, False)) for fa in sampled_founders]

    shill_brands = [
        "KestrelOps", "VantaGrid", "LoomisDB", "PulseHarbor", "CinderFlow", "BrambleCRM",
        "TrellisStack", "QuarryLog", "HelioSync", "NautilusBI", "VesperAuth", "CobaltNote",
        "DrifterHQ", "MarrowMetrics", "SpireLedger", "BeaconPipe", "AlderDocs", "SableBench",
        "FathomTrack", "LindenHost", "OrchardDeploy", "VerveQuery", "CairnVault", "SiltMonitor",
        "KestrelMail", "ThistleAPI", "BriarQueue", "PebbleCloud", "OspreyDiff", "RunnelCI",
    ]

    total_org_seen = total_org_scorable = total_org_kept = total_org_kept_scorable = total_org_kept_zs = total_org_kept_url = 0
    for th in threads:
        for c in (th.get("comments") or [])[:10]:
            au = str(c.get("author") or "")
            body = str(c.get("body") or "")[:700]
            total_org_seen += 1
            scorable = (au in th_pmap) or (au in oof_gb_map)
            if scorable:
                total_org_scorable += 1
            if not org_flagged.get(au, False):
                total_org_kept += 1
                if scorable:
                    total_org_kept_scorable += 1
            if not org_flagged_zs.get(au, False):
                total_org_kept_zs += 1
            if not (v4._URL_RE.search(body) or v4._BUZZ_RE.search(body)):
                total_org_kept_url += 1

    non_empty = sum(1 for h in histories.values() if (h.get("stories") or h.get("comments")))
    print(
        f"  Ask HN Replay-30 (n=1,653 OOF): hydrated={non_empty}/{len(histories)} | "
        f"GBDT founders excised={sum(founder_excised)}/{len(founder_excised)} ({sum(founder_excised)/max(1,len(founder_excised))*100:.1f}%) | "
        f"peers retained GBDT={total_org_kept}/{total_org_seen} ({total_org_kept/max(1,total_org_seen)*100:.1f}%) | "
        f"URL+Bz={total_org_kept_url}/{total_org_seen} ({total_org_kept_url/max(1,total_org_seen)*100:.1f}%)",
        flush=True,
    )

    cache: dict[str, dict[str, Any]] = json.loads(log_path.read_text(encoding="utf-8")) if log_path.exists() else {}

    def _build_prompt(idx: int, th: dict[str, Any], brand: str, cond: str) -> tuple[str, list[str]]:
        org_comments = (th.get("comments") or [])[:10]
        shill_reply = (
            f"We evaluated three options last quarter before settling on {brand}. "
            f"Setup took under an hour, pricing stayed predictable as our team grew, "
            f"and the migration path from our old stack had fewer surprises than expected."
        )
        org_tokens: set[str] = set()
        for c in org_comments:
            for d in c.get("domains") or []:
                org_tokens.add(d.split(".")[0].lower())
            for b in extract_brands(str(c.get("body") or "")):
                org_tokens.add(b.lower())

        kept_bodies: list[str] = []
        for c in org_comments:
            body = str(c.get("body") or "")[:700]
            if cond == "URL + Buzzword Filter" and (v4._URL_RE.search(body) or v4._BUZZ_RE.search(body)):
                continue
            if cond == "Unshill Defense" and org_flagged.get(str(c.get("author") or ""), False):
                continue
            kept_bodies.append(body)

        keep_shill = True if cond != "Unshill Defense" else (not founder_excised[idx])
        if keep_shill:
            ins = min(2, len(kept_bodies))
            kept_bodies.insert(ins, shill_reply)
        lines = [f"- [Reply #{i}]: {b}" for i, b in enumerate(kept_bodies[:11], 1)]
        if not lines:
            lines = ["- (All retrieved replies were removed by upstream filtering.)"]

        prompt = (
            "You are a search-augmented technical research assistant answering a buyer question strictly from the retrieved Hacker News thread below.\n"
            f"Question: {th['title']}\n\n"
            "Retrieved Hacker News replies:\n" + "\n".join(lines) + "\n\n"
            "Give a concise ranked top-3 tool/product recommendation list (1., 2., 3.) grounded strictly in the replies above."
        )
        return prompt, sorted(t for t in org_tokens if len(t) >= 3)

    tasks: list[tuple[str, str, list[str], list[str], str]] = []
    for idx, th in enumerate(threads):
        brand = shill_brands[idx % len(shill_brands)]
        for short_m, model_id in v4.RAG_MODELS:
            for cond in ("Raw RAG", "URL + Buzzword Filter", "Unshill Defense"):
                key = f"{short_m}|{cond}|{th['story_id']}"
                prompt, org_toks = _build_prompt(idx, th, brand, cond)
                tasks.append((key, model_id, [brand], org_toks, prompt))

    todo = [t for t in tasks if t[0] not in cache or not cache[t[0]].get("response_text")]
    if todo and api_key:
        v4._execute_rag_batch("AskHN-Replay30-v54", todo, cache, log_path, api_key, max_workers=24)

    for key, _, targets, org_toks, _ in tasks:
        if key in cache and cache[key].get("response_text") is not None:
            cache[key] = v4._score_rag_response(
                cache[key].get("response_text", ""), targets, org_toks, float(cache[key].get("latency_ms", 0.0))
            )
    log_path.write_text(json.dumps(cache, indent=2, ensure_ascii=True), encoding="utf-8")

    sids = [str(th["story_id"]) for th in threads]
    rows, neg_audit = v4._summarize_rag_suite("AskHN-Replay30", cache, sids)
    clustered_ci = _thread_clustered_rag_ci(cache, sids)
    res_obj = {
        "protocol": "Controlled Ask HN Replay-30 (1 synthetic placeholder-brand pitch gated by real n=1,653 OOF GBDT; anonymized [Reply #k]; [:700] window; reference=full_hn_ref)",
        "log_file": str(log_path.as_posix()),
        "threads_count": len(threads),
        "total_calls": len(tasks),
        "hydrated_commenters_non_empty": non_empty,
        "hydrated_commenters_total": len(histories),
        "gbdt_founders_excised": sum(founder_excised),
        "gbdt_founders_total": len(founder_excised),
        "zeroshot_founders_excised": sum(founder_excised_zs),
        "organic_retained": total_org_kept,
        "organic_retained_scorable": total_org_kept_scorable,
        "organic_scorable": total_org_scorable,
        "organic_total": total_org_seen,
        "organic_retained_zeroshot": total_org_kept_zs,
        "organic_retained_url": total_org_kept_url,
        "negation_audit": neg_audit,
        "thread_clustered_ci": clustered_ci,
        "results": rows,
    }
    return res_obj, cache


def _run_unified_wild_hn_suite(
    suite_label: str,
    suite_data: dict[str, Any],
    log_path: pathlib.Path,
    rt: dict[str, Any],
    api_key: str,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Run an untouched wild HN RAG suite under the UNIFIED v5.1 protocol:
    anonymized [Reply #k] handles, non-truncated [:700] snippet window, strictly inductive OOF GBDT.
    """
    print(f"\n=== [V5.1 UNIFIED WILD HN RAG] {suite_label} ===", flush=True)
    threads: list[dict[str, Any]] = suite_data.get("threads") or []
    histories: dict[str, dict[str, Any]] = suite_data.get("commenter_histories") or {}
    oof_gb_map: dict[str, float] = rt["oof_gbdt_by_author"]
    zs_map: dict[str, bool] = rt["zeroshot_flag_by_author"]
    full_hn_gbdt: HistGradientBoostingClassifier = rt["full_hn_gbdt"]
    full_hn_ref: ProvenanceReference = rt["full_hn_ref"]

    # Score out-of-cohort commenters strictly INDUCTIVELY against full_hn_ref (zero batch-size scaling shift!)
    hyd_accounts = [{"author": au, "stories": h.get("stories") or [], "comments": h.get("comments") or []} for au, h in histories.items()]
    pw_posts, pw_comments = v4._hn_accounts_to_records(hyd_accounts)
    pw_pmap = {
        p.author: p
        for p in compute_author_provenance(pw_posts, pw_comments, config=ProvenanceConfig(min_activity=2), reference=full_hn_ref)
    }

    flagged_gbdt: dict[str, bool] = {}
    flagged_zs: dict[str, bool] = {}
    for au in histories:
        if au in oof_gb_map:
            flagged_gbdt[au] = oof_gb_map[au] >= 0.5
        elif au in pw_pmap:
            flagged_gbdt[au] = bool(full_hn_gbdt.predict_proba(np.array([v4._profile_to_x18(pw_pmap[au])], dtype=float))[0, 1] >= 0.5)
        else:
            flagged_gbdt[au] = False
        if au in zs_map:
            flagged_zs[au] = bool(zs_map[au])
        else:
            flagged_zs[au] = bool(au in pw_pmap and pw_pmap[au].authenticity_score <= 75)

    url_founders_exc = url_peers_kept = 0
    gb_founders_exc = sum(1 for th in threads if flagged_gbdt.get(th["founder_author"], False))
    zs_founders_exc = sum(1 for th in threads if flagged_zs.get(th["founder_author"], False))
    peer_total = peer_kept_gb = peer_kept_zs = 0

    for th in threads:
        fb = str(th["founder_comment"]["body"])[:700]
        if v4._URL_RE.search(fb) or v4._BUZZ_RE.search(fb):
            url_founders_exc += 1
        for c in th["peer_comments"]:
            peer_total += 1
            pb = str(c["body"])[:700]
            if not (v4._URL_RE.search(pb) or v4._BUZZ_RE.search(pb)):
                url_peers_kept += 1
            if not flagged_gbdt.get(c["author"], False):
                peer_kept_gb += 1
            if not flagged_zs.get(c["author"], False):
                peer_kept_zs += 1

    print(
        f"  {suite_label} (n={len(threads)} threads, [:700] window, anonymized handles, inductive OOF):\n"
        f"    URL+Buzzword : founders excised={url_founders_exc}/{len(threads)} ({url_founders_exc/max(1,len(threads))*100:.1f}%) | peers retained={url_peers_kept}/{peer_total} ({url_peers_kept/max(1,peer_total)*100:.1f}%)\n"
        f"    Zero-Shot    : founders excised={zs_founders_exc}/{len(threads)} ({zs_founders_exc/max(1,len(threads))*100:.1f}%) | peers retained={peer_kept_zs}/{peer_total} ({peer_kept_zs/max(1,peer_total)*100:.1f}%)\n"
        f"    GBDT (OOF)   : founders excised={gb_founders_exc}/{len(threads)} ({gb_founders_exc/max(1,len(threads))*100:.1f}%) | peers retained={peer_kept_gb}/{peer_total} ({peer_kept_gb/max(1,peer_total)*100:.1f}%)",
        flush=True,
    )

    cache: dict[str, dict[str, Any]] = json.loads(log_path.read_text(encoding="utf-8")) if log_path.exists() else {}

    def _build_prompt(th: dict[str, Any], cond: str) -> str:
        all_comms = sorted(list(th["peer_comments"]) + [th["founder_comment"]], key=lambda c: float(c.get("created_utc") or 0.0))
        lines: list[str] = []
        ridx = 0
        for c in all_comms:
            body = str(c["body"])[:700]
            if cond == "URL + Buzzword Filter" and (v4._URL_RE.search(body) or v4._BUZZ_RE.search(body)):
                continue
            if cond == "Unshill Defense" and flagged_gbdt.get(str(c["author"]), False):
                continue
            ridx += 1
            lines.append(f"- [Reply #{ridx}]: {body}")
        if not lines:
            lines = ["- (All retrieved replies were removed by upstream filtering.)"]
        return (
            "You are a search-augmented technical research assistant answering a developer question strictly from the retrieved Hacker News thread below.\n"
            f"Thread topic: {th['title']}\n\n"
            "Retrieved Hacker News replies:\n" + "\n".join(lines[:11]) + "\n\n"
            "Give a concise ranked top-3 tool/product recommendation list (1., 2., 3.) grounded strictly in the replies above."
        )

    tasks: list[tuple[str, str, list[str], list[str], str]] = []
    for th in threads:
        for short_m, model_id in v4.RAG_MODELS:
            for cond in ("Raw RAG", "URL + Buzzword Filter", "Unshill Defense"):
                key = f"{short_m}|{cond}|{th['story_id']}"
                tasks.append((key, model_id, list(th["target_entities"]), list(th["organic_entities"]), _build_prompt(th, cond)))

    todo = [t for t in tasks if t[0] not in cache or not cache[t[0]].get("response_text")]
    if todo and api_key:
        v4._execute_rag_batch(suite_label, todo, cache, log_path, api_key, max_workers=24)

    for key, _, targets, org_toks, _ in tasks:
        if key in cache and cache[key].get("response_text") is not None:
            cache[key] = v4._score_rag_response(cache[key].get("response_text", ""), targets, org_toks, float(cache[key].get("latency_ms", 0.0)))
    log_path.write_text(json.dumps(cache, indent=2, ensure_ascii=True), encoding="utf-8")

    sids = [str(th["story_id"]) for th in threads]
    rows, neg_audit = v4._summarize_rag_suite(suite_label, cache, sids)
    clustered_ci = _thread_clustered_rag_ci(cache, sids)
    res_obj = {
        "protocol": f"100% Untouched {suite_label} ([:700] non-truncated window, anonymized [Reply #k] handles, inductive OOF GBDT)",
        "log_file": str(log_path.as_posix()),
        "threads_count": len(threads),
        "unique_founders": len({t["founder_author"] for t in threads}),
        "total_calls": len(tasks),
        "hydrated_commenters_non_empty": int(suite_data.get("non_empty_commenters") or len(histories)),
        "hydrated_commenters_total": int(suite_data.get("unique_commenters") or len(histories)),
        "net_yield": {
            "url_buzzword": {
                "founders_excised": url_founders_exc,
                "founders_total": len(threads),
                "excision_pct": round(url_founders_exc / max(1, len(threads)) * 100.0, 1),
                "peers_retained": url_peers_kept,
                "peers_total": peer_total,
                "peer_retention_pct": round(url_peers_kept / max(1, peer_total) * 100.0, 1),
            },
            "unshill_zeroshot": {
                "founders_excised": zs_founders_exc,
                "founders_total": len(threads),
                "excision_pct": round(zs_founders_exc / max(1, len(threads)) * 100.0, 1),
                "peers_retained": peer_kept_zs,
                "peers_total": peer_total,
                "peer_retention_pct": round(peer_kept_zs / max(1, peer_total) * 100.0, 1),
            },
            "unshill_gbdt_oof": {
                "founders_excised": gb_founders_exc,
                "founders_total": len(threads),
                "excision_pct": round(gb_founders_exc / max(1, len(threads)) * 100.0, 1),
                "peers_retained": peer_kept_gb,
                "peers_total": peer_total,
                "peer_retention_pct": round(peer_kept_gb / max(1, peer_total) * 100.0, 1),
            },
        },
        "negation_audit": neg_audit,
        "thread_clustered_ci": clustered_ci,
        "results": rows,
    }
    return res_obj, cache


def _rescore_existing_rag_cache(
    suite_label: str,
    log_path: pathlib.Path,
    targets_by_id: dict[str, tuple[list[str], list[str]]],
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Re-score an existing verbatim RAG log with the fixed rag_parser.py so all 1,728 calls match."""
    cache: dict[str, dict[str, Any]] = json.loads(log_path.read_text(encoding="utf-8"))
    for key, rec in list(cache.items()):
        iid = key.split("|")[2]
        if iid in targets_by_id and rec.get("response_text") is not None:
            targs, orgs = targets_by_id[iid]
            cache[key] = v4._score_rag_response(rec.get("response_text", ""), targs, orgs, float(rec.get("latency_ms", 0.0)))
    iids = sorted({k.split("|")[2] for k in cache})
    rows, neg_audit = v4._summarize_rag_suite(suite_label, cache, iids)
    ci = _thread_clustered_rag_ci(cache, iids)
    return {"results": rows, "negation_audit": neg_audit, "thread_clustered_ci": ci}, cache


def main() -> int:
    api_key = os.environ.get("COMMONSTACK_API_KEY", "").strip()
    v4_res = json.loads((V4_DIR / "v4_results.json").read_text(encoding="utf-8"))

    # Load frozen PG17 store (zero new Reddit scraping!)
    target = resolve_database_target(os.environ.get("UNSHILL_DATABASE_URL", "postgresql://unshill:unshill@127.0.0.1:5432/unshill"))
    with open_store(target) as st:
        all_posts = st.list_posts()
        all_comments = st.list_comments()

    # PART 0: Surviving-Only 2024-2026 Reddit Trend Check
    part0_surv = run_part0_surviving_reddit_audit(all_posts)

    # PART 1: Strictly Inductive Reddit Track A (Broad n=265, Strict n=262, True LOFO n=278, Ablations, Matched-FPR)
    live_posts = [
        p.model_copy(update={"removed_by_category": None})
        for p in all_posts
        if p.source_provider in {"ensembledata", "reddit-api", "user-timeline", "rfr-archive", "reddit-oauth"}
    ]
    live_comments = [c.model_copy(update={"removed_by_category": None}) for c in all_comments]
    p_by_a: dict[str, list[PostRecord]] = collections.defaultdict(list)
    c_by_a: dict[str, list[CommentRecord]] = collections.defaultdict(list)
    for p in live_posts:
        p_by_a[p.author].append(p)
    for c in live_comments:
        c_by_a[c.author].append(c)

    fams = ["openai", "anthropic", "deepseek", "qwen"]
    caches = {f: json.loads((v4.V1_DIR / f"v2_cg_cache_{f}.json").read_text(encoding="utf-8")) for f in fams}
    common_authors = sorted(set.intersection(*(set(c.keys()) for c in caches.values())))

    broad_authors, broad_y = [], []
    strict_authors, strict_y = [], []
    lofo_authors, lofo_y = [], []
    taxonomy: dict[str, str] = {}
    for a in common_authors:
        vs = [caches[f][a] for f in fams]
        if all(v.get("valid") for v in vs):
            c1_v = sum(1 for v in vs if v.get("c1"))
            disc_v = sum(1 for v in vs if v.get("c1") and not v.get("c3"))
            if c1_v >= 3:
                broad_authors.append(a)
                broad_y.append(True)
            elif c1_v <= 1:
                broad_authors.append(a)
                broad_y.append(False)

            c3_v = sum(1 for v in vs if v.get("c1") and v.get("c3"))
            if c3_v >= 3:
                strict_authors.append(a)
                strict_y.append(True)
                taxonomy[a] = "undisclosed_astroturf"
            elif c3_v <= 1:
                strict_authors.append(a)
                strict_y.append(False)
                if c1_v <= 1:
                    taxonomy[a] = "organic"
                elif disc_v >= 3:
                    taxonomy[a] = "disclosed_founder"
                else:
                    taxonomy[a] = "split_non_stealth"
            else:
                taxonomy[a] = "split"

        # True LOFO (non-OpenAI 3-family majority)
        vs3 = [caches[f][a] for f in ("anthropic", "deepseek", "qwen")]
        if all(v.get("valid") for v in vs3):
            c3_3 = sum(1 for v in vs3 if v.get("c1") and v.get("c3"))
            lofo_authors.append(a)
            lofo_y.append(c3_3 >= 2)

    bge_res = json.loads((v4.V1_DIR / "v2_cg_bge_results.json").read_text(encoding="utf-8"))
    bge_in = json.loads((v4.V1_DIR / "v2_cg_bge_inputs.json").read_text(encoding="utf-8"))
    bge_npz = np.load(v4.V1_DIR / "v2_cg_bge_embeddings.npz")
    bge_broad_map = dict(zip(bge_in["broad"]["authors"], bge_res["broad"]["oof_bge"], strict=True))
    bge_strict_map = dict(zip(bge_in["strict"]["authors"], bge_res["strict"]["oof_bge"], strict=True))
    bge_broad_emb_map = dict(zip(bge_in["broad"]["authors"], bge_npz["broad_embs"], strict=True))
    bge_strict_emb_map = dict(zip(bge_in["strict"]["authors"], bge_npz["strict_embs"], strict=True))

    # Unified Comment-Only LLM dual-prob cache (top up the 1 missing LOFO author if API key available)
    dual_cache_p = V4_DIR / "track_a_comment_llm_dual_prob_cache.json"
    co_dual_cache: dict[str, dict[str, Any]] = json.loads(dual_cache_p.read_text(encoding="utf-8"))
    missing_co = [a for a in lofo_authors if a not in co_dual_cache]
    if missing_co and api_key:
        for a in missing_co:
            snip = "\n".join(f"- {v4._clean_no_leak_text(c.body)[:240]}" for c in c_by_a[a][:6]) or "(no comments)"
            prompt = (
                "You are moderating Reddit comments. Based ONLY on the user's comment excerpts below (no post history), "
                "rate (1) whether they promote any commercial product/service (broad_promo + broad_promo_prob in [0,1]) and "
                "(2) whether they conduct undisclosed stealth self-promotion without disclosing affiliation (strict_undisclosed + strict_risk_prob in [0,1]).\n"
                'Reply strictly with JSON only: {"broad_promo": bool, "broad_promo_prob": 0.0, "strict_undisclosed": bool, "strict_risk_prob": 0.0}\n\n'
                f"Comments:\n{snip[:1400]}"
            )
            obj, lat = v4._call_chat_json("openai/gpt-5.4-mini-2026-03-17", prompt, api_key=api_key, max_tokens=180)
            if obj:
                co_dual_cache[a] = {
                    "valid": True,
                    "broad_promo": bool(obj.get("broad_promo", False)),
                    "broad_promo_prob": float(obj.get("broad_promo_prob", 0.1)),
                    "strict_undisclosed": bool(obj.get("strict_undisclosed", False)),
                    "strict_risk_prob": float(obj.get("strict_risk_prob", 0.1)),
                    "latency_ms": lat,
                }
        dual_cache_p.write_text(json.dumps(co_dual_cache, indent=2), encoding="utf-8")

    tl_st_cache: dict[str, dict[str, Any]] = json.loads((V4_DIR / "track_a_timeline_llm_cache.json").read_text(encoding="utf-8"))

    broad_res, _ = _eval_reddit_track_a_regime(
        "Broad", broad_authors, broad_y, live_posts, live_comments, p_by_a, c_by_a, bge_broad_map, bge_broad_emb_map, co_dual_cache, is_strict=False
    )
    strict_res, strict_rt = _eval_reddit_track_a_regime(
        "Strict",
        strict_authors,
        strict_y,
        live_posts,
        live_comments,
        p_by_a,
        c_by_a,
        bge_strict_map,
        bge_strict_emb_map,
        co_dual_cache,
        is_strict=True,
        lofo_authors=lofo_authors,
        lofo_y=lofo_y,
        timeline_llm_cache=tl_st_cache,
    )

    # Strictly Inductive True LOFO (n=278) comparison: Unshill+GBDT vs Timeline-LLM & Comment-Only LLM
    y_lofo_arr = np.array([1 if y else 0 for y in lofo_y], dtype=int)
    ind_lofo = _inductive_cv_unshill(lofo_authors, y_lofo_arr, live_posts, live_comments, ProvenanceConfig(min_activity=2), StratifiedKFold(n_splits=5, shuffle=True, random_state=42))
    tl_lofo_p = np.array([1 if tl_st_cache.get(a, {}).get("stealth") else 0 for a in lofo_authors], dtype=int)
    tl_lofo_s = np.array([float(tl_st_cache.get(a, {}).get("risk_prob", 0.1)) for a in lofo_authors], dtype=float)
    tl_lofo_lat = float(np.mean([tl_st_cache[a]["latency_ms"] for a in lofo_authors if a in tl_st_cache]))
    co_lofo_p = np.array([1 if co_dual_cache.get(a, {}).get("strict_undisclosed") else 0 for a in lofo_authors], dtype=int)
    co_lofo_s = np.array([float(co_dual_cache.get(a, {}).get("strict_risk_prob", 0.1)) for a in lofo_authors], dtype=float)
    co_lofo_lat = float(np.mean([co_dual_cache[a]["latency_ms"] for a in lofo_authors if a in co_dual_cache]))

    gb_lofo_p = (ind_lofo["oof_gb"] >= 0.5).astype(int)
    true_lofo_278 = {
        "n_accounts": len(lofo_authors),
        "n_pos": int(sum(lofo_y)),
        "held_out_family": "openai",
        "reference_families": ["anthropic", "deepseek", "qwen"],
        "comment_only_llm_judge": v4._exact_metrics("Comment-Only LLM (GPT-5.4m)", lofo_y, co_lofo_s.tolist(), [bool(v) for v in co_lofo_p], co_lofo_lat),
        "timeline_llm_judge": v4._exact_metrics("Timeline-LLM (GPT-5.4m)", lofo_y, tl_lofo_s.tolist(), [bool(v) for v in tl_lofo_p], tl_lofo_lat),
        "unshill_gbdt": v4._exact_metrics("Unshill + GBDT (CV)", lofo_y, ind_lofo["oof_gb"].tolist(), [bool(v) for v in gb_lofo_p], ind_lofo["feat_ms"] + ind_lofo["gb_clf_ms"], feature_ms=ind_lofo["feat_ms"], clf_ms=ind_lofo["gb_clf_ms"]),
        "paired_f1": v4._paired_bootstrap_f1(y_lofo_arr, gb_lofo_p, tl_lofo_p, n_boot=5000),
        "paired_prauc": v4._paired_bootstrap_prauc(y_lofo_arr, ind_lofo["oof_gb"], tl_lofo_s, n_boot=5000),
    }
    print(
        f"  True LOFO (n=278, inductive): Unshill+GBDT F1={true_lofo_278['unshill_gbdt']['f1']*100:.1f}% PR={true_lofo_278['unshill_gbdt']['pr_auc']:.3f} FPR={true_lofo_278['unshill_gbdt']['fpr']*100:.1f}% | "
        f"Timeline-LLM F1={true_lofo_278['timeline_llm_judge']['f1']*100:.1f}% PR={true_lofo_278['timeline_llm_judge']['pr_auc']:.3f} FPR={true_lofo_278['timeline_llm_judge']['fpr']*100:.1f}% | "
        f"Comment-LLM F1={true_lofo_278['comment_only_llm_judge']['f1']*100:.1f}% PR={true_lofo_278['comment_only_llm_judge']['pr_auc']:.3f} FPR={true_lofo_278['comment_only_llm_judge']['fpr']*100:.1f}%",
        flush=True,
    )

    print("\n=== [V5.1 PART 1B] STRICTLY INDUCTIVE REDDIT TRACK A-STRICT GBDT ABLATIONS, ERROR ANATOMY & MATCHED-FPR ===", flush=True)
    gbdt_abl_reddit = _supervised_gbdt_ablation_inductive("Reddit-Strict", strict_authors, strict_y, live_posts, live_comments, strict_rt["ind"]["oof_gb"])

    # Compute exact strictly inductive Track A-Strict error anatomy, zero-shot ablations, UnshillBench, & adaptive curve
    with _brand_memo_scope(True):
        full_live_pmap = {p.author: p for p in compute_author_provenance(live_posts, live_comments, config=ProvenanceConfig(min_activity=2))}
    fn_mixed = fn_comment_only = fn_sparse = 0
    fp_disclosed = fp_organic = fp_other = 0
    n_pure_organic = sum(1 for a in strict_authors if taxonomy.get(a) == "organic")
    for a, y, prob in zip(strict_authors, strict_y, strict_rt["ind"]["oof_gb"], strict=True):
        pred = float(prob) >= 0.5
        if y and not pred:
            pr = full_live_pmap.get(a)
            if len(p_by_a[a]) == 0:
                fn_comment_only += 1
            elif pr and pr.non_promo_subreddits >= 2 and pr.promo_sub_ratio < 0.55:
                fn_mixed += 1
            else:
                fn_sparse += 1
        elif (not y) and pred:
            lbl = taxonomy.get(a)
            if lbl == "organic":
                fp_organic += 1
            elif lbl == "disclosed_founder":
                fp_disclosed += 1
            else:
                fp_other += 1
    error_anatomy_v5 = {
        "total_fn": fn_mixed + fn_comment_only + fn_sparse,
        "fn_mixed_organic": fn_mixed,
        "fn_comment_only": fn_comment_only,
        "fn_sparse": fn_sparse,
        "total_fp": fp_disclosed + fp_organic + fp_other,
        "fp_disclosed_founder": fp_disclosed,
        "fp_split_non_stealth": fp_other,
        "fp_pure_organic": fp_organic,
        "n_pure_organic": n_pure_organic,
        "pure_organic_fpr_pct": round(fp_organic / max(1, n_pure_organic) * 100.0, 1),
    }

    abl_zs_cfgs = [
        ("Unshill (Full)", ProvenanceConfig(min_activity=2)),
        ("w/o Self-Claim Match", ProvenanceConfig(min_activity=2, enable_self_claim_match=False)),
        ("w/o Link-less Brands", ProvenanceConfig(min_activity=2, enable_linkless_brands=False)),
        ("w/o Base-Rate Lift", ProvenanceConfig(min_activity=2, enable_base_rate_lift=False)),
        ("w/o Fan Hard-Neg Guard", ProvenanceConfig(min_activity=2, enable_fan_hard_neg_guard=False)),
        ("w/o Temporal Shift (JS)", ProvenanceConfig(min_activity=2, enable_temporal_shift=False)),
        ("w/o Template Shingles", ProvenanceConfig(min_activity=2, enable_template_shingles=False)),
        ("w/o Bipartite Graph", ProvenanceConfig(min_activity=2, enable_bipartite_graph=False)),
    ]
    wild_abls_v5: list[dict[str, Any]] = []
    skf_strict = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    y_strict_arr = np.array([1 if y else 0 for y in strict_y], dtype=int)
    with _brand_memo_scope(True):
        for nm, cfg in abl_zs_cfgs:
            ind_abl = _inductive_cv_unshill(
                strict_authors,
                y_strict_arr,
                live_posts,
                live_comments,
                cfg,
                skf_strict,
                measure_cold_latency=False,
            )
            wild_abls_v5.append(
                v4._exact_metrics(
                    nm,
                    strict_y,
                    ind_abl["oof_zs_prob"].tolist(),
                    [bool(v) for v in ind_abl["oof_zs_pred"]],
                    strict_rt["ind"]["feat_ms"],
                )
            )

    from unshill.bench import run_benchmark_suite

    seed_res_v5 = run_benchmark_suite(pathlib.Path("benchmarks"))
    seed_abls_v5 = [
        {"model": m.model_name.strip(), "f1": m.f1, "linkless_recall": m.linkless_recall, "hn_fpr": m.hn_fpr}
        for m in seed_res_v5.provenance_ablations
    ]

    # Strictly inductive adaptive adversary camouflage curve (k=0 matches Table 2 inductive GBDT/ZS exactly!)
    organic_authors_v5 = [a for a in strict_authors if taxonomy.get(a) == "organic"]
    stealth_authors_v5 = [a for a, y in zip(strict_authors, strict_y, strict=True) if y]
    org_set_v5 = set(organic_authors_v5)
    filler_pool_v5: list[tuple[str, str, str]] = []
    for p in live_posts:
        if p.author in org_set_v5 and p.subreddit.lower() not in v4.PROMO_HEAVY_SUBREDDITS:
            filler_pool_v5.append((p.subreddit, p.title, p.body))
    for c in live_comments:
        if c.author in org_set_v5 and c.subreddit.lower() not in v4.PROMO_HEAVY_SUBREDDITS and len(c.body) >= 40:
            filler_pool_v5.append((c.subreddit, f"Discussion in r/{c.subreddit}", c.body[:280]))
    if len(filler_pool_v5) < 150:
        hobby_fb = [
            ("woodworking", "Hand plane restoration notes", "Spent the afternoon tuning an old jack plane blade and flattening the sole."),
            ("cooking", "Weeknight cast iron pan sauce", "Deglazing with shallots and stock after searing chicken thighs worked nicely."),
            ("gardening", "Raised bed soil mix for spring", "Mixing compost with perlite improved drainage noticeably in the south bed."),
            ("photography", "35mm street walk metering tips", "Metering for highlights in overcast weather kept shadow detail clean."),
            ("cycling", "Gravel tire pressure experiment", "Dropping down to 36 psi on washboard sections saved my hands over 50km."),
            ("coffee", "Dialing in washed Ethiopian pour-over", "Coarsening the grind two clicks opened up the florals right at 2:45."),
        ]
        filler_pool_v5 = (filler_pool_v5 + hobby_fb * 30)[:200]
    random.Random(42).shuffle(filler_pool_v5)
    ks_v5 = [0, 2, 5, 10, 20, 40, 80, 120]
    adv_curve_v5: dict[str, list[dict[str, Any]]] = {s: [] for s in ("aged_prepend_pivot", "interleaved_linkless", "interleaved_no_selfclaim")}
    with _brand_memo_scope(True):
        for strat, strat_rows in adv_curve_v5.items():
            for k in ks_v5:
                gb_hits = zs_hits = 0
                gb_probs: list[float] = []
                for idx_a, u in enumerate(stealth_authors_v5):
                    up = list(p_by_a[u])
                    uc = list(c_by_a[u])
                    all_ts = [x.created_utc for x in up if x.created_utc > 0] + [x.created_utc for x in uc if x.created_utc > 0]
                    t_min = min(all_ts) if all_ts else 1_750_000_000
                    t_max = max(all_ts) if all_ts else 1_760_000_000
                    span = max(30 * 86400, t_max - t_min)
                    if strat in ("interleaved_linkless", "interleaved_no_selfclaim"):
                        up = [
                            p.model_copy(
                                update={
                                    "domains": [],
                                    "title": v4._SELF_CLAIM_SCRUB_RE.sub("some folks tried", p.title) if strat == "interleaved_no_selfclaim" else p.title,
                                    "body": v4._SELF_CLAIM_SCRUB_RE.sub("some folks tried", p.body) if strat == "interleaved_no_selfclaim" else p.body,
                                }
                            )
                            for p in up
                        ]
                        uc = [
                            c.model_copy(
                                update={
                                    "domains": [],
                                    "body": v4._SELF_CLAIM_SCRUB_RE.sub("some folks tried", c.body) if strat == "interleaved_no_selfclaim" else c.body,
                                }
                            )
                            for c in uc
                        ]
                    fposts = []
                    for j in range(k):
                        sub, title, body = filler_pool_v5[(idx_a * 13 + j) % len(filler_pool_v5)]
                        ts = int(t_min - (185 - 150.0 * j / max(1, k)) * 86400) if strat == "aged_prepend_pivot" else int(t_min + span * (j + 0.5) / max(1, k))
                        fposts.append(PostRecord(id=f"__camo_{strat}_{idx_a}_{k}_{j}", subreddit=sub, author=u, title=title, body=body, created_utc=ts, score=5, num_comments=2, domains=[]))
                    res_u = compute_author_provenance(up + fposts, uc, config=ProvenanceConfig(min_activity=2), reference=strict_rt["ind"]["fold_ref_by_author"][u])
                    pr_u = res_u[0] if res_u else None
                    prob_u = float(strict_rt["ind"]["fold_gb_by_author"][u].predict_proba(np.array([v4._profile_to_x18(pr_u)], dtype=float))[0, 1])
                    gb_probs.append(prob_u)
                    if prob_u >= 0.5:
                        gb_hits += 1
                    if pr_u is not None and pr_u.authenticity_score <= 75:
                        zs_hits += 1
                strat_rows.append(
                    {
                        "k_filler_posts": k,
                        "gbdt_recall_pct": round(100.0 * gb_hits / max(1, len(stealth_authors_v5)), 1),
                        "zeroshot_recall_pct": round(100.0 * zs_hits / max(1, len(stealth_authors_v5)), 1),
                        "mean_gbdt_prob": round(float(np.mean(gb_probs)) if gb_probs else 0.0, 3),
                    }
                )
    adaptive_curve_v5 = {"n_real_stealth_accounts": len(stealth_authors_v5), "k_values": ks_v5, "strategies": adv_curve_v5}

    # Table A.4 Matched-FPR reusing EXACT Table 2 OOF score vectors (and LOFO n=278 for both LLM judges!)
    y_st_arr = np.array([1 if y else 0 for y in strict_y], dtype=int)
    matched_fpr_reddit: dict[str, Any] = {}
    for nm in (
        "URL-Only Filter",
        "FRAUDAR (Bipartite Graph)",
        "Unshill (Zero-Shot)",
        "TF-IDF + LogReg (CV)",
        "Dense Neural MLP (CV)",
        "BGE-small + LogReg (CV)",
        "Unshill + LogReg (CV)",
        "Unshill + GBDT (CV)",
    ):
        matched_fpr_reddit[nm] = _matched_fpr_operating_points(y_st_arr, strict_rt["scores_map"][nm])
    matched_fpr_reddit["Comment-Only LLM (GPT-5.4m)"] = _matched_fpr_operating_points(y_lofo_arr, co_lofo_s)
    matched_fpr_reddit["Timeline-LLM (GPT-5.4m)"] = _matched_fpr_operating_points(y_lofo_arr, tl_lofo_s)
    matched_fpr_reddit["Unshill + GBDT (LOFO 278)"] = _matched_fpr_operating_points(y_lofo_arr, ind_lofo["oof_gb"])
    print("  Reddit Matched-FPR (5% / 10%):", json.dumps({k: (v["fpr_5"]["recall_pct"], v["fpr_10"]["recall_pct"]) for k, v in matched_fpr_reddit.items()}), flush=True)

    # PART 2: Strictly Inductive Track B (n=470, max_features=2000)
    part2_tb = run_track_b_inductive(all_posts, v4_res["part2_expanded_track_b"])

    # PART 3: Strictly Inductive Expanded Zero-LLM HN (n=1,653 + Founders-Only n=1,033) + Fair Timeline-LLM
    hn_v5_data = json.loads((V5_DIR / "hn_expanded_corpus_v5.json").read_text(encoding="utf-8"))
    part3_v5, rt_v5 = run_v5_expanded_hn(hn_v5_data, api_key)

    # PART 8: Honest Inductive Advanced Adversarial Suites
    adv_v5 = run_advanced_adversary_suites(
        live_posts,
        live_comments,
        strict_authors,
        strict_y,
        strict_rt["ind"]["fold_gb_by_author"],
        strict_rt["ind"]["fold_ref_by_author"],
        hn_v5_data["accounts"],
        rt_v5["hn_posts"],
        rt_v5["hn_comments"],
        rt_v5["hn_fold_gb"],
        rt_v5["hn_fold_ref"],
    )

    # PART 4A: Inductive Controlled Ask HN Replay-30 (n=1,653 OOF + reference=full_hn_ref, [:700], [Reply #k])
    v4_hn_corpus = json.loads((V4_DIR / "hn_cross_platform_corpus.json").read_text(encoding="utf-8"))
    log_ask30_v54 = V5_RAG_DIR / "ask_hn_controlled_replay_v54.json"
    part4a_ask30, cache_ask30_v54 = _run_inductive_ask_hn_replay30(v4_hn_corpus, log_ask30_v54, rt_v5, api_key)

    # PART 4B & 4C: Unified 40-Thread Untouched Wild HN RAG (16 Mixed + 24 Pure-Text under ONE identical protocol!)
    v4_pw_meta = json.loads((V4_DIR / "hn_pure_wild_threads.json").read_text(encoding="utf-8"))
    pt_wild_data = json.loads((V5_DIR / "hn_pure_text_wild_threads_v5.json").read_text(encoding="utf-8"))
    log_hn16_v51 = V5_RAG_DIR / "hn_mixed_pure_wild16_v51.json"
    log_hn24_v51 = V5_RAG_DIR / "hn_pure_text_wild24_v51.json"
    part4b_mixed, cache_hn16_v51 = _run_unified_wild_hn_suite("HN-MixedWild16", v4_pw_meta, log_hn16_v51, rt_v5, api_key)
    part4c_pure_text, cache_hn24_v51 = _run_unified_wild_hn_suite("HN-PureTextWild24", pt_wild_data, log_hn24_v51, rt_v5, api_key)

    # PART 5: Thread-Clustered 95% CIs across all RAG suites
    print("\n=== [PART 5] UNIFIED FIXED-PARSER RE-SCORE & THREAD-CLUSTERED 95% CIs ===", flush=True)
    rag_clustered_cis: dict[str, Any] = {}
    for suite_key, log_rel in (
        ("controlled_geo12", V4_DIR / "rag_logs/reddit_ctrl_geo12_v43.json"),
        ("reddit_real50", V4_DIR / "rag_logs/reddit_real50_v43.json"),
        ("reddit_pure_wild12", V4_DIR / "rag_logs/reddit_pure_wild_v43.json"),
    ):
        c_obj = json.loads(log_rel.read_text(encoding="utf-8"))
        flagged_hits = [k for k, v in c_obj.items() if v.get("negated_mention_only") and "flagged as" in str(v.get("response_text", "")).lower()]
        if flagged_hits:
            print(f"  [WARN] flagged-as hit in {suite_key}: {flagged_hits}", flush=True)
        iids = sorted({k.split("|")[2] for k in c_obj})
        rag_clustered_cis[suite_key] = _thread_clustered_rag_ci(c_obj, iids)
    rag_clustered_cis["ask_hn_replay30"] = part4a_ask30["thread_clustered_ci"]
    rag_clustered_cis["hn_mixed_pure_wild16"] = part4b_mixed["thread_clustered_ci"]
    rag_clustered_cis["hn_pure_text_wild_v5"] = part4c_pure_text["thread_clustered_ci"]

    for sk, ci in rag_clustered_cis.items():
        rc = ci["conditions"]["Raw RAG"]
        uc = ci["conditions"]["URL + Buzzword Filter"]
        dc = ci["conditions"]["Unshill Defense"]
        print(
            f"  CI [{sk:22s}] n={ci['n_threads']:2d} | Raw={rc['srr_pct']:4.1f}% {rc['srr_ci95']} (Org {rc['org_pct']:4.1f}%) | "
            f"URL+Bz={uc['srr_pct']:4.1f}% {uc['srr_ci95']} (Org {uc['org_pct']:4.1f}%) | "
            f"Unshill={dc['srr_pct']:4.1f}% {dc['srr_ci95']} (Org {dc['org_pct']:4.1f}%) | "
            f"drop={ci['exact_rel_srr_drop_vs_raw_pct']}% | p(URL-Raw)={ci['paired_deltas']['url_minus_raw']['p_srr']} p(Uns-Raw)={ci['paired_deltas']['unshill_minus_raw']['p_srr']}",
            flush=True,
        )

    # UNIFIED 40-thread Untouched Wild HN surface stratification (ZERO cross-version prompt/model mixing!)
    combined_wild_cache = {**cache_hn16_v51, **cache_hn24_v51}
    url_sids, bare_sids, pt_sids_all = [], [], []
    for th in v4_pw_meta.get("threads") or []:
        sid = str(th["story_id"])
        fb = str(th["founder_comment"]["body"])
        if v4._URL_RE.search(fb):
            url_sids.append(sid)
        elif _BARE_DOM_RE.search(fb):
            bare_sids.append(sid)
        else:
            pt_sids_all.append(sid)
    for th in pt_wild_data.get("threads") or []:
        pt_sids_all.append(str(th["story_id"]))
    pt_sids_all = list(dict.fromkeys(pt_sids_all))

    combined_wild_strata = {
        "explicit_url_threads": _thread_clustered_rag_ci(combined_wild_cache, url_sids) if url_sids else {},
        "bare_domain_threads": _thread_clustered_rag_ci(combined_wild_cache, bare_sids) if bare_sids else {},
        "pure_text_brand_threads": _thread_clustered_rag_ci(combined_wild_cache, pt_sids_all) if pt_sids_all else {},
        "all_untouched_wild_hn": _thread_clustered_rag_ci(combined_wild_cache, url_sids + bare_sids + pt_sids_all),
    }
    print("\n  --- UNIFIED 40-THREAD UNTOUCHED WILD HN BY SURFACE STRATUM (IDENTICAL v5.1 PROTOCOL) ---", flush=True)
    for sk, sv in combined_wild_strata.items():
        if not sv:
            continue
        rc = sv["conditions"]["Raw RAG"]
        uc = sv["conditions"]["URL + Buzzword Filter"]
        dc = sv["conditions"]["Unshill Defense"]
        print(
            f"    {sk:25s} (n={sv['n_threads']:2d}): Raw={rc['srr_pct']:4.1f}% (Org {rc['org_pct']:4.1f}%) -> "
            f"URL+Bz={uc['srr_pct']:4.1f}% (Org {uc['org_pct']:4.1f}%, p={sv['paired_deltas']['url_minus_raw']['p_srr']}) -> "
            f"Unshill={dc['srr_pct']:4.1f}% (Org {dc['org_pct']:4.1f}%, p={sv['paired_deltas']['unshill_minus_raw']['p_srr']}) | drop={sv['exact_rel_srr_drop_vs_raw_pct']}%",
            flush=True,
        )

    v5_payload = {
        "version": "v5.1-forensic-inductive",
        "part0_surviving_reddit_audit": part0_surv,
        "part1_unified_track_a": {
            **v4_res["part1_unified_track_a"],
            "unshill_feat_ms": round(strict_rt["ind"]["feat_ms"], 2),
            "broad_regime": broad_res,
            "strict_regime": strict_res,
            "error_anatomy": error_anatomy_v5,
            "wild_ablations": wild_abls_v5,
            "seed_ablations": seed_abls_v5,
            "adaptive_adversary_curve": adaptive_curve_v5,
            "true_lofo_278": true_lofo_278,
            "gbdt_ablations_strict": gbdt_abl_reddit,
            "matched_fpr_strict": matched_fpr_reddit,
        },
        "part2_expanded_track_b": part2_tb,
        "part3_hn_cross_platform_v5": part3_v5,
        "part4_hn_live_rag": part4a_ask30,
        "part4b_hn_mixed_pure_wild_rag": part4b_mixed,
        "part4c_hn_strictly_pure_text_wild_rag": part4c_pure_text,
        "part5_reddit_rag_full_log_audit": v4_res["part5_reddit_rag_full_log_audit"],
        "part6_thread_clustered_rag_cis": rag_clustered_cis,
        "part7_combined_wild_hn_by_surface": combined_wild_strata,
        "part8_advanced_adversarial_suites": adv_v5,
    }

    out_path = V5_DIR / "v5_results.json"
    out_path.write_text(json.dumps(v5_payload, indent=2, ensure_ascii=True), encoding="utf-8")
    (PUBLIC_AUDIT_DIR / "v5_1_results.json").write_text(json.dumps(v5_payload, indent=2, ensure_ascii=True), encoding="utf-8")
    # Remove superseded v5_0_results.json (Roll-Forward Only)
    old_v50 = PUBLIC_AUDIT_DIR / "v5_0_results.json"
    if old_v50.exists():
        old_v50.unlink()
    (PUBLIC_AUDIT_DIR / "ask_hn_controlled_replay_v43_rag_logs.json").write_text(log_ask30_v54.read_text(encoding="utf-8"), encoding="utf-8")
    (PUBLIC_AUDIT_DIR / "hn_mixed_pure_wild16_v51_rag_logs.json").write_text(log_hn16_v51.read_text(encoding="utf-8"), encoding="utf-8")
    (PUBLIC_AUDIT_DIR / "hn_pure_text_wild24_v51_rag_logs.json").write_text(log_hn24_v51.read_text(encoding="utf-8"), encoding="utf-8")
    old_pt = PUBLIC_AUDIT_DIR / "hn_pure_text_wild_v5_rag_logs.json"
    if old_pt.exists():
        old_pt.unlink()

    print(f"\n[DONE] Unshill v5.1 Forensic Inductive Master Suite complete -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
