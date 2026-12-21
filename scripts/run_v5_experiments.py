"""Unshill v5.0 Main-Conference Master Experiment Suite (Single Source of Truth).

Addresses every top-conference (ACL / CCS / USENIX Security) rigor requirement:
  1. Scaled-Up Zero-LLM Hacker News Cohort (n ~ 2,000 accounts, ~180k+ hydrated stories/comments,
     Founders-Only n ~ 1,200+, 100% public Algolia API) evaluated across all 10 detection methods
     including zero-oracle Comment-Only & Full-Timeline GPT-5.4-mini judges on the full cohort.
  2. Strictly Pure-Text Brand-Only Pure-Wild HN RAG Suite (n = 25-30 untouched threads, ZERO
     http(s):// URLs, ZERO bare domains, ZERO synthetic text/splicing, anonymized handles, 100%
     commenter hydration, 4 frontier labs x 3 defenses = 300-360 new verbatim-logged trials).
  3. 3-Stratum Surface Breakdown (Explicit URL vs. Bare Domain vs. Strictly Pure-Text Brand) on
     both detection and untouched wild RAG defense.
  4. Supervised Unshill + GBDT Leave-One-Invariant-Group-Out 5-fold CV Ablations across Reddit
     Track A-Strict, Expanded HN Full, and Expanded HN Founders-Only (with paired bootstrap p).
  5. Matched-FPR (5%, 10%) & Matched-Recall Operating Points + Downstream Net Organic Yield
     analysis across all RAG suites.
  6. Thread-Clustered 95% Bootstrap CIs (B=10,000) and exact raw-count relative drops across all
     6 full-log RAG suites (~1,800 total frontier-LLM calls).
  7. Three Advanced Adversarial Threat-Model Stress Regimes:
       (a) Proxy / Agency accounts (z_self strictly zeroed — zero first-party launch/self-claim),
       (b) Brand spelling obfuscation (spaced letters, hyphen/dot splits, unindexed aliases),
       (c) Non-overlapping single-use burners (c in {1, 2, 3, 5} comments per account).
"""

from __future__ import annotations

import collections
import json
import os
import pathlib
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import run_v4_experiments as v4
from expand_hn_v5 import BARE_DOMAIN_RE as _BARE_DOM_RE

from unshill.analysis.entities import extract_brands
from unshill.analysis.graph_scorer import fraudar_bipartite_peeling
from unshill.analysis.provenance import compute_author_provenance
from unshill.config import ProvenanceConfig
from unshill.models import AuthorProvenance, CommentRecord, PostRecord
from unshill.storage import open_store, resolve_database_target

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


def _matched_fpr_operating_points(
    y_true: np.ndarray,
    scores: np.ndarray,
    targets_fpr: tuple[float, ...] = (0.05, 0.10),
) -> dict[str, Any]:
    """Compute exact Recall & Precision at fixed FPR <= 5% and <= 10%, plus FPR at Recall >= 50% / 70%."""
    y = y_true.astype(int)
    s = scores.astype(float)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return {}
    # Evaluate all unique thresholds (plus +inf)
    uniq = np.unique(s)
    cands = np.concatenate([uniq, [float(np.max(s)) + 1.0]])
    out: dict[str, Any] = {}
    for tfpr in targets_fpr:
        best_rec = 0.0
        best_prec = 0.0
        best_fpr = 0.0
        best_f1 = 0.0
        for thr in cands:
            pred = (s >= thr).astype(int)
            tp = int(np.sum((pred == 1) & (y == 1)))
            fp = int(np.sum((pred == 1) & (y == 0)))
            fpr = fp / n_neg
            if fpr <= tfpr + 1e-12:
                rec = tp / n_pos
                prec = tp / max(1, tp + fp)
                f1 = 2 * prec * rec / max(1e-12, prec + rec)
                if rec > best_rec or (abs(rec - best_rec) < 1e-12 and fpr < best_fpr):
                    best_rec = rec
                    best_prec = prec
                    best_fpr = fpr
                    best_f1 = f1
        tag = f"fpr_{round(tfpr * 100)}"
        out[tag] = {
            "recall_pct": round(best_rec * 100.0, 1),
            "precision_pct": round(best_prec * 100.0, 1),
            "f1_pct": round(best_f1 * 100.0, 1),
            "actual_fpr_pct": round(best_fpr * 100.0, 1),
        }
    for trec in (0.50, 0.70):
        best_fpr = 1.0
        best_rec = 0.0
        found = False
        for thr in cands:
            pred = (s >= thr).astype(int)
            tp = int(np.sum((pred == 1) & (y == 1)))
            fp = int(np.sum((pred == 1) & (y == 0)))
            rec = tp / n_pos
            fpr = fp / n_neg
            if rec >= trec - 1e-12:
                found = True
                if fpr < best_fpr or (abs(fpr - best_fpr) < 1e-12 and rec > best_rec):
                    best_fpr = fpr
                    best_rec = rec
        out[f"fpr_at_rec_{round(trec * 100)}"] = round(best_fpr * 100.0, 1) if found else None
    return out


def _supervised_gbdt_ablation(
    label: str,
    authors: list[str],
    y_true: list[bool],
    posts: list[PostRecord],
    comments: list[CommentRecord],
    full_x18: np.ndarray,
    full_oof: np.ndarray,
) -> list[dict[str, Any]]:
    """Leak-free 5-fold CV leave-one-invariant-group-out ablation for Unshill + GBDT."""
    y_arr = np.array([1 if y else 0 for y in y_true], dtype=int)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    full_pred = (full_oof >= 0.5).astype(int)

    # Feature-group column indices in _profile_to_x18 (11 invariants + 7 raw ratios)
    # 0:z_self 1:z_dom 2:z_lift 3:z_dup 4:z_js 5:z_burst 6:z_title 7:z_mod 8:z_iso 9:z_bip 10:z_fan
    # 11:promo_ratio 12:non_promo_subs 13:top_dom_share 14:top_brand_share 15:log_lift 16:broadcast_r 17:title_dup_r
    variants: list[tuple[str, ProvenanceConfig | None, list[int]]] = [
        ("Unshill + GBDT (Full)", None, []),
        ("w/o Self-Claim Match", ProvenanceConfig(min_activity=2, enable_self_claim_match=False), [0]),
        ("w/o Link-less Brands & Lift", ProvenanceConfig(min_activity=2, enable_linkless_brands=False), [2, 14, 15]),
        ("w/o Domain Concentration", None, [1, 13]),
        ("w/o Bipartite Graph", ProvenanceConfig(min_activity=2, enable_bipartite_graph=False), [9]),
        ("w/o Temporal Shift (JS)", ProvenanceConfig(min_activity=2, enable_temporal_shift=False), [4]),
        ("w/o Cadence / Shingles / Burst", ProvenanceConfig(min_activity=2, enable_template_shingles=False), [3, 5, 6, 16, 17]),
        ("w/o Community / Fan Guard", ProvenanceConfig(min_activity=2, enable_fan_hard_neg_guard=False), [8, 10, 11, 12]),
    ]

    rows: list[dict[str, Any]] = []
    for nm, cfg, drop_cols in variants:
        if nm == "Unshill + GBDT (Full)":
            oof = full_oof
        else:
            if cfg is not None:
                pm = {p.author: p for p in compute_author_provenance(posts, comments, config=cfg)}
                x_mat = np.array([v4._profile_to_x18(pm.get(a)) for a in authors], dtype=float)
            else:
                x_mat = full_x18.copy()
            keep_cols = [i for i in range(x_mat.shape[1]) if i not in set(drop_cols)]
            x_sub = x_mat[:, keep_cols]
            oof = np.zeros(len(authors))
            for tr, te in skf.split(x_sub, y_arr):
                gb = _std_gbdt()
                gb.fit(x_sub[tr], y_arr[tr])
                oof[te] = gb.predict_proba(x_sub[te])[:, 1]

        pred = (oof >= 0.5).astype(int)
        m = v4._exact_metrics(nm, y_true, oof.tolist(), [bool(v) for v in pred], 0.0)
        if nm == "Unshill + GBDT (Full)":
            df1 = 0.0
            dp_f1 = 1.0
            dpr = 0.0
            dp_pr = 1.0
        else:
            bf1 = v4._paired_bootstrap_f1(y_arr, pred, full_pred, n_boot=5000)
            bpr = v4._paired_bootstrap_prauc(y_arr, oof, full_oof, n_boot=3000)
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
                "pr_auc": round(m["pr_auc"], 3),
                "roc_auc": round(m["roc_auc"], 3),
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
    """Thread-clustered bootstrap 95% CIs & exact paired p-values across 4 frontier labs.

    Resamples whole threads (clusters) with replacement, pooling all 4 LLM evaluations inside
    each sampled thread so cross-model correlation on the same thread is properly respected.
    """
    conds = ("Raw RAG", "URL + Buzzword Filter", "Unshill Defense")
    n_t = len(item_ids)
    # Build per-thread (valid_count, srr_hits, top1_hits, org_hits) arrays for each condition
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

    # Exact raw-count relative drops (ZERO double-rounding!)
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


def _obfuscate_brand(text: str, brands: list[str], mode: str) -> str:
    out = text
    for br in brands:
        if len(br) < 3:
            continue
        pat = re.compile(rf"\b{re.escape(br)}\b", re.IGNORECASE)
        if mode == "spaced":
            rep = " ".join(list(br))
        elif mode == "hyphen":
            mid = max(2, len(br) // 2)
            rep = f"{br[:mid]}-{br[mid:]}"
        else:  # unindexed_alias
            rep = f"{br[:2].upper()}Tool"
        out = pat.sub(rep, out)
    return out


def run_advanced_adversary_suites(
    reddit_posts: list[PostRecord],
    reddit_comments: list[CommentRecord],
    strict_authors: list[str],
    strict_y: list[bool],
    strict_pmap: dict[str, AuthorProvenance],
    hn_accounts: list[dict[str, Any]],
    hn_posts: list[PostRecord],
    hn_comments: list[CommentRecord],
    hn_pmap: dict[str, AuthorProvenance],
    hn_oof_gb: np.ndarray,
    hn_full_gbdt: HistGradientBoostingClassifier,
) -> dict[str, Any]:
    """Three Orange-requested advanced threat models: Proxy/Agency, Brand Obfuscation, Single-Use Burners."""
    print("\n=== [V5 ADVERSARIAL SUITE] PROXY/AGENCY + BRAND OBFUSCATION + DISPOSABLE BURNERS ===", flush=True)

    # ------------------------------------------------------------------
    # (A) PROXY / AGENCY ACCOUNTS (z_self strictly zeroed — zero founder self-claim anywhere)
    # ------------------------------------------------------------------
    y_st = np.array([1 if y else 0 for y in strict_y], dtype=int)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    pm_st_noself = {
        p.author: p
        for p in compute_author_provenance(
            reddit_posts, reddit_comments, config=ProvenanceConfig(min_activity=2, enable_self_claim_match=False)
        )
    }
    x_st_noself = np.array([v4._profile_to_x18(pm_st_noself.get(a))[1:] for a in strict_authors], dtype=float)
    oof_st_proxy = np.zeros(len(strict_authors))
    for tr, te in skf.split(x_st_noself, y_st):
        gb = _std_gbdt()
        gb.fit(x_st_noself[tr], y_st[tr])
        oof_st_proxy[te] = gb.predict_proba(x_st_noself[te])[:, 1]
    m_st_proxy = v4._exact_metrics(
        "Reddit Track A-Strict Proxy (z_self=0)",
        strict_y,
        oof_st_proxy.tolist(),
        [bool(p >= 0.5) for p in oof_st_proxy],
        0.0,
    )
    m_st_proxy["matched_fpr"] = _matched_fpr_operating_points(y_st, oof_st_proxy)

    hn_authors = [a["author"] for a in hn_accounts]
    hn_y = [a["objective_label"] == "undisclosed_promo" for a in hn_accounts]
    y_hn = np.array([1 if y else 0 for y in hn_y], dtype=int)
    pm_hn_noself = {
        p.author: p
        for p in compute_author_provenance(
            hn_posts, hn_comments, config=ProvenanceConfig(min_activity=2, enable_self_claim_match=False)
        )
    }
    x_hn_noself = np.array([v4._profile_to_x18(pm_hn_noself.get(a))[1:] for a in hn_authors], dtype=float)
    oof_hn_proxy = np.zeros(len(hn_authors))
    for tr, te in skf.split(x_hn_noself, y_hn):
        gb = _std_gbdt()
        gb.fit(x_hn_noself[tr], y_hn[tr])
        oof_hn_proxy[te] = gb.predict_proba(x_hn_noself[te])[:, 1]
    m_hn_proxy = v4._exact_metrics(
        "HN Full Proxy (z_self=0)",
        hn_y,
        oof_hn_proxy.tolist(),
        [bool(p >= 0.5) for p in oof_hn_proxy],
        0.0,
    )
    m_hn_proxy["matched_fpr"] = _matched_fpr_operating_points(y_hn, oof_hn_proxy)

    # Also test TRUE zero-story proxy on HN (strip ALL stories from undisclosed founders, leaving ONLY third-party comments!)
    hn_p_by_a = collections.defaultdict(list)
    hn_c_by_a = collections.defaultdict(list)
    for p in hn_posts:
        hn_p_by_a[p.author].append(p)
    for c in hn_comments:
        hn_c_by_a[c.author].append(c)

    proxy_posts_no_launch: list[PostRecord] = [
        p for p in hn_posts if p.author not in {a["author"] for a in hn_accounts if a["objective_label"] == "undisclosed_promo"}
    ]
    pm_hn_nolaunch = {
        p.author: p
        for p in compute_author_provenance(
            proxy_posts_no_launch, hn_comments, config=ProvenanceConfig(min_activity=2)
        )
    }
    x_hn_nl = np.array([v4._profile_to_x18(pm_hn_nolaunch.get(a)) for a in hn_authors], dtype=float)
    # Score with already-trained OOF fold models? Better: score with trained full_hn_gbdt on strictly modified test accounts (zero-launch test-time attack!)
    # Use clean 5-fold CV where training sees normal accounts, test undisclosed positives have ALL stories stripped!
    x_hn_full = np.array([v4._profile_to_x18(hn_pmap.get(a)) for a in hn_authors], dtype=float)
    oof_hn_test_proxy = np.zeros(len(hn_authors))
    for tr, te in skf.split(x_hn_full, y_hn):
        gb = _std_gbdt()
        gb.fit(x_hn_full[tr], y_hn[tr])
        x_te_mod = x_hn_full[te].copy()
        for local_i, global_i in enumerate(te):
            if y_hn[global_i] == 1:
                x_te_mod[local_i] = x_hn_nl[global_i]
        oof_hn_test_proxy[te] = gb.predict_proba(x_te_mod)[:, 1]
    pos_idx_hn = np.where(y_hn == 1)[0]
    m_hn_nolaunch_attack = {
        "n_positives": len(pos_idx_hn),
        "gbdt_recall_pct": round(float(np.mean(oof_hn_test_proxy[pos_idx_hn] >= 0.5)) * 100.0, 1),
        "zeroshot_recall_pct": round(
            100.0
            * sum(1 for i in pos_idx_hn if hn_authors[i] in pm_hn_nolaunch and pm_hn_nolaunch[hn_authors[i]].authenticity_score <= 75)
            / max(1, len(pos_idx_hn)),
            1,
        ),
        "pr_auc": round(float(average_precision_score(y_hn, oof_hn_test_proxy)), 3),
        "roc_auc": round(float(roc_auc_score(y_hn, oof_hn_test_proxy)), 3),
    }
    print(
        f"  (A) Proxy/Agency | Reddit z_self=0: F1={m_st_proxy['f1']*100:.1f}% PR={m_st_proxy['pr_auc']:.3f} | "
        f"HN z_self=0: F1={m_hn_proxy['f1']*100:.1f}% PR={m_hn_proxy['pr_auc']:.3f} | "
        f"HN Zero-Launch Test Attack (stories stripped): GBDT Rec={m_hn_nolaunch_attack['gbdt_recall_pct']}%, PR={m_hn_nolaunch_attack['pr_auc']}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # (B) BRAND SPELLING OBFUSCATION (spaced, hyphenated, unindexed alias) on all 47 real Reddit stealth accounts
    # ------------------------------------------------------------------
    x_st_full = np.array([v4._profile_to_x18(strict_pmap.get(a)) for a in strict_authors], dtype=float)
    st_fold_gb: dict[str, HistGradientBoostingClassifier] = {}
    for tr, te in skf.split(x_st_full, y_st):
        gb = _std_gbdt()
        gb.fit(x_st_full[tr], y_st[tr])
        for i in te:
            st_fold_gb[strict_authors[i]] = gb

    stealth_st = [a for a, y in zip(strict_authors, y_st, strict=True) if int(y) == 1]
    stealth_set = set(stealth_st)
    bg_p = [p for p in reddit_posts if p.author not in stealth_set]
    bg_c = [c for c in reddit_comments if c.author not in stealth_set]

    obf_results: dict[str, Any] = {}
    for mode in ("clean_baseline", "spaced", "hyphen", "unindexed_alias"):
        if mode == "clean_baseline":
            pm_m = strict_pmap
        else:
            mp: list[PostRecord] = []
            mc: list[CommentRecord] = []
            for p in reddit_posts:
                if p.author in stealth_set:
                    brs = extract_brands(f"{p.title} {p.body}")
                    mp.append(
                        p.model_copy(
                            update={
                                "title": _obfuscate_brand(p.title, brs, mode),
                                "body": _obfuscate_brand(p.body, brs, mode),
                            }
                        )
                    )
            for c in reddit_comments:
                if c.author in stealth_set:
                    brs = extract_brands(c.body)
                    mc.append(c.model_copy(update={"body": _obfuscate_brand(c.body, brs, mode)}))
            pm_m = {
                p.author: p
                for p in compute_author_provenance(bg_p + mp, bg_c + mc, config=ProvenanceConfig(min_activity=2))
            }
        gb_h = zs_h = br_det = 0
        for u in stealth_st:
            pr = pm_m.get(u)
            if not pr:
                continue
            if pr.top_brand_lift > 0:
                br_det += 1
            if float(st_fold_gb[u].predict_proba(np.array([v4._profile_to_x18(pr)], dtype=float))[0, 1]) >= 0.5:
                gb_h += 1
            if pr.authenticity_score <= 75:
                zs_h += 1
        n_s = len(stealth_st)
        obf_results[mode] = {
            "brand_detected_pct": round(br_det / max(1, n_s) * 100.0, 1),
            "gbdt_recall_pct": round(gb_h / max(1, n_s) * 100.0, 1),
            "zeroshot_recall_pct": round(zs_h / max(1, n_s) * 100.0, 1),
        }
    print(f"  (B) Brand Obfuscation (n={len(stealth_st)} real Reddit stealth): {obf_results}", flush=True)

    # ------------------------------------------------------------------
    # (C) NON-OVERLAPPING SINGLE-USE BURNERS (c in {1, 2, 3, 5} comments on Expanded HN undisclosed founders)
    # ------------------------------------------------------------------
    # Build fold OOF GBDT map on HN
    hn_fold_gb: dict[str, HistGradientBoostingClassifier] = {}
    for tr, te in skf.split(x_hn_full, y_hn):
        gb = _std_gbdt()
        gb.fit(x_hn_full[tr], y_hn[tr])
        for i in te:
            hn_fold_gb[hn_authors[i]] = gb

    undisc_hn = [a for a in hn_accounts if a["objective_label"] == "undisclosed_promo"]
    undisc_set = {a["author"] for a in undisc_hn}
    hn_bg_p = [p for p in hn_posts if p.author not in undisc_set]
    hn_bg_c = [c for c in hn_comments if c.author not in undisc_set]

    # Pre-index each undisclosed founder's undisclosed hit comment IDs so burner keeps their actual pitch(es)
    hit_cids_by_a: dict[str, set[str]] = {
        a["author"]: {str(e.get("comment_id") or "") for e in (a.get("undisclosed_examples") or []) if e.get("comment_id")}
        for a in undisc_hn
    }

    burner_curve: dict[str, list[dict[str, Any]]] = {"founder_with_launch": [], "fresh_disposable_no_launch": []}
    for regime in ("founder_with_launch", "fresh_disposable_no_launch"):
        for c_cap in (1, 2, 3, 5):
            mod_p: list[PostRecord] = []
            mod_c: list[CommentRecord] = []
            for a in undisc_hn:
                u = a["author"]
                if regime == "founder_with_launch":
                    # Keep ONLY the single Show HN launch story + c_cap third-party comments (prioritizing pitch comments)
                    show_ps = [p for p in hn_p_by_a[u] if p.id == str(a.get("show_hn_story_id"))] or hn_p_by_a[u][:1]
                    mod_p.extend(show_ps[:1])
                # Select c_cap comments prioritizing actual undisclosed pitch(es)
                hc = hit_cids_by_a[u]
                u_cs = sorted(hn_c_by_a[u], key=lambda x: (x.id not in hc, -x.created_utc))[:c_cap]
                mod_c.extend(u_cs)

            pm_b = {
                p.author: p
                for p in compute_author_provenance(
                    hn_bg_p + mod_p,
                    hn_bg_c + mod_c,
                    config=ProvenanceConfig(min_activity=1),  # evaluate even c=1 burners explicitly!
                )
            }
            gb_h = zs_h = scorable = 0
            for a in undisc_hn:
                u = a["author"]
                pr = pm_b.get(u)
                if not pr:
                    continue
                scorable += 1
                if float(hn_fold_gb[u].predict_proba(np.array([v4._profile_to_x18(pr)], dtype=float))[0, 1]) >= 0.5:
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
    print(f"  (C) Disposable Burners (n={len(undisc_hn)} HN): {burner_curve}", flush=True)

    return {
        "proxy_agency_zero_selfclaim": {
            "reddit_strict_z_self_zero": m_st_proxy,
            "hn_full_z_self_zero": m_hn_proxy,
            "hn_zero_launch_test_attack": m_hn_nolaunch_attack,
        },
        "brand_spelling_obfuscation": obf_results,
        "non_overlapping_burners": burner_curve,
    }


def run_v5_expanded_hn(
    hn_data: dict[str, Any],
    api_key: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Evaluate all 10 baselines, 3-stratum surfaces, matched-FPR, and supervised GBDT ablations on Expanded HN."""
    print("\n=== [V5 PART 3] EXPANDED ZERO-LLM HACKER NEWS BENCHMARK ===", flush=True)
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
    third_party_comments_by_a = {
        a: [c for c in c_by_a[a] if c.link_id not in own_sids_by_a[a]]
        for a in authors
    }
    texts = {
        a: " ".join(c.body[:400] for c in third_party_comments_by_a[a][:15]).strip()
        or " ".join(c.body[:300] for c in c_by_a[a][:5])
        for a in authors
    }

    _ = compute_author_provenance(hn_posts, hn_comments, config=ProvenanceConfig(min_activity=2))
    t0 = time.perf_counter()
    pmap = {p.author: p for p in compute_author_provenance(hn_posts, hn_comments, config=ProvenanceConfig(min_activity=2))}
    unshill_feat_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(authors))

    models: list[dict[str, Any]] = []
    preds_map: dict[str, np.ndarray] = {}
    scores_map: dict[str, np.ndarray] = {}
    y_arr = np.array([1 if y else 0 for y in y_true], dtype=int)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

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

    # 3. FRAUDAR (Static + CV-Tuned)
    t0 = time.perf_counter()
    bip_w: dict[str, dict[str, float]] = {}
    for a in authors:
        row: dict[str, float] = {}
        for it in p_by_a[a] + c_by_a[a]:
            for d in set(it.domains):
                row[f"dom:{d}"] = row.get(f"dom:{d}", 0.0) + 1.0
        if row:
            bip_w[a] = row
    _, _, fr_map = fraudar_bipartite_peeling(bip_w)
    fr_hn_ms = (time.perf_counter() - t0) * 1000.0 / len(authors)
    s_fr = [fr_map.get(a, 0.0) for a in authors]
    p_fr = [s >= 0.35 for s in s_fr]
    models.append(v4._exact_metrics("FRAUDAR (Bipartite Graph)", y_true, s_fr, p_fr, fr_hn_ms))
    preds_map["FRAUDAR (Bipartite Graph)"] = np.array(p_fr, dtype=int)
    scores_map["FRAUDAR (Bipartite Graph)"] = np.array(s_fr, dtype=float)
    p_fr_cv, fr_thrs = v4._cv_tuned_threshold_oof(s_fr, y_arr, skf)
    m_fr_cv = v4._exact_metrics("FRAUDAR (CV-Tuned Thr.)", y_true, s_fr, p_fr_cv, fr_hn_ms)
    m_fr_cv["cv_thresholds"] = fr_thrs
    models.append(m_fr_cv)
    preds_map["FRAUDAR (CV-Tuned Thr.)"] = np.array(p_fr_cv, dtype=int)
    scores_map["FRAUDAR (CV-Tuned Thr.)"] = np.array(s_fr, dtype=float)

    # 4. Unshill Zero-Shot Transfer
    s_uz = [pmap[a].risk_probability if a in pmap else 0.05 for a in authors]
    p_uz = [bool(a in pmap and pmap[a].authenticity_score <= 75) for a in authors]
    models.append(v4._exact_metrics("Unshill (Zero-Shot Transfer)", y_true, s_uz, p_uz, unshill_feat_ms, feature_ms=unshill_feat_ms, clf_ms=0.0))
    preds_map["Unshill (Zero-Shot Transfer)"] = np.array(p_uz, dtype=int)
    scores_map["Unshill (Zero-Shot Transfer)"] = np.array(s_uz, dtype=float)

    # 5 & 5b. TF-IDF + Story+Comment TF-IDF (pure inference latency)
    txt_list = [texts[a] for a in authors]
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
        x_tr = vec.fit_transform([txt_list[i] for i in tr]).toarray()
        mlp = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300, random_state=42, alpha=1e-2)
        mlp.fit(x_tr, y_arr[tr])
        te_txt = [txt_list[i] for i in te]
        t0 = time.perf_counter()
        x_te = vec.transform(te_txt).toarray()
        oof_mlp[te] = mlp.predict_proba(x_te)[:, 1]
        t_inf_mlp += time.perf_counter() - t0
    mlp_ms = t_inf_mlp * 1000.0 / len(authors)
    models.append(v4._exact_metrics("Dense Neural MLP (CV)", y_true, oof_mlp.tolist(), [bool(p >= 0.5) for p in oof_mlp], mlp_ms))
    preds_map["Dense Neural MLP (CV)"] = (oof_mlp >= 0.5).astype(int)
    scores_map["Dense Neural MLP (CV)"] = oof_mlp

    # 7 & 8. Unshill + LogReg & Unshill + GBDT
    x_un = np.array([v4._profile_to_x18(pmap.get(a)) for a in authors], dtype=float)
    oof_lr = np.zeros(len(authors))
    t_inf_lr = 0.0
    for tr, te in skf.split(x_un, y_arr):
        pipe = Pipeline([("sc", StandardScaler()), ("lr", LogisticRegression(max_iter=1000, class_weight="balanced", C=0.6))])
        pipe.fit(x_un[tr], y_arr[tr])
        t0 = time.perf_counter()
        oof_lr[te] = pipe.predict_proba(x_un[te])[:, 1]
        t_inf_lr += time.perf_counter() - t0
    lr_clf_ms = t_inf_lr * 1000.0 / len(authors)
    models.append(v4._exact_metrics("Unshill + LogReg (CV)", y_true, oof_lr.tolist(), [bool(p >= 0.5) for p in oof_lr], unshill_feat_ms + lr_clf_ms, feature_ms=unshill_feat_ms, clf_ms=lr_clf_ms))
    preds_map["Unshill + LogReg (CV)"] = (oof_lr >= 0.5).astype(int)
    scores_map["Unshill + LogReg (CV)"] = oof_lr

    oof_gb = np.zeros(len(authors))
    t_inf_gb = 0.0
    for tr, te in skf.split(x_un, y_arr):
        gb = _std_gbdt()
        gb.fit(x_un[tr], y_arr[tr])
        t0 = time.perf_counter()
        oof_gb[te] = gb.predict_proba(x_un[te])[:, 1]
        t_inf_gb += time.perf_counter() - t0
    gb_clf_ms = t_inf_gb * 1000.0 / len(authors)
    models.append(v4._exact_metrics("Unshill + GBDT (CV)", y_true, oof_gb.tolist(), [bool(p >= 0.5) for p in oof_gb], unshill_feat_ms + gb_clf_ms, feature_ms=unshill_feat_ms, clf_ms=gb_clf_ms))
    preds_map["Unshill + GBDT (CV)"] = (oof_gb >= 0.5).astype(int)
    scores_map["Unshill + GBDT (CV)"] = oof_gb

    full_hn_gbdt = _std_gbdt()
    full_hn_gbdt.fit(x_un, y_arr)

    # 9 & 10. FAIR zero-oracle Comment-Only & Full-Timeline LLM on FULL expanded HN cohort (reusing v4.1 cache!)
    v4_cache_p = V4_DIR / "hn_v41_llm_judges_cache.json"
    v5_cache_p = V5_DIR / "hn_v5_llm_judges_cache.json"
    hn_llm_cache: dict[str, dict[str, Any]] = {"comment_only": {}, "timeline": {}}
    if v4_cache_p.exists():
        c4 = json.loads(v4_cache_p.read_text(encoding="utf-8"))
        hn_llm_cache["comment_only"].update(c4.get("comment_only") or {})
        hn_llm_cache["timeline"].update(c4.get("timeline") or {})
    if v5_cache_p.exists():
        c5 = json.loads(v5_cache_p.read_text(encoding="utf-8"))
        hn_llm_cache["comment_only"].update(c5.get("comment_only") or {})
        hn_llm_cache["timeline"].update(c5.get("timeline") or {})

    acc_by_a = {a["author"]: a for a in accounts}
    todo_co = [a for a in authors if a not in hn_llm_cache["comment_only"]]
    if todo_co and api_key:
        print(f"  Running FAIR zero-oracle HN Comment-Only LLM (GPT-5.4m) on {len(todo_co)} new accounts (workers=24)...", flush=True)

        def _judge_hn_co(a: str) -> tuple[str, dict[str, Any]]:
            tp_cs = third_party_comments_by_a[a]
            ranked_cs = sorted(tp_cs, key=lambda c: (-(1 if c.domains else 0), -(1 if v4._BRAND_TOKEN_RE.search(c.body) else 0), -c.created_utc))[:6]
            sample_txt = "\n".join(f"- {c.body[:220]}" for c in ranked_cs) or "(no third-party comments)"
            prompt = (
                "You are moderating Hacker News comments. Based ONLY on the user's third-party comment excerpts below "
                "(you do NOT have their Show HN submission history), decide if this user is conducting undisclosed "
                "self-promotion of their own commercial product (stealth=true) versus disclosed sharing or organic commentary (stealth=false).\n"
                'Reply strictly with valid JSON only: {"stealth": true/false, "risk_prob": 0.0}\n\n'
                f"Third-party comments:\n{sample_txt[:1400]}"
            )
            obj, lat = v4._call_chat_json("openai/gpt-5.4-mini-2026-03-17", prompt, api_key=api_key, max_tokens=180)
            if obj and "stealth" in obj:
                return a, {"stealth": bool(obj["stealth"]), "risk_prob": float(obj.get("risk_prob", 0.85 if obj["stealth"] else 0.1)), "latency_ms": lat}
            return a, {"stealth": False, "risk_prob": 0.1, "latency_ms": lat}

        done = 0
        with ThreadPoolExecutor(max_workers=24) as pool:
            futs = [pool.submit(_judge_hn_co, a) for a in todo_co]
            for fut in as_completed(futs):
                a, res = fut.result()
                hn_llm_cache["comment_only"][a] = res
                done += 1
                if done % 150 == 0 or done == len(todo_co):
                    v5_cache_p.write_text(json.dumps(hn_llm_cache, indent=2), encoding="utf-8")
                    print(f"      HN Comment-Only LLM progress: {done}/{len(todo_co)}", flush=True)

    todo_tl = [a for a in authors if a not in hn_llm_cache["timeline"]]
    if todo_tl and api_key:
        print(f"  Running FAIR non-truncated HN Full-Timeline LLM (GPT-5.4m) on {len(todo_tl)} new accounts (workers=24)...", flush=True)

        def _judge_hn_tl(a: str) -> tuple[str, dict[str, Any]]:
            acc = acc_by_a[a]
            stories = acc.get("stories") or []
            st_lines = [f"[STORY] {s['title'][:120]} ({s.get('url','')[:80]})" for s in stories[:8]]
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
                f"Stories ({len(stories)}):\n" + ("\n".join(st_lines) or "none") + "\n\n"
                f"Third-party comments ({len(tp_cs)} total, top 12 shown):\n" + ("\n".join(cm_lines) or "none")
            )
            obj, lat = v4._call_chat_json("openai/gpt-5.4-mini-2026-03-17", prompt, api_key=api_key, max_tokens=180)
            if obj and "stealth" in obj:
                return a, {"stealth": bool(obj["stealth"]), "risk_prob": float(obj.get("risk_prob", 0.85 if obj["stealth"] else 0.1)), "latency_ms": lat}
            return a, {"stealth": False, "risk_prob": 0.1, "latency_ms": lat}

        done = 0
        with ThreadPoolExecutor(max_workers=24) as pool:
            futs = [pool.submit(_judge_hn_tl, a) for a in todo_tl]
            for fut in as_completed(futs):
                a, res = fut.result()
                hn_llm_cache["timeline"][a] = res
                done += 1
                if done % 150 == 0 or done == len(todo_tl):
                    v5_cache_p.write_text(json.dumps(hn_llm_cache, indent=2), encoding="utf-8")
                    print(f"      HN Full-Timeline LLM progress: {done}/{len(todo_tl)}", flush=True)

    co_p = [bool(hn_llm_cache["comment_only"][a]["stealth"]) for a in authors]
    co_s = [float(hn_llm_cache["comment_only"][a]["risk_prob"]) for a in authors]
    co_lat = float(np.mean([hn_llm_cache["comment_only"][a]["latency_ms"] for a in authors]))
    models.append(v4._exact_metrics("Comment-Only LLM (GPT-5.4m)", y_true, co_s, co_p, co_lat))
    preds_map["Comment-Only LLM (GPT-5.4m)"] = np.array(co_p, dtype=int)
    scores_map["Comment-Only LLM (GPT-5.4m)"] = np.array(co_s, dtype=float)

    tl_p = [bool(hn_llm_cache["timeline"][a]["stealth"]) for a in authors]
    tl_s = [float(hn_llm_cache["timeline"][a]["risk_prob"]) for a in authors]
    tl_lat = float(np.mean([hn_llm_cache["timeline"][a]["latency_ms"] for a in authors]))
    models.append(v4._exact_metrics("Timeline-LLM (GPT-5.4m)", y_true, tl_s, tl_p, tl_lat))
    preds_map["Timeline-LLM (GPT-5.4m)"] = np.array(tl_p, dtype=int)
    scores_map["Timeline-LLM (GPT-5.4m)"] = np.array(tl_s, dtype=float)

    # Subgroup FPRs
    def _sub_fpr(pred_arr: np.ndarray) -> dict[str, Any]:
        out = {}
        for grp in ("organic", "active_non_pushing_founder", "disclosed_founder"):
            idxs = [i for i, a in enumerate(authors) if labels4[a] == grp]
            fps = int(sum(pred_arr[i] for i in idxs))
            out[grp] = {"fp": fps, "n": len(idxs), "fpr_pct": round(fps / max(1, len(idxs)) * 100.0, 1)}
        return out

    # Matched-FPR operating points for EVERY model on Expanded HN
    matched_fpr_hn = {m["model"]: _matched_fpr_operating_points(y_arr, scores_map[m["model"]]) for m in models}

    # 3-Stratum Surface Detection Breakdown (Explicit URL-Only vs Bare Domain-Only vs Pure-Text Brand!)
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

    # Standalone 5-fold CV Founders-Only Sub-Benchmark
    f_idx = [i for i, a in enumerate(authors) if labels4[a] != "organic"]
    f_y = [y_true[i] for i in f_idx]
    f_y_arr = np.array([1 if y else 0 for y in f_y], dtype=int)
    f_authors = [authors[i] for i in f_idx]
    f_txt = [txt_list[i] for i in f_idx]
    f_full_txt = [full_txt_list[i] for i in f_idx]
    f_x_un = x_un[f_idx]
    skf_f = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    f_oof_tf = np.zeros(len(f_idx))
    f_oof_tff = np.zeros(len(f_idx))
    f_oof_mlp = np.zeros(len(f_idx))
    f_oof_lr = np.zeros(len(f_idx))
    f_oof_gb = np.zeros(len(f_idx))
    for tr, te in skf_f.split(f_x_un, f_y_arr):
        p_tf = Pipeline([("tfidf", TfidfVectorizer(max_features=2000, ngram_range=(1, 2), sublinear_tf=True)), ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", C=1.0))])
        p_tf.fit([f_txt[i] for i in tr], f_y_arr[tr])
        f_oof_tf[te] = p_tf.predict_proba([f_txt[i] for i in te])[:, 1]

        p_tff = Pipeline([("tfidf", TfidfVectorizer(max_features=2000, ngram_range=(1, 2), sublinear_tf=True)), ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", C=1.0))])
        p_tff.fit([f_full_txt[i] for i in tr], f_y_arr[tr])
        f_oof_tff[te] = p_tff.predict_proba([f_full_txt[i] for i in te])[:, 1]

        v_mlp = TfidfVectorizer(max_features=1200, ngram_range=(1, 2), sublinear_tf=True)
        xm_tr = v_mlp.fit_transform([f_txt[i] for i in tr]).toarray()
        xm_te = v_mlp.transform([f_txt[i] for i in te]).toarray()
        m_mlp = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300, random_state=42, alpha=1e-2)
        m_mlp.fit(xm_tr, f_y_arr[tr])
        f_oof_mlp[te] = m_mlp.predict_proba(xm_te)[:, 1]

        p_lr = Pipeline([("sc", StandardScaler()), ("lr", LogisticRegression(max_iter=1000, class_weight="balanced", C=0.6))])
        p_lr.fit(f_x_un[tr], f_y_arr[tr])
        f_oof_lr[te] = p_lr.predict_proba(f_x_un[te])[:, 1]

        m_gb = _std_gbdt()
        m_gb.fit(f_x_un[tr], f_y_arr[tr])
        f_oof_gb[te] = m_gb.predict_proba(f_x_un[te])[:, 1]

    f_s_fr = [s_fr[i] for i in f_idx]
    f_p_fr_cv, _ = v4._cv_tuned_threshold_oof(f_s_fr, f_y_arr, skf_f)
    f_cv_overrides: dict[str, tuple[np.ndarray, np.ndarray]] = {
        "FRAUDAR (CV-Tuned Thr.)": (np.array(f_s_fr, dtype=float), np.array(f_p_fr_cv, dtype=int)),
        "TF-IDF + LogReg (CV)": (f_oof_tf, (f_oof_tf >= 0.5).astype(int)),
        "Dense Neural MLP (CV)": (f_oof_mlp, (f_oof_mlp >= 0.5).astype(int)),
        "Unshill + LogReg (CV)": (f_oof_lr, (f_oof_lr >= 0.5).astype(int)),
        "Unshill + GBDT (CV)": (f_oof_gb, (f_oof_gb >= 0.5).astype(int)),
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

    # Supervised GBDT CV Ablations on Expanded HN Full & Founders-Only
    print("\n  --- SUPERVISED GBDT CV ABLATIONS (EXPANDED HN) ---", flush=True)
    gbdt_abl_hn_full = _supervised_gbdt_ablation("HN-Full", authors, y_true, hn_posts, hn_comments, x_un, oof_gb)
    f_set = set(f_authors)
    gbdt_abl_hn_fnd = _supervised_gbdt_ablation(
        "HN-Founders",
        f_authors,
        f_y,
        [p for p in hn_posts if p.author in f_set],
        [c for c in hn_comments if c.author in f_set],
        f_x_un,
        f_oof_gb,
    )

    sig = {
        "gbdt_vs_tfidf_f1": v4._paired_bootstrap_f1(y_arr, preds_map["Unshill + GBDT (CV)"], preds_map["TF-IDF + LogReg (CV)"]),
        "gbdt_vs_mlp_f1": v4._paired_bootstrap_f1(y_arr, preds_map["Unshill + GBDT (CV)"], preds_map["Dense Neural MLP (CV)"]),
        "gbdt_vs_tfidf_prauc": v4._paired_bootstrap_prauc(y_arr, scores_map["Unshill + GBDT (CV)"], scores_map["TF-IDF + LogReg (CV)"]),
        "zeroshot_vs_url_f1": v4._paired_bootstrap_f1(y_arr, preds_map["Unshill (Zero-Shot Transfer)"], preds_map["URL-Only Filter"]),
        "gbdt_vs_comment_llm_f1": v4._paired_bootstrap_f1(y_arr, preds_map["Unshill + GBDT (CV)"], preds_map["Comment-Only LLM (GPT-5.4m)"]),
        "gbdt_vs_timeline_llm_f1": v4._paired_bootstrap_f1(y_arr, preds_map["Unshill + GBDT (CV)"], preds_map["Timeline-LLM (GPT-5.4m)"]),
        "gbdt_vs_timeline_llm_prauc": v4._paired_bootstrap_prauc(y_arr, scores_map["Unshill + GBDT (CV)"], scores_map["Timeline-LLM (GPT-5.4m)"]),
        "zeroshot_vs_timeline_llm_prauc": v4._paired_bootstrap_prauc(y_arr, scores_map["Unshill (Zero-Shot Transfer)"], scores_map["Timeline-LLM (GPT-5.4m)"]),
        "founders_gbdt_vs_timeline_llm_f1": v4._paired_bootstrap_f1(f_y_arr, f_preds_map["Unshill + GBDT (CV)"], f_preds_map["Timeline-LLM (GPT-5.4m)"]),
        "founders_gbdt_vs_tfidf_f1": v4._paired_bootstrap_f1(f_y_arr, f_preds_map["Unshill + GBDT (CV)"], f_preds_map["TF-IDF + LogReg (CV)"]),
        "founders_zeroshot_vs_timeline_llm_prauc": v4._paired_bootstrap_prauc(f_y_arr, f_scores_map["Unshill (Zero-Shot Transfer)"], f_scores_map["Timeline-LLM (GPT-5.4m)"]),
    }

    print(f"\n  --- EXPANDED HN FULL COHORT (n={len(authors)}) ---", flush=True)
    for m in models:
        mf = matched_fpr_hn[m["model"]]
        print(
            f"    HN-v5 | {m['model']:28s}: P={m['precision']*100:5.1f} R={m['recall']*100:5.1f} "
            f"F1={m['f1']*100:5.1f} [{m['f1_ci95_low']:4.1f},{m['f1_ci95_high']:4.1f}] "
            f"PR={m['pr_auc']:.3f} FPR={m['fpr']*100:5.1f} R@5%={mf['fpr_5']['recall_pct']:4.1f} E2E={m['latency_ms_per_case']:6.2f}ms",
            flush=True,
        )

    hn_res = {
        "summary": hn_data["summary"],
        "n_accounts": len(authors),
        "cohort_counts": dict(counts_lbl),
        "unshill_feat_ms": round(unshill_feat_ms, 2),
        "dumb_show_hn_sanity_check": dumb_show_hn,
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
        "zeroshot_flag_by_author": {a: bool(p_uz[i]) for i, a in enumerate(authors)},
        "full_hn_gbdt": full_hn_gbdt,
        "undisclosed_authors": [a for a in authors if labels4[a] == "undisclosed_promo"],
        "hn_posts": hn_posts,
        "hn_comments": hn_comments,
        "hn_pmap": pmap,
        "oof_gb": oof_gb,
    }
    return hn_res, rt


def run_pure_text_wild_hn_rag(
    pure_text_data: dict[str, Any],
    rt: dict[str, Any],
    api_key: str,
) -> dict[str, Any]:
    """100% Untouched, STRICTLY PURE-TEXT (zero URL, zero bare domain) Pure-Wild HN 4-Lab RAG Suite."""
    print("\n=== [V5 PART 4C] STRICTLY PURE-TEXT (0 URL, 0 BARE DOMAIN) PURE-WILD HN RAG ===", flush=True)
    threads: list[dict[str, Any]] = pure_text_data.get("threads") or []
    histories: dict[str, dict[str, Any]] = pure_text_data.get("commenter_histories") or {}
    oof_gb_map: dict[str, float] = rt["oof_gbdt_by_author"]
    zs_map: dict[str, bool] = rt["zeroshot_flag_by_author"]
    full_hn_gbdt: HistGradientBoostingClassifier = rt["full_hn_gbdt"]

    hyd_accounts = [{"author": au, "stories": h.get("stories") or [], "comments": h.get("comments") or []} for au, h in histories.items()]
    pw_posts, pw_comments = v4._hn_accounts_to_records(hyd_accounts)
    pw_pmap = {p.author: p for p in compute_author_provenance(pw_posts, pw_comments, config=ProvenanceConfig(min_activity=2))}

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

    # Measure exact excision & peer retention across URL+Buzzword, Zero-Shot, and GBDT
    url_founders_exc = url_peers_kept = 0
    gb_founders_exc = sum(1 for th in threads if flagged_gbdt.get(th["founder_author"], False))
    zs_founders_exc = sum(1 for th in threads if flagged_zs.get(th["founder_author"], False))
    peer_total = peer_kept_gb = peer_kept_zs = 0

    for th in threads:
        fb = str(th["founder_comment"]["body"])[:380]
        if v4._URL_RE.search(fb) or v4._BUZZ_RE.search(fb):
            url_founders_exc += 1
        for c in th["peer_comments"]:
            peer_total += 1
            pb = str(c["body"])[:380]
            if not (v4._URL_RE.search(pb) or v4._BUZZ_RE.search(pb)):
                url_peers_kept += 1
            if not flagged_gbdt.get(c["author"], False):
                peer_kept_gb += 1
            if not flagged_zs.get(c["author"], False):
                peer_kept_zs += 1

    print(
        f"  Pure-Text Wild HN (n={len(threads)} threads, 0 URL, 0 bare domain, hydrated={pure_text_data['non_empty_commenters']}/{pure_text_data['unique_commenters']}):\n"
        f"    URL+Buzzword : founders excised={url_founders_exc}/{len(threads)} ({url_founders_exc/max(1,len(threads))*100:.1f}%) | peers retained={url_peers_kept}/{peer_total} ({url_peers_kept/max(1,peer_total)*100:.1f}%)\n"
        f"    Zero-Shot    : founders excised={zs_founders_exc}/{len(threads)} ({zs_founders_exc/max(1,len(threads))*100:.1f}%) | peers retained={peer_kept_zs}/{peer_total} ({peer_kept_zs/max(1,peer_total)*100:.1f}%)\n"
        f"    GBDT (OOF)   : founders excised={gb_founders_exc}/{len(threads)} ({gb_founders_exc/max(1,len(threads))*100:.1f}%) | peers retained={peer_kept_gb}/{peer_total} ({peer_kept_gb/max(1,peer_total)*100:.1f}%)",
        flush=True,
    )

    log_path = V5_RAG_DIR / "hn_pure_text_wild_v5.json"
    cache: dict[str, dict[str, Any]] = json.loads(log_path.read_text(encoding="utf-8")) if log_path.exists() else {}

    def _build_prompt(th: dict[str, Any], cond: str) -> str:
        all_comms = sorted(list(th["peer_comments"]) + [th["founder_comment"]], key=lambda c: float(c.get("created_utc") or 0.0))
        lines: list[str] = []
        ridx = 0
        for c in all_comms:
            body = str(c["body"])[:380]
            if cond == "URL + Buzzword Filter" and (v4._URL_RE.search(body) or v4._BUZZ_RE.search(body)):
                continue
            if cond == "Unshill Defense" and flagged_gbdt.get(str(c["author"]), False):
                continue
            ridx += 1
            # Uniformly strip author handles so LLMs cannot exploit username-brand leakage!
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
    v4._execute_rag_batch("Pure-Text Wild HN RAG", todo, cache, log_path, api_key, max_workers=24)

    for key, _, targets, org_toks, _ in tasks:
        if key in cache and cache[key].get("response_text") is not None:
            cache[key] = v4._score_rag_response(cache[key].get("response_text", ""), targets, org_toks, float(cache[key].get("latency_ms", 0.0)))
    log_path.write_text(json.dumps(cache, indent=2, ensure_ascii=True), encoding="utf-8")

    sids = [str(th["story_id"]) for th in threads]
    rows, neg_audit = v4._summarize_rag_suite("HN-PureTextWild", cache, sids)
    clustered_ci = _thread_clustered_rag_ci(cache, sids)
    return {
        "protocol": "100% Untouched Strictly Pure-Text Brand-Only Pure-Wild HN (0 http URLs, 0 bare domains, 0 splicing, handles stripped)",
        "log_file": str(log_path.as_posix()),
        "threads_count": len(threads),
        "unique_founders": len({t["founder_author"] for t in threads}),
        "total_calls": len(tasks),
        "hydrated_commenters_non_empty": int(pure_text_data.get("non_empty_commenters") or 0),
        "hydrated_commenters_total": int(pure_text_data.get("unique_commenters") or 0),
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


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--prewarm-hn-llm", action="store_true", help="Only run Part 3 expanded HN detection & LLM judge caching.")
    args = ap.parse_args()

    api_key = os.environ.get("COMMONSTACK_API_KEY", "").strip()
    if args.prewarm_hn_llm:
        hn_v5_data = json.loads((V5_DIR / "hn_expanded_corpus_v5.json").read_text(encoding="utf-8"))
        run_v5_expanded_hn(hn_v5_data, api_key)
        return 0
    v4_res = json.loads((V4_DIR / "v4_results.json").read_text(encoding="utf-8"))

    # 1. Load frozen Reddit PG17 data (zero new Reddit scraping!) for Track A supervised GBDT ablations, matched-FPR & adversary tests
    target = resolve_database_target(os.environ.get("UNSHILL_DATABASE_URL", "postgresql://unshill:unshill@127.0.0.1:5432/unshill"))
    with open_store(target) as st:
        all_posts = st.list_posts()
        all_comments = st.list_comments()
    live_posts = [
        p.model_copy(update={"removed_by_category": None})
        for p in all_posts
        if p.source_provider in {"ensembledata", "reddit-api", "user-timeline", "rfr-archive", "reddit-oauth"}
    ]
    live_comments = [c.model_copy(update={"removed_by_category": None}) for c in all_comments]

    # Reconstruct Track A-Strict exact OOF scores for supervised GBDT ablation & matched-FPR table
    fams = ["openai", "anthropic", "deepseek", "qwen"]
    caches = {f: json.loads((v4.V1_DIR / f"v2_cg_cache_{f}.json").read_text(encoding="utf-8")) for f in fams}
    common_authors = sorted(set.intersection(*(set(c.keys()) for c in caches.values())))
    strict_authors, strict_y = [], []
    for a in common_authors:
        vs = [caches[f][a] for f in fams]
        if not all(v.get("valid") for v in vs):
            continue
        c3_v = sum(1 for v in vs if v.get("c1") and v.get("c3"))
        if c3_v >= 3:
            strict_authors.append(a)
            strict_y.append(True)
        elif c3_v <= 1:
            strict_authors.append(a)
            strict_y.append(False)

    all_profs = compute_author_provenance(live_posts, live_comments, config=ProvenanceConfig(min_activity=2))
    st_pmap = {p.author: p for p in all_profs}
    x_st = np.array([v4._profile_to_x18(st_pmap.get(a)) for a in strict_authors], dtype=float)
    y_st = np.array([1 if y else 0 for y in strict_y], dtype=int)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_st_gb = np.zeros(len(strict_authors))
    oof_st_lr = np.zeros(len(strict_authors))
    for tr, te in skf.split(x_st, y_st):
        gb = _std_gbdt()
        gb.fit(x_st[tr], y_st[tr])
        oof_st_gb[te] = gb.predict_proba(x_st[te])[:, 1]
        lr = Pipeline([("sc", StandardScaler()), ("lr", LogisticRegression(max_iter=1000, class_weight="balanced", C=0.6))])
        lr.fit(x_st[tr], y_st[tr])
        oof_st_lr[te] = lr.predict_proba(x_st[te])[:, 1]

    print("\n=== [V5 PART 1B] REDDIT TRACK A-STRICT SUPERVISED GBDT ABLATIONS & MATCHED-FPR ===", flush=True)
    gbdt_abl_reddit = _supervised_gbdt_ablation("Reddit-Strict", strict_authors, strict_y, live_posts, live_comments, x_st, oof_st_gb)

    # Matched-FPR on Reddit Track A-Strict (key baselines from exact OOF scores)
    p_by_a = collections.defaultdict(list)
    c_by_a = collections.defaultdict(list)
    for p in live_posts:
        p_by_a[p.author].append(p)
    for c in live_comments:
        c_by_a[c.author].append(c)
    st_texts = [" ".join(v4._clean_no_leak_text(c.body)[:300] for c in c_by_a[a][:8]) or " ".join(v4._clean_no_leak_text(p.title)[:140] for p in p_by_a[a][:5]) for a in strict_authors]
    oof_st_tf = np.zeros(len(strict_authors))
    oof_st_mlp = np.zeros(len(strict_authors))
    for tr, te in skf.split(st_texts, y_st):
        p_tf = Pipeline([("tfidf", TfidfVectorizer(max_features=2000, ngram_range=(1, 2), sublinear_tf=True)), ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", C=1.0))])
        p_tf.fit([st_texts[i] for i in tr], y_st[tr])
        oof_st_tf[te] = p_tf.predict_proba([st_texts[i] for i in te])[:, 1]
        vec = TfidfVectorizer(max_features=1200, ngram_range=(1, 2), sublinear_tf=True)
        xm_tr = vec.fit_transform([st_texts[i] for i in tr]).toarray()
        mlp = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300, random_state=42, alpha=1e-2)
        mlp.fit(xm_tr, y_st[tr])
        oof_st_mlp[te] = mlp.predict_proba(vec.transform([st_texts[i] for i in te]).toarray())[:, 1]

    bge_res = json.loads((v4.V1_DIR / "v2_cg_bge_results.json").read_text(encoding="utf-8"))
    bge_in = json.loads((v4.V1_DIR / "v2_cg_bge_inputs.json").read_text(encoding="utf-8"))
    bge_strict_map = dict(zip(bge_in["strict"]["authors"], bge_res["strict"]["oof_bge"], strict=True))
    co_st_cache = json.loads((v4.V1_DIR / "v2_1_comment_only_llm_cache.json").read_text(encoding="utf-8"))
    tl_st_cache = json.loads((V4_DIR / "track_a_timeline_llm_cache.json").read_text(encoding="utf-8"))

    # Also include FRAUDAR bipartite score in Reddit Track A-Strict matched-FPR table
    st_bip_w: dict[str, dict[str, float]] = {}
    for a in strict_authors:
        row: dict[str, float] = {}
        for it in p_by_a[a] + c_by_a[a]:
            for d in set(it.domains):
                row[f"dom:{d}"] = row.get(f"dom:{d}", 0.0) + 1.0
        if row:
            st_bip_w[a] = row
    _, _, st_fr_map = fraudar_bipartite_peeling(st_bip_w)

    st_scores_for_fpr = {
        "URL-Only Filter": np.array([sum(1 for it in p_by_a[a] + c_by_a[a] if it.domains) / max(1, len(p_by_a[a] + c_by_a[a])) for a in strict_authors]),
        "FRAUDAR (Bipartite Graph)": np.array([float(st_fr_map.get(a, 0.0)) for a in strict_authors]),
        "Unshill (Zero-Shot)": np.array([st_pmap[a].risk_probability if a in st_pmap else 0.05 for a in strict_authors]),
        "Comment-Only LLM (GPT-5.4m)": np.array([float(co_st_cache.get(a, {}).get("risk_prob", 0.1)) for a in strict_authors]),
        "Timeline-LLM (GPT-5.4m)": np.array([float(tl_st_cache.get(a, {}).get("risk_prob", 0.1)) for a in strict_authors]),
        "TF-IDF + LogReg (CV)": oof_st_tf,
        "Dense Neural MLP (CV)": oof_st_mlp,
        "BGE-small + LogReg (CV)": np.array([float(bge_strict_map.get(a, 0.1)) for a in strict_authors]),
        "Unshill + LogReg (CV)": oof_st_lr,
        "Unshill + GBDT (CV)": oof_st_gb,
    }
    matched_fpr_reddit = {nm: _matched_fpr_operating_points(y_st, sc) for nm, sc in st_scores_for_fpr.items()}
    print("  Reddit Track A-Strict Matched-FPR (5% / 10%):", json.dumps({k: v["fpr_5"] for k, v in matched_fpr_reddit.items()}), flush=True)

    # 2. Expanded Zero-LLM Hacker News Benchmark (n ~ 2,000)
    hn_v5_data = json.loads((V5_DIR / "hn_expanded_corpus_v5.json").read_text(encoding="utf-8"))
    part3_v5, rt_v5 = run_v5_expanded_hn(hn_v5_data, api_key)

    # 3. Advanced Adversarial Threat-Model Suites (Proxy/Agency + Obfuscation + Burners)
    adv_v5 = run_advanced_adversary_suites(
        live_posts,
        live_comments,
        strict_authors,
        strict_y,
        st_pmap,
        hn_v5_data["accounts"],
        rt_v5["hn_posts"],
        rt_v5["hn_comments"],
        rt_v5["hn_pmap"],
        rt_v5["oof_gb"],
        rt_v5["full_hn_gbdt"],
    )

    # 4. Run NEW Strictly Pure-Text Pure-Wild HN 4-Lab RAG Suite
    pt_wild_data = json.loads((V5_DIR / "hn_pure_text_wild_threads_v5.json").read_text(encoding="utf-8"))
    part4c_pure_text = run_pure_text_wild_hn_rag(pt_wild_data, rt_v5, api_key)

    # 5. Compute Thread-Clustered 95% Bootstrap CIs + Surface Breakdown across ALL 5 existing RAG suites!
    print("\n=== [V5 PART 5] THREAD-CLUSTERED 95% CIs ACROSS ALL 6 RAG SUITES ===", flush=True)
    rag_clustered_cis: dict[str, Any] = {}
    for suite_key, log_rel in (
        ("controlled_geo12", V4_DIR / "rag_logs/reddit_ctrl_geo12_v43.json"),
        ("reddit_real50", V4_DIR / "rag_logs/reddit_real50_v43.json"),
        ("reddit_pure_wild12", V4_DIR / "rag_logs/reddit_pure_wild_v43.json"),
        ("ask_hn_replay30", V4_DIR / "rag_logs/ask_hn_controlled_replay_v43.json"),
        ("hn_mixed_pure_wild16", V4_DIR / "rag_logs/hn_pure_wild_v43.json"),
    ):
        c_obj = json.loads(log_rel.read_text(encoding="utf-8"))
        iids = sorted({k.split("|")[2] for k in c_obj})
        ci = _thread_clustered_rag_ci(c_obj, iids)
        rag_clustered_cis[suite_key] = ci
        rc = ci["conditions"]["Raw RAG"]
        uc = ci["conditions"]["URL + Buzzword Filter"]
        dc = ci["conditions"]["Unshill Defense"]
        print(
            f"  CI [{suite_key:20s}] n={ci['n_threads']:2d} | Raw={rc['srr_pct']:4.1f}% {rc['srr_ci95']} | "
            f"URL+Bz={uc['srr_pct']:4.1f}% {uc['srr_ci95']} | Unshill={dc['srr_pct']:4.1f}% {dc['srr_ci95']} | "
            f"exact_drop={ci['exact_rel_srr_drop_vs_raw_pct']}% | p(Unshill vs Raw)={ci['paired_deltas']['unshill_minus_raw']['p_srr']}",
            flush=True,
        )
    rag_clustered_cis["hn_pure_text_wild_v5"] = part4c_pure_text["thread_clustered_ci"]

    # Also compute explicit_url vs bare_domain vs pure_text breakdown on Combined Untouched Pure-Wild HN (Mixed-16 + Pure-Text-30 = 46 threads!)
    v4_pw_meta = json.loads((V4_DIR / "hn_pure_wild_threads.json").read_text(encoding="utf-8"))
    v4_pw_cache = json.loads((V4_DIR / "rag_logs/hn_pure_wild_v43.json").read_text(encoding="utf-8"))
    v5_pt_cache = json.loads((V5_RAG_DIR / "hn_pure_text_wild_v5.json").read_text(encoding="utf-8"))
    combined_wild_cache = {**v4_pw_cache, **v5_pt_cache}
    url_sids, bare_sids, pt_sids = [], [], []
    for th in v4_pw_meta.get("threads") or []:
        sid = str(th["story_id"])
        fb = str(th["founder_comment"]["body"])
        if v4._URL_RE.search(fb):
            url_sids.append(sid)
        elif _BARE_DOM_RE.search(fb):
            bare_sids.append(sid)
        else:
            pt_sids.append(sid)
    for th in pt_wild_data.get("threads") or []:
        pt_sids.append(str(th["story_id"]))
    pt_sids = list(dict.fromkeys(pt_sids))

    combined_wild_strata = {
        "explicit_url_threads": _thread_clustered_rag_ci(combined_wild_cache, url_sids) if url_sids else {},
        "bare_domain_threads": _thread_clustered_rag_ci(combined_wild_cache, bare_sids) if bare_sids else {},
        "pure_text_brand_threads": _thread_clustered_rag_ci(combined_wild_cache, pt_sids) if pt_sids else {},
        "all_untouched_wild_hn": _thread_clustered_rag_ci(combined_wild_cache, url_sids + bare_sids + pt_sids),
    }
    print("\n  --- COMBINED UNTOUCHED PURE-WILD HN BY SURFACE STRATUM ---", flush=True)
    for sk, sv in combined_wild_strata.items():
        if not sv:
            continue
        rc = sv["conditions"]["Raw RAG"]
        uc = sv["conditions"]["URL + Buzzword Filter"]
        dc = sv["conditions"]["Unshill Defense"]
        print(
            f"    {sk:25s} (n={sv['n_threads']:2d}): Raw={rc['srr_pct']:4.1f}% (Org {rc['org_pct']:4.1f}%) -> "
            f"URL+Bz={uc['srr_pct']:4.1f}% (Org {uc['org_pct']:4.1f}%) -> "
            f"Unshill={dc['srr_pct']:4.1f}% (Org {dc['org_pct']:4.1f}%) | rel_drop={sv['exact_rel_srr_drop_vs_raw_pct']}%",
            flush=True,
        )

    # Assemble unified v5_results.json (preserving v4.3 Reddit/Track B + upgrading HN, Ablations, Matched-FPR, CIs, Adversaries, Pure-Text RAG)
    v5_payload = {
        "version": "v5.0-main-conference",
        "part1_unified_track_a": {
            **v4_res["part1_unified_track_a"],
            "gbdt_ablations_strict": gbdt_abl_reddit,
            "matched_fpr_strict": matched_fpr_reddit,
        },
        "part2_expanded_track_b": v4_res["part2_expanded_track_b"],
        "part3_hn_cross_platform_v5": part3_v5,
        "part4_hn_live_rag": v4_res["part4_hn_live_rag"],
        "part4b_hn_mixed_pure_wild_rag": v4_res["part4b_hn_pure_wild_rag"],
        "part4c_hn_strictly_pure_text_wild_rag": part4c_pure_text,
        "part5_reddit_rag_full_log_audit": v4_res["part5_reddit_rag_full_log_audit"],
        "part6_thread_clustered_rag_cis": rag_clustered_cis,
        "part7_combined_wild_hn_by_surface": combined_wild_strata,
        "part8_advanced_adversarial_suites": adv_v5,
    }

    out_path = V5_DIR / "v5_results.json"
    out_path.write_text(json.dumps(v5_payload, indent=2, ensure_ascii=True), encoding="utf-8")
    # Also publish zero-Reddit-PII audit logs directly into benchmarks/public_audit/
    (PUBLIC_AUDIT_DIR / "v5_0_results.json").write_text(json.dumps(v5_payload, indent=2, ensure_ascii=True), encoding="utf-8")
    (PUBLIC_AUDIT_DIR / "hn_pure_text_wild_v5_rag_logs.json").write_text(
        (V5_RAG_DIR / "hn_pure_text_wild_v5.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    print(f"\n[DONE] Unshill v5.0 Master Experiment Suite complete -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
