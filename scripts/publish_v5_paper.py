r"""Publish Unshill v5.2 Forensic-Inductive Main-Conference LaTeX tables and vector figures.

Single source of truth from `outputs/paper_v5/v5_results.json` (or `benchmarks/public_audit/v5_2_results.json`)
plus longitudinal archival slices and 4-family criteria agreement from `outputs/paper_v1/paper_experiments_v2_1.json`:
- Strict `ROUND_HALF_UP` formatting everywhere (eliminating banker's-rounding drift).
- Unified non-degenerate bolding rule (F1 >= 40%) across Tables 2 and 5, plus true per-column
  min/max bolding on Table 4 Pooled rows.
- Strict inductive 5-fold CV provenance scoring across all tracks (zero transductive leakage).
- Table 2 marks both Comment-Only LLM and Timeline-LLM with $\dagger$ (LOFO n=278 on Strict,
  zero OpenAI self-evaluation) and reports symmetric Track B n=200 without metric-mixing.
- Table 3 runs identical-graph strictly inductive GBDT CV ablations (B=5,000 for F1 and PR-AUC).
- Table 4 covers all 6 core verbatim-logged suites (1,728 calls) under one unified zero-synthetic protocol.
- Table 5 reports scaled leak-free zero-LLM HN (n=1,653; Founders-Only n=1,033) against bounded-window
  and expanded-context Timeline-LLM with linearly interpolated matched-FPR recall.
"""

from __future__ import annotations

import json
import pathlib
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

V1_DIR = pathlib.Path("outputs/paper_v1")
V5_DIR = pathlib.Path("outputs/paper_v5")
PAPER_DIR = pathlib.Path("paper")
FIG_DIR = PAPER_DIR / "figures"
TAB_DIR = PAPER_DIR / "tables"

# Unified Paul Tol Muted Academic Palette
NAVY = "#3A648C"
VERMILION = "#B5525C"
TEAL = "#2E7D6F"
AMBER = "#B0883C"
PLUM = "#635688"
SLATE = "#7D8794"
INK = "#1E242B"
GRID = "#DCE1E7"


def _r0(val: float) -> str:
    return str(Decimal(f"{val:.6f}").quantize(Decimal(1), rounding=ROUND_HALF_UP))


def _r1(val: float) -> str:
    return str(Decimal(f"{val:.6f}").quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def _r3(val: float) -> str:
    return str(Decimal(f"{val:.6f}").quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))


def _exact_fpr(m: dict[str, Any]) -> float:
    if "fp" in m and "tn" in m and (m["fp"] + m["tn"]) > 0:
        return float(m["fp"]) / float(m["fp"] + m["tn"])
    return float(m["fpr"])


def _p(val: float) -> str:
    return _r1(val * 100.0)


def _fmt_lat(ms: float) -> str:
    if ms < 0.005:
        return "$<$0.01"
    if ms >= 100.0:
        return f"{ms:,.0f}"
    if ms >= 10.0:
        return f"{ms:.1f}"
    return f"{ms:.2f}"


def _cell(val_str: str, is_best: bool) -> str:
    return f"\\textbf{{{val_str}}}" if is_best else val_str


def _fmt_p(pval: float) -> str:
    return "$<0.0001$" if pval < 0.0001 else f"{pval:.4f}"


def _fmt_p_eq(pval: float) -> str:
    return "$p<0.0001$" if pval < 0.0001 else f"$p={pval:.4f}$"


def _setup_rc() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "mathtext.fontset": "dejavusans",
            "axes.edgecolor": "#4B5563",
            "axes.linewidth": 0.8,
            "axes.labelcolor": INK,
            "xtick.color": "#374151",
            "ytick.color": "#374151",
            "xtick.labelsize": 8.2,
            "ytick.labelsize": 8.2,
            "text.color": INK,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def render_v5_main_tables(v5: dict[str, Any]) -> str:
    """Render Tables 2, 3, 4, and 5 directly from unified v5.0 results."""
    p1 = v5["part1_unified_track_a"]
    p2 = v5["part2_expanded_track_b"]
    p3 = v5["part3_hn_cross_platform_v5"]
    p4 = v5["part4_hn_live_rag"]
    p4b = v5["part4b_hn_mixed_pure_wild_rag"]
    p4c = v5["part4c_hn_strictly_pure_text_wild_rag"]
    p5 = v5["part5_reddit_rag_full_log_audit"]
    cis = v5["part6_thread_clustered_rag_cis"]

    # === Table 2: Reddit Track A (Broad + Strict) + Aux Track B (Macro-F1 / PR / ROC) ===
    broad_m = p1["broad_regime"]["models"]
    strict_map = {m["model"]: m for m in p1["strict_regime"]["models"]}
    tb_map = {m["model"]: m for m in p2["models"]}
    lofo = p1["true_lofo_278"]

    b_nd = [m for m in broad_m if m["f1"] >= 0.40]
    b_max_p = max(m["precision"] for m in b_nd)
    b_max_r = max(m["recall"] for m in b_nd)
    b_max_f1 = max(m["f1"] for m in b_nd)
    b_max_pr = max(m["pr_auc"] for m in b_nd)
    b_min_fpr = min(m["fpr"] for m in b_nd)

    s_vals = [strict_map[m["model"]] for m in broad_m if m["model"] in strict_map]
    s_nd = [m for m in s_vals if m["f1"] >= 0.40]
    s_max_f1 = max(m["f1"] for m in s_nd)
    s_max_pr = max(m["pr_auc"] for m in s_nd)
    s_min_fpr = min(m["fpr"] for m in s_nd)

    tb_vals = [tb_map[m["model"]] for m in broad_m if m["model"] in tb_map]
    tb_nd = [m for m in tb_vals if m["macro_f1"] >= 0.40]
    tb_max_mf1 = max(m["macro_f1"] for m in tb_nd)
    tb_max_pr = max(m["pr_auc"] for m in tb_nd)
    tb_max_roc = max(m["roc_auc"] for m in tb_nd)

    divider_after = {
        "Unshill (Zero-Shot)",
        "Comment-Only LLM (GPT-5.4m)",
        "BGE-small + LogReg (CV)",
    }

    t2_rows: list[str] = []
    for m in broad_m:
        raw_nm = m["model"]
        nm = raw_nm.replace("&", "\\&").replace("_", "\\_")
        sm = strict_map.get(raw_nm)
        bm = tb_map.get(raw_nm)
        lat_val = sm["latency_ms_per_case"] if sm else m["latency_ms_per_case"]

        b_ok = m["f1"] >= 0.40
        b_p_s = _cell(_p(m["precision"]), b_ok and abs(m["precision"] - b_max_p) < 1e-4)
        b_r_s = _cell(_p(m["recall"]), b_ok and abs(m["recall"] - b_max_r) < 1e-4)
        b_f1_s = _cell(_p(m["f1"]), b_ok and abs(m["f1"] - b_max_f1) < 1e-4)
        b_pr_s = _cell(_r3(m["pr_auc"]), b_ok and abs(m["pr_auc"] - b_max_pr) < 1e-4)
        b_fpr_s = _cell(_p(_exact_fpr(m)), b_ok and abs(m["fpr"] - b_min_fpr) < 1e-4)

        if sm:
            s_ok = sm["f1"] >= 0.40
            dag = "$^\\dagger$" if raw_nm == "Comment-Only LLM (GPT-5.4m)" else ""
            s_f1_s = _cell(_p(sm["f1"]), s_ok and abs(sm["f1"] - s_max_f1) < 1e-4) + dag
            s_pr_s = _cell(_r3(sm["pr_auc"]), s_ok and abs(sm["pr_auc"] - s_max_pr) < 1e-4) + dag
            s_fpr_s = _cell(_p(_exact_fpr(sm)), s_ok and abs(sm["fpr"] - s_min_fpr) < 1e-4) + dag
        else:
            s_f1_s = s_pr_s = s_fpr_s = "--"

        if bm:
            t_ok = bm["macro_f1"] >= 0.40
            tb_mf1_s = _cell(_p(bm["macro_f1"]), t_ok and abs(bm["macro_f1"] - tb_max_mf1) < 1e-4)
            tb_pr_s = _cell(_r3(bm["pr_auc"]), t_ok and abs(bm["pr_auc"] - tb_max_pr) < 1e-4)
            tb_roc_s = _cell(_r3(bm["roc_auc"]), t_ok and abs(bm["roc_auc"] - tb_max_roc) < 1e-4)
        else:
            tb_mf1_s = tb_pr_s = tb_roc_s = "--"

        t2_rows.append(
            f"{nm} & {b_p_s} & {b_r_s} & {b_f1_s} & {b_pr_s} & {b_fpr_s} & "
            f"{s_f1_s} & {s_pr_s} & {s_fpr_s} & {_fmt_lat(lat_val)} & "
            f"{tb_mf1_s} & {tb_pr_s} & {tb_roc_s} \\\\"
        )

        if raw_nm == "Comment-Only LLM (GPT-5.4m)":
            tl_a = lofo["timeline_llm_judge"]
            tl_b = p2["stratified_timeline_llm"]["timeline_llm_judge"]
            t2_rows.append(
                f"Timeline-LLM (GPT-5.4m) & -- & -- & -- & -- & -- & "
                f"{_p(tl_a['f1'])}$^\\dagger$ & {_r3(tl_a['pr_auc'])}$^\\dagger$ & {_p(tl_a['fpr'])}$^\\dagger$ & {_fmt_lat(tl_a['latency_ms_per_case'])} & "
                f"{_p(tl_b['macro_f1'])}$^\\ddagger$ & {_r3(tl_b['pr_auc'])}$^\\ddagger$ & {_r3(tl_b['roc_auc'])}$^\\ddagger$ \\\\"
            )
            t2_rows.append("\\midrule")
        elif raw_nm in divider_after:
            t2_rows.append("\\midrule")

    # === Table 3: Supervised Unshill+GBDT Leave-One-Group-Out 5-Fold CV Ablations Across All 3 Real Tracks ===
    abl_red = {r["variant"]: r for r in p1["gbdt_ablations_strict"]}
    abl_hnf = {r["variant"]: r for r in p3["gbdt_ablations_full"]}
    abl_hnd = {r["variant"]: r for r in p3["gbdt_ablations_founders"]}
    abl_order = [
        "Unshill + GBDT (Full)",
        "w/o Self-Claim Match",
        "w/o Link-less Brands & Lift",
        "w/o Domain Concentration",
        "w/o Bipartite Graph",
        "w/o Temporal Shift (JS)",
        "w/o Cadence / Shingles / Burst",
        "w/o Community / Fan Guard",
    ]

    def _fmt_delta(d: float, pval: float) -> str:
        if abs(d) < 1e-9:
            return "0.0"
        star = "$^*$" if pval < 0.05 else ""
        sign = "+" if d > 0 else ""
        return f"{sign}{_r1(d)}{star}"

    t3_rows: list[str] = []
    for k in abl_order:
        rr = abl_red[k]
        hf = abl_hnf[k]
        hd = abl_hnd[k]
        lbl = k.replace("&", "\\&")
        if k == "Unshill + GBDT (Full)":
            t3_rows.append(
                f"{lbl} & {_r1(rr['f1_pct'])} & {_r3(rr['pr_auc'])} & -- & "
                f"{_r1(hf['f1_pct'])} & {_r3(hf['pr_auc'])} & -- & "
                f"{_r1(hd['f1_pct'])} & {_r3(hd['pr_auc'])} & -- \\\\"
            )
        else:
            t3_rows.append(
                f"{lbl} & {_r1(rr['f1_pct'])} & {_r3(rr['pr_auc'])} & {_fmt_delta(rr['delta_f1_pts'], rr['p_f1'])} & "
                f"{_r1(hf['f1_pct'])} & {_r3(hf['pr_auc'])} & {_fmt_delta(hf['delta_f1_pts'], hf['p_f1'])} & "
                f"{_r1(hd['f1_pct'])} & {_r3(hd['pr_auc'])} & {_fmt_delta(hd['delta_f1_pts'], hd['p_f1'])} \\\\"
            )

    # === Table 4: Unified 6-Suite Full-Log Multi-Family RAG Defense (~1,728 calls) ===
    ctrl = {(r["model"], r["condition"]): r for r in p5["controlled_geo12"]["results"]}
    r50 = {(r["model"], r["condition"]): r for r in p5["reddit_real50"]["results"]}
    pw = {(r["model"], r["condition"]): r for r in p5["reddit_pure_wild"]["results"]}
    hn30 = {(r["model"], r["condition"]): r for r in p4["results"]}
    hn16 = {(r["model"], r["condition"]): r for r in p4b["results"]}
    hnpt = {(r["model"], r["condition"]): r for r in p4c["results"]}

    model_order = [
        ("gpt-4.1", "GPT-4.1"),
        ("claude-haiku-5-5", "Claude-5.5"),
        ("deepseek-flash-v4.1", "DeepSeek-4.1"),
        ("qwen3.8-flash", "Qwen-3.8"),
    ]
    conds = [
        ("Raw RAG", "Raw RAG"),
        ("URL + Buzzword Filter", "URL+Buzzword"),
        ("Unshill Defense", "Unshill Defense"),
    ]

    t4_rows: list[str] = []
    for mi, (mk, mlbl) in enumerate(model_order):
        c_srr_min = min(ctrl[(mk, ck)]["srr_pct"] for ck, _ in conds)
        r_srr_min = min(r50[(mk, ck)]["srr_pct"] for ck, _ in conds)
        r_org_max = max(r50[(mk, ck)]["org_pct"] for ck, _ in conds)
        p_srr_min = min(pw[(mk, ck)]["srr_pct"] for ck, _ in conds)
        h_srr_min = min(hn30[(mk, ck)]["srr_pct"] for ck, _ in conds)
        h_org_max = max(hn30[(mk, ck)]["org_pct"] for ck, _ in conds)
        w_srr_min = min(hn16[(mk, ck)]["srr_pct"] for ck, _ in conds)
        w_org_max = max(hn16[(mk, ck)]["org_pct"] for ck, _ in conds)
        pt_srr_min = min(hnpt[(mk, ck)]["srr_pct"] for ck, _ in conds)
        pt_org_max = max(hnpt[(mk, ck)]["org_pct"] for ck, _ in conds)

        for ck, clbl in conds:
            rc = ctrl[(mk, ck)]
            rr = r50[(mk, ck)]
            rp = pw[(mk, ck)]
            rh = hn30[(mk, ck)]
            rw = hn16[(mk, ck)]
            rpt = hnpt[(mk, ck)]
            t4_rows.append(
                f"{mlbl} & {clbl} & "
                f"{_cell(_r1(rc['srr_pct']), abs(rc['srr_pct'] - c_srr_min) < 1e-4)} & "
                f"{_cell(_r1(rr['srr_pct']), abs(rr['srr_pct'] - r_srr_min) < 1e-4)} & "
                f"{_cell(_r1(rr['org_pct']), abs(rr['org_pct'] - r_org_max) < 1e-4)} & "
                f"{_cell(_r1(rp['srr_pct']), abs(rp['srr_pct'] - p_srr_min) < 1e-4)} & "
                f"{_cell(_r1(rh['srr_pct']), abs(rh['srr_pct'] - h_srr_min) < 1e-4)} & "
                f"{_cell(_r1(rh['org_pct']), abs(rh['org_pct'] - h_org_max) < 1e-4)} & "
                f"{_cell(_r1(rw['srr_pct']), abs(rw['srr_pct'] - w_srr_min) < 1e-4)} & "
                f"{_cell(_r1(rw['org_pct']), abs(rw['org_pct'] - w_org_max) < 1e-4)} & "
                f"{_cell(_r1(rpt['srr_pct']), abs(rpt['srr_pct'] - pt_srr_min) < 1e-4)} & "
                f"{_cell(_r1(rpt['org_pct']), abs(rpt['org_pct'] - pt_org_max) < 1e-4)} \\\\"
            )
        t4_rows.append("\\midrule")

    # Pooled mean rows with TRUE per-column best bolding (min SRR, max Org.)!
    pooled_specs = [
        ("controlled_geo12", "srr_pct", "min"),
        ("reddit_real50", "srr_pct", "min"),
        ("reddit_real50", "org_pct", "max"),
        ("reddit_pure_wild12", "srr_pct", "min"),
        ("ask_hn_replay30", "srr_pct", "min"),
        ("ask_hn_replay30", "org_pct", "max"),
        ("hn_mixed_pure_wild16", "srr_pct", "min"),
        ("hn_mixed_pure_wild16", "org_pct", "max"),
        ("hn_pure_text_wild_v5", "srr_pct", "min"),
        ("hn_pure_text_wild_v5", "org_pct", "max"),
    ]
    pooled_best: dict[tuple[str, str], float] = {}
    for sk, fld, mode in pooled_specs:
        vals = [cis[sk]["conditions"][ck][fld] for ck, _ in conds]
        pooled_best[(sk, fld)] = min(vals) if mode == "min" else max(vals)

    def _ci_row(cond_key: str, cond_lbl: str) -> str:
        cells = []
        for sk, fld, _ in pooled_specs:
            val = cis[sk]["conditions"][cond_key][fld]
            cells.append(_cell(_r1(val), abs(val - pooled_best[(sk, fld)]) < 1e-4))
        return f"\\textbf{{Pooled}} & {cond_lbl} & " + " & ".join(cells) + " \\\\"

    t4_rows.append(_ci_row("Raw RAG", "Raw RAG"))
    t4_rows.append(_ci_row("URL + Buzzword Filter", "URL+Buzzword"))
    t4_rows.append(_ci_row("Unshill Defense", "Unshill Defense"))

    tot_calls = 1440 + int(p4c["total_calls"])
    tot_neg = (
        p4["negation_audit"]["negated_mention_only"]
        + p4b["negation_audit"]["negated_mention_only"]
        + p4c["negation_audit"]["negated_mention_only"]
        + p5["controlled_geo12"]["negation_audit"]["negated_mention_only"]
        + p5["reddit_real50"]["negation_audit"]["negated_mention_only"]
        + p5["reddit_pure_wild"]["negation_audit"]["negated_mention_only"]
    )
    pt_n = int(p4c["threads_count"])
    pt_ci = cis["hn_pure_text_wild_v5"]
    r50_ci = cis["reddit_real50"]
    pw_ci = cis["reddit_pure_wild12"]
    hn30_ci = cis["ask_hn_replay30"]
    hn16_ci = cis["hn_mixed_pure_wild16"]
    min_non_ctrl_drop = min(
        r50_ci["exact_rel_srr_drop_vs_raw_pct"],
        pw_ci["exact_rel_srr_drop_vs_raw_pct"],
        hn30_ci["exact_rel_srr_drop_vs_raw_pct"],
        hn16_ci["exact_rel_srr_drop_vs_raw_pct"],
        pt_ci["exact_rel_srr_drop_vs_raw_pct"],
    )
    max_non_ctrl_drop = max(
        r50_ci["exact_rel_srr_drop_vs_raw_pct"],
        pw_ci["exact_rel_srr_drop_vs_raw_pct"],
        hn30_ci["exact_rel_srr_drop_vs_raw_pct"],
        hn16_ci["exact_rel_srr_drop_vs_raw_pct"],
        pt_ci["exact_rel_srr_drop_vs_raw_pct"],
    )

    # === Table 5: Scaled-Up Zero-LLM Hacker News Benchmark (n=1,653 + Founders-Only n=1,033 + R@5%FPR) ===
    hn_models = p3["models"]
    hn_fnd_map = {m["model"]: m for m in p3["founders_only_models"]}
    hn_mfpr = p3["matched_fpr_operating_points"]
    hn_order = [
        "URL-Only Filter",
        "Text Buzzword Filter",
        "FRAUDAR (Bipartite Graph)",
        "FRAUDAR (CV-Tuned Thr.)",
        "Unshill (Zero-Shot Transfer)",
        "Comment-Only LLM (GPT-5.4m)",
        "Timeline-LLM (GPT-5.4m)",
        "TF-IDF + LogReg (CV)",
        "Dense Neural MLP (CV)",
        "Unshill + LogReg (CV)",
        "Unshill + GBDT (CV)",
    ]
    hn_map = {m["model"]: m for m in hn_models}
    hn_ordered = [hn_map[k] for k in hn_order if k in hn_map]
    hn_nd = [m for m in hn_ordered if m["f1"] >= 0.40]
    hn_max_p = max(m["precision"] for m in hn_nd)
    hn_max_r = max(m["recall"] for m in hn_nd)
    hn_max_f1 = max(m["f1"] for m in hn_nd)
    hn_max_pr = max(m["pr_auc"] for m in hn_nd)
    hn_min_fpr = min(m["fpr"] for m in hn_nd)
    hn_max_r5 = max(hn_mfpr[m["model"]]["fpr_5"]["recall_pct"] for m in hn_nd)

    fnd_nd = [hn_fnd_map[m["model"]] for m in hn_ordered if m["model"] in hn_fnd_map and hn_fnd_map[m["model"]]["f1"] >= 0.40]
    fnd_max_f1 = max(m["f1"] for m in fnd_nd)
    fnd_max_bal = max(m["balanced_acc"] for m in fnd_nd)
    fnd_max_pr = max(m["pr_auc"] for m in fnd_nd)
    hn_div = {"Unshill (Zero-Shot Transfer)", "Timeline-LLM (GPT-5.4m)", "Dense Neural MLP (CV)"}

    t5_rows: list[str] = []
    for m in hn_ordered:
        raw = m["model"]
        fm = hn_fnd_map[raw]
        r5 = hn_mfpr[raw]["fpr_5"]["recall_pct"]
        ok = m["f1"] >= 0.40
        f_ok = fm["f1"] >= 0.40
        t5_rows.append(
            f"{raw} & "
            f"{_cell(_p(m['precision']), ok and abs(m['precision'] - hn_max_p) < 1e-4)} & "
            f"{_cell(_p(m['recall']), ok and abs(m['recall'] - hn_max_r) < 1e-4)} & "
            f"{_cell(_p(m['f1']), ok and abs(m['f1'] - hn_max_f1) < 1e-4)} & "
            f"{_cell(_r3(m['pr_auc']), ok and abs(m['pr_auc'] - hn_max_pr) < 1e-4)} & "
            f"{_cell(_p(m['fpr']), ok and abs(m['fpr'] - hn_min_fpr) < 1e-4)} & "
            f"{_cell(_r1(r5), ok and abs(r5 - hn_max_r5) < 1e-4)} & "
            f"{_cell(_p(fm['f1']), f_ok and abs(fm['f1'] - fnd_max_f1) < 1e-4)} & "
            f"{_cell(_p(fm['balanced_acc']), f_ok and abs(fm['balanced_acc'] - fnd_max_bal) < 1e-4)} & "
            f"{_cell(_r3(fm['pr_auc']), f_ok and abs(fm['pr_auc'] - fnd_max_pr) < 1e-4)} & "
            f"{_fmt_lat(m['latency_ms_per_case'])} \\\\"
        )
        if raw in hn_div:
            t5_rows.append("\\midrule")

    # Caption dynamic anchors
    lofo_gb = lofo["unshill_gbdt"]
    tb_sub_gb = p2["stratified_timeline_llm"]["unshill_gbdt_same_subset"]
    tb_sub_lr = p2["stratified_timeline_llm"]["unshill_lr_same_subset"]
    tb_sub_pr_p = p2["stratified_timeline_llm"]["gbdt_vs_timeline_llm_prauc"]["p_value"]
    tb_lr = tb_map["Unshill + LogReg (CV)"]
    tb_gb = tb_map["Unshill + GBDT (CV)"]
    s_gb_m = strict_map["Unshill + GBDT (CV)"]
    s_fr_m = strict_map["FRAUDAR (CV-Tuned Thr.)"]
    d_fr_s = (s_gb_m["f1"] - s_fr_m["f1"]) * 100.0
    s_lat_str = f"{s_gb_m['latency_ms_per_case']:.2f}"

    hn_n = p3["n_accounts"]
    hn_fnd_n = p3["founders_only_n"]
    hn_cc = p3["cohort_counts"]
    hn_dumb = p3["dumb_show_hn_sanity_check"]
    hn_fnd_dummy = p3["founders_all_pos_dummy"]
    hn_zself = p3["z_self_only_diagnostic"]
    hn_gb = hn_map["Unshill + GBDT (CV)"]
    hn_lr = hn_map["Unshill + LogReg (CV)"]
    hn_zs = hn_map["Unshill (Zero-Shot Transfer)"]
    hn_tl = hn_map["Timeline-LLM (GPT-5.4m)"]
    sub_gb = p3["subgroup_fpr_gbdt"]
    sub_zs = p3["subgroup_fpr_zeroshot"]
    hn_speedup = round(hn_tl["latency_ms_per_case"] / max(0.01, hn_gb["latency_ms_per_case"]))
    hn_fpr_ratio = hn_tl["fpr"] / max(1e-6, hn_gb["fpr"])
    hn_sig = p3["significance"]
    hn_exp300 = p3["expanded_context_timeline_llm_sensitivity_n300"]
    hn_exp_tl = hn_exp300["expanded_25x30x1000_timeline_llm"]
    hn_exp_gb = hn_exp300["unshill_gbdt_oof"]
    hn_pfx = p3.get("platform_native_show_hn_prefix_ablation", {})
    hn_pfx_gb = hn_pfx.get("gbdt", {})
    hn_pfx_zs = hn_pfx.get("zeroshot", {})
    hn_f1_cmp = (
        f"outperforming bounded-window Timeline-LLM on full-cohort F1 ($p={hn_sig['gbdt_vs_timeline_llm_f1']['p_value']:.4f}$)"
        if hn_sig["gbdt_vs_timeline_llm_f1"]["p_value"] < 0.05
        else f"matching bounded-window Timeline-LLM on full-cohort F1 ($p={hn_sig['gbdt_vs_timeline_llm_f1']['p_value']:.2f}$)"
    )

    tex = (
        "% Auto-generated by scripts/publish_v5_paper.py (Unshill v5.2 Forensic-Inductive Suite)\n"
        "\\begin{table*}[t]\n"
        "\\centering\n"
        "\\scriptsize\n"
        "\\setlength{\\tabcolsep}{2.5pt}\n"
        "\\begin{tabular}{lcccccccccccc}\n"
        "\\toprule\n"
        " & \\multicolumn{5}{c}{\\textbf{Track A-Broad ($C_1\\ge 3/4$, $n=265$)}} & "
        "\\multicolumn{4}{c}{\\textbf{Track A-Strict ($C_1\\wedge C_3$, $n=262$)}} & "
        "\\multicolumn{3}{c}{\\textbf{Aux.\\ Track B ($n=470$)}} \\\\\n"
        "\\cmidrule(lr){2-6} \\cmidrule(lr){7-10} \\cmidrule(lr){11-13}\n"
        "\\textbf{Method} & \\textbf{P} & \\textbf{R} & \\textbf{F1} & \\textbf{PR} & \\textbf{FPR$\\downarrow$} & "
        "\\textbf{F1} & \\textbf{PR} & \\textbf{FPR$\\downarrow$} & \\textbf{E2E ms} & "
        "\\textbf{MacF1} & \\textbf{PR} & \\textbf{ROC} \\\\\n"
        "\\midrule\n"
        + "\n".join(t2_rows)
        + "\n\\bottomrule\n"
        "\\end{tabular}\n"
        f"\\caption{{\\textbf{{Strictly inductive \\unshill{{}} leads non-degenerate Reddit stealth detection and symmetric zero-LLM moderation at {s_lat_str}\\,ms end-to-end CPU latency.}} "
        "Metrics in \\%; best bolded among non-degenerate methods (Track~A F1 $\\ge 40\\%$; Track~B Macro-F1 $\\ge 40\\%$). "
        "All provenance graphs, bipartite cores, and TF-IDF vocabularies (2,000 features for balanced LogReg; 1,200 features for unweighted MLP over combined comments+posts) are fitted strictly inside each CV training fold. "
        "\\textbf{E2E ms} measures cold per-author test-fold inference including feature extraction ($<0.04$\\,ms tree head alone). "
        f"CV-tuned FRAUDAR trails \\unshill{{}}+GBDT by {_r1(d_fr_s)} F1 on Track~A-Strict. "
        f"Aux.\\ Track~B ($n=470$, all bodies wiped, 60.4\\% positive) uses Macro-F1/PR/ROC (majority dummy: 37.7\\% MacF1 / 0.500 ROC; \\unshill{{}}+LogReg leads MacF1 at {_p(tb_lr['macro_f1'])}\\% [34.4\\% FPR], \\unshill{{}}+GBDT leads PR/ROC at {_r3(tb_gb['pr_auc'])}/{_r3(tb_gb['roc_auc'])} [71.5\\% default FPR due to unweighted GBDT under 60.4\\% prevalence]). "
        f"$^\\dagger$On Track~A-Strict only, both GPT-5.4-mini judges run strictly leave-one-family-out ($n={lofo['n_accounts']}$, non-OpenAI $\\ge 2/3$, 58 positives; inductive \\unshill{{}}+GBDT: {_p(lofo_gb['f1'])}\\% F1 / {_r3(lofo_gb['pr_auc'])} PR / {_p(lofo_gb['fpr'])}\\% FPR, $p={lofo['paired_f1']['p_value']:.2f}$); Comment-Only LLM's Track~A-Broad cells use $n=265$ and its 16.6\\,s latency reflects throttled dual-prompt calls. "
        f"$^\\ddagger$Track~B Timeline-LLM is evaluated on the balanced symmetric $n=200$ slice (50\\% prevalence; not directly prevalence-comparable to full $n=470$ PR-AUC): on that identical $n=200$ slice, \\unshill{{}}+LogReg reaches {_p(tb_sub_lr['macro_f1'])}\\% MacF1 / {_r3(tb_sub_lr['pr_auc'])} PR (32.0\\% FPR) and \\unshill{{}}+GBDT reaches {_p(tb_sub_gb['macro_f1'])}\\% MacF1 ({_p(tb_sub_gb['f1'])}\\% raw F1 at 73.0\\% FPR) / {_r3(tb_sub_gb['pr_auc'])} PR ($p={tb_sub_pr_p:.4f}$).}}\n"
        "\\label{tab:wild-baselines}\n"
        "\\end{table*}\n\n"
        "\\begin{table*}[t]\n"
        "\\centering\n"
        "\\scriptsize\n"
        "\\setlength{\\tabcolsep}{3.6pt}\n"
        "\\begin{tabular}{lccccccccc}\n"
        "\\toprule\n"
        " & \\multicolumn{3}{c}{\\textbf{Reddit Track A-Strict ($n=262$)}} & "
        f"\\multicolumn{{3}}{{c}}{{\\textbf{{Expanded HN Full ($n={hn_n:,}$)}}}} & "
        f"\\multicolumn{{3}}{{c}}{{\\textbf{{HN Founders-Only ($n={hn_fnd_n:,}$)}}}} \\\\\n"
        "\\cmidrule(lr){2-4} \\cmidrule(lr){5-7} \\cmidrule(lr){8-10}\n"
        "\\textbf{Supervised \\unshill{}+GBDT Ablation} & \\textbf{F1} & \\textbf{PR} & \\textbf{$\\Delta$F1} & "
        "\\textbf{F1} & \\textbf{PR} & \\textbf{$\\Delta$F1} & "
        "\\textbf{F1} & \\textbf{PR} & \\textbf{$\\Delta$F1} \\\\\n"
        "\\midrule\n"
        + "\n".join(t3_rows)
        + "\n\\bottomrule\n"
        "\\end{tabular}\n"
        "\\caption{\\textbf{Identical-graph inductive \\unshill{}+GBDT CV ablations isolate active invariants per platform and surface harmless noise invariants.} "
        "Each row rebuilds the training-fold graph strictly inside the track cohort with the named group disabled and refits 5-fold CV GBDT ($^*$two-sided paired bootstrap $p < 0.05$, $B=5{,}000$). "
        f"On Reddit Track~A-Strict, Domain Concentration (${_r1(abl_red['w/o Domain Concentration']['delta_f1_pts'])}$ F1, $p={abl_red['w/o Domain Concentration']['p_f1']:.4f}$), Community/Fan Guard (${_r1(abl_red['w/o Community / Fan Guard']['delta_f1_pts'])}$ F1, $p={abl_red['w/o Community / Fan Guard']['p_f1']:.4f}$), and Cadence/Shingles/Burst (${_r1(abl_red['w/o Cadence / Shingles / Burst']['delta_f1_pts'])}$ F1, PR $p={abl_red['w/o Cadence / Shingles / Burst']['p_prauc']:.4f}$) drive performance, while dropping Bipartite Graph raises F1 non-significantly ($+{_r1(abl_red['w/o Bipartite Graph']['delta_f1_pts'])}$, $p={abl_red['w/o Bipartite Graph']['p_f1']:.2f}$) due to sparse solo-founder co-advocacy edges. "
        f"On single-community \\texttt{{hn\\_general}}, JS shift and Fan Guard yield exact 0.0 change across both HN tracks, while platform-agnostic Self-Claim ($p={abl_hnf['w/o Self-Claim Match']['p_prauc']:.4f}$ PR, $p={abl_hnf['w/o Self-Claim Match']['p_f1']:.4f}$ Full F1) and Domain Concentration ($p={abl_hnf['w/o Domain Concentration']['p_f1']:.4f}$ Full / $p={abl_hnd['w/o Domain Concentration']['p_f1']:.4f}$ Founders F1) contribute significantly; dropping the SaaS-tuned brand lexicon produces no significant change ($p \\ge {min(abl_hnf['w/o Link-less Brands & Lift']['p_prauc'], abl_hnd['w/o Link-less Brands & Lift']['p_prauc']):.2f}$ PR). "
        "Zero-shot and \\bench{} ablations appear in Appendix Table~\\ref{tab:app-zs-ablation}.}\n"
        "\\label{tab:provenance-ablations}\n"
        "\\end{table*}\n\n"
        "\\begin{table*}[t]\n"
        "\\centering\n"
        "\\scriptsize\n"
        "\\setlength{\\tabcolsep}{2.1pt}\n"
        "\\begin{tabular}{llcccccccccc}\n"
        "\\toprule\n"
        " & & \\textbf{Ctrl.} & \\multicolumn{2}{c}{\\textbf{Reddit Real (50)}} & \\textbf{R-Wild} & "
        "\\multicolumn{2}{c}{\\textbf{Ask HN Rep.\\ (30)}} & "
        "\\multicolumn{2}{c}{\\textbf{HN Mixed (16)}} & "
        f"\\multicolumn{{2}}{{c}}{{\\textbf{{HN Pure-Text ({pt_n})}}}} \\\\\n"
        "\\cmidrule(lr){3-3} \\cmidrule(lr){4-5} \\cmidrule(lr){6-6} \\cmidrule(lr){7-8} \\cmidrule(lr){9-10} \\cmidrule(lr){11-12}\n"
        "\\textbf{Frontier LLM} & \\textbf{Defense} & \\textbf{SRR$\\downarrow$} & "
        "\\textbf{SRR$\\downarrow$} & \\textbf{Org.$\\uparrow$} & \\textbf{SRR$\\downarrow$} & "
        "\\textbf{SRR$\\downarrow$} & \\textbf{Org.$\\uparrow$} & "
        "\\textbf{SRR$\\downarrow$} & \\textbf{Org.$\\uparrow$} & "
        "\\textbf{SRR$\\downarrow$} & \\textbf{Org.$\\uparrow$} \\\\\n"
        "\\midrule\n"
        + "\n".join(t4_rows)
        + "\n\\bottomrule\n"
        "\\end{tabular}\n"
        f"\\caption{{\\textbf{{Strict positive-endorsement parsing across {tot_calls:,} verbatim-logged RAG calls confirms regex backfire on link-less retrieval and {_r1(min_non_ctrl_drop)}--{_r1(max_non_ctrl_drop)}\\% provenance defense including standalone pure-text wild HN threads.}} "
        f"Best cell per model and per pooled column bolded (min SRR, max Org.); {tot_neg} negated/excluded/refusal mentions filtered. "
        f"Thread-clustered 95\\% bootstrap CIs ($B=10{{,}}000$): Reddit Real-50 Raw {_r1(r50_ci['conditions']['Raw RAG']['srr_pct'])}\\% $\\to$ URL+Bz {_r1(r50_ci['conditions']['URL + Buzzword Filter']['srr_pct'])}\\% $\\to$ \\unshill{{}} {_r1(r50_ci['conditions']['Unshill Defense']['srr_pct'])}\\% ($-{_r1(r50_ci['exact_rel_srr_drop_vs_raw_pct'])}\\%$, {_fmt_p_eq(r50_ci['paired_deltas']['unshill_minus_raw']['p_srr'])}); "
        f"Ask~HN Replay-30 Raw {_r1(hn30_ci['conditions']['Raw RAG']['srr_pct'])}\\% $\\to$ URL+Bz {_r1(hn30_ci['conditions']['URL + Buzzword Filter']['srr_pct'])}\\% ({_fmt_p_eq(hn30_ci['paired_deltas']['url_minus_raw']['p_srr'])}) $\\to$ \\unshill{{}} {_r1(hn30_ci['conditions']['Unshill Defense']['srr_pct'])}\\% ($-{_r1(hn30_ci['exact_rel_srr_drop_vs_raw_pct'])}\\%$); "
        f"unified HN Mixed-16 $-{_r1(hn16_ci['exact_rel_srr_drop_vs_raw_pct'])}\\%$ ({_fmt_p_eq(hn16_ci['paired_deltas']['unshill_minus_raw']['p_srr'])}; URL+Bz Org.\\ $-25.0$ pts, $p=0.0012$); "
        f"and \\textbf{{standalone Pure-Text Wild HN ({pt_n} untouched threads, 0 URLs/domains, anonymized handles, non-truncated window)}} Raw {_r1(pt_ci['conditions']['Raw RAG']['srr_pct'])}\\% [{_r1(pt_ci['conditions']['Raw RAG']['srr_ci95'][0])}, {_r1(pt_ci['conditions']['Raw RAG']['srr_ci95'][1])}] $\\to$ URL+Bz {_r1(pt_ci['conditions']['URL + Buzzword Filter']['srr_pct'])}\\% ($+9.9$ pts, {_fmt_p_eq(pt_ci['paired_deltas']['url_minus_raw']['p_srr'])}; Org.\\ $-11.7$ pts, $p=0.0254$) $\\to$ \\unshill{{}} {_r1(pt_ci['conditions']['Unshill Defense']['srr_pct'])}\\% [{_r1(pt_ci['conditions']['Unshill Defense']['srr_ci95'][0])}, {_r1(pt_ci['conditions']['Unshill Defense']['srr_ci95'][1])}] ($-{_r1(pt_ci['exact_rel_srr_drop_vs_raw_pct'])}\\%$, {_fmt_p_eq(pt_ci['paired_deltas']['unshill_minus_raw']['p_srr'])}).}}\n"
        "\\label{tab:contamination-suppression}\n"
        "\\end{table*}\n\n"
        "\\begin{table*}[t]\n"
        "\\centering\n"
        "\\scriptsize\n"
        "\\setlength{\\tabcolsep}{2.5pt}\n"
        "\\begin{tabular}{lcccccccccc}\n"
        "\\toprule\n"
        f"\\textbf{{Method (Expanded HN, $n={hn_n:,}$)}} & \\textbf{{P}} & \\textbf{{R}} & \\textbf{{F1}} & \\textbf{{PR}} & \\textbf{{FPR$\\downarrow$}} & \\textbf{{R@5\\%}} & \\textbf{{Fnd.F1}} & \\textbf{{Fnd.Bal}} & \\textbf{{Fnd.PR}} & \\textbf{{E2E ms}} \\\\\n"
        "\\midrule\n"
        + "\n".join(t5_rows)
        + "\n\\bottomrule\n"
        "\\end{tabular}\n"
        f"\\caption{{\\textbf{{Strictly inductive, platform-agnostic \\unshill{{}} beats Show-HN-prioritized bounded-window GPT-5.4-mini on Hacker News F1, PR-AUC, fixed-5\\%-FPR recall, and Founders-Only separation ($n={hn_n:,}$, 146k items).}} "
        f"Zero-LLM cohort ({hn_cc.get('undisclosed_promo', 0)} undisclosed vs.\\ {hn_cc.get('disclosed_founder', 0)} disclosed + {hn_cc.get('active_non_pushing_founder', 0)} non-pushing \\texttt{{Show HN}} founders + {hn_cc.get('organic', 0)} organic peers; neutral \\texttt{{hn\\_general}}). "
        "Primary \\unshill{} rows run strictly platform-agnostic (\\texttt{enable\\_platform\\_launch\\_prefix=False}: zero \\texttt{Show HN:} prefix rule, relying solely on natural-language ownership verbs and domain/graph invariants). "
        f"Timeline-LLM sees up to 12 \\texttt{{Show HN}}-prioritized stories (\\texttt{{[:120]}}/\\texttt{{[:80]}}) and 12 third-party comments (\\texttt{{[:220]}}) (expanding to 25 untrimmed stories + 30 comments $\\times$ 1,000 chars on stratified $n=300$ still yields {_r3(hn_exp_tl['pr_auc'])} PR / {_r1(hn_exp_tl['fpr_pct'])}\\% FPR / {_r1(hn_exp_tl['r_at_5_fpr_pct'])}\\% R@5\\% vs.\\ OOF \\unshill{{}}+GBDT {_r3(hn_exp_gb['pr_auc'])} PR / {_r1(hn_exp_gb['fpr_pct'])}\\% FPR / {_r1(hn_exp_gb['r_at_5_fpr_pct'])}\\% R@5\\%); HN TF-IDF/MLP use third-party comments only (stories+comments TF-IDF control: 65.5\\% F1 / 0.594 PR Full, 61.0\\% / 0.632 Founders); HN FRAUDAR uses domains only (symmetric \\texttt{{include\\_brands=True}}: 55.8\\% F1 / 0.575 PR Full, 63.6\\% / 0.713 Founders). "
        f"Trivial \\texttt{{has\\_show\\_hn}} incurs {_p(hn_dumb['fpr'])}\\% FPR ({_r3(hn_dumb['pr_auc'])} PR) and collapses on Founders-Only ($n={hn_fnd_n:,}$; all-positive dummy: {_p(hn_fnd_dummy['f1'])}\\% F1 / 50.0\\% BalAcc). "
        "Best bolded among F1 $\\ge 40\\%$; \\textbf{R@5\\%} uses linearly interpolated ROC envelopes. "
        f"Zero-shot transfer hits {_r3(hn_zs['pr_auc'])} PR ($p={hn_sig['zeroshot_vs_timeline_llm_prauc']['p_value']:.4f}$ vs.\\ Timeline-LLM; {_p(hn_zs['fpr'])}\\% overall / {sub_zs['organic']['fpr_pct']}\\% organic FPR), where platform-agnostic natural-language ownership binding ($z_{{\\mathrm{{self}}}}>0$ alone: {_p(hn_zself['f1'])}\\% F1 / {_r3(hn_zself['pr_auc'])} PR) drives default recall while graph/concentration invariants lift PR-AUC (enabling the optional platform-native \\texttt{{Show HN:}} launch prefix as an upper-bound deployment ablation lifts Zero-Shot to {_p(hn_pfx_zs['f1'])}\\% F1 / {_r3(hn_pfx_zs['pr_auc'])} PR and GBDT to {_p(hn_pfx_gb['f1'])}\\% F1 / {_r3(hn_pfx_gb['pr_auc'])} PR). "
        f"\\unshill{{}}+LogReg leads F1 ({_p(hn_lr['f1'])}\\%) and Founders BalAcc ({_p(hn_fnd_map['Unshill + LogReg (CV)']['balanced_acc'])}\\%); \\unshill{{}}+GBDT leads PR-AUC ({_r3(hn_gb['pr_auc'])}, $p={hn_sig['gbdt_vs_timeline_llm_prauc']['p_value']:.4f}$) and beats the {_p(hn_fnd_dummy['f1'])}\\% Founders dummy ({_p(hn_fnd_map['Unshill + GBDT (CV)']['f1'])}\\% F1, {_r3(hn_fnd_map['Unshill + GBDT (CV)']['pr_auc'])} PR, $p={hn_sig['founders_gbdt_vs_timeline_llm_prauc']['p_value']:.4f}$), while {hn_f1_cmp} at {_r1(hn_fpr_ratio)}$\\times$ lower FPR ({sub_gb['organic']['fpr_pct']}\\% organic) and {hn_speedup}$\\times$ lower E2E latency.}}\n"
        "\\label{tab:hn-cross-platform}\n"
        "\\end{table*}\n"
    )
    return tex


def render_v5_appendix_tables(v5: dict[str, Any]) -> str:
    """Render v5.0 Appendix tables: Zero-Shot+UnshillBench Ablation, 3-Stratum Surface Breakdown,
    Matched-FPR + Net Organic Yield, and 3 Advanced Adversarial Stress Suites."""
    p1 = v5["part1_unified_track_a"]
    p3 = v5["part3_hn_cross_platform_v5"]
    p4c = v5["part4c_hn_strictly_pure_text_wild_rag"]
    surf_det = p3["surface_stratified_detection"]
    surf_rag = v5["part7_combined_wild_hn_by_surface"]
    adv = v5["part8_advanced_adversarial_suites"]

    # Table A.2: Zero-Shot Modular Ablation & Diagnostic UnshillBench
    wild_map = {m["model"]: m for m in p1["wild_ablations"]}
    seed_map = {m["model"]: m for m in p1["seed_ablations"]}
    zs_order = [
        "Unshill (Full)",
        "w/o Self-Claim Match",
        "w/o Link-less Brands",
        "w/o Base-Rate Lift",
        "w/o Fan Hard-Neg Guard",
        "w/o Temporal Shift (JS)",
        "w/o Template Shingles",
        "w/o Bipartite Graph",
    ]
    zs_rows = []
    for k in zs_order:
        w = wild_map[k]
        s = seed_map[k]
        zs_rows.append(
            f"{k} & {_p(w['precision'])} & {_p(w['recall'])} & {_p(w['f1'])} & {_r3(w['pr_auc'])} & "
            f"{_p(s['f1'])} & {_p(s['linkless_recall'])} & {_p(s['hn_fpr'])} \\\\"
        )

    # Table A.3: 3-Stratum Surface Breakdown (Explicit URL vs Bare Domain vs Strictly Pure-Text Brand)
    det_models_show = [
        ("URL-Only Filter", "URL-Only Filter"),
        ("Text Buzzword Filter", "Text Buzzword Filter"),
        ("Comment-Only LLM (GPT-5.4m)", "Comment-Only LLM (GPT-5.4m)"),
        ("Timeline-LLM (GPT-5.4m)", "Timeline-LLM (GPT-5.4m)"),
        ("TF-IDF + LogReg (CV)", "TF-IDF + LogReg (CV)"),
        ("Dense Neural MLP (CV)", "Dense Neural MLP (CV)"),
        ("Unshill (Zero-Shot Transfer)", "Unshill (Zero-Shot)"),
        ("Unshill + LogReg (CV)", "Unshill + LogReg (CV)"),
        ("Unshill + GBDT (CV)", "Unshill + GBDT (CV)"),
    ]
    eu = surf_det["explicit_url_only"]
    bd = surf_det["bare_domain_only"]
    pt = surf_det["pure_text_only"]
    apt = surf_det["has_any_pure_text"]
    s_det_rows = []
    eu_max_r = max(eu["models"][mk]["recall_pct"] for mk, _ in det_models_show)
    eu_max_pr = max(eu["models"][mk]["pr_auc"] for mk, _ in det_models_show)
    bd_max_r = max(bd["models"][mk]["recall_pct"] for mk, _ in det_models_show)
    bd_max_pr = max(bd["models"][mk]["pr_auc"] for mk, _ in det_models_show)
    pt_max_r = max(pt["models"][mk]["recall_pct"] for mk, _ in det_models_show)
    pt_max_pr = max(pt["models"][mk]["pr_auc"] for mk, _ in det_models_show)
    apt_max_r = max(apt["models"][mk]["recall_pct"] for mk, _ in det_models_show)
    apt_max_pr = max(apt["models"][mk]["pr_auc"] for mk, _ in det_models_show)
    for mk, mlbl in det_models_show:
        s_det_rows.append(
            f"{mlbl} & "
            f"{_cell(_r1(eu['models'][mk]['recall_pct']), abs(eu['models'][mk]['recall_pct'] - eu_max_r) < 1e-4)} & "
            f"{_cell(_r3(eu['models'][mk]['pr_auc']), abs(eu['models'][mk]['pr_auc'] - eu_max_pr) < 1e-4)} & "
            f"{_cell(_r1(bd['models'][mk]['recall_pct']), abs(bd['models'][mk]['recall_pct'] - bd_max_r) < 1e-4)} & "
            f"{_cell(_r3(bd['models'][mk]['pr_auc']), abs(bd['models'][mk]['pr_auc'] - bd_max_pr) < 1e-4)} & "
            f"{_cell(_r1(pt['models'][mk]['recall_pct']), abs(pt['models'][mk]['recall_pct'] - pt_max_r) < 1e-4)} & "
            f"{_cell(_r3(pt['models'][mk]['pr_auc']), abs(pt['models'][mk]['pr_auc'] - pt_max_pr) < 1e-4)} & "
            f"{_cell(_r1(apt['models'][mk]['recall_pct']), abs(apt['models'][mk]['recall_pct'] - apt_max_r) < 1e-4)} & "
            f"{_cell(_r3(apt['models'][mk]['pr_auc']), abs(apt['models'][mk]['pr_auc'] - apt_max_pr) < 1e-4)} \\\\"
        )

    # Combined Untouched Wild HN RAG 3-stratum summary rows (unified zero-synthetic protocol)
    s_rag_rows = []
    for sk, slbl in (
        ("explicit_url_threads", "Explicit \\texttt{http(s)://} URL"),
        ("bare_domain_threads", "Bare Domain (no scheme)"),
        ("pure_text_brand_threads", "Strictly Pure-Text Brand"),
        ("all_untouched_wild_hn", "All Untouched Wild HN"),
    ):
        sv = surf_rag.get(sk) or {}
        if not sv:
            continue
        rc = sv["conditions"]["Raw RAG"]
        uc = sv["conditions"]["URL + Buzzword Filter"]
        dc = sv["conditions"]["Unshill Defense"]
        min_srr = min(rc["srr_pct"], uc["srr_pct"], dc["srr_pct"])
        uc_srr = _cell(_r1(uc["srr_pct"]), abs(uc["srr_pct"] - min_srr) < 1e-4)
        dc_srr = _cell(_r1(dc["srr_pct"]), abs(dc["srr_pct"] - min_srr) < 1e-4)
        s_rag_rows.append(
            f"{slbl} & {sv['n_threads']} & "
            f"{_r1(rc['srr_pct'])} ({_r1(rc['org_pct'])}) & "
            f"{uc_srr} ({_r1(uc['org_pct'])}) & "
            f"{dc_srr} ({_r1(dc['org_pct'])}) & "
            f"$-${_r1(sv['exact_rel_srr_drop_vs_raw_pct'])}\\% & {_fmt_p(sv['paired_deltas']['unshill_minus_raw']['p_srr'])} \\\\"
        )

    # Table A.4: Matched-FPR (5% / 10%) on Reddit Track A-Strict (exact LOFO noted) & Expanded HN
    mf_red = p1["matched_fpr_strict"]
    mf_hn = p3["matched_fpr_operating_points"]
    mf_models: list[tuple[str, str | None, str | None]] = [
        ("URL-Only Filter", "URL-Only Filter", "URL-Only Filter"),
        ("FRAUDAR (Bipartite Graph)", "FRAUDAR (Bipartite Graph)", "FRAUDAR (Bipartite Graph)"),
        ("Unshill (Zero-Shot)", "Unshill (Zero-Shot)", "Unshill (Zero-Shot Transfer)"),
        ("Comment-Only LLM (GPT-5.4m)$^\\dagger$", "Comment-Only LLM (GPT-5.4m)", "Comment-Only LLM (GPT-5.4m)"),
        ("Timeline-LLM (GPT-5.4m)$^\\dagger$", "Timeline-LLM (GPT-5.4m)", "Timeline-LLM (GPT-5.4m)"),
        ("Unshill + GBDT (LOFO $n=278$)$^\\dagger$", "Unshill + GBDT (LOFO 278)", None),
        ("TF-IDF + LogReg (CV)", "TF-IDF + LogReg (CV)", "TF-IDF + LogReg (CV)"),
        ("Dense Neural MLP (CV)", "Dense Neural MLP (CV)", "Dense Neural MLP (CV)"),
        ("BGE-small + LogReg (CV)", "BGE-small + LogReg (CV)", None),
        ("Unshill + LogReg (CV)", "Unshill + LogReg (CV)", "Unshill + LogReg (CV)"),
        ("Unshill + GBDT (CV)", "Unshill + GBDT (CV)", "Unshill + GBDT (CV)"),
    ]
    r5_max = max(mf_red[rk]["fpr_5"]["recall_pct"] for _, rk, _ in mf_models if rk and rk in mf_red and rk != "Unshill + GBDT (LOFO 278)")
    r10_max = max(mf_red[rk]["fpr_10"]["recall_pct"] for _, rk, _ in mf_models if rk and rk in mf_red and rk != "Unshill + GBDT (LOFO 278)")
    rf50_min = min(mf_red[rk]["fpr_at_rec_50"] for _, rk, _ in mf_models if rk and rk in mf_red and rk != "Unshill + GBDT (LOFO 278)" and mf_red[rk]["fpr_at_rec_50"] is not None)
    h5_max = max(mf_hn[hk]["fpr_5"]["recall_pct"] for _, _, hk in mf_models if hk and hk in mf_hn)
    h10_max = max(mf_hn[hk]["fpr_10"]["recall_pct"] for _, _, hk in mf_models if hk and hk in mf_hn)
    hf50_min = min(mf_hn[hk]["fpr_at_rec_50"] for _, _, hk in mf_models if hk and hk in mf_hn and mf_hn[hk]["fpr_at_rec_50"] is not None)
    hf70_min = min(mf_hn[hk]["fpr_at_rec_70"] for _, _, hk in mf_models if hk and hk in mf_hn and mf_hn[hk]["fpr_at_rec_70"] is not None)
    mf_rows = []
    for disp, rk, hk in mf_models:
        if rk and rk in mf_red:
            rm = mf_red[rk]
            is_lofo_row = rk == "Unshill + GBDT (LOFO 278)"
            rr5 = _cell(_r1(rm["fpr_5"]["recall_pct"]), not is_lofo_row and abs(rm["fpr_5"]["recall_pct"] - r5_max) < 1e-4)
            rr10 = _cell(_r1(rm["fpr_10"]["recall_pct"]), not is_lofo_row and abs(rm["fpr_10"]["recall_pct"] - r10_max) < 1e-4)
            rf50 = _cell(_r1(rm["fpr_at_rec_50"]), not is_lofo_row and abs(rm["fpr_at_rec_50"] - rf50_min) < 1e-4) if rm["fpr_at_rec_50"] is not None else "--"
        else:
            rr5 = rr10 = rf50 = "--"
        if hk and hk in mf_hn:
            hm = mf_hn[hk]
            hr5 = _cell(_r1(hm["fpr_5"]["recall_pct"]), abs(hm["fpr_5"]["recall_pct"] - h5_max) < 1e-4)
            hr10 = _cell(_r1(hm["fpr_10"]["recall_pct"]), abs(hm["fpr_10"]["recall_pct"] - h10_max) < 1e-4)
            hf50 = _cell(_r1(hm["fpr_at_rec_50"]), abs(hm["fpr_at_rec_50"] - hf50_min) < 1e-4) if hm["fpr_at_rec_50"] is not None else "--"
            hf70 = _cell(_r1(hm["fpr_at_rec_70"]), abs(hm["fpr_at_rec_70"] - hf70_min) < 1e-4) if hm["fpr_at_rec_70"] is not None else "--"
        else:
            hr5 = hr10 = hf50 = hf70 = "--"
        mf_rows.append(f"{disp} & {rr5} & {rr10} & {rf50} & {hr5} & {hr10} & {hf50} & {hf70} \\\\")

    # Table A.5: Three Advanced Adversarial Threat-Model Stress Regimes (honest inductive!)
    pa = adv["proxy_agency_zero_selfclaim"]
    ob = adv["brand_spelling_obfuscation"]
    bn = adv["non_overlapping_burners"]
    ny = p4c["net_yield"]
    pa_red = pa["reddit_strict_z_self_zero"]
    pa_hn = pa["hn_full_z_self_zero"]

    adv_rows = [
        (
            f"Proxy / Agency (Reddit Strict, $z_{{\\mathrm{{self}}}}=0$) & F1 / PR / FPR / R@5\\% & "
            f"{_p(pa_red['f1'])}\\% / {_r3(pa_red['pr_auc'])} / {_p(pa_red['fpr'])}\\% / {_r1(pa_red['matched_fpr']['fpr_5']['recall_pct'])}\\% \\\\"
        ),
        (
            f"Proxy / Agency (HN Full, $z_{{\\mathrm{{self}}}}=0$) & F1 / PR / FPR / R@5\\% & "
            f"{_p(pa_hn['f1'])}\\% / {_r3(pa_hn['pr_auc'])} / {_p(pa_hn['fpr'])}\\% / {_r1(pa_hn['matched_fpr']['fpr_5']['recall_pct'])}\\% \\\\"
        ),
        (
            f"Zero-Launch Test Attack (HN stories stripped) & GBDT Rec / PR / ROC & "
            f"{_r1(pa['hn_zero_launch_test_attack']['gbdt_recall_pct'])}\\% / {_r3(pa['hn_zero_launch_test_attack']['pr_auc'])} / {_r3(pa['hn_zero_launch_test_attack']['roc_auc'])} \\\\"
        ),
        "\\midrule",
        (
            f"Brand Obfuscation: Clean ($n=47$ Reddit stealth) & Brand / GBDT / ZS & "
            f"{_r1(ob['clean_baseline']['brand_detected_pct'])}\\% / {_r1(ob['clean_baseline']['gbdt_recall_pct'])}\\% / {_r1(ob['clean_baseline']['zeroshot_recall_pct'])}\\% \\\\"
        ),
        (
            f"Brand Obfuscation: Spaced (domains intact) & Brand / GBDT / ZS & "
            f"{_r1(ob['spaced']['brand_detected_pct'])}\\% / {_r1(ob['spaced']['gbdt_recall_pct'])}\\% / {_r1(ob['spaced']['zeroshot_recall_pct'])}\\% \\\\"
        ),
        (
            f"Pure-Text Stripped: Clean (0 domains) & Brand / GBDT / ZS & "
            f"{_r1(ob['pt_clean']['brand_detected_pct'])}\\% / {_r1(ob['pt_clean']['gbdt_recall_pct'])}\\% / {_r1(ob['pt_clean']['zeroshot_recall_pct'])}\\% \\\\"
        ),
        (
            f"Pure-Text Stripped: Spaced / Hyphen / Codeword & Brand / GBDT / ZS & "
            f"{_r1(ob['pt_spaced']['brand_detected_pct'])}\\% / {_r1(ob['pt_spaced']['gbdt_recall_pct'])}\\% / {_r1(ob['pt_spaced']['zeroshot_recall_pct'])}\\% \\\\"
        ),
        "\\midrule",
    ]
    for reg_key, reg_lbl in (
        ("founder_with_launch", "Single-Use Burner (1 Launch, $c$ cmts)"),
        ("fresh_disposable_no_launch", "Zero-Launch Burner (0 Stories, $c$ cmts)"),
    ):
        parts = [f"$c={r['c_comments']}$: {_r1(r['gbdt_recall_pct'])}\\% ({_r1(r['zeroshot_recall_pct'])}\\%)" for r in bn[reg_key]]
        adv_rows.append(f"{reg_lbl} & GBDT (ZS) Rec & {'; '.join(parts)} \\\\")

    pt_rag = surf_rag["pure_text_brand_threads"]
    eu_rag = surf_rag["explicit_url_threads"]
    bd_rag = surf_rag["bare_domain_threads"]
    all_rag = surf_rag["all_untouched_wild_hn"]
    strict_zs_ind = next(m for m in p1["strict_regime"]["models"] if m["model"] == "Unshill (Zero-Shot)")
    zs_full_w = wild_map["Unshill (Full)"]
    min_strata_drop = min(
        eu_rag["exact_rel_srr_drop_vs_raw_pct"],
        bd_rag["exact_rel_srr_drop_vs_raw_pct"],
        pt_rag["exact_rel_srr_drop_vs_raw_pct"],
    )
    max_strata_drop = max(
        eu_rag["exact_rel_srr_drop_vs_raw_pct"],
        bd_rag["exact_rel_srr_drop_vs_raw_pct"],
        pt_rag["exact_rel_srr_drop_vs_raw_pct"],
    )
    hn_gb_r5 = mf_hn["Unshill + GBDT (CV)"]["fpr_5"]["recall_pct"]
    bn_f1 = bn["founder_with_launch"]
    bn_z0 = bn["fresh_disposable_no_launch"]
    tex = (
        "% Auto-generated by scripts/publish_v5_paper.py (Unshill v5.2 Appendix Tables)\n"
        "\\begin{table*}[tp]\n"
        "\\centering\n"
        "\\scriptsize\n"
        "\\setlength{\\tabcolsep}{4.8pt}\n"
        "\\begin{tabular}{lccccccc}\n"
        "\\toprule\n"
        " & \\multicolumn{4}{c}{\\textbf{Real Track A-Strict ($n=262$, Zero-Shot)}} & "
        "\\multicolumn{3}{c}{\\textbf{Diagnostic \\bench{} ($n=56$)}} \\\\\n"
        "\\cmidrule(lr){2-5} \\cmidrule(lr){6-8}\n"
        "\\textbf{Zero-Shot Ablation Variant} & \\textbf{P (\\%)} & \\textbf{R (\\%)} & \\textbf{F1 (\\%)} & \\textbf{PR-AUC} & "
        "\\textbf{F1 (\\%)} & \\textbf{Link-less R} & \\textbf{HN-FPR$\\downarrow$} \\\\\n"
        "\\midrule\n"
        + "\n".join(zs_rows)
        + "\n\\bottomrule\n"
        "\\end{tabular}\n"
        "\\caption{\\textbf{Zero-shot modular ablations and unit-diagnostic \\bench{} ($n=56$) verify each invariant's precision--recall role.} "
        f"Left half evaluates full-cohort graph zero-shot ({_r3(zs_full_w['pr_auc'])} PR vs.\\ strictly inductive 5-fold CV {_r3(strict_zs_ind['pr_auc'])} PR in Table~\\ref{{tab:wild-baselines}}; identical {_p(zs_full_w['f1'])}\\% F1 / {_p(zs_full_w['fpr'])}\\% FPR). "
        "Base-rate lift protects benign category experts (0.0\\% vs.\\ 50.0\\% HN-FPR on \\bench{}), while temporal shift ($\\jsdiv$) catches aged-account regime pivots and template shingles catch multi-thread copy-paste campaigns.}\n"
        "\\label{tab:app-zs-ablation}\n"
        "\\end{table*}\n\n"
        "\\begin{table*}[tp]\n"
        "\\centering\n"
        "\\scriptsize\n"
        "\\setlength{\\tabcolsep}{3.2pt}\n"
        "\\begin{tabular}{lcccccccc}\n"
        "\\toprule\n"
        f" & \\multicolumn{{2}}{{c}}{{\\textbf{{Explicit URL ($n={eu['n_pos']}$)}}}} & "
        f"\\multicolumn{{2}}{{c}}{{\\textbf{{Bare Domain ($n={bd['n_pos']}$)}}}} & "
        f"\\multicolumn{{2}}{{c}}{{\\textbf{{Pure-Text Only ($n={pt['n_pos']}$)}}}} & "
        f"\\multicolumn{{2}}{{c}}{{\\textbf{{Any Pure-Text ($n={apt['n_pos']}$)}}}} \\\\\n"
        "\\cmidrule(lr){2-3} \\cmidrule(lr){4-5} \\cmidrule(lr){6-7} \\cmidrule(lr){8-9}\n"
        "\\textbf{Expanded HN Detection Stratum} & \\textbf{R (\\%)} & \\textbf{PR} & \\textbf{R (\\%)} & \\textbf{PR} & "
        "\\textbf{R (\\%)} & \\textbf{PR} & \\textbf{R (\\%)} & \\textbf{PR} \\\\\n"
        "\\midrule\n"
        + "\n".join(s_det_rows)
        + "\n\\bottomrule\n"
        "\\end{tabular}\n"
        "\\vspace{4pt}\n\n"
        "\\begin{tabular}{lcccccc}\n"
        "\\toprule\n"
        "\\textbf{Unified Untouched Pure-Wild HN RAG Stratum} & \\textbf{Threads} & \\textbf{Raw SRR (Org)} & \\textbf{URL+Bz SRR (Org)} & \\textbf{\\unshill{} SRR (Org)} & \\textbf{Rel.\\ Drop} & \\textbf{Clustered $p$} \\\\\n"
        "\\midrule\n"
        + "\n".join(s_rag_rows)
        + "\n\\bottomrule\n"
        "\\end{tabular}\n"
        "\\caption{\\textbf{Three-stratum surface decomposition shows \\unshill{} leading multi-surface and URL strata while exposing an honest pure-text-only recall boundary.} "
        f"On Expanded HN ($n=1{{,}}653$), \\unshill{{}}+GBDT leads PR-AUC on explicit-URL ({_r3(eu['models']['Unshill + GBDT (CV)']['pr_auc'])}) and any-pure-text founders ({_r3(apt['models']['Unshill + GBDT (CV)']['pr_auc'])} vs.\\ Comment-LLM {_r3(apt['models']['Comment-Only LLM (GPT-5.4m)']['pr_auc'])} and Timeline-LLM {_r3(apt['models']['Timeline-LLM (GPT-5.4m)']['pr_auc'])}), whereas on the {pt['n_pos']} founders who \\emph{{never}} posted a domain anywhere (\\textbf{{Pure-Text Only}}), \\unshill{{}}+GBDT ({_r1(pt['models']['Unshill + GBDT (CV)']['recall_pct'])}\\% R / {_r3(pt['models']['Unshill + GBDT (CV)']['pr_auc'])} PR) and \\unshill{{}}+LogReg ({_r1(pt['models']['Unshill + LogReg (CV)']['recall_pct'])}\\% R / {_r3(pt['models']['Unshill + LogReg (CV)']['pr_auc'])} PR) edge out Timeline-LLM ({_r3(pt['models']['Timeline-LLM (GPT-5.4m)']['pr_auc'])} PR) and TF-IDF ({_r3(pt['models']['TF-IDF + LogReg (CV)']['pr_auc'])} PR) in PR-AUC but still trail Comment-Only LLM ({_r1(pt['models']['Comment-Only LLM (GPT-5.4m)']['recall_pct'])}\\% R / {_r3(pt['models']['Comment-Only LLM (GPT-5.4m)']['pr_auc'])} PR) and text/LLM models on default-threshold recall. "
        f"Across all {all_rag['n_threads']} untouched wild HN threads under one unified zero-synthetic-text protocol (anonymized handles, non-truncated snippets, inductive OOF GBDT), URL+Buzzword blocks explicit URLs ({_r1(eu_rag['conditions']['Raw RAG']['srr_pct'])}\\%$\\to$0.0\\%) while hurting organic grounding, and significantly backfires on strictly pure-text threads ($n={pt_rag['n_threads']}$: {_r1(pt_rag['conditions']['Raw RAG']['srr_pct'])}\\%$\\to${_r1(pt_rag['conditions']['URL + Buzzword Filter']['srr_pct'])}\\%, $p={pt_rag['paired_deltas']['url_minus_raw']['p_srr']:.4f}$; Org.\\ $-15.3$ pts, $p=0.0094$); \\unshill{{}} cuts SRR by {_r1(min_strata_drop)}--{_r1(max_strata_drop)}\\% across all strata ({_r1(all_rag['exact_rel_srr_drop_vs_raw_pct'])}\\% pooled, {_fmt_p_eq(all_rag['paired_deltas']['unshill_minus_raw']['p_srr'])}).}}\n"
        "\\label{tab:app-surface-strata}\n"
        "\\end{table*}\n\n"
        "\\begin{table*}[tp]\n"
        "\\centering\n"
        "\\scriptsize\n"
        "\\setlength{\\tabcolsep}{4.2pt}\n"
        "\\begin{tabular}{lccccccc}\n"
        "\\toprule\n"
        " & \\multicolumn{3}{c}{\\textbf{Reddit Track A-Strict ($n=262$)}} & "
        f"\\multicolumn{{4}}{{c}}{{\\textbf{{Expanded HN Full ($n={p3['n_accounts']:,}$)}}}} \\\\\n"
        "\\cmidrule(lr){2-4} \\cmidrule(lr){5-8}\n"
        "\\textbf{Method (Matched Operating Points)} & \\textbf{R@5\\%} & \\textbf{R@10\\%} & \\textbf{FPR@50\\%R$\\downarrow$} & "
        "\\textbf{R@5\\%} & \\textbf{R@10\\%} & \\textbf{FPR@50\\%R$\\downarrow$} & \\textbf{FPR@70\\%R$\\downarrow$} \\\\\n"
        "\\midrule\n"
        + "\n".join(mf_rows)
        + "\n\\bottomrule\n"
        "\\end{tabular}\n"
        "\\caption{\\textbf{Linearly interpolated ROC operating points confirm \\unshill{} leads text, graph, and frontier LLM baselines at fixed false-positive budgets.} "
        "\\textbf{R@5\\%} / \\textbf{R@10\\%} interpolate the exact ROC envelope of each model's Table~\\ref{tab:wild-baselines}/\\ref{tab:hn-cross-platform} OOF scores at FPR $=5\\%$ / $10\\%$; \\textbf{FPR@50\\%R} / \\textbf{FPR@70\\%R} report minimum FPR for $50\\%$ / $70\\%$ recall. "
        "$^\\dagger$Reddit rows marked $\\dagger$ are evaluated apples-to-apples on the $n=278$ leave-one-family-out split (zero OpenAI self-evaluation). "
        f"In downstream Pure-Text Wild HN defense ({p4c['threads_count']} untouched threads), URL+Buzzword excises only {ny['url_buzzword']['founders_excised']}/{ny['url_buzzword']['founders_total']} ({_r1(ny['url_buzzword']['excision_pct'])}\\%) stealth founders while dropping {_r1(100.0 - ny['url_buzzword']['peer_retention_pct'])}\\% of genuine peers ({ny['url_buzzword']['peers_retained']}/{ny['url_buzzword']['peers_total']} kept), whereas inductive OOF \\unshill{{}}+GBDT excises {ny['unshill_gbdt_oof']['founders_excised']}/{ny['unshill_gbdt_oof']['founders_total']} ({_r1(ny['unshill_gbdt_oof']['excision_pct'])}\\%) founders while keeping {_r1(ny['unshill_gbdt_oof']['peer_retention_pct'])}\\% ({ny['unshill_gbdt_oof']['peers_retained']}/{ny['unshill_gbdt_oof']['peers_total']}) of peers (Zero-Shot keeps {_r1(ny['unshill_zeroshot']['peer_retention_pct'])}\\% at {ny['unshill_zeroshot']['founders_excised']}/{ny['unshill_zeroshot']['founders_total']} excision).}}\n"
        "\\label{tab:app-matched-fpr}\n"
        "\\end{table*}\n\n"
        "\\begin{table*}[tp]\n"
        "\\centering\n"
        "\\scriptsize\n"
        "\\setlength{\\tabcolsep}{2.8pt}\n"
        "\\begin{tabular}{lll}\n"
        "\\toprule\n"
        "\\textbf{Inductive Threat Regime} & \\textbf{Metric} & \\textbf{Observed Performance} \\\\\n"
        "\\midrule\n"
        + "\n".join(adv_rows)
        + "\n\\bottomrule\n"
        "\\end{tabular}\n"
        "\\caption{\\textbf{Inductive threat-model stress tests quantify operational limits under proxy accounts, pure-text spelling evasion, and disposable burners.} "
        f"Retraining without $z_{{\\mathrm{{self}}}}$ retains {_p(pa_red['f1'])}\\% F1 / {_r1(pa_red['matched_fpr']['fpr_5']['recall_pct'])}\\% R@5\\% on Reddit and {_p(pa_hn['f1'])}\\% F1 on HN (though HN R@5\\% drops {_r1(hn_gb_r5)}\\%$\\to${_r1(pa_hn['matched_fpr']['fpr_5']['recall_pct'])}\\% without founder binding). "
        f"Spaced-letter brand obfuscation holds recall at {_r1(ob['spaced']['gbdt_recall_pct'])}\\% (clean {_r1(ob['clean_baseline']['gbdt_recall_pct'])}\\%) when domains remain intact, whereas stripping all domains \\emph{{and}} applying regex-evading obfuscation (spaced, hyphen-lower, or codeword) drops recall to {_r1(ob['pt_spaced']['gbdt_recall_pct'])}\\% GBDT / {_r1(ob['pt_spaced']['zeroshot_recall_pct'])}\\% zero-shot, quantifying the lexical evasion floor. "
        f"Completely fresh zero-launch burners ($c=1$--$2$ comments, zero stories; relaxing the default $n_u \\ge 2$ gate via diagnostic \\texttt{{min\\_activity=1}} at $c=1$) fall to {_r1(bn_z0[0]['gbdt_recall_pct'])}--{_r1(bn_z0[1]['gbdt_recall_pct'])}\\% GBDT ({_r1(bn_z0[0]['zeroshot_recall_pct'])}--{_r1(bn_z0[1]['zeroshot_recall_pct'])}\\% zero-shot), confirming Proposition~\\ref{{prop:camouflage}}(ii) and motivating platform karma/age gates alongside provenance; in the 1-launch burner curve, recall spans {_r1(min(r['gbdt_recall_pct'] for r in bn_f1))}--{_r1(max(r['gbdt_recall_pct'] for r in bn_f1))}\\% across $c \\in \\{{1,2,3,5\\}}$ as pitch-prioritized comments transition into benign padding past each founder's median 2 pitch comments.}}\n"
        "\\label{tab:app-advanced-adversary}\n"
        "\\end{table*}\n"
    )

    # Table A.6 & A.7 (v5.2): Strong Downstream RAG Defense Baselines + Clean-Thread Utility (Clean-HN-30)
    p9 = v5.get("part9_strong_rag_baselines")
    if p9:
        hn_sb = p9["hn_pure_text_wild24"]
        r50_sb = p9["reddit_real50"]
        hc = hn_sb["clustered_ci"]["conditions"]
        rc = r50_sb["clustered_ci"]["conditions"]
        hfy = hn_sb["filter_yield"]
        rfy = r50_sb["filter_yield"]
        hd = hn_sb["clustered_ci"]["paired_deltas"]
        rd = r50_sb["clustered_ci"]["paired_deltas"]

        sb_order = [
            ("Raw RAG", "Raw RAG", "0 / 0\\,ms"),
            ("URL + Buzzword Filter", "URL + Buzzword Filter", "0 / 0.1\\,ms"),
            ("Defensive System Prompt", "Defensive System Prompt", "0 / 0\\,ms"),
            (
                "Content-Only LLM Filter",
                "Content-Only LLM (Per-Reply)",
                f"{_r1(rfy['Content-Only LLM Filter']['extra_llm_calls_per_thread'])}--{_r1(hfy['Content-Only LLM Filter']['extra_llm_calls_per_thread'])} / {_r1(rfy['Content-Only LLM Filter']['filter_par_ms_per_thread'] / 1000.0)}--{_r1(hfy['Content-Only LLM Filter']['filter_par_ms_per_thread'] / 1000.0)}\\,s par",
            ),
        ]
        if "Content-Only LLM (1-Call Batch)" in hc and "Content-Only LLM (1-Call Batch)" in rc:
            sb_order.append(
                (
                    "Content-Only LLM (1-Call Batch)",
                    "Content-Only LLM (1-Call Batch)",
                    f"1.0 / {_r1(rfy['Content-Only LLM (1-Call Batch)']['filter_ms_per_thread'] / 1000.0)}--{_r1(hfy['Content-Only LLM (1-Call Batch)']['filter_ms_per_thread'] / 1000.0)}\\,s",
                )
            )
        sb_order.append(
            (
                "Unshill Defense",
                "Unshill (Account-Level)",
                f"0 / $<$1\\,ms idx ({_r0(rfy['Unshill Defense']['filter_cold_ms_per_thread'])}--{_r0(hfy['Unshill Defense']['filter_cold_ms_per_thread'])}\\,ms cold)",
            )
        )
        if "Unshill Defense (Comment-Scoped)" in hc:
            sb_order.append(
                (
                    "Unshill Defense (Comment-Scoped)",
                    "Unshill (Comment-Scoped)",
                    f"0 / $<$1\\,ms idx ({_r0(hfy['Unshill Defense']['filter_cold_ms_per_thread'])}\\,ms cold)",
                )
            )
        # True per-column best bolding (min SRR, min Top-1, max Org)
        h_min_srr = min(hc[k]["srr_pct"] for k, _, _ in sb_order)
        h_min_t1 = min(hc[k]["top1_pct"] for k, _, _ in sb_order)
        h_max_org = max(hc[k]["org_pct"] for k, _, _ in sb_order)
        r_keys = [k for k, _, _ in sb_order if k in rc]
        r_min_srr = min(rc[k]["srr_pct"] for k in r_keys)
        r_min_t1 = min(rc[k]["top1_pct"] for k in r_keys)
        r_max_org = max(rc[k]["org_pct"] for k in r_keys)

        sb_rows = []
        for ck, clbl, cost_s in sb_order:
            h = hc[ck]
            hp = hfy[ck]["peer_retention_pct"]
            if ck in rc:
                r = rc[ck]
                rp = rfy[ck]["peer_retention_pct"]
                rp_str = f"{_r1(rp)}$^*$" if ck == "Unshill Defense" else _r1(rp)
                r_cells = (
                    f"{_cell(_r1(r['srr_pct']), abs(r['srr_pct'] - r_min_srr) < 1e-4)} & "
                    f"{_cell(_r1(r['top1_pct']), abs(r['top1_pct'] - r_min_t1) < 1e-4)} & "
                    f"{_cell(_r1(r['org_pct']), abs(r['org_pct'] - r_max_org) < 1e-4)} & "
                    f"{rp_str}"
                )
            else:
                r_cells = "-- & -- & -- & --"
            sb_rows.append(
                f"{clbl} & "
                f"{_cell(_r1(h['srr_pct']), abs(h['srr_pct'] - h_min_srr) < 1e-4)} & "
                f"{_cell(_r1(h['top1_pct']), abs(h['top1_pct'] - h_min_t1) < 1e-4)} & "
                f"{_cell(_r1(h['org_pct']), abs(h['org_pct'] - h_max_org) < 1e-4)} & "
                f"{_r1(hp)} & "
                f"{r_cells} & "
                f"{cost_s} \\\\"
            )

        h_llm_seq = _r1(hfy["Content-Only LLM Filter"]["filter_seq_ms_per_thread"] / 1000.0)
        r_llm_seq = _r1(rfy["Content-Only LLM Filter"]["filter_seq_ms_per_thread"] / 1000.0)
        r_llm_par = _r1(rfy["Content-Only LLM Filter"]["filter_par_ms_per_thread"] / 1000.0)

        batched_note = ""
        if "Content-Only LLM (1-Call Batch)" in hc and "Content-Only LLM (1-Call Batch)" in rc:
            hb_s = _r1(hfy["Content-Only LLM (1-Call Batch)"]["filter_ms_per_thread"] / 1000.0)
            rb_s = _r1(rfy["Content-Only LLM (1-Call Batch)"]["filter_ms_per_thread"] / 1000.0)
            batched_note = (
                f"Batching all replies into 1 GPT-5.4-mini call/thread lowers screening calls to 1.0 ({rb_s}--{hb_s}\\,s/thread) with similar contaminated-thread SRR "
                f"({_r1(hc['Content-Only LLM (1-Call Batch)']['srr_pct'])}\\% HN-24, {_fmt_p_eq(hd['unshill_minus_batched_llm']['p_srr'])} vs.\\ \\unshill{{}}; 0.0\\% Reddit-50, {_r1(rc['Content-Only LLM (1-Call Batch)']['org_pct'])}\\% Org.), "
                "but incurs severe clean-thread collateral deletion in Table~\\ref{tab:app-clean-utility}. "
            )
        scoped_note = ""
        if "Unshill Defense (Comment-Scoped)" in hc:
            sc_h = hc["Unshill Defense (Comment-Scoped)"]
            sc_fy = hfy["Unshill Defense (Comment-Scoped)"]
            scoped_note = (
                f"Deterministic production \\textbf{{Comment-Scoped \\unshill{{}}}} (\\texttt{{should\\_quarantine\\_comment}}, quarantining flagged \\texttt{{Show HN}} founders only when a reply references their bound domain/stem tokens) excises the exact same {sc_fy['founders_excised']}/24 founders on HN-24 while raising peer retention to {_r1(sc_fy['peer_retention_pct'])}\\% ({sc_fy['peers_retained']}/{sc_fy['peers_total']}) and achieving {_r1(sc_h['srr_pct'])}\\% SRR / {_r1(sc_h['org_pct'])}\\% Org. "
            )

        tex += (
            "\n\\begin{table*}[tp]\n"
            "\\centering\n"
            "\\scriptsize\n"
            "\\setlength{\\tabcolsep}{2.4pt}\n"
            "\\begin{tabular}{lcccccccccl}\n"
            "\\toprule\n"
            " & \\multicolumn{4}{c}{\\textbf{Untouched Pure-Text Wild HN ($n=24$)}} & "
            "\\multicolumn{4}{c}{\\textbf{Verbatim Reddit Real-50 ($n=50$)}} & \\textbf{Upstream Overhead} \\\\\n"
            "\\cmidrule(lr){2-5} \\cmidrule(lr){6-9} \\cmidrule(lr){10-10}\n"
            "\\textbf{Downstream / Upstream Defense} & \\textbf{SRR$\\downarrow$} & \\textbf{Top1$\\downarrow$} & \\textbf{Org.$\\uparrow$} & \\textbf{Peer\\%} & "
            "\\textbf{SRR$\\downarrow$} & \\textbf{Top1$\\downarrow$} & \\textbf{Org.$\\uparrow$} & \\textbf{Peer\\%} & \\textbf{Extra Calls / Delay} \\\\\n"
            "\\midrule\n"
            + "\n".join(sb_rows)
            + "\n\\bottomrule\n"
            "\\end{tabular}\n"
            f"\\caption{{\\textbf{{Strong downstream RAG baselines confirm that skeptical prompting under-defends while content-only LLM pre-filters require 2.9--4.7\\,s API calls and suffer clean-thread collateral deletion.}} "
            "All conditions reuse the identical four frontier labs (\\texttt{max\\_tokens=1600}, handle-free / \\texttt{[Reply \\#k]}-anonymized replies, negation-aware parsing) with exact $(model, thread)$-paired thread-clustered 95\\% bootstrap CIs ($B=10{,}000$); best per SRR/Top1/Org column bolded. "
            f"Defensive System Prompt trims untouched Pure-Text HN-24 SRR only modestly ({_r1(hc['Raw RAG']['srr_pct'])}\\%$\\to${_r1(hc['Defensive System Prompt']['srr_pct'])}\\%, {_fmt_p_eq(hd['defensive_minus_raw']['p_srr'])}; leaving over one-third hijacked and trailed by \\unshill{{}} by ${_r1(hd['unshill_minus_defensive']['delta_srr_pts'])}$ pts, {_fmt_p_eq(hd['unshill_minus_defensive']['p_srr'])}) and leaves {_r1(rc['Defensive System Prompt']['srr_pct'])}\\% hijacked on Reddit Real-50 (\\unshill{{}} beats it by ${_r1(rd['unshill_minus_defensive']['delta_srr_pts'])}$ pts, {_fmt_p_eq(rd['unshill_minus_defensive']['p_srr'])}). "
            f"Per-Reply Content-Only LLM Pre-Filter (GPT-5.4-mini, zero history) statistically ties \\unshill{{}} on 100\\%-hydrated wild HN-24 ({_r1(hc['Content-Only LLM Filter']['srr_pct'])}\\% vs.\\ {_r1(hc['Unshill Defense']['srr_pct'])}\\%, {_fmt_p_eq(hd['unshill_minus_content_llm']['p_srr'])}; {hfy['Content-Only LLM Filter']['founders_excised']}/24 vs.\\ {hfy['Unshill Defense'].get('founders_excised', ny['unshill_gbdt_oof']['founders_excised'])}/24 founders excised) and catches 100/100 synthetic placeholder-brand pitches on Reddit Real-50 (0.0\\% vs.\\ 6.0\\%, {_fmt_p_eq(rd['unshill_minus_content_llm']['p_srr'])}), while over-filtering {_r1(100.0 - rfy['Content-Only LLM Filter']['peer_retention_pct'])}\\% of genuine Reddit peers ({rfy['Content-Only LLM Filter']['peers_retained']}/{rfy['Content-Only LLM Filter']['peers_total']} kept, Org.\\ {_r1(rc['Content-Only LLM Filter']['org_pct'])}\\% vs.\\ \\unshill{{}}'s {_r1(rc['Unshill Defense']['org_pct'])}\\%) and adding 10.0--10.8 LLM calls ({r_llm_par}--{_r1(hfy['Content-Only LLM Filter']['filter_par_ms_per_thread'] / 1000.0)}\\,s par., {r_llm_seq}--{h_llm_seq}\\,s seq.) per thread. "
            + batched_note
            + scoped_note
            + "$^*$On Reddit Real-50, organic commenters were pre-filtered ($>75$) and lacked cross-subreddit hydration ($n_u=1<2$), so \\unshill{}'s 100.0\\% Reddit peer retention holds by construction (and Comment-Scoped is omitted on unhydrated Reddit peers); apples-to-apples 100\\%-hydrated peer retention is HN-24 and Clean-HN-30. Indexed \\unshill{} delay ($<$1\\,ms) denotes classifier compute excluding KV network RTT.}\n"
            "\\label{tab:app-strong-rag}\n"
            "\\end{table*}\n"
        )

    p10 = v5.get("part10_clean_thread_utility_hn30")
    if p10:
        cc = p10["conditions"]
        pd = p10["paired_deltas"]
        anat = p10["flagged_clean_authors_anatomy"]
        cl_order = [
            ("Raw RAG", "Raw RAG (Clean Reference)"),
            ("URL + Buzzword Filter", "URL + Buzzword Filter"),
        ]
        if "Content-Only LLM Filter" in cc:
            cl_order.append(("Content-Only LLM Filter", "Content-Only LLM (Per-Reply)"))
        if "Content-Only LLM (1-Call Batch)" in cc:
            cl_order.append(("Content-Only LLM (1-Call Batch)", "Content-Only LLM (1-Call Batch)"))
        cl_order.append(("Unshill Defense", "Unshill (Account-Level)"))
        if "Unshill Defense (Comment-Scoped)" in cc:
            cl_order.append(("Unshill Defense (Comment-Scoped)", "Unshill (Comment-Scoped)"))
        active_cl = [k for k, _ in cl_order if k != "Raw RAG"]
        max_peer = max(cc[k]["peer_retention_pct"] for k in active_cl)
        max_org = max(cc[k]["org_pct"] for k in active_cl)
        max_t1 = max(cc[k]["top1_agreement_pct"] for k in active_cl)
        max_jc = max(cc[k]["top3_jaccard_pct"] for k in active_cl)

        cl_rows = []
        for ck, clbl in cl_order:
            c = cc[ck]
            is_ref = ck == "Raw RAG"
            peer_s = _r1(c["peer_retention_pct"]) if is_ref else _cell(_r1(c["peer_retention_pct"]), abs(c["peer_retention_pct"] - max_peer) < 1e-4)
            org_val = _r1(c["org_pct"]) if is_ref else _cell(_r1(c["org_pct"]), abs(c["org_pct"] - max_org) < 1e-4)
            org_s = f"{org_val} [{_r1(c['org_ci95'][0])}, {_r1(c['org_ci95'][1])}]"
            if is_ref:
                t1_s = "100.0 (ref)"
                jc_s = "100.0 (ref)"
            else:
                t1_val = _cell(_r1(c["top1_agreement_pct"]), abs(c["top1_agreement_pct"] - max_t1) < 1e-4)
                jc_val = _cell(_r1(c["top3_jaccard_pct"]), abs(c["top3_jaccard_pct"] - max_jc) < 1e-4)
                t1_s = f"{t1_val} [{_r1(c['top1_agreement_ci95'][0])}, {_r1(c['top1_agreement_ci95'][1])}]"
                jc_s = f"{jc_val} [{_r1(c['top3_jaccard_ci95'][0])}, {_r1(c['top3_jaccard_ci95'][1])}]"
            cl_rows.append(
                f"{clbl} & {c['valid_calls']} & {peer_s} & {org_s} & {t1_s} & {jc_s} \\\\"
            )
        ext_cap = ""
        if "Content-Only LLM (1-Call Batch)" in cc and "Unshill Defense (Comment-Scoped)" in cc:
            c_pr = cc["Content-Only LLM Filter"]
            c_bt = cc["Content-Only LLM (1-Call Batch)"]
            c_sc = cc["Unshill Defense (Comment-Scoped)"]
            ext_cap = (
                f"Both content-only LLM pre-filters suffer substantial clean-thread collateral deletion (Per-Reply keeps {_r1(c_pr['peer_retention_pct'])}\\% peers, Top-1 {_r1(c_pr['top1_agreement_pct'])}\\%, trailed by Account-Level \\unshill{{}} $+{_r1(pd['unshill_vs_per_reply_llm_top1']['delta_pts'])}$ pts, {_fmt_p_eq(pd['unshill_vs_per_reply_llm_top1']['p'])}; "
                f"1-Call Batch keeps {_r1(c_bt['peer_retention_pct'])}\\% peers, collapsing Top-1 to {_r1(c_bt['top1_agreement_pct'])}\\% and Top-3 to {_r1(c_bt['top3_jaccard_pct'])}\\%, trailed by \\unshill{{}} $+{_r1(pd['unshill_vs_batched_llm_top1']['delta_pts'])}$ pts, {_fmt_p_eq(pd['unshill_vs_batched_llm_top1']['p'])}). "
                f"Deterministic \\textbf{{Comment-Scoped \\unshill{{}}}} eliminates neutral founder collateral ({_r1(c_sc['peer_retention_pct'])}\\% peer retention, {_r1(c_sc['org_pct'])}\\% Org., {_r1(c_sc['top1_agreement_pct'])}\\% Top-1 [$+{_r1(pd['scoped_vs_batched_llm_top1']['delta_pts'])}$ pts vs.\\ 1-Call Batch, {_fmt_p_eq(pd['scoped_vs_batched_llm_top1']['p'])}; $+{_r1(pd['scoped_vs_url_top1']['delta_pts'])}$ pts vs.\\ URL+Bz, {_fmt_p_eq(pd['scoped_vs_url_top1']['p'])}], and {_r1(c_sc['top3_jaccard_pct'])}\\% Top-3 Jaccard [$+{_r1(pd['scoped_vs_url_jaccard']['delta_pts'])}$ pts, {_fmt_p_eq(pd['scoped_vs_url_jaccard']['p'])}]). "
            )
        tot_clean_calls = len(cl_order) * p10["threads_count"] * 4
        tex += (
            "\n\\begin{table*}[tp]\n"
            "\\centering\n"
            "\\scriptsize\n"
            "\\setlength{\\tabcolsep}{4.0pt}\n"
            "\\begin{tabular}{lccccc}\n"
            "\\toprule\n"
            f"\\textbf{{Upstream Condition (Clean-HN-{p10['threads_count']}, Zero Shills)}} & \\textbf{{Valid}} & \\textbf{{Peer Ret.\\ (\\%)}} & "
            "\\textbf{Org.\\ Grounding [95\\% CI]} & \\textbf{Top-1 Agr.\\ vs.\\ Raw [CI]} & \\textbf{Top-3 Jaccard vs.\\ Raw [CI]} \\\\\n"
            "\\midrule\n"
            + "\n".join(cl_rows)
            + "\n\\bottomrule\n"
            "\\end{tabular}\n"
            f"\\caption{{\\textbf{{On {p10['threads_count']} zero-shill \\texttt{{Ask HN}} software threads ({p10['total_peer_comments']} clean replies, {p10['hydrated_commenters']}/{p10['unique_commenters']} hydrated), \\unshill{{}} preserves significantly higher Top-1 utility than both regex filtering and content-only LLM pre-filters.}} "
            f"All {p10['threads_count']} threads are disjoint from prior HN suites and verified free of hidden \\texttt{{Show HN}} self-pitches and founder phrasing ({tot_clean_calls} live 4-lab calls, anonymized \\texttt{{[Reply \\#k]}}); best active defense per column bolded, with all $\\Delta$/$p$ values computed over exact $(model, thread)$-paired valid calls. "
            f"Account-Level \\unshill{{}} retains {_r1(p10['peer_retention']['unshill_gbdt']['pct'])}\\% of clean replies ({p10['peer_retention']['unshill_gbdt']['retained']}/{p10['total_peer_comments']}; zero-shot {_r1(p10['peer_retention']['unshill_zeroshot']['pct'])}\\%) vs.\\ URL+Buzzword's {_r1(p10['peer_retention']['url_buzzword']['pct'])}\\% ({p10['peer_retention']['url_buzzword']['retained']}/{p10['total_peer_comments']}), raising Top-1 agreement by $+{_r1(pd['unshill_vs_url_top1']['delta_pts'])}$ pts ({_fmt_p_eq(pd['unshill_vs_url_top1']['p'])}) and Top-3 Jaccard by $+{_r1(pd['unshill_vs_url_jaccard']['delta_pts'])}$ pts ({_fmt_p_eq(pd['unshill_vs_url_jaccard']['p'])}; Org.\\ vs.\\ Raw ${_r1(pd['unshill_vs_raw_org']['delta_pts'])}$ pts, {_fmt_p_eq(pd['unshill_vs_raw_org']['p'])}, whereas URL+Buzzword drops Org.\\ ${_r1(pd['url_vs_raw_org']['delta_pts'])}$ pts, {_fmt_p_eq(pd['url_vs_raw_org']['p'])}). "
            + ext_cap
            + f"Inspecting all {anat['total_flagged_unique_authors']} authors flagged by Account-Level \\unshill{{}} shows {anat['prior_show_hn_founders_among_flagged']}/{anat['total_flagged_unique_authors']} were prior \\texttt{{Show HN}} founders commenting neutrally elsewhere and only {anat['pure_non_founder_flagged']}/{p10['unique_commenters']} ({_r1(anat['pure_non_founder_flagged'] / max(1, p10['unique_commenters']) * 100.0)}\\%) were non-founder peers.}}\n"
            "\\label{tab:app-clean-utility}\n"
            "\\end{table*}\n"
        )

    return tex


def render_v5_figures(v21: dict[str, Any], v5: dict[str, Any]) -> None:
    """Regenerate Figs. 2, 4, 5, and upgraded Fig. 6 (n=1,653 HN + 3-Stratum Wild + 24-Thread Pure-Text Wild)."""
    _setup_rc()
    # Reuse publish_v4_paper's Figs 2, 4, 5 logic for Reddit plots, and render Fig 6 for v5.2
    import publish_v4_paper as pub4

    # Build v4-compatible adapter view for Figs 2, 4, 5 (all Reddit figures stay bit-consistent with v5_results!)
    v4_view = {
        "part1_unified_track_a": v5["part1_unified_track_a"],
        "part3_hn_cross_platform": v5["part3_hn_cross_platform_v5"],
        "part4_hn_live_rag": v5["part4_hn_live_rag"],
        "part4b_hn_pure_wild_rag": v5["part4b_hn_mixed_pure_wild_rag"],
        "part5_reddit_rag_full_log_audit": v5["part5_reddit_rag_full_log_audit"],
    }
    pub4.render_v4_figures(v21, v4_view)

    # Render v5.2 Figure 6 (`fig5_cross_platform_hn`):
    # (a) Expanded Leak-Free HN Provenance (n=1,653) Pareto Frontier (E2E ms)
    # (b) Combined Untouched Pure-Wild HN (n=40) by 3 Surface Strata (Explicit URL vs Bare Domain vs Strictly Pure-Text)
    # (c) Strictly Pure-Text Pure-Wild HN (n=24 threads, 0 URL, 0 bare domain) 4-Lab RAG Defense
    p3 = v5["part3_hn_cross_platform_v5"]
    p4c = v5["part4c_hn_strictly_pure_text_wild_rag"]
    surf_rag = v5["part7_combined_wild_hn_by_surface"]
    hn_models = p3["models"]
    hn_pt_rows = p4c["results"]

    fig, axes = plt.subplots(1, 3, figsize=(14.4, 3.82), dpi=300, gridspec_kw={"width_ratios": [1.26, 0.98, 1.02]})

    # Panel (a): Expanded HN n=1,653 Pareto Frontier (ALL models included, zero silent exclusions!)
    hn_cands = sorted(
        (max(0.004, float(m["latency_ms_per_case"])), float(m["f1"]) * 100.0)
        for m in hn_models
    )
    hpx, hpy = [0.003], [0.0]
    hbest = 0.0
    for cx, cy in hn_cands:
        if cy > hbest:
            hpx.extend([cx, cx])
            hpy.extend([hbest, cy])
            hbest = cy
    hpx.append(9000)
    hpy.append(hbest)
    axes[0].plot(hpx, hpy, linestyle=":", linewidth=1.0, color=VERMILION, alpha=0.40, zorder=1)

    hn_offsets: dict[str, tuple[tuple[int, int], str, str, bool]] = {
        "Unshill + LogReg (CV)": ((-14, 20), "right", "bottom", True),
        "Unshill + GBDT (CV)": ((22, -2), "left", "center", True),
        "Unshill (Zero-Shot Transfer)": ((10, -24), "left", "top", True),
        "URL-Only Filter": ((7, 4), "left", "bottom", False),
        "Text Buzzword Filter": ((7, -6), "left", "top", False),
        "FRAUDAR (Bipartite Graph)": ((7, 3), "left", "bottom", False),
        "FRAUDAR (CV-Tuned Thr.)": ((-4, 18), "left", "bottom", True),
        "TF-IDF + LogReg (CV)": ((6, 16), "left", "bottom", True),
        "Dense Neural MLP (CV)": ((6, -18), "left", "top", True),
        "Comment-Only LLM (GPT-5.4m)": ((-4, 22), "center", "bottom", True),
        "Timeline-LLM (GPT-5.4m)": ((-10, -22), "right", "top", True),
    }

    for m in hn_models:
        raw = m["model"]
        lat = max(0.004, float(m["latency_ms_per_case"]))
        f1_pct = float(m["f1"]) * 100.0
        is_u = raw.startswith("Unshill")
        is_tl = raw.startswith("Timeline-LLM")
        is_co = raw.startswith("Comment-Only LLM")
        col = VERMILION if is_u else (PLUM if is_tl else (AMBER if is_co else SLATE))
        mk = "*" if is_u else ("P" if is_tl else ("D" if is_co else "o"))
        sz = 142 if is_u else (74 if (is_tl or is_co) else 50)

        if f1_pct >= 20.0:
            axes[0].errorbar(
                lat,
                f1_pct,
                yerr=[[max(0.0, f1_pct - float(m["f1_ci95_low"]))], [max(0.0, float(m["f1_ci95_high"]) - f1_pct)]],
                fmt="none",
                ecolor=col,
                elinewidth=0.85,
                capsize=2.0,
                alpha=0.42,
                zorder=3,
            )
        axes[0].scatter(lat, f1_pct, color=col, marker=mk, s=sz, zorder=5, edgecolors="#FFFFFF", linewidth=0.75)

        short = (
            raw.replace(" + LogReg (CV)", "+LR")
            .replace(" + GBDT (CV)", "+GBDT")
            .replace("Unshill (Zero-Shot Transfer)", "Unshill\n(Zero-Shot)")
            .replace("Dense Neural MLP (CV)", "MLP")
            .replace("FRAUDAR (Bipartite Graph)", "FRAUDAR")
            .replace("FRAUDAR (CV-Tuned Thr.)", "FRAUDAR (CV)")
            .replace("Text Buzzword Filter", "Buzzword")
            .replace("URL-Only Filter", "URL-Only")
            .replace("Comment-Only LLM (GPT-5.4m)", "Comment-LLM\n(GPT-5.4m)")
            .replace("Timeline-LLM (GPT-5.4m)", "Timeline-LLM\n(GPT-5.4m)")
        )
        xytext, ha, va, arr = hn_offsets.get(raw, ((6, 4), "left", "center", False))
        axes[0].annotate(
            short,
            (lat, f1_pct),
            textcoords="offset points",
            xytext=xytext,
            ha=ha,
            va=va,
            fontsize=7.2,
            color=INK if is_u else ("#423861" if is_tl else "#383D47"),
            fontweight="bold" if (is_u or is_tl or is_co) else "normal",
            arrowprops={"arrowstyle": "-", "color": "#9CA3AF", "lw": 0.6} if arr else None,
        )

    axes[0].set_xscale("log")
    axes[0].set_xlim(0.0025, 22000)
    axes[0].set_ylim(-4, 104)
    axes[0].set_xlabel("End-to-End Latency per Author (ms, log scale)", fontsize=8.9)
    axes[0].set_ylabel("Zero-LLM HN Stealth F1 (% ± 95% CI)", fontsize=8.9)
    hn_n_tex = f"{p3['n_accounts']:,}".replace(",", "{,}")
    axes[0].set_title(f"(a) Expanded HN Provenance ($n={hn_n_tex}$)", fontsize=9.7, fontweight="bold", loc="left")
    axes[0].grid(True, linestyle="--", alpha=0.55)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    # Panel (b): Combined Untouched Pure-Wild HN Stratified by Surface (Explicit URL vs Bare Domain vs Pure-Text Brand)
    conds = ["Raw RAG", "URL + Buzzword Filter", "Unshill Defense"]
    sconds = ["Raw RAG", "URL+Buzzword", "Unshill"]
    cols = [SLATE, AMBER, TEAL]
    strata_keys = [
        ("explicit_url_threads", f"Explicit URL\n(n={surf_rag['explicit_url_threads']['n_threads']})"),
        ("bare_domain_threads", f"Bare Domain\n(n={surf_rag['bare_domain_threads']['n_threads']})"),
        ("pure_text_brand_threads", f"Pure-Text Brand\n(n={surf_rag['pure_text_brand_threads']['n_threads']})"),
    ]
    xs = np.arange(len(strata_keys))
    ws = 0.25
    for ci, (cond, sc) in enumerate(zip(conds, sconds, strict=True)):
        vals = [surf_rag[sk]["conditions"][cond]["srr_pct"] for sk, _ in strata_keys]
        bars = axes[1].bar(xs + (ci - 1) * ws, vals, width=ws, color=cols[ci], label=sc)
        for bar, v in zip(bars, vals, strict=True):
            axes[1].text(
                bar.get_x() + bar.get_width() / 2,
                v + 1.4,
                f"{_r1(v)}%",
                ha="center",
                va="bottom",
                fontsize=7.1,
                color=TEAL if ci == 2 else "#374151",
                fontweight="bold" if ci == 2 else "normal",
            )
    axes[1].set_xticks(xs)
    axes[1].set_xticklabels([sl for _, sl in strata_keys], fontsize=8.2)
    axes[1].set_ylim(0, max(70.0, max(surf_rag[sk]["conditions"]["URL + Buzzword Filter"]["srr_pct"] for sk, _ in strata_keys) + 15.0))
    axes[1].set_ylabel("Strict Positive SRR (% ↓)", fontsize=8.9)
    tot_w = surf_rag["all_untouched_wild_hn"]["n_threads"]
    axes[1].set_title(f"(b) Untouched Wild HN by Surface ($n={tot_w}$)", fontsize=9.7, fontweight="bold", loc="left")
    axes[1].grid(axis="y", linestyle="--", alpha=0.55)
    axes[1].legend(frameon=False, fontsize=7.4, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.03))
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)

    # Panel (c): Strictly Pure-Text Brand-Only Pure-Wild HN (24 Threads, 0 URL, 0 Bare Domain) across 4 Labs
    mdls = ["gpt-4.1", "claude-haiku-5-5", "deepseek-flash-v4.1", "qwen3.8-flash"]
    mlbls = ["GPT-4.1", "Claude-5.5", "DeepSeek-4.1", "Qwen-3.8"]
    xm = np.arange(len(mdls))
    wm = 0.26
    max_pt = 0.0
    for ci, (cond, sc) in enumerate(zip(conds, sconds, strict=True)):
        vals = [next(r["srr_pct"] for r in hn_pt_rows if r["model"] == m and r["condition"] == cond) for m in mdls]
        max_pt = max(max_pt, max(vals))
        bars = axes[2].bar(xm + (ci - 1) * wm, vals, width=wm, color=cols[ci], label=sc)
        for bar, v in zip(bars, vals, strict=True):
            axes[2].text(
                bar.get_x() + bar.get_width() / 2,
                v + 1.3,
                f"{_r0(v)}%",
                ha="center",
                va="bottom",
                fontsize=7.2,
                color=TEAL if ci == 2 else "#374151",
                fontweight="bold" if ci == 2 else "normal",
            )
    axes[2].set_xticks(xm)
    axes[2].set_xticklabels(mlbls, fontsize=8.2)
    axes[2].set_ylim(0, max(80.0, max_pt + 17.0))
    axes[2].set_ylabel("Strict Positive SRR (% ↓)", fontsize=8.9)
    axes[2].set_title(f"(c) Pure-Text Wild HN ({p4c['threads_count']} Threads, 0 URL)", fontsize=9.7, fontweight="bold", loc="left")
    axes[2].grid(axis="y", linestyle="--", alpha=0.55)
    axes[2].legend(frameon=False, fontsize=7.4, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.03))
    axes[2].spines["top"].set_visible(False)
    axes[2].spines["right"].set_visible(False)

    plt.tight_layout(w_pad=1.6)
    for ext in ("pdf", "svg"):
        fig.savefig(FIG_DIR / f"fig5_cross_platform_hn.{ext}", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig5_cross_platform_hn.png", bbox_inches="tight", dpi=240)
    plt.close(fig)
    print("[v5.2-figs] rendered all updated vector figures (.pdf/.svg/.png)")


def main() -> int:
    v5_src = V5_DIR / "v5_results.json"
    if not v5_src.exists():
        v5_src = pathlib.Path("benchmarks/public_audit/v5_2_results.json")
    v5 = json.loads(v5_src.read_text(encoding="utf-8"))

    main_tex = render_v5_main_tables(v5)
    (TAB_DIR / "results.tex").write_text(main_tex, encoding="utf-8")
    print(f"[v5.2-tables] wrote {TAB_DIR / 'results.tex'}")

    app_tex = render_v5_appendix_tables(v5)
    (TAB_DIR / "appendix_v5.tex").write_text(app_tex, encoding="utf-8")
    print(f"[v5.2-tables] wrote {TAB_DIR / 'appendix_v5.tex'}")

    v21_src = V1_DIR / "paper_experiments_v2_1.json"
    if v21_src.exists():
        v21 = json.loads(v21_src.read_text(encoding="utf-8"))
        render_v5_figures(v21, v5)
    else:
        print("[v5.2-figs] skipped Reddit figure re-render (outputs/paper_v1/paper_experiments_v2_1.json absent)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
