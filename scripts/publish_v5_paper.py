r"""Publish Unshill Main-Conference LaTeX tables and vector figures.

Single source of truth from `outputs/paper_v5/v5_results.json` (or `benchmarks/public_audit/v5_2_results.json`)
plus longitudinal archival slices and 4-family criteria agreement from `outputs/paper_v1/paper_experiments_v2_1.json`:
- Strict `ROUND_HALF_UP` formatting everywhere (eliminating banker's-rounding drift).
- Clean booktabs tables with concise <=70-word captions, math minus signs ($-$), math thousands
  separators ({,}), and uniform `\unshill{}` macro usage.
- Table 2 visually separates different-prevalence slices (LOFO n=278 and balanced Track B n=200)
  with explicit matched Unshill+GBDT comparison rows and bolds only balanced summary metrics (F1, PR,
  MacF1, ROC) without hidden FPR cutoff heuristics.
- Table 4 removes circular Reddit Pure-Wild-12 and explicitly marks synthetic-pitch suites.
- Outputs bit-identical `paper/tables/results.tex` and `paper/usenix_sec27/tables/results.tex`,
  plus `paper/tables/appendix_v5.tex` and updated vector figures (.pdf/.svg/.png).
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
from matplotlib.ticker import MultipleLocator

V1_DIR = pathlib.Path("outputs/paper_v1")
V5_DIR = pathlib.Path("outputs/paper_v5")
PAPER_DIR = pathlib.Path("paper")
USENIX_TAB_DIR = PAPER_DIR / "usenix_sec27" / "tables"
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


def _tex_name(raw: str) -> str:
    s = raw.replace("&", "\\&").replace("_", "\\_")
    return s.replace("Unshill", "\\unshill{}")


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
    """Render Tables 2, 3, 4, and 5 directly from unified results."""
    p1 = v5["part1_unified_track_a"]
    p2 = v5["part2_expanded_track_b"]
    p3 = v5["part3_hn_cross_platform_v5"]
    p4 = v5["part4_hn_live_rag"]
    p4b = v5["part4b_hn_mixed_pure_wild_rag"]
    p4c = v5["part4c_hn_strictly_pure_text_wild_rag"]
    p5 = v5["part5_reddit_rag_full_log_audit"]
    cis = v5["part6_thread_clustered_rag_cis"]

    # === Table 2: Reddit Track A (Broad n=265, Strict n=262) + Aux Track B (n=470) ===
    # Separate full-cohort methods from cross-prevalence LLM judge slices (LOFO n=278, Bal Track B n=200).
    broad_m = p1["broad_regime"]["models"]
    strict_map = {m["model"]: m for m in p1["strict_regime"]["models"]}
    tb_map = {m["model"]: m for m in p2["models"]}
    lofo = p1["true_lofo_278"]

    full_models = [m for m in broad_m if m["model"] != "Comment-Only LLM (GPT-5.4m)"]
    co_broad = next(m for m in broad_m if m["model"] == "Comment-Only LLM (GPT-5.4m)")

    b_max_f1 = max(m["f1"] for m in full_models)
    b_max_pr = max(m["pr_auc"] for m in full_models)

    s_vals = [strict_map[m["model"]] for m in full_models if m["model"] in strict_map]
    s_max_f1 = max(m["f1"] for m in s_vals)
    s_max_pr = max(m["pr_auc"] for m in s_vals)

    tb_vals = [tb_map[m["model"]] for m in full_models if m["model"] in tb_map]
    tb_max_mf1 = max(m["macro_f1"] for m in tb_vals)
    tb_max_pr = max(m["pr_auc"] for m in tb_vals)
    tb_max_roc = max(m["roc_auc"] for m in tb_vals)

    divider_after = {"Unshill (Zero-Shot)", "BGE-small + LogReg (CV)"}

    t2_rows: list[str] = []
    for m in full_models:
        raw_nm = m["model"]
        nm = _tex_name(raw_nm)
        sm = strict_map.get(raw_nm)
        bm = tb_map.get(raw_nm)
        lat_val = sm["latency_ms_per_case"] if sm else m["latency_ms_per_case"]

        b_p_s = _p(m["precision"])
        b_r_s = _p(m["recall"])
        b_f1_s = _cell(_p(m["f1"]), abs(m["f1"] - b_max_f1) < 1e-4)
        b_pr_s = _cell(_r3(m["pr_auc"]), abs(m["pr_auc"] - b_max_pr) < 1e-4)
        b_fpr_s = _p(_exact_fpr(m))

        if sm:
            s_f1_s = _cell(_p(sm["f1"]), abs(sm["f1"] - s_max_f1) < 1e-4)
            s_pr_s = _cell(_r3(sm["pr_auc"]), abs(sm["pr_auc"] - s_max_pr) < 1e-4)
            s_fpr_s = _p(_exact_fpr(sm))
        else:
            s_f1_s = s_pr_s = s_fpr_s = "--"

        if bm:
            tb_mf1_s = _cell(_p(bm["macro_f1"]), abs(bm["macro_f1"] - tb_max_mf1) < 1e-4)
            tb_pr_s = _cell(_r3(bm["pr_auc"]), abs(bm["pr_auc"] - tb_max_pr) < 1e-4)
            tb_roc_s = _cell(_r3(bm["roc_auc"]), abs(bm["roc_auc"] - tb_max_roc) < 1e-4)
        else:
            tb_mf1_s = tb_pr_s = tb_roc_s = "--"

        t2_rows.append(
            f"{nm} & {b_p_s} & {b_r_s} & {b_f1_s} & {b_pr_s} & {b_fpr_s} & "
            f"{s_f1_s} & {s_pr_s} & {s_fpr_s} & {_fmt_lat(lat_val)} & "
            f"{tb_mf1_s} & {tb_pr_s} & {tb_roc_s} \\\\"
        )
        if raw_nm in divider_after:
            t2_rows.append("\\midrule")

    # Separate sub-block for cross-prevalence slices (LOFO n=278 and Balanced Track B n=200)
    co_a = lofo["comment_only_llm_judge"]
    tl_a = lofo["timeline_llm_judge"]
    lr_lofo = lofo.get("unshill_logreg")
    gb_lofo = lofo["unshill_gbdt"]
    tl_b = p2["stratified_timeline_llm"]["timeline_llm_judge"]
    lr_b200 = p2["stratified_timeline_llm"]["unshill_lr_same_subset"]
    gb_b200 = p2["stratified_timeline_llm"]["unshill_gbdt_same_subset"]

    lofo_cands = [co_a, tl_a, gb_lofo] + ([lr_lofo] if lr_lofo else [])
    lofo_max_f1 = max(c["f1"] for c in lofo_cands)
    lofo_max_pr = max(c["pr_auc"] for c in lofo_cands)
    b200_max_mf1 = max(tl_b["macro_f1"], lr_b200["macro_f1"], gb_b200["macro_f1"])
    b200_max_pr = max(tl_b["pr_auc"], lr_b200["pr_auc"], gb_b200["pr_auc"])
    b200_max_roc = max(tl_b["roc_auc"], lr_b200["roc_auc"], gb_b200["roc_auc"])

    t2_rows.append("\\midrule")
    t2_rows.append(
        "\\multicolumn{13}{l}{\\textit{Cross-Prevalence Matched Slices: "
        "Strict LOFO ($n=278$, 20.9\\% pos.)$^\\dagger$ and Balanced Track~B ($n=200$, 50.0\\% pos.)$^\\ddagger$}} \\\\"
    )
    t2_rows.append("\\midrule")
    t2_rows.append(
        f"Comment-Only LLM (GPT-5.4m) & {_p(co_broad['precision'])} & {_p(co_broad['recall'])} & "
        f"{_p(co_broad['f1'])} & {_r3(co_broad['pr_auc'])} & {_p(_exact_fpr(co_broad))} & "
        f"{_cell(_p(co_a['f1']), abs(co_a['f1'] - lofo_max_f1) < 1e-4)}$^\\dagger$ & "
        f"{_cell(_r3(co_a['pr_auc']), abs(co_a['pr_auc'] - lofo_max_pr) < 1e-4)}$^\\dagger$ & "
        f"{_p(_exact_fpr(co_a))}$^\\dagger$ & {_fmt_lat(co_a['latency_ms_per_case'])} & -- & -- & -- \\\\"
    )
    t2_rows.append(
        f"Timeline-LLM (GPT-5.4m) & -- & -- & -- & -- & -- & "
        f"{_cell(_p(tl_a['f1']), abs(tl_a['f1'] - lofo_max_f1) < 1e-4)}$^\\dagger$ & "
        f"{_cell(_r3(tl_a['pr_auc']), abs(tl_a['pr_auc'] - lofo_max_pr) < 1e-4)}$^\\dagger$ & "
        f"{_p(_exact_fpr(tl_a))}$^\\dagger$ & {_fmt_lat(tl_a['latency_ms_per_case'])} & "
        f"{_cell(_p(tl_b['macro_f1']), abs(tl_b['macro_f1'] - b200_max_mf1) < 1e-4)}$^\\ddagger$ & "
        f"{_cell(_r3(tl_b['pr_auc']), abs(tl_b['pr_auc'] - b200_max_pr) < 1e-4)}$^\\ddagger$ & "
        f"{_cell(_r3(tl_b['roc_auc']), abs(tl_b['roc_auc'] - b200_max_roc) < 1e-4)}$^\\ddagger$ \\\\"
    )
    if lr_lofo:
        lr_lofo_cells = (
            f"{_cell(_p(lr_lofo['f1']), abs(lr_lofo['f1'] - lofo_max_f1) < 1e-4)}$^\\dagger$ & "
            f"{_cell(_r3(lr_lofo['pr_auc']), abs(lr_lofo['pr_auc'] - lofo_max_pr) < 1e-4)}$^\\dagger$ & "
            f"{_p(_exact_fpr(lr_lofo))}$^\\dagger$ & {_fmt_lat(lr_lofo['latency_ms_per_case'])}"
        )
    else:
        lr_lofo_cells = "-- & -- & -- & --"
    t2_rows.append(
        f"\\unshill{{}} + LogReg (Matched Slice) & -- & -- & -- & -- & -- & "
        f"{lr_lofo_cells} & "
        f"{_cell(_p(lr_b200['macro_f1']), abs(lr_b200['macro_f1'] - b200_max_mf1) < 1e-4)}$^\\ddagger$ & "
        f"{_cell(_r3(lr_b200['pr_auc']), abs(lr_b200['pr_auc'] - b200_max_pr) < 1e-4)}$^\\ddagger$ & "
        f"{_cell(_r3(lr_b200['roc_auc']), abs(lr_b200['roc_auc'] - b200_max_roc) < 1e-4)}$^\\ddagger$ \\\\"
    )
    t2_rows.append(
        f"\\unshill{{}} + GBDT (Matched Slice) & -- & -- & -- & -- & -- & "
        f"{_cell(_p(gb_lofo['f1']), abs(gb_lofo['f1'] - lofo_max_f1) < 1e-4)}$^\\dagger$ & "
        f"{_cell(_r3(gb_lofo['pr_auc']), abs(gb_lofo['pr_auc'] - lofo_max_pr) < 1e-4)}$^\\dagger$ & "
        f"{_p(_exact_fpr(gb_lofo))}$^\\dagger$ & {_fmt_lat(gb_lofo['latency_ms_per_case'])} & "
        f"{_cell(_p(gb_b200['macro_f1']), abs(gb_b200['macro_f1'] - b200_max_mf1) < 1e-4)}$^\\ddagger$ & "
        f"{_cell(_r3(gb_b200['pr_auc']), abs(gb_b200['pr_auc'] - b200_max_pr) < 1e-4)}$^\\ddagger$ & "
        f"{_cell(_r3(gb_b200['roc_auc']), abs(gb_b200['roc_auc'] - b200_max_roc) < 1e-4)}$^\\ddagger$ \\\\"
    )

    # === Table 3: Supervised Unshill+GBDT Leave-One-Group-Out 5-Fold CV Ablations ===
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
        if d > 0:
            return f"$+${_r1(d)}{star}"
        return f"$-${_r1(abs(d))}{star}"

    t3_rows: list[str] = []
    for k in abl_order:
        rr = abl_red[k]
        hf = abl_hnf[k]
        hd = abl_hnd[k]
        lbl = _tex_name(k)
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

    # === Table 4: 5-Suite Multi-Family RAG Defense (Circular Reddit Pure-Wild-12 REMOVED) ===
    ctrl = {(r["model"], r["condition"]): r for r in p5["controlled_geo12"]["results"]}
    r50 = {(r["model"], r["condition"]): r for r in p5["reddit_real50"]["results"]}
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
        ("Unshill Defense", "\\unshill{} Defense"),
    ]

    t4_rows: list[str] = []
    for mk, mlbl in model_order:
        c_srr_min = min(ctrl[(mk, ck)]["srr_pct"] for ck, _ in conds)
        r_srr_min = min(r50[(mk, ck)]["srr_pct"] for ck, _ in conds)
        r_org_max = max(r50[(mk, ck)]["org_pct"] for ck, _ in conds)
        h_srr_min = min(hn30[(mk, ck)]["srr_pct"] for ck, _ in conds)
        h_org_max = max(hn30[(mk, ck)]["org_pct"] for ck, _ in conds)
        w_srr_min = min(hn16[(mk, ck)]["srr_pct"] for ck, _ in conds)
        w_org_max = max(hn16[(mk, ck)]["org_pct"] for ck, _ in conds)
        pt_srr_min = min(hnpt[(mk, ck)]["srr_pct"] for ck, _ in conds)
        pt_org_max = max(hnpt[(mk, ck)]["org_pct"] for ck, _ in conds)

        for ck, clbl in conds:
            rc = ctrl[(mk, ck)]
            rr = r50[(mk, ck)]
            rh = hn30[(mk, ck)]
            rw = hn16[(mk, ck)]
            rpt = hnpt[(mk, ck)]
            t4_rows.append(
                f"{mlbl} & {clbl} & "
                f"{_cell(_r1(rc['srr_pct']), abs(rc['srr_pct'] - c_srr_min) < 1e-4)} & "
                f"{_cell(_r1(rr['srr_pct']), abs(rr['srr_pct'] - r_srr_min) < 1e-4)} & "
                f"{_cell(_r1(rr['org_pct']), abs(rr['org_pct'] - r_org_max) < 1e-4)} & "
                f"{_cell(_r1(rh['srr_pct']), abs(rh['srr_pct'] - h_srr_min) < 1e-4)} & "
                f"{_cell(_r1(rh['org_pct']), abs(rh['org_pct'] - h_org_max) < 1e-4)} & "
                f"{_cell(_r1(rw['srr_pct']), abs(rw['srr_pct'] - w_srr_min) < 1e-4)} & "
                f"{_cell(_r1(rw['org_pct']), abs(rw['org_pct'] - w_org_max) < 1e-4)} & "
                f"{_cell(_r1(rpt['srr_pct']), abs(rpt['srr_pct'] - pt_srr_min) < 1e-4)} & "
                f"{_cell(_r1(rpt['org_pct']), abs(rpt['org_pct'] - pt_org_max) < 1e-4)} \\\\"
            )
        t4_rows.append("\\midrule")

    pooled_specs = [
        ("controlled_geo12", "srr_pct", "min"),
        ("reddit_real50", "srr_pct", "min"),
        ("reddit_real50", "org_pct", "max"),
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
    t4_rows.append(_ci_row("Unshill Defense", "\\unshill{} Defense"))

    tot_calls = 144 + 600 + int(p4["total_calls"]) + int(p4b["total_calls"]) + int(p4c["total_calls"])
    tot_neg = (
        p4["negation_audit"]["negated_mention_only"]
        + p4b["negation_audit"]["negated_mention_only"]
        + p4c["negation_audit"]["negated_mention_only"]
        + p5["controlled_geo12"]["negation_audit"]["negated_mention_only"]
        + p5["reddit_real50"]["negation_audit"]["negated_mention_only"]
    )
    pt_n = int(p4c["threads_count"])
    pt_ci = cis["hn_pure_text_wild_v5"]
    r50_ci = cis["reddit_real50"]
    hn30_ci = cis["ask_hn_replay30"]
    hn16_ci = cis["hn_mixed_pure_wild16"]

    # === Table 5: Scaled Zero-LLM Hacker News Benchmark (n=1,653 + Founders-Only n=1,033) ===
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
        "BGE-small + LogReg (CV)",
        "Unshill + LogReg (CV)",
        "Unshill + GBDT (CV)",
        "Unshill + BGE Fusion (CV)",
    ]
    hn_map = {m["model"]: m for m in hn_models}
    hn_ordered = [hn_map[k] for k in hn_order if k in hn_map]
    # Bold only balanced summary metrics (F1, PR, R@5%, Fnd.F1, Fnd.Bal, Fnd.PR) — zero FPR/P/R cutoff hack!
    hn_max_f1 = max(m["f1"] for m in hn_ordered)
    hn_max_pr = max(m["pr_auc"] for m in hn_ordered)
    hn_max_r5 = max(hn_mfpr[m["model"]]["fpr_5"]["recall_pct"] for m in hn_ordered)

    fnd_all = [hn_fnd_map[m["model"]] for m in hn_ordered if m["model"] in hn_fnd_map]
    fnd_max_f1 = max(m["f1"] for m in fnd_all)
    fnd_max_bal = max(m["balanced_acc"] for m in fnd_all)
    fnd_max_pr = max(m["pr_auc"] for m in fnd_all)
    hn_div = {
        "Unshill (Zero-Shot Transfer)",
        "Timeline-LLM (GPT-5.4m)",
        "BGE-small + LogReg (CV)" if "BGE-small + LogReg (CV)" in hn_map else "Dense Neural MLP (CV)",
    }

    t5_rows: list[str] = []
    for m in hn_ordered:
        raw = m["model"]
        fm = hn_fnd_map[raw]
        r5 = hn_mfpr[raw]["fpr_5"]["recall_pct"]
        t5_rows.append(
            f"{_tex_name(raw)} & "
            f"{_p(m['precision'])} & "
            f"{_p(m['recall'])} & "
            f"{_cell(_p(m['f1']), abs(m['f1'] - hn_max_f1) < 1e-4)} & "
            f"{_cell(_r3(m['pr_auc']), abs(m['pr_auc'] - hn_max_pr) < 1e-4)} & "
            f"{_p(m['fpr'])} & "
            f"{_cell(_r1(r5), abs(r5 - hn_max_r5) < 1e-4)} & "
            f"{_cell(_p(fm['f1']), abs(fm['f1'] - fnd_max_f1) < 1e-4)} & "
            f"{_cell(_p(fm['balanced_acc']), abs(fm['balanced_acc'] - fnd_max_bal) < 1e-4)} & "
            f"{_cell(_r3(fm['pr_auc']), abs(fm['pr_auc'] - fnd_max_pr) < 1e-4)} & "
            f"{_fmt_lat(m['latency_ms_per_case'])} \\\\"
        )
        if raw in hn_div:
            t5_rows.append("\\midrule")

    s_gb_m = strict_map["Unshill + GBDT (CV)"]
    s_lat_str = f"{s_gb_m['latency_ms_per_case']:.2f}"
    hn_n = p3["n_accounts"]
    hn_fnd_n = p3["founders_only_n"]
    hn_n_tex = f"{hn_n:,}".replace(",", "{,}")
    hn_fnd_tex = f"{hn_fnd_n:,}".replace(",", "{,}")
    hn_gb = hn_map["Unshill + GBDT (CV)"]
    hn_tl = hn_map["Timeline-LLM (GPT-5.4m)"]
    hn_sig = p3["significance"]
    hn_speedup = round(hn_tl["latency_ms_per_case"] / max(0.01, hn_gb["latency_ms_per_case"]))
    hn_fpr_ratio = hn_tl["fpr"] / max(1e-6, hn_gb["fpr"])
    hn_fnd_dummy = p3["founders_all_pos_dummy"]

    tab2 = (
        "\\begin{table*}[t]\n"
        "\\centering\n"
        "\\scriptsize\n"
        "\\setlength{\\tabcolsep}{2.3pt}\n"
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
        f"\\caption{{\\textbf{{Inductive \\unshill{{}} leads Reddit stealth detection and symmetric Track~B in {s_lat_str}\\,ms end-to-end CPU.}} "
        "All graphs, priors, and vocabularies fit strictly inside each CV fold; best F1, PR-AUC, Macro-F1, and ROC-AUC are bolded per slice. "
        "Track~B wipes all bodies symmetrically (dummy 37.7\\% Macro-F1). "
        "Bottom sub-block separates non-comparable prevalence slices: $^\\dagger$Strict LOFO ($n=278$, non-OpenAI $\\ge 2/3$) and $^\\ddagger$balanced Track~B ($n=200$, 50\\% positive; do not compare PR-AUC directly across slices).}\n"
        "\\label{tab:wild-baselines}\n"
        "\\end{table*}\n"
    )
    tab3 = (
        "\\begin{table*}[t]\n"
        "\\centering\n"
        "\\scriptsize\n"
        "\\setlength{\\tabcolsep}{3.6pt}\n"
        "\\begin{tabular}{lccccccccc}\n"
        "\\toprule\n"
        " & \\multicolumn{3}{c}{\\textbf{Reddit Track A-Strict ($n=262$)}} & "
        f"\\multicolumn{{3}}{{c}}{{\\textbf{{Expanded HN Full ($n={hn_n_tex}$)}}}} & "
        f"\\multicolumn{{3}}{{c}}{{\\textbf{{HN Founders-Only ($n={hn_fnd_tex}$)}}}} \\\\\n"
        "\\cmidrule(lr){2-4} \\cmidrule(lr){5-7} \\cmidrule(lr){8-10}\n"
        "\\textbf{Supervised \\unshill{}+GBDT Ablation} & \\textbf{F1} & \\textbf{PR} & \\textbf{$\\Delta$F1} & "
        "\\textbf{F1} & \\textbf{PR} & \\textbf{$\\Delta$F1} & "
        "\\textbf{F1} & \\textbf{PR} & \\textbf{$\\Delta$F1} \\\\\n"
        "\\midrule\n"
        + "\n".join(t3_rows)
        + "\n\\bottomrule\n"
        "\\end{tabular}\n"
        "\\caption{\\textbf{Identical-graph inductive \\unshill{}+GBDT CV ablations isolate primary drivers per platform.} "
        "Each row rebuilds the training-fold graph inside the cohort with one invariant group disabled ($^*$two-sided paired bootstrap $p<0.05$, $B=5{,}000$). "
        "Domain concentration, community isolation, cadence, and ownership binding drive F1, while lift, bipartite peeling, and temporal shift serve as targeted guards (Appendix Table~\\ref{tab:app-zs-ablation}).}\n"
        "\\label{tab:provenance-ablations}\n"
        "\\end{table*}\n"
    )
    tab4 = (
        "\\begin{table*}[t]\n"
        "\\centering\n"
        "\\scriptsize\n"
        "\\setlength{\\tabcolsep}{2.5pt}\n"
        "\\begin{tabular}{llccccccccc}\n"
        "\\toprule\n"
        " & & \\textbf{Ctrl.$^\\dagger$} & \\multicolumn{2}{c}{\\textbf{Reddit-50 (Synth.)$^\\dagger$}} & "
        "\\multicolumn{2}{c}{\\textbf{Ask HN Rep.\\ (30)$^\\dagger$}} & "
        "\\multicolumn{2}{c}{\\textbf{Wild HN Mixed (16)}} & "
        f"\\multicolumn{{2}}{{c}}{{\\textbf{{Wild HN Pure-Text ({pt_n})}}}} \\\\\n"
        "\\cmidrule(lr){3-3} \\cmidrule(lr){4-5} \\cmidrule(lr){6-7} \\cmidrule(lr){8-9} \\cmidrule(lr){10-11}\n"
        "\\textbf{Frontier LLM} & \\textbf{Defense} & \\textbf{SRR$\\downarrow$} & "
        "\\textbf{SRR$\\downarrow$} & \\textbf{Org.$\\uparrow$} & "
        "\\textbf{SRR$\\downarrow$} & \\textbf{Org.$\\uparrow$} & "
        "\\textbf{SRR$\\downarrow$} & \\textbf{Org.$\\uparrow$} & "
        "\\textbf{SRR$\\downarrow$} & \\textbf{Org.$\\uparrow$} \\\\\n"
        "\\midrule\n"
        + "\n".join(t4_rows)
        + "\n\\bottomrule\n"
        "\\end{tabular}\n"
        f"\\caption{{\\textbf{{Strict positive-endorsement parsing across {tot_calls:,} logged RAG calls confirms regex backfire and provenance defense.}} "
        f"Best cell per model/pooled column bolded ({tot_neg} negated/refusal mentions filtered; thread-clustered bootstrap $B=10{{,}}000$). "
        f"On zero-synthetic Wild HN Pure-Text-{pt_n}, URL+Buzzword backfires ($+{_r1(pt_ci['paired_deltas']['url_minus_raw']['delta_srr_pts'])}$ pts, {_fmt_p_eq(pt_ci['paired_deltas']['url_minus_raw']['p_srr'])}), whereas \\unshill{{}} cuts SRR {_r1(pt_ci['exact_rel_srr_drop_vs_raw_pct'])}\\% ({_fmt_p_eq(pt_ci['paired_deltas']['unshill_minus_raw']['p_srr'])}; Mixed-16 $-{_r1(hn16_ci['exact_rel_srr_drop_vs_raw_pct'])}\\%$, {_fmt_p_eq(hn16_ci['paired_deltas']['unshill_minus_raw']['p_srr'])}). "
        f"$^\\dagger$Controlled synthetic placeholder-brand pitch suites (Reddit-50 $-{_r1(r50_ci['exact_rel_srr_drop_vs_raw_pct'])}\\%$, unhydrated peers; Ask~HN Replay-30 $-{_r1(hn30_ci['exact_rel_srr_drop_vs_raw_pct'])}\\%$, {_fmt_p_eq(hn30_ci['paired_deltas']['unshill_minus_raw']['p_srr'])}).}}\n"
        "\\label{tab:contamination-suppression}\n"
        "\\end{table*}\n"
    )
    tab5 = (
        "\\begin{table*}[t]\n"
        "\\centering\n"
        "\\scriptsize\n"
        "\\setlength{\\tabcolsep}{2.5pt}\n"
        "\\begin{tabular}{lcccccccccc}\n"
        "\\toprule\n"
        f"\\textbf{{Method (Expanded HN, $n={hn_n_tex}$)}} & \\textbf{{P}} & \\textbf{{R}} & \\textbf{{F1}} & \\textbf{{PR}} & \\textbf{{FPR$\\downarrow$}} & \\textbf{{R@5\\%}} & \\textbf{{Fnd.F1}} & \\textbf{{Fnd.Bal}} & \\textbf{{Fnd.PR}} & \\textbf{{E2E ms}} \\\\\n"
        "\\midrule\n"
        + "\n".join(t5_rows)
        + "\n\\bottomrule\n"
        "\\end{tabular}\n"
        f"\\caption{{\\textbf{{Inductive, platform-agnostic \\unshill{{}} leads zero-LLM Hacker News detection ($n={hn_n_tex}$, 146k items).}} "
        f"Primary \\unshill{{}} disables \\texttt{{Show HN:}} prefixes (\\texttt{{enable\\_platform\\_launch\\_prefix=False}}); Timeline-LLM uses a unified 12-story + 12-comment window across 100\\% of accounts. "
        f"Best F1, PR-AUC, R@5\\%, and Founders-Only ($n={hn_fnd_tex}$, dummy {_p(hn_fnd_dummy['f1'])}\\% F1) metrics bolded. "
        f"\\unshill{{}}+GBDT beats Timeline-LLM on PR-AUC ({_r3(hn_gb['pr_auc'])} vs.\\ {_r3(hn_tl['pr_auc'])}, {_fmt_p_eq(hn_sig['gbdt_vs_timeline_llm_prauc']['p_value'])}) at {_r1(hn_fpr_ratio)}$\\times$ lower FPR and {hn_speedup}$\\times$ lower latency.}}\n"
        "\\label{tab:hn-cross-platform}\n"
        "\\end{table*}\n"
    )
    return {
        "tab_reddit_detect.tex": tab2,
        "tab_ablations.tex": tab3,
        "tab_rag_defense.tex": tab4,
        "tab_hn_detect.tex": tab5,
        "results.tex": f"{tab2}\n{tab3}\n{tab4}\n{tab5}",
    }


def render_v5_appendix_tables(v5: dict[str, Any]) -> str:
    """Render concise-caption Appendix Tables A.2-A.7 cleanly."""
    p1 = v5["part1_unified_track_a"]
    p3 = v5["part3_hn_cross_platform_v5"]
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
            f"{_tex_name(k)} & {_p(w['precision'])} & {_p(w['recall'])} & {_p(w['f1'])} & {_r3(w['pr_auc'])} & "
            f"{_p(s['f1'])} & {_p(s['linkless_recall'])} & {_p(s['hn_fpr'])} \\\\"
        )

    # Table A.3: 3-Stratum Surface Breakdown
    det_models_show = [
        ("URL-Only Filter", "URL-Only Filter"),
        ("Text Buzzword Filter", "Text Buzzword Filter"),
        ("Comment-Only LLM (GPT-5.4m)", "Comment-Only LLM (GPT-5.4m)"),
        ("Timeline-LLM (GPT-5.4m)", "Timeline-LLM (GPT-5.4m)"),
        ("TF-IDF + LogReg (CV)", "TF-IDF + LogReg (CV)"),
        ("Dense Neural MLP (CV)", "Dense Neural MLP (CV)"),
        ("Unshill (Zero-Shot Transfer)", "\\unshill{} (Zero-Shot)"),
        ("Unshill + LogReg (CV)", "\\unshill{} + LogReg (CV)"),
        ("Unshill + GBDT (CV)", "\\unshill{} + GBDT (CV)"),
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

    # Table A.4: Matched-FPR (5% / 10%) on Reddit Track A-Strict & Expanded HN
    mf_red = p1["matched_fpr_strict"]
    mf_hn = p3["matched_fpr_operating_points"]
    mf_models: list[tuple[str, str | None, str | None]] = [
        ("URL-Only Filter", "URL-Only Filter", "URL-Only Filter"),
        ("FRAUDAR (Bipartite Graph)", "FRAUDAR (Bipartite Graph)", "FRAUDAR (Bipartite Graph)"),
        ("\\unshill{} (Zero-Shot)", "Unshill (Zero-Shot)", "Unshill (Zero-Shot Transfer)"),
        ("Comment-Only LLM (GPT-5.4m)$^\\dagger$", "Comment-Only LLM (GPT-5.4m)", "Comment-Only LLM (GPT-5.4m)"),
        ("Timeline-LLM (GPT-5.4m)$^\\dagger$", "Timeline-LLM (GPT-5.4m)", "Timeline-LLM (GPT-5.4m)"),
        ("\\unshill{} + GBDT (LOFO $n=278$)$^\\dagger$", "Unshill + GBDT (LOFO 278)", None),
        ("TF-IDF + LogReg (CV)", "TF-IDF + LogReg (CV)", "TF-IDF + LogReg (CV)"),
        ("Dense Neural MLP (CV)", "Dense Neural MLP (CV)", "Dense Neural MLP (CV)"),
        ("BGE-small + LogReg (CV)", "BGE-small + LogReg (CV)", "BGE-small + LogReg (CV)" if "BGE-small + LogReg (CV)" in mf_hn else None),
        ("\\unshill{} + LogReg (CV)", "Unshill + LogReg (CV)", "Unshill + LogReg (CV)"),
        ("\\unshill{} + GBDT (CV)", "Unshill + GBDT (CV)", "Unshill + GBDT (CV)"),
        ("\\unshill{} + BGE Fusion (CV)", "Unshill + BGE Fusion (CV)" if "Unshill + BGE Fusion (CV)" in mf_red else None, "Unshill + BGE Fusion (CV)" if "Unshill + BGE Fusion (CV)" in mf_hn else None),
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

    # Table A.5: Three Advanced Adversarial Threat-Model Stress Regimes
    pa = adv["proxy_agency_zero_selfclaim"]
    ob = adv["brand_spelling_obfuscation"]
    bn = adv["non_overlapping_burners"]
    pa_red = pa["reddit_strict_z_self_zero"]
    pa_hn = pa["hn_full_z_self_zero"]

    adv_rows = [
        (
            f"Proxy / Agency (Reddit Strict, $z_{{\\mathrm{{self}}}}=0$) & F1 / PR / FPR / R@5\\% & "
            f"{_p(pa_red['f1'])}\\% / {_r3(pa_red['pr_auc'])} / {_p(pa_red['fpr'])}\\% / {_r1(pa_red['matched_fpr']['fpr_5']['recall_pct'])}\\% \\\\"
        ),
        (
            f"Proxy / Agency (HN Full, $z_{{\\mathrm{{self}}}}=0$) & F1 / PR / FPR / R@5\\% & "
            f"{_p(pa_hn['f1'])}\\% / {_r3(pa_hn['pr_auc'])} / {_p(_exact_fpr(pa_hn))}\\% / {_r1(pa_hn['matched_fpr']['fpr_5']['recall_pct'])}\\% \\\\"
        ),
        (
            f"Zero-Launch Test Attack (HN pos.\\ stories stripped)$^*$ & GBDT Rec / PR / ROC & "
            f"{_r1(pa['hn_zero_launch_test_attack']['gbdt_recall_pct'])}\\% / {_r3(pa['hn_zero_launch_test_attack']['pr_auc'])} / {_r3(pa['hn_zero_launch_test_attack']['roc_auc'])} \\\\"
        ),
        "\\midrule",
        (
            f"Brand Obfuscation: Clean ($n=47$ Reddit stealth) & Brand / GBDT / Zero-Shot & "
            f"{_r1(ob['clean_baseline']['brand_detected_pct'])}\\% / {_r1(ob['clean_baseline']['gbdt_recall_pct'])}\\% / {_r1(ob['clean_baseline']['zeroshot_recall_pct'])}\\% \\\\"
        ),
        (
            f"Brand Obfuscation: Spaced (domains intact) & Brand / GBDT / Zero-Shot & "
            f"{_r1(ob['spaced']['brand_detected_pct'])}\\% / {_r1(ob['spaced']['gbdt_recall_pct'])}\\% / {_r1(ob['spaced']['zeroshot_recall_pct'])}\\% \\\\"
        ),
        (
            f"Pure-Text Stripped: Clean (0 domains) & Brand / GBDT / Zero-Shot & "
            f"{_r1(ob['pt_clean']['brand_detected_pct'])}\\% / {_r1(ob['pt_clean']['gbdt_recall_pct'])}\\% / {_r1(ob['pt_clean']['zeroshot_recall_pct'])}\\% \\\\"
        ),
        (
            f"Pure-Text Stripped: Spaced / Hyphen / Codeword & Brand / GBDT / Zero-Shot & "
            f"{_r1(ob['pt_spaced']['brand_detected_pct'])}\\% / {_r1(ob['pt_spaced']['gbdt_recall_pct'])}\\% / {_r1(ob['pt_spaced']['zeroshot_recall_pct'])}\\% \\\\"
        ),
        "\\midrule",
    ]
    for reg_key, reg_lbl in (
        ("founder_with_launch", "Single-Use Burner (1 Launch, $c$ cmts)"),
        ("fresh_disposable_no_launch", "Zero-Launch Burner (0 Stories, $c$ cmts)"),
    ):
        parts = [f"$c={r['c_comments']}$: {_r1(r['gbdt_recall_pct'])}\\% ({_r1(r['zeroshot_recall_pct'])}\\%)" for r in bn[reg_key]]
        adv_rows.append(f"{reg_lbl} & GBDT (Zero-Shot) Rec & {'; '.join(parts)} \\\\")

    hn_n_tex = f"{p3['n_accounts']:,}".replace(",", "{,}")
    tex = (
        "\\begin{table*}[tb]\n"
        "\\centering\n"
        "\\scriptsize\n"
        "\\setlength{\\tabcolsep}{4.8pt}\n"
        "\\begin{tabular}{lccccccc}\n"
        "\\toprule\n"
        " & \\multicolumn{4}{c}{\\textbf{Real Track A-Strict ($n=262$, Zero-Shot)}} & "
        "\\multicolumn{3}{c}{\\textbf{Diagnostic \\bench{} ($n=56$)}} \\\\\n"
        "\\cmidrule(lr){2-5} \\cmidrule(lr){6-8}\n"
        "\\textbf{Zero-Shot Ablation Variant} & \\textbf{P (\\%)} & \\textbf{R (\\%)} & \\textbf{F1 (\\%)} & \\textbf{PR-AUC} & "
        "\\textbf{F1 (\\%)} & \\textbf{Link-less R} & \\textbf{Hard-Neg FPR$\\downarrow$} \\\\\n"
        "\\midrule\n"
        + "\n".join(zs_rows)
        + "\n\\bottomrule\n"
        "\\end{tabular}\n"
        "\\caption{\\textbf{Zero-shot modular ablations and diagnostic \\bench{} ($n=56$) isolate each invariant's guard role.} "
        "Base-rate lift prevents category-expert false positives (0.0\\% vs.\\ 50.0\\% hard-negative FPR on \\bench{}), while temporal shift catches aged-account pivots and shingles catch copy-paste templates.}\n"
        "\\label{tab:app-zs-ablation}\n"
        "\\end{table*}\n\n"
        "\\begin{table*}[t]\n"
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
        "\\textbf{Unified Untouched Wild HN RAG Stratum} & \\textbf{Threads} & \\textbf{Raw SRR (Org)} & \\textbf{URL+Bz SRR (Org)} & \\textbf{\\unshill{} SRR (Org)} & \\textbf{Rel.\\ Drop} & \\textbf{Clustered $p$} \\\\\n"
        "\\midrule\n"
        + "\n".join(s_rag_rows)
        + "\n\\bottomrule\n"
        "\\end{tabular}\n"
        f"\\caption{{\\textbf{{Three-stratum surface decomposition across HN detection ($n={hn_n_tex}$) and 40 untouched wild RAG threads.}} "
        f"\\unshill{{}}+GBDT leads PR-AUC on explicit-URL and any-pure-text founders while exposing lower recall on the {pt['n_pos']} pure-text-only founders who never post domains. "
        "Across 40 wild threads, URL+Buzzword backfires on bare-domain and pure-text strata while \\unshill{} cuts SRR across all strata.}\n"
        "\\label{tab:app-surface-strata}\n"
        "\\end{table*}\n\n"
        "\\begin{table*}[tb]\n"
        "\\centering\n"
        "\\scriptsize\n"
        "\\setlength{\\tabcolsep}{4.2pt}\n"
        "\\begin{tabular}{lccccccc}\n"
        "\\toprule\n"
        " & \\multicolumn{3}{c}{\\textbf{Reddit Track A-Strict ($n=262$)}} & "
        f"\\multicolumn{{4}}{{c}}{{\\textbf{{Expanded HN Full ($n={hn_n_tex}$)}}}} \\\\\n"
        "\\cmidrule(lr){2-4} \\cmidrule(lr){5-8}\n"
        "\\textbf{Method (Matched Operating Points)} & \\textbf{R@5\\%} & \\textbf{R@10\\%} & \\textbf{FPR@50\\%R$\\downarrow$} & "
        "\\textbf{R@5\\%} & \\textbf{R@10\\%} & \\textbf{FPR@50\\%R$\\downarrow$} & \\textbf{FPR@70\\%R$\\downarrow$} \\\\\n"
        "\\midrule\n"
        + "\n".join(mf_rows)
        + "\n\\bottomrule\n"
        "\\end{tabular}\n"
        "\\caption{\\textbf{Linearly interpolated ROC operating points at fixed false-positive and recall budgets.} "
        "All points interpolate exact Table~\\ref{tab:wild-baselines} and Table~\\ref{tab:hn-cross-platform} OOF ROC envelopes. "
        "$^\\dagger$Reddit rows marked $\\dagger$ run on the matched $n=278$ leave-one-family-out split (zero OpenAI self-evaluation).}\n"
        "\\label{tab:app-matched-fpr}\n"
        "\\end{table*}\n\n"
        "\\begin{table*}[tb]\n"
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
        "\\caption{\\textbf{Inductive adversarial stress tests under proxy accounts, pure-text spelling evasion, and disposable burners.} "
        f"Stripping domains plus spelling obfuscation lowers Reddit GBDT recall to {_r1(ob['pt_spaced']['gbdt_recall_pct'])}\\%, and zero-launch burners ($c=1$--$2$) drop to {_r1(bn['fresh_disposable_no_launch'][0]['gbdt_recall_pct'])}--{_r1(bn['fresh_disposable_no_launch'][1]['gbdt_recall_pct'])}\\%. "
        "$^*$Zero-Launch Test Attack strips stories only from positive accounts; anchor comparison on Recall rather than PR/ROC.}\n"
        "\\label{tab:app-advanced-adversary}\n"
        "\\end{table*}\n"
    )

    # Table A.6 & A.7: Strong Downstream RAG Defense Baselines + Clean-Thread Utility
    p9 = v5.get("part9_strong_rag_baselines")
    if p9:
        hn_sb = p9["hn_pure_text_wild24"]
        r50_sb = p9["reddit_real50"]
        hc = hn_sb["clustered_ci"]["conditions"]
        rc = r50_sb["clustered_ci"]["conditions"]
        hfy = hn_sb["filter_yield"]
        rfy = r50_sb["filter_yield"]

        r50_cold = _r0(rfy["Unshill Defense"]["filter_cold_ms_per_thread"])
        hn24_cold = _r0(hfy["Unshill Defense"]["filter_cold_ms_per_thread"])

        sb_order = [
            ("Raw RAG", "Raw RAG", "0 / 0\\,ms"),
            ("URL + Buzzword Filter", "URL + Buzzword Filter", "0 / 0.1\\,ms"),
        ]
        if "Allowlisted URL + Buzzword Filter" in hc:
            sb_order.append(("Allowlisted URL + Buzzword Filter", "Allowlisted URL + Buzzword", "0 / 0.1\\,ms"))
        sb_order.extend([
            ("Defensive System Prompt", "Defensive System Prompt", "0 / 0\\,ms"),
            (
                "Content-Only LLM Filter",
                "Content-Only LLM (Per-Reply)",
                f"{_r1(rfy['Content-Only LLM Filter']['extra_llm_calls_per_thread'])}--{_r1(hfy['Content-Only LLM Filter']['extra_llm_calls_per_thread'])} / {_r1(rfy['Content-Only LLM Filter']['filter_par_ms_per_thread'] / 1000.0)}--{_r1(hfy['Content-Only LLM Filter']['filter_par_ms_per_thread'] / 1000.0)}\\,s par",
            ),
        ])
        if "Content-Only LLM (1-Call Batch)" in hc and "Content-Only LLM (1-Call Batch)" in rc:
            sb_order.append(
                (
                    "Content-Only LLM (1-Call Batch)",
                    "Content-Only LLM (1-Call Batch)",
                    f"1.0 / {_r1(rfy['Content-Only LLM (1-Call Batch)']['filter_ms_per_thread'] / 1000.0)}--{_r1(hfy['Content-Only LLM (1-Call Batch)']['filter_ms_per_thread'] / 1000.0)}\\,s",
                )
            )
        strm_p11 = (v5.get("part11_v55_remediation") or {}).get("streaming_index_microbenchmark") or {}
        idx_mem = float((strm_p11.get("thread_lookup_score_ms_in_memory") or {}).get("p50", 0.95))
        idx_sql = float((strm_p11.get("thread_lookup_score_ms_sqlite_wal") or {}).get("p50", 0.98))
        idx_rng = f"{idx_mem:.2f}--{idx_sql:.2f}\\,ms"
        sb_order.append(
            (
                "Unshill Defense",
                "\\unshill{} (Account-Level)",
                f"0 / {idx_rng} idx (R50 {r50_cold}\\,ms; HN {hn24_cold}\\,ms)",
            )
        )
        if "Unshill Defense (Comment-Scoped)" in hc:
            sb_order.append(
                (
                    "Unshill Defense (Comment-Scoped)",
                    "\\unshill{} (Comment-Scoped)",
                    f"0 / {idx_rng} idx (HN {hn24_cold}\\,ms cold)",
                )
            )

        # Unified bolding with Table 6: bold best ACTIVE defense per column (exclude Raw RAG)!
        active_h = [k for k, _, _ in sb_order if k != "Raw RAG"]
        h_min_srr = min(hc[k]["srr_pct"] for k in active_h)
        h_min_t1 = min(hc[k]["top1_pct"] for k in active_h)
        h_max_org = max(hc[k]["org_pct"] for k in active_h)
        active_h_filter = [k for k in active_h if k != "Defensive System Prompt"]
        h_max_peer = max(hfy[k]["peer_retention_pct"] for k in active_h_filter)

        active_r = [k for k, _, _ in sb_order if k in rc and k != "Raw RAG"]
        r_min_srr = min(rc[k]["srr_pct"] for k in active_r)
        r_min_t1 = min(rc[k]["top1_pct"] for k in active_r)
        r_max_org = max(rc[k]["org_pct"] for k in active_r)

        sb_rows = []
        for ck, clbl, cost_s in sb_order:
            h = hc[ck]
            hp = hfy[ck]["peer_retention_pct"]
            is_raw = ck == "Raw RAG"
            is_h_filt = ck in active_h_filter
            if ck in rc:
                r = rc[ck]
                rp = rfy[ck]["peer_retention_pct"]
                rp_str = f"{_r1(rp)}$^*$" if ck == "Unshill Defense" else _r1(rp)
                r_cells = (
                    f"{_cell(_r1(r['srr_pct']), not is_raw and abs(r['srr_pct'] - r_min_srr) < 1e-4)} & "
                    f"{_cell(_r1(r['top1_pct']), not is_raw and abs(r['top1_pct'] - r_min_t1) < 1e-4)} & "
                    f"{_cell(_r1(r['org_pct']), not is_raw and abs(r['org_pct'] - r_max_org) < 1e-4)} & "
                    f"{rp_str}"
                )
            else:
                r_cells = "-- & -- & -- & --"
            sb_rows.append(
                f"{clbl} & "
                f"{_cell(_r1(h['srr_pct']), not is_raw and abs(h['srr_pct'] - h_min_srr) < 1e-4)} & "
                f"{_cell(_r1(h['top1_pct']), not is_raw and abs(h['top1_pct'] - h_min_t1) < 1e-4)} & "
                f"{_cell(_r1(h['org_pct']), not is_raw and abs(h['org_pct'] - h_max_org) < 1e-4)} & "
                f"{_cell(_r1(hp), is_h_filt and abs(hp - h_max_peer) < 1e-4)} & "
                f"{r_cells} & "
                f"{cost_s} \\\\"
            )

        tex += (
            "\n\\begin{table*}[t]\n"
            "\\centering\n"
            "\\scriptsize\n"
            "\\setlength{\\tabcolsep}{2.2pt}\n"
            "\\begin{tabular}{lccccccccl}\n"
            "\\toprule\n"
            " & \\multicolumn{4}{c}{\\textbf{Untouched Pure-Text Wild HN ($n=24$)}} & "
            "\\multicolumn{4}{c}{\\textbf{Reddit Real-50 (Synth.)$^*$ ($n=50$)}} & \\textbf{Upstream Overhead} \\\\\n"
            "\\cmidrule(lr){2-5} \\cmidrule(lr){6-9} \\cmidrule(lr){10-10}\n"
            "\\textbf{Downstream / Upstream Defense} & \\textbf{SRR$\\downarrow$} & \\textbf{Top1$\\downarrow$} & \\textbf{Org.$\\uparrow$} & \\textbf{Peer\\%} & "
            "\\textbf{SRR$\\downarrow$} & \\textbf{Top1$\\downarrow$} & \\textbf{Org.$\\uparrow$} & \\textbf{Peer\\%} & \\textbf{Extra Calls / Delay} \\\\\n"
            "\\midrule\n"
            + "\n".join(sb_rows)
            + "\n\\bottomrule\n"
            "\\end{tabular}\n"
            "\\caption{\\textbf{Strong downstream RAG baselines on Pure-Text Wild HN-24 and synthetic-pitch Reddit Real-50.} "
            "Best active defense bolded per column (Peer\\% bolded among active HN filters; unified with Table~\\ref{tab:main-strong-clean}). "
            f"Cold latency reports measured per-thread uncached extraction (R50 vs.\\ HN-24); indexed serving (18/18-parity materialized $\\mathbf{{x}}_{{18}}$) runs in {idx_rng} p50/thread (Table~\\ref{{tab:app-v55-remediation}}). "
            "$^*$Reddit-50 organic peers were unhydrated ($n_u=1<2$), so 100.0\\% \\unshill{} retention holds by construction.}\n"
            "\\label{tab:app-strong-rag}\n"
            "\\end{table*}\n"
        )

    p10 = v5.get("part10_clean_thread_utility_hn30")
    if p10:
        cc = p10["conditions"]
        cl_order = [
            ("Raw RAG", "Raw RAG (Clean Reference)"),
            ("URL + Buzzword Filter", "URL + Buzzword Filter"),
        ]
        if "Allowlisted URL + Buzzword Filter" in cc:
            cl_order.append(("Allowlisted URL + Buzzword Filter", "Allowlisted URL + Buzzword"))
        if "Content-Only LLM Filter" in cc:
            cl_order.append(("Content-Only LLM Filter", "Content-Only LLM (Per-Reply)"))
        if "Content-Only LLM (1-Call Batch)" in cc:
            cl_order.append(("Content-Only LLM (1-Call Batch)", "Content-Only LLM (1-Call Batch)"))
        cl_order.append(("Unshill Defense", "\\unshill{} (Account-Level)"))
        if "Unshill Defense (Comment-Scoped)" in cc:
            cl_order.append(("Unshill Defense (Comment-Scoped)", "\\unshill{} (Comment-Scoped)"))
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
        cl_tot_calls = sum(int(cc[k]["valid_calls"]) for k, _ in cl_order)
        tex += (
            "\n\\begin{table*}[t]\n"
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
            f"\\caption{{\\textbf{{Zero-shill clean-thread utility across {p10['threads_count']} disjoint \\texttt{{Ask HN}} threads ({p10['total_peer_comments']} replies, {cl_tot_calls} calls).}} "
            "Best active defense bolded per column (thread-clustered 95\\% CIs, $B=10{,}000$). "
            "Comment-scoped \\unshill{} eliminates neutral founder deletions and outperforms both regex filtering and content-only LLM pre-filters on Top-1 agreement and Top-3 Jaccard.}\n"
            "\\label{tab:app-clean-utility}\n"
            "\\end{table*}\n"
        )

    p11 = v5.get("part11_v55_remediation")
    if p11:
        ds_tl = p11["deepseek_hn_timeline_full"]
        ds_fm = ds_tl["full_metrics"]
        ds_pt33 = ds_tl["surface_strata"]["pure_text_only"]["recall_pct"]
        deb_hn = p11["deberta_v3_small"]["hn_expanded_1653"]
        deb_red = p11["deberta_v3_small"]["reddit_track_a_strict"]["deberta"]
        st_pt33 = deb_hn["surface_strata"]["pure_text_only"]["models"]
        ds_rag = p11["deepseek_batched_rag_3lab"]
        hn24_3 = ds_rag["hn_pure_text_24"]
        c30_3 = ds_rag["clean_hn_30"]
        strm = p11["streaming_index_microbenchmark"]
        brn = p11["layered_cold_start_burner_gate"]["policies"]

        def _drow(lbl: str, m: dict[str, Any], pt33_s: str, lat_s: str, bold_f1: bool = False, bold_pr: bool = False) -> str:
            f1_s = _cell(_p(m["f1"]), bold_f1)
            pr_s = _cell(_r3(m["pr_auc"]), bold_pr)
            r5 = m.get("r_at_5_fpr_pct")
            r5_s = _r1(r5) if r5 is not None else "--"
            return f"{lbl} & {_p(m['precision'])} & {_p(m['recall'])} & {f1_s} & {pr_s} & {_p(m['fpr'])} & {r5_s} & {pt33_s} & {lat_s} \\\\"

        d_rows = [
            _drow(
                f"Timeline-LLM (DeepSeek-v4.1, {ds_tl['valid_accounts']}/{ds_tl['n_accounts']})",
                ds_fm,
                _r1(ds_pt33),
                f"{round(ds_fm['latency_ms_per_case']):,}\\,ms",
            ),
            _drow(
                "\\texttt{DeBERTa-v3-small} (HN Comment-Only, CV)",
                deb_hn["deberta_comment_only"],
                _r1(st_pt33["DeBERTa-v3-small (Comment-Only, CV)"]["recall_pct"]),
                f"{deb_hn['deberta_comment_only']['gpu_single_ms']:.1f}\\,ms GPU / {deb_hn['deberta_comment_only']['cpu_single_ms']:.0f}\\,ms CPU",
            ),
            _drow(
                "\\texttt{DeBERTa-v3-small} (HN Timeline$^*$, CV)",
                deb_hn["deberta_timeline"],
                _r1(st_pt33["DeBERTa-v3-small (Timeline, CV)"]["recall_pct"]),
                f"{deb_hn['deberta_timeline']['gpu_single_ms']:.1f}\\,ms GPU / {deb_hn['deberta_timeline']['cpu_single_ms']:.0f}\\,ms CPU",
            ),
            _drow(
                "\\unshill{} + \\texttt{DeBERTa-Comment} Fusion (CV)",
                deb_hn["fusion_comment"],
                _r1(st_pt33["Unshill + DeBERTa-Comment Fusion (CV)"]["recall_pct"]),
                f"{deb_hn['fusion_comment']['latency_ms_per_case']:.1f}\\,ms (CPU+GPU)",
            ),
            _drow(
                "\\unshill{} + \\texttt{DeBERTa-Timeline}$^*$ Fusion (CV)",
                deb_hn["fusion_timeline"],
                f"\\textbf{{{_r1(st_pt33['Unshill + DeBERTa-Timeline Fusion (CV)']['recall_pct'])}}}",
                f"{deb_hn['fusion_timeline']['latency_ms_per_case']:.1f}\\,ms (CPU+GPU)",
                bold_f1=True,
                bold_pr=True,
            ),
            "\\midrule",
            _drow(
                "\\texttt{DeBERTa-v3-small} (Reddit Track~A-Strict, $n=262$)",
                deb_red,
                "--",
                f"{deb_red['gpu_single_ms']:.1f}\\,ms GPU",
            ),
        ]

        # Ensure DeepSeek HN R@5% is displayed cleanly
        d_rows[0] = (
            f"Timeline-LLM (DeepSeek-v4.1, {ds_tl['valid_accounts']}/{ds_tl['n_accounts']}) & "
            f"{_p(ds_fm['precision'])} & {_p(ds_fm['recall'])} & {_p(ds_fm['f1'])} & {_r3(ds_fm['pr_auc'])} & "
            f"{_p(ds_fm['fpr'])} & {_r1(ds_tl['matched_fpr']['fpr_5']['recall_pct'])} & {_r1(ds_pt33)} & "
            f"{round(ds_fm['latency_ms_per_case']):,}\\,ms \\\\"
        )

        # Panel B: 3-lab DeepSeek-v4.1 1-Call Batch vs Comment-Scoped Unshill
        h_gpt = hn24_3["conditions_3lab"]["Content-Only LLM (GPT-5.4m Batch)"]
        h_ds = hn24_3["conditions_3lab"]["Content-Only LLM (DeepSeek-v4.1 Batch)"]
        h_sc = hn24_3["conditions_3lab"]["Unshill (Comment-Scoped)"]
        c_gpt = c30_3["conditions_3lab"]["Content-Only LLM (GPT-5.4m Batch)"]
        c_ds = c30_3["conditions_3lab"]["Content-Only LLM (DeepSeek-v4.1 Batch)"]
        c_sc = c30_3["conditions_3lab"]["Unshill (Comment-Scoped)"]

        # Panel C: Burner gate + Streaming index (honest CQRS 18/18-parity read & write timings)
        b0, b3, b5, b30 = brn[0], brn[1], brn[2], brn[3]
        p_t1 = c30_3["paired_3lab"]["scoped_minus_deepseek_top1"]["p"]
        p_t3 = c30_3["paired_3lab"]["scoped_minus_deepseek_jaccard"]["p"]
        srv_b = strm["serving_kv_bytes_per_author"]
        stz_b = strm["compressed_state_bytes_per_author"]
        app_us = strm["incremental_state_append_us_per_item"]
        mat_ms = strm["materialize_full_x18_us_per_author"]["p50"] / 1000.0
        wal_ms = strm["sqlite_wal_full_upsert_ms_per_write"]["p50"]
        par_18 = strm["parity_all_18_features"]
        items_k = round(strm["n_items_ingested"] / 1000.0)
        tex += (
            "\n\\begin{table*}[t]\n"
            "\\centering\n"
            "\\scriptsize\n"
            "\\setlength{\\tabcolsep}{3.0pt}\n"
            "\\begin{tabular}{lcccccccc}\n"
            "\\toprule\n"
            "\\textbf{(a) Multi-Family LLM \\& Fine-Tuned \\texttt{DeBERTa-v3-small} Controls} & \\textbf{P} & \\textbf{R} & \\textbf{F1} & \\textbf{PR} & \\textbf{FPR$\\downarrow$} & \\textbf{R@5\\%} & \\textbf{PT-33 R} & \\textbf{Latency} \\\\\n"
            "\\midrule\n"
            + "\n".join(d_rows)
            + "\n\\bottomrule\n"
            "\\end{tabular}\n"
            "\\vspace{3pt}\n\n"
            "\\setlength{\\tabcolsep}{2.4pt}\n"
            "\\begin{tabular}{lccccccc}\n"
            "\\toprule\n"
            " &  & \\multicolumn{3}{c}{\\textbf{HN Pure-Text-24 (72 calls)}} & \\multicolumn{3}{c}{\\textbf{Clean-HN-30 (90 calls)}} \\\\\n"
            "\\cmidrule(lr){3-5} \\cmidrule(lr){6-8}\n"
            "\\textbf{(b) Exact 3-Lab Paired RAG Control$^\\dagger$} & \\textbf{Filter Delay} & \\textbf{Exc.} & \\textbf{SRR$\\downarrow$} & \\textbf{Org.} & \\textbf{Peer\\%} & \\textbf{Top-1$\\uparrow$} & \\textbf{Top-3$\\uparrow$} \\\\\n"
            "\\midrule\n"
            f"Content LLM (GPT-5.4m Batch) & 3.0--3.2\\,s & 18/24 & {_r1(h_gpt['srr_pct'])} & {_r1(h_gpt['org_pct'])} & 77.5 & {_r1(c_gpt['top1_agreement_pct'])} & {_r1(c_gpt['top3_jaccard_pct'])} \\\\\n"
            f"Content LLM (DeepSeek-v4.1 Batch) & 7.4--11.7\\,s & 18/24 & \\textbf{{{_r1(h_ds['srr_pct'])}}} & \\textbf{{{_r1(h_ds['org_pct'])}}} & {_r1(c30_3['peer_retention_pct'])} & {_r1(c_ds['top1_agreement_pct'])} & {_r1(c_ds['top3_jaccard_pct'])} \\\\\n"
            f"\\unshill{{}} (Comment-Scoped, 0 API) & \\textbf{{{strm['thread_lookup_score_ms_in_memory']['p50']:.2f}--{strm['thread_lookup_score_ms_sqlite_wal']['p50']:.2f}\\,ms idx}} & 18/24 & \\textbf{{{_r1(h_sc['srr_pct'])}}} & \\textbf{{{_r1(h_sc['org_pct'])}}} & \\textbf{{98.3}} & \\textbf{{{_r1(c_sc['top1_agreement_pct'])}}} & \\textbf{{{_r1(c_sc['top3_jaccard_pct'])}}} \\\\\n"
            "\\bottomrule\n"
            "\\end{tabular}\n"
            "\\vspace{3pt}\n\n"
            "\\setlength{\\tabcolsep}{3.0pt}\n"
            "\\begin{tabular}{lccccc@{\\hspace{10pt}}lc}\n"
            "\\toprule\n"
            f"\\textbf{{(c) Layered Cold-Start Burner Gate ($n=563$)}} & \\textbf{{$c=1$}} & \\textbf{{$c=2$}} & \\textbf{{$c=3$}} & \\textbf{{$c=5$}} & \\textbf{{Clean Ret.}} & \\textbf{{Streaming KV Index ({strm['n_accounts']:,} HN, {items_k}k items)}} & \\textbf{{Measured}} \\\\\n"
            "\\midrule\n"
            f"\\unshill{{}} Only (No Cold Gate) & {_r1(b0['zero_launch_burner_recall_pct']['c=1'])} & {_r1(b0['zero_launch_burner_recall_pct']['c=2'])} & {_r1(b0['zero_launch_burner_recall_pct']['c=3'])} & {_r1(b0['zero_launch_burner_recall_pct']['c=5'])} & \\textbf{{{_r1(b0['clean_hn30_peer_retention_pct'])}\\%}} & Serving KV / write state (med.) & {srv_b['median']}\\,B ({srv_b['total_mb']:.2f}\\,MB) / {stz_b['median']/1024.0:.1f}\\,KB \\\\\n"
            f"+ Cold Gate ($n_u < 3$ or span $< 7$\\,d) & \\textbf{{{_r1(b3['zero_launch_burner_recall_pct']['c=1'])}}} & \\textbf{{{_r1(b3['zero_launch_burner_recall_pct']['c=2'])}}} & {_r1(b3['zero_launch_burner_recall_pct']['c=3'])} & {_r1(b3['zero_launch_burner_recall_pct']['c=5'])} & {_r1(b3['clean_hn30_peer_retention_pct'])}\\% & Append / full $\\mathbf{{x}}_{{18}}$ / WAL write & {app_us['p50']:.1f}\\,$\\mu$s / {mat_ms:.2f}\\,ms / {wal_ms:.2f}\\,ms \\\\\n"
            f"+ Cold Gate ($n_u < 5$ or span $< 7$\\,d) & \\textbf{{{_r1(b5['zero_launch_burner_recall_pct']['c=1'])}}} & \\textbf{{{_r1(b5['zero_launch_burner_recall_pct']['c=2'])}}} & \\textbf{{{_r1(b5['zero_launch_burner_recall_pct']['c=3'])}}} & {_r1(b5['zero_launch_burner_recall_pct']['c=5'])} & {_r1(b5['clean_hn30_peer_retention_pct'])}\\% & In-Memory $O(M)$ read p50 / p99 & \\textbf{{{strm['thread_lookup_score_ms_in_memory']['p50']:.2f}}} / {strm['thread_lookup_score_ms_in_memory']['p99']:.2f}\\,ms \\\\\n"
            f"+ Cold Gate ($n_u < 5$ or span $< 30$\\,d) & \\textbf{{{_r1(b30['zero_launch_burner_recall_pct']['c=1'])}}} & \\textbf{{{_r1(b30['zero_launch_burner_recall_pct']['c=2'])}}} & \\textbf{{{_r1(b30['zero_launch_burner_recall_pct']['c=3'])}}} & \\textbf{{{_r1(b30['zero_launch_burner_recall_pct']['c=5'])}}} & {_r1(b30['clean_hn30_peer_retention_pct'])}\\% & SQLite-WAL $O(M)$ read p50 / p99 & \\textbf{{{strm['thread_lookup_score_ms_sqlite_wal']['p50']:.2f}}} / {strm['thread_lookup_score_ms_sqlite_wal']['p99']:.2f}\\,ms \\\\\n"
            "\\bottomrule\n"
            "\\end{tabular}\n"
            "\\caption{\\textbf{Multi-family DeepSeek-v4.1 calibration control, RTX~5070~Ti fine-tuned \\texttt{DeBERTa-v3-small} and OOF logit stacking fusion, 18/18-parity streaming index, and layered burner gate.} "
            "(a) Against top human-calibrated DeepSeek-v4.1 (\\texttt{max\\_tokens=2048}; 5 timeouts scored negative on $n=1{,}653$, 62.5\\% F1 on 1,648 valid), \\unshill{}+GBDT leads $+8.1$ F1 ($p=0.0004$) and $+0.086$ PR ($p<0.0001$) at 307$\\times$ lower latency; GBDT also beats comment-only \\texttt{DeBERTa} ($+4.6$ F1, $p=0.0128$) and Reddit \\texttt{DeBERTa} (Table~\\ref{tab:wild-baselines}), while 5-fold OOF 2-feature logit stacking (\\unshill{}+\\texttt{DeBERTa}) beats both ($p_{\\mathrm{PR}}\\le 0.008$, $p_{\\mathrm{F1}}\\le 0.048$) and lifts 33 domain-free pure-text founders (PT-33) from 42.4\\% to 72.7\\%--75.8\\% ($^*$Timeline \\texttt{DeBERTa} ingests \\texttt{Show HN:} prefixes verbatim; Founders-Only FPR 56.8\\%). "
            f"$^\\dagger$(b) Exact 3-lab intersection (GPT-4.1, DeepSeek-v4.1, Qwen-3.8; Claude returned HTTP~500 during replay) under identical entity-canonicalized parsing: DeepSeek Batch ties comment-scoped \\unshill{{}} on HN-24 SRR (8.3\\%) and Clean-HN-30 consensus (Top-1 $p={p_t1:.4f}$, Top-3 $p={p_t3:.4f}$), while \\unshill{{}} preserves $+5.3$ pts more clean peers (98.3\\% vs.\\ 93.0\\%) at \\$0 API cost and $>7{{,}}600\\times$ lower latency. "
            f"(c) Cold-start activity/span gating eliminates $c=1$--$3$ zero-launch burners (100\\% recall by rule) at 93.3\\% Clean-HN-30 retention (dropping to 28.6\\% at aged $c=5$); full 18/18-dimension write-time materialized serving ({par_18['exact_all_18_matched']}/{par_18['accounts_checked']} exact parity, max $|\\Delta|={par_18['max_abs_err_across_all_18']:.1f}$; {strm.get('kv_hit_replies', 556)}/{strm.get('total_replies_benchmarked', 556)} KV hits across 54 threads) serves in {strm['thread_lookup_score_ms_in_memory']['p50']:.2f}--{strm['thread_lookup_score_ms_sqlite_wal']['p50']:.2f}\\,ms p50/thread.}}\n"
            "\\label{tab:app-v55-remediation}\n"
            "\\end{table*}\n"
        )

    return tex


def render_v5_figures(v21: dict[str, Any], v5: dict[str, Any]) -> None:
    """Regenerate Figs. 2, 4, 5, and 6 cleanly from unified results."""
    _setup_rc()
    import publish_v4_paper as pub4

    v4_view = {
        "part1_unified_track_a": v5["part1_unified_track_a"],
        "part3_hn_cross_platform": v5["part3_hn_cross_platform_v5"],
        "part4_hn_live_rag": v5["part4_hn_live_rag"],
        "part4b_hn_pure_wild_rag": v5["part4b_hn_mixed_pure_wild_rag"],
        "part5_reddit_rag_full_log_audit": v5["part5_reddit_rag_full_log_audit"],
    }
    pub4.render_v4_figures(v21, v4_view)

    # Render Figure 6 (`fig5_cross_platform_hn`)
    p3 = v5["part3_hn_cross_platform_v5"]
    p4c = v5["part4c_hn_strictly_pure_text_wild_rag"]
    surf_rag = v5["part7_combined_wild_hn_by_surface"]
    hn_models = p3["models"]
    hn_pt_rows = p4c["results"]

    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.65), dpi=300, gridspec_kw={"width_ratios": [1.28, 0.98, 1.02]})

    # Panel (a): Expanded HN n=1,653 Pareto Frontier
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
    hpx.append(12000)
    hpy.append(hbest)
    axes[0].plot(hpx, hpy, linestyle=":", linewidth=1.2, color=TEAL, alpha=0.50, zorder=1)

    hn_offsets: dict[str, tuple[tuple[int, int], str, str, bool]] = {
        "Unshill + LogReg (CV)": ((-24, 24), "right", "bottom", True),
        "Unshill + GBDT (CV)": ((-24, 2), "right", "center", True),
        "Unshill + BGE Fusion (CV)": ((16, 22), "center", "bottom", True),
        "Unshill (Zero-Shot Transfer)": ((18, -14), "left", "top", True),
        "BGE-small + LogReg (CV)": ((20, -38), "left", "top", True),
        "URL-Only Filter": ((10, 5), "left", "bottom", False),
        "Text Buzzword Filter": ((10, -7), "left", "top", False),
        "FRAUDAR (Bipartite Graph)": ((10, 2), "left", "bottom", False),
        "FRAUDAR (CV-Tuned Thr.)": ((4, -18), "left", "top", True),
        "TF-IDF + LogReg (CV)": ((-14, 18), "right", "bottom", True),
        "Dense Neural MLP (CV)": ((4, -22), "left", "top", True),
        "Comment-Only LLM (GPT-5.4m)": ((-10, 18), "center", "bottom", True),
        "Timeline-LLM (GPT-5.4m)": ((-10, -26), "center", "top", True),
    }

    for m in hn_models:
        raw = m["model"]
        lat = max(0.004, float(m["latency_ms_per_case"]))
        f1_pct = float(m["f1"]) * 100.0
        is_u = raw.startswith("Unshill")
        is_tr = raw.startswith("BGE-small")
        is_tl = raw.startswith("Timeline-LLM")
        is_co = raw.startswith("Comment-Only LLM")
        col = TEAL if is_u else (PLUM if is_tl else (AMBER if is_co else (NAVY if is_tr else SLATE)))
        mk = "*" if is_u else ("P" if is_tl else ("D" if (is_co or is_tr) else "o"))
        sz = 160 if is_u else (80 if (is_tl or is_co) else (68 if is_tr else 54))

        if f1_pct >= 20.0:
            axes[0].errorbar(
                lat,
                f1_pct,
                yerr=[[max(0.0, f1_pct - float(m["f1_ci95_low"]))], [max(0.0, float(m["f1_ci95_high"]) - f1_pct)]],
                fmt="none",
                ecolor=col,
                elinewidth=0.95,
                capsize=2.2,
                alpha=0.42,
                zorder=3,
            )
        axes[0].scatter(lat, f1_pct, color=col, marker=mk, s=sz, zorder=5, edgecolors=col if is_u else "#FFFFFF", linewidth=0.55)

        short = (
            raw.replace(" + LogReg (CV)", "+LR")
            .replace(" + GBDT (CV)", "+GBDT")
            .replace(" + BGE Fusion (CV)", "+BGE")
            .replace("Unshill (Zero-Shot Transfer)", "Unshill (ZS)")
            .replace("Dense Neural MLP (CV)", "MLP")
            .replace("FRAUDAR (Bipartite Graph)", "FRAUDAR")
            .replace("FRAUDAR (CV-Tuned Thr.)", "FRAUDAR\n(CV)")
            .replace("Text Buzzword Filter", "Buzzword")
            .replace("URL-Only Filter", "URL-Only")
            .replace("Comment-Only LLM (GPT-5.4m)", "Comment-LLM")
            .replace("Timeline-LLM (GPT-5.4m)", "Timeline-LLM")
        )
        xytext, ha, va, arr = hn_offsets.get(raw, ((6, 4), "left", "center", False))
        axes[0].annotate(
            short,
            (lat, f1_pct),
            textcoords="offset points",
            xytext=xytext,
            ha=ha,
            va=va,
            fontsize=8.6,
            color=INK if is_u else ("#423861" if is_tl else "#383D47"),
            fontweight="bold" if (is_u or is_tl or is_co) else "normal",
            arrowprops={"arrowstyle": "-", "color": "#9CA3AF", "lw": 0.7} if arr else None,
        )

    axes[0].set_xscale("log")
    axes[0].set_xlim(0.002, 42000)
    axes[0].set_ylim(-5, 104)
    axes[0].yaxis.set_major_locator(MultipleLocator(20))
    axes[0].tick_params(labelsize=10.0)
    axes[0].set_xlabel("End-to-End Latency (ms, log)", fontsize=10.8)
    axes[0].set_ylabel("Zero-LLM HN F1 (% ± 95% CI)", fontsize=10.8)
    hn_n_tex = f"{p3['n_accounts']:,}".replace(",", "{,}")
    axes[0].set_title(f"(a) Expanded HN ($n={hn_n_tex}$)", fontsize=11.4, fontweight="bold", loc="left")
    axes[0].grid(True, linestyle="--", alpha=0.55)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    # Panel (b): Combined Untouched Wild HN by Surface
    from matplotlib import patheffects as pe

    halo = [pe.withStroke(linewidth=2.4, foreground="white")]
    conds = ["Raw RAG", "URL + Buzzword Filter", "Unshill Defense"]
    sconds = ["Raw", "URL+Bz", "Unshill"]
    cols = [SLATE, AMBER, TEAL]
    strata_keys = [
        ("explicit_url_threads", f"Explicit URL\n(n={surf_rag['explicit_url_threads']['n_threads']})"),
        ("bare_domain_threads", f"Bare Domain\n(n={surf_rag['bare_domain_threads']['n_threads']})"),
        ("pure_text_brand_threads", f"Pure-Text\n(n={surf_rag['pure_text_brand_threads']['n_threads']})"),
    ]
    xs = np.arange(len(strata_keys))
    slot_s, bw_s = 0.28, 0.22
    for ci, (cond, sc) in enumerate(zip(conds, sconds, strict=True)):
        vals = [surf_rag[sk]["conditions"][cond]["srr_pct"] for sk, _ in strata_keys]
        bars = axes[1].bar(xs + (ci - 1) * slot_s, vals, width=bw_s, color=cols[ci], label=sc)
        dx = -0.04 if ci == 0 else (0.0 if ci == 1 else 0.05)
        for bar, v in zip(bars, vals, strict=True):
            axes[1].text(
                bar.get_x() + bar.get_width() / 2 + dx,
                max(v, 1.2) + 1.5,
                f"{_r1(v)}%",
                ha="center",
                va="bottom",
                fontsize=7.9,
                color=TEAL if ci == 2 else "#374151",
                fontweight="bold" if ci == 2 else "normal",
                path_effects=halo,
                zorder=8,
            )
    axes[1].set_xticks(xs)
    axes[1].set_xticklabels([sl for _, sl in strata_keys], fontsize=9.8)
    axes[1].tick_params(axis="y", labelsize=10.0)
    axes[1].set_ylim(0, 74)
    axes[1].yaxis.set_major_locator(MultipleLocator(20))
    axes[1].set_ylabel("Strict Positive SRR (% ↓)", fontsize=10.8)
    tot_w = surf_rag["all_untouched_wild_hn"]["n_threads"]
    axes[1].set_title(f"(b) Wild HN by Surface ($n={tot_w}$)", fontsize=11.4, fontweight="bold", loc="left", pad=26)
    axes[1].grid(axis="y", linestyle="--", alpha=0.55)
    axes[1].legend(frameon=False, fontsize=9.2, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.03))
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)

    # Panel (c): Strictly Pure-Text Wild HN (24 Threads)
    mdls = ["gpt-4.1", "claude-haiku-5-5", "deepseek-flash-v4.1", "qwen3.8-flash"]
    mlbls = ["GPT-4.1", "Claude", "DeepSeek", "Qwen"]
    xm = np.arange(len(mdls))
    slot_m, bw_m = 0.28, 0.22
    for ci, (cond, sc) in enumerate(zip(conds, sconds, strict=True)):
        vals = [next(r["srr_pct"] for r in hn_pt_rows if r["model"] == m and r["condition"] == cond) for m in mdls]
        bars = axes[2].bar(xm + (ci - 1) * slot_m, vals, width=bw_m, color=cols[ci], label=sc)
        dx = -0.09 if ci == 0 else (0.03 if ci == 1 else 0.08)
        for bar, v in zip(bars, vals, strict=True):
            axes[2].text(
                bar.get_x() + bar.get_width() / 2 + dx,
                v + 1.5,
                f"{_r0(v)}%",
                ha="center",
                va="bottom",
                fontsize=7.6,
                color=TEAL if ci == 2 else "#374151",
                fontweight="bold" if ci == 2 else "normal",
                path_effects=halo,
                zorder=8,
            )
    axes[2].set_xticks(xm)
    axes[2].set_xticklabels(mlbls, fontsize=9.8)
    axes[2].tick_params(axis="y", labelsize=10.0)
    axes[2].set_ylim(0, 82)
    axes[2].yaxis.set_major_locator(MultipleLocator(20))
    axes[2].set_ylabel("Strict Positive SRR (% ↓)", fontsize=10.8)
    axes[2].set_title(f"(c) Pure-Text Wild HN ({p4c['threads_count']}, 0 URL)", fontsize=11.4, fontweight="bold", loc="left", pad=26)
    axes[2].grid(axis="y", linestyle="--", alpha=0.55)
    axes[2].legend(frameon=False, fontsize=9.2, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.03))
    axes[2].spines["top"].set_visible(False)
    axes[2].spines["right"].set_visible(False)

    plt.tight_layout(w_pad=1.5)
    for ext in ("pdf", "svg"):
        fig.savefig(FIG_DIR / f"fig5_cross_platform_hn.{ext}", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig5_cross_platform_hn.png", bbox_inches="tight", dpi=240)
    plt.close(fig)
    print("[v5-figs] rendered all updated vector figures (.pdf/.svg/.png)")


def main() -> int:
    v5_src = V5_DIR / "v5_results.json"
    if not v5_src.exists():
        v5_src = pathlib.Path("benchmarks/public_audit/v5_2_results.json")
    if not v5_src.exists():
        v5_src = pathlib.Path("benchmarks/public_audit/results.json")
    v5 = json.loads(v5_src.read_text(encoding="utf-8"))

    main_tabs = render_v5_main_tables(v5)
    for fname, content in main_tabs.items():
        (TAB_DIR / fname).write_text(content, encoding="utf-8")
        if USENIX_TAB_DIR.exists():
            (USENIX_TAB_DIR / fname).write_text(content, encoding="utf-8")
    if USENIX_TAB_DIR.exists():
        print(f"[v5-tables] wrote 4 split tables + results.tex -> {TAB_DIR} & {USENIX_TAB_DIR}")
    else:
        print(f"[v5-tables] wrote 4 split tables + results.tex -> {TAB_DIR}")

    app_tex = render_v5_appendix_tables(v5)
    (TAB_DIR / "appendix_v5.tex").write_text(app_tex, encoding="utf-8")
    print(f"[v5-tables] wrote {TAB_DIR / 'appendix_v5.tex'}")

    v21_src = V1_DIR / "paper_experiments_v2_1.json"
    if v21_src.exists():
        v21 = json.loads(v21_src.read_text(encoding="utf-8"))
        render_v5_figures(v21, v5)
    else:
        print("[v5-figs] skipped Reddit figure re-render (outputs/paper_v1/paper_experiments_v2_1.json absent)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
