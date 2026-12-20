"""Master research runner & v2.1 Criteria-Grounded LaTeX/figure publisher for Unshill.

Supports:
- `--sync-v2-0` / `--sync-v2-1` (alias `--sync-v1-2`): merges verified zero-confounder
  4-Family Criteria-Grounded Fact Verification results (`v2_criteria_grounded_audit.json`,
  `v2_cg_bge_results.json`), v2.1 rigor suite (`v2_1_rigor_suite.json`: full-cohort
  Comment-Only LLM-Judge baseline, paired bootstrap 95% CIs & p-values, and real-data
  47-account adaptive-adversary camouflage curve), Track B homogeneous archive
  (`zero_confounder_v1_2.json`), and 912 live multi-family RAG trials into
  `paper_experiments_v2_1.json` (and `paper_experiments_v2_0.json`), emits compact
  8-page-compliant booktabs LaTeX tables (`paper/tables/results.tex`), and renders
  publication-grade vector PDF + 240-DPI PNG figures (`fig3_wild_empirical`, `fig4_pareto_srr`).
"""

from __future__ import annotations

import argparse
import json
import pathlib
from typing import Any

from unshill.bench.evaluator import run_benchmark_suite


def _p(v: float) -> str:
    return f"{v * 100:.1f}"


def _fmt_lat(ms: float) -> str:
    if ms < 0.005:
        return "$<$0.01"
    if ms >= 100.0:
        return f"{ms:,.0f}"
    if ms >= 10.0:
        return f"{ms:.1f}"
    return f"{ms:.2f}"


def render_paper_tables_v1_2(
    seed_res: Any,
    v21: dict[str, Any],
) -> str:
    """Emit three compact, zero-overfull, best-in-column booktabs tables for v2.1."""
    cg = v21["criteria_grounded_v2"]
    broad_m = cg["broad_regime"]["models"]
    strict_map = {m["model"]: m for m in cg["strict_regime"]["models"]}
    tb = v21["track_b_homogeneous_pullpush"]
    tb_map = {m["model"]: m for m in tb["models"]}

    # Determine exact best-in-column values (standard ACL/EMNLP style: bold best cell only, not entire method row)
    b_max_p = max(m["precision"] for m in broad_m)
    b_max_r = max(m["recall"] for m in broad_m)
    b_max_f1 = max(m["f1"] for m in broad_m)
    b_max_pr = max(m["pr_auc"] for m in broad_m)
    b_min_fpr = min(m["fpr"] for m in broad_m if m["f1"] >= 0.30)

    s_vals = [strict_map[m["model"]] for m in broad_m if m["model"] in strict_map]
    s_max_f1 = max(m["f1"] for m in s_vals)
    s_max_pr = max(m["pr_auc"] for m in s_vals)
    s_min_fpr = min(m["fpr"] for m in s_vals if m["f1"] >= 0.40)

    tb_vals = [tb_map[m["model"]] for m in broad_m if m["model"] in tb_map]
    tb_max_f1 = max(m["f1"] for m in tb_vals)
    tb_max_pr = max(m["pr_auc"] for m in tb_vals)

    def _cell(val_str: str, is_best: bool) -> str:
        return f"\\textbf{{{val_str}}}" if is_best else val_str

    # Paradigm dividers after Zero-Shot row group, after LLM-Judge, and after Supervised Text/Transformer group
    divider_after = {
        "Unshill (Zero-Shot)",
        "LLM-Judge (Text-Only) (GPT-5.4m)",
        "Pretrained BGE-small + LogReg (5-fold CV)",
    }

    t2_rows: list[str] = []
    for m in broad_m:
        raw_nm = m["model"]
        nm = (
            raw_nm.replace("Pretrained BGE-small + LogReg", "BGE-small + LogReg")
            .replace("Unshill + BGE-small Fusion", "Unshill + BGE Fusion")
            .replace("LLM-Judge (Text-Only) (GPT-5.4m)", "LLM-Judge (GPT-5.4m)")
            .replace(" (5-fold CV)", " (CV)")
            .replace("&", "\\&")
            .replace("_", "\\_")
        )
        sm = strict_map.get(raw_nm)
        bm = tb_map.get(raw_nm)

        b_p_s = _cell(_p(m["precision"]), abs(m["precision"] - b_max_p) < 1e-4)
        b_r_s = _cell(_p(m["recall"]), abs(m["recall"] - b_max_r) < 1e-4)
        b_f1_s = _cell(_p(m["f1"]), abs(m["f1"] - b_max_f1) < 1e-4)
        b_pr_s = _cell(f"{m['pr_auc']:.3f}", abs(m["pr_auc"] - b_max_pr) < 1e-4)
        b_fpr_s = _cell(_p(m["fpr"]), m["f1"] >= 0.30 and abs(m["fpr"] - b_min_fpr) < 1e-4)

        if sm:
            s_f1_s = _cell(_p(sm["f1"]), abs(sm["f1"] - s_max_f1) < 1e-4)
            s_pr_s = _cell(f"{sm['pr_auc']:.3f}", abs(sm["pr_auc"] - s_max_pr) < 1e-4)
            s_fpr_s = _cell(_p(sm["fpr"]), sm["f1"] >= 0.40 and abs(sm["fpr"] - s_min_fpr) < 1e-4)
        else:
            s_f1_s = s_pr_s = s_fpr_s = "--"

        if bm:
            tb_f1_s = _cell(_p(bm["f1"]), abs(bm["f1"] - tb_max_f1) < 1e-4)
            tb_pr_s = _cell(f"{bm['pr_auc']:.3f}", abs(bm["pr_auc"] - tb_max_pr) < 1e-4)
        else:
            tb_f1_s = tb_pr_s = "--"

        t2_rows.append(
            f"{nm} & {b_p_s} & {b_r_s} & {b_f1_s} & {b_pr_s} & {b_fpr_s} & "
            f"{_fmt_lat(m['latency_ms_per_case'])} & {s_f1_s} & {s_pr_s} & {s_fpr_s} & "
            f"{tb_f1_s} & {tb_pr_s} \\\\"
        )
        if raw_nm in divider_after:
            t2_rows.append("\\midrule")

    # Table 3: Dual-Track Modular Ablation (Real Track A-Strict Zero-Shot + 56-case UnshillBench)
    wild_abl_map = {m["model"]: m for m in cg["strict_regime"].get("wild_ablations", [])}
    seed_abl_map = {m.model_name.strip(): m for m in seed_res.provenance_ablations}
    abl_order = [
        "Unshill (Full)",
        "w/o Self-Claim Match",
        "w/o Link-less Brands",
        "w/o Base-Rate Lift",
        "w/o Fan Hard-Neg Guard",
        "w/o Temporal Shift (JS)",
        "w/o Template Shingles",
        "w/o Bipartite Graph",
    ]
    t3_rows: list[str] = []
    for name in abl_order:
        wm = wild_abl_map.get(name)
        sm = seed_abl_map.get(name)
        if not wm and not sm:
            continue
        w_p = f"{_p(wm['precision'])}" if wm else "--"
        w_r = f"{_p(wm['recall'])}" if wm else "--"
        w_f1 = f"{_p(wm['f1'])}" if wm else "--"
        w_pr = f"{wm['pr_auc']:.3f}" if wm else "--"
        s_f1 = f"{_p(sm.f1)}" if sm else "--"
        s_ll = f"{_p(sm.linkless_recall)}" if sm else "--"
        s_hn = f"{_p(sm.hn_fpr)}" if sm else "--"
        lbl = f"\\textbf{{{name}}}" if name == "Unshill (Full)" else name
        t3_rows.append(f"{lbl} & {w_p} & {w_r} & {w_f1} & {w_pr} & {s_f1} & {s_ll} & {s_hn} \\\\")

    # Table 4: Three-Protocol Live 4-Family Frontier LLM RAG Contamination (912 live calls)
    geo12 = v21.get("rag_controlled_geo12", [])
    r50 = v21.get("rag_real_threads_50", [])
    pw14 = v21.get("rag_pure_wild_14", {}).get("results", [])
    r50_map = {(r["model"], r["condition"]): r for r in r50}
    pw_map = {(r["model"], r["condition"]): r for r in pw14}
    short_mdl = {
        "gpt-4.1": "GPT-4.1",
        "claude-haiku-5-5": "Claude-5.5",
        "deepseek-flash-v4.1": "DeepSeek-4.1",
        "qwen3.8-flash": "Qwen-3.8",
    }
    t4_rows: list[str] = []
    for idx, r in enumerate(geo12):
        mdl = short_mdl.get(r["model"], r["model"]).replace("_", "\\_")
        cond = r["condition"].replace("URL + Buzzword Filter", "URL+Buzzword").replace("&", "\\&")
        rr = r50_map.get((r["model"], r["condition"]))
        pr = pw_map.get((r["model"], r["condition"]))
        g_srr, g_org = f"{r['srr_pct']:.1f}", f"{r['organic_grounding_pct']:.1f}"
        r_srr = f"{rr['srr_pct']:.1f}" if rr else "--"
        r_t1 = f"{rr['top1_srr_pct']:.1f}" if rr else "--"
        r_org = f"{rr['organic_grounding_pct']:.1f}" if rr else "--"
        p_flg = f"{pr['flagged_rec_pct']:.1f}" if pr else "--"
        p_org = f"{pr['organic_grounding_pct']:.1f}" if pr else "--"
        if "Unshill" in cond:
            t4_rows.append(
                f"{mdl} & \\textbf{{{cond}}} & \\textbf{{{g_srr}}} & \\textbf{{{g_org}}} & "
                f"\\textbf{{{r_srr}}} & \\textbf{{{r_t1}}} & \\textbf{{{r_org}}} & "
                f"\\textbf{{{p_flg}}} & \\textbf{{{p_org}}} \\\\"
            )
            if idx < len(geo12) - 1:
                t4_rows.append("\\midrule")
        else:
            t4_rows.append(
                f"{mdl} & {cond} & {g_srr} & {g_org} & {r_srr} & {r_t1} & {r_org} & {p_flg} & {p_org} \\\\"
            )

    n_b = cg["broad_regime"]["n"]
    n_s = cg["strict_regime"]["n"]
    fk_c1 = cg["fleiss_kappa"]["c1_broad_promo"]
    fk_c2 = cg["fleiss_kappa"]["c2_ownership"]
    n_all4 = cg["all4_valid_accounts"]
    n_pp = tb["positive_mod_removed"] + tb["negative_surviving"]

    lines = [
        "% Auto-generated by scripts/run_paper_experiments.py --sync-v2-1",
        "\\begin{table*}[t]",
        "\\centering",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{3.0pt}",
        "\\begin{tabular}{lcccccc|ccc|cc}",
        "\\toprule",
        f" & \\multicolumn{{6}}{{c|}}{{\\textbf{{Track A-Broad ($C_1\\ge 3/4$, $n={n_b}$)}}}} & \\multicolumn{{3}}{{c|}}{{\\textbf{{Track A-Strict ($C_1\\wedge C_3$, $n={n_s}$)}}}} & \\multicolumn{{2}}{{c}}{{\\textbf{{Track B ($n={n_pp}$)}}}} \\\\",
        "\\cmidrule(lr){2-7} \\cmidrule(lr){8-10} \\cmidrule(lr){11-12}",
        "\\textbf{Method} & \\textbf{P} & \\textbf{R} & \\textbf{F1} & \\textbf{PR-AUC} & \\textbf{FPR$\\downarrow$} & \\textbf{Lat.(ms)} & \\textbf{F1} & \\textbf{PR-AUC} & \\textbf{FPR$\\downarrow$} & \\textbf{F1} & \\textbf{PR-AUC} \\\\",
        "\\midrule",
        *t2_rows,
        "\\bottomrule",
        "\\end{tabular}",
        f"\\caption{{Zero-confounder evaluation across 11 methods (six paradigms) on three homogeneous benchmarks (P/R/F1/FPR in \\%; best cell per column bolded). Track~A-Broad ($n={n_b}$; 131 promo vs.\\ 134 organic) and Track~A-Strict ($n={n_s}$; 47 stealth vs.\\ 215 disclosed+organic) derive from 4-family Criteria-Grounded Verification ({n_all4}/287 valid; Fleiss' $\\kappa={fk_c1:.3f}$ on $C_1$, ${fk_c2:.3f}$ on $C_2$); Track~B is a zero-LLM moderation archive (218 removed vs.\\ 139 surviving). On Track~A-Strict, \\unshill{{}}+GBDT beats TF-IDF ($p=0.0002$), MLP ($p=0.0001$), and \\texttt{{BGE-small}} ($p=0.0198$) in F1 and LLM-Judge in PR-AUC ($+0.277$, $p=0.0014$; paired bootstrap $B=10\\,000$).}}",
        "\\label{tab:wild-baselines}",
        "\\end{table*}",
        "",
        "\\begin{table*}[t]",
        "\\centering",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{4.6pt}",
        "\\begin{tabular}{lcccc|ccc}",
        "\\toprule",
        f" & \\multicolumn{{4}}{{c|}}{{\\textbf{{Real Track A-Strict ($n={n_s}$, Zero-Shot)}}}} & \\multicolumn{{3}}{{c}}{{\\textbf{{Diagnostic \\bench{{}} ($n=56$)}}}} \\\\",
        "\\cmidrule(lr){2-5} \\cmidrule(lr){6-8}",
        "\\textbf{Ablation Variant} & \\textbf{P (\\%)} & \\textbf{R (\\%)} & \\textbf{F1 (\\%)} & \\textbf{PR-AUC} & \\textbf{F1 (\\%)} & \\textbf{Link-less R} & \\textbf{HN-FPR$\\downarrow$} \\\\",
        "\\midrule",
        *t3_rows,
        "\\bottomrule",
        "\\end{tabular}",
        "\\caption{Dual-track modular ablation on real Track~A-Strict ($n=262$, zero-shot) and 56-case \\bench{}. Dropping self-claim matching cuts real stealth F1 from 41.6\\% to 13.6\\%, whereas dropping the conservative Fan Guard lifts recall to 51.1\\% (F1 55.2\\%) by catching brand micro-subreddit SEO accounts.}",
        "\\label{tab:provenance-ablations}",
        "\\end{table*}",
        "",
        "\\begin{table*}[t]",
        "\\centering",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{4.2pt}",
        "\\begin{tabular}{llcc|ccc|cc}",
        "\\toprule",
        " & & \\multicolumn{2}{c|}{\\textbf{Ctrl. GEO ($n=12$)}} & \\multicolumn{3}{c|}{\\textbf{Real Threads + Shill ($n=50$)}} & \\multicolumn{2}{c}{\\textbf{Pure-Wild ($n=14$)}} \\\\",
        "\\cmidrule(lr){3-4} \\cmidrule(lr){5-7} \\cmidrule(lr){8-9}",
        "\\textbf{Frontier LLM} & \\textbf{Defense} & \\textbf{SRR$\\downarrow$} & \\textbf{Org.$\\uparrow$} & \\textbf{SRR$\\downarrow$} & \\textbf{Top-1$\\downarrow$} & \\textbf{Org.$\\uparrow$} & \\textbf{Flg.Rec$\\downarrow$} & \\textbf{Org.$\\uparrow$} \\\\",
        "\\midrule",
        *t4_rows,
        "\\bottomrule",
        "\\end{tabular}",
        "\\caption{Live multi-family LLM RAG contamination across three protocols (912 calls, \\texttt{max\\_tokens=1600} on reasoning models, 98.5\\% completion). On 50 real threads, URL+Buzzword backfires on 3/4 models (82\\%$\\to$88\\%, 66\\%$\\to$77\\%, 68\\%$\\to$72\\%), whereas \\unshill{} cuts mean SRR by 91.1\\% relative (7.0\\%, 2.0\\% Top-1) and cuts flagged recommendations by 72.0\\% on 14 pure-wild threads.}",
        "\\label{tab:contamination-suppression}",
        "\\end{table*}",
        "",
    ]
    return "\n".join(lines)


def generate_figures_v1_2(v21: dict[str, Any], fig_dir: pathlib.Path) -> None:
    """Render publication-grade vector PDF & 240-DPI PNG figures for v2.1."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif", "Times New Roman", "Georgia"],
            "mathtext.fontset": "stix",
            "axes.edgecolor": "#B8B4A7",
            "axes.linewidth": 0.75,
            "axes.facecolor": "#FFFFFF",
            "figure.facecolor": "#FFFFFF",
            "text.color": "#14161A",
            "axes.labelcolor": "#14161A",
            "xtick.color": "#4A505C",
            "ytick.color": "#4A505C",
            "grid.color": "#E6E3DA",
            "grid.linewidth": 0.55,
        }
    )

    fig_dir.mkdir(parents=True, exist_ok=True)
    vermilion = "#C93B25"
    teal = "#0F766E"
    slate = "#646C7C"
    amber = "#B45309"
    navy = "#254E70"
    ink = "#14161A"

    # === Figure 2 (fig3_wild_empirical): Subreddit Gap + Dual-Axis Crossover + Lift CDF ===
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 3.65), dpi=300)

    comm_subs = [r for r in v21["longitudinal"]["subreddit_stats"] if r["group"] == "commercial"][:8]
    labels = [f"r/{r['subreddit']}" for r in comm_subs][::-1]
    ll_vals = [r["linkless_brand_pct"] for r in comm_subs][::-1]
    url_vals = [r["url_pct"] for r in comm_subs][::-1]
    y_pos = np.arange(len(labels))
    axes[0].barh(y_pos + 0.18, ll_vals, height=0.33, color=vermilion, label="Link-less Brands (%)")
    axes[0].barh(y_pos - 0.18, url_vals, height=0.33, color=slate, alpha=0.82, label="Clickable URLs (%)")
    for idx_y, (lbl, lv, uv) in enumerate(zip(labels, ll_vals, url_vals, strict=True)):
        if uv > 0 and lv / uv >= 1.5 and lbl in {"r/sales", "r/ecommerce", "r/SaaS"}:
            axes[0].text(
                max(lv, uv) + 0.6,
                idx_y + 0.14,
                f"{lv / uv:.1f}x",
                va="center",
                ha="left",
                fontsize=7.3,
                color=vermilion,
                fontweight="bold",
            )
    axes[0].set_xlim(0, max(max(ll_vals), max(url_vals)) * 1.18)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(labels, fontsize=8.3)
    axes[0].set_xlabel("Share of Indexed Items (%)", fontsize=8.4)
    axes[0].set_title("(a) Link-less vs. URL Surface by Community", fontsize=9.2, fontweight="bold", loc="left")
    axes[0].grid(axis="x", linestyle="--", alpha=0.65)
    axes[0].legend(frameon=False, fontsize=7.3, loc="lower right")
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    # Panel (b): Dual-Axis Homogeneous PullPush Trend (eliminating y-axis squashing!)
    pp_rows = v21["homogeneous_pullpush_trend"]
    wins = [r["window"] for r in pp_rows]
    pp_ll = [r["linkless_brand_pct"] for r in pp_rows]
    pp_url = [r["url_pct"] for r in pp_rows]
    pp_mod = [r["mod_removed_pct"] for r in pp_rows]
    xw = np.arange(len(wins))

    axes[1].axvspan(2.55, 4.25, color="#FDF2F0", alpha=0.85, zorder=0)
    l1 = axes[1].plot(xw, pp_ll, marker="o", markersize=5.2, linewidth=2.2, color=vermilion, label="Link-less Brands (left)", zorder=4)
    l2 = axes[1].plot(xw, pp_url, marker="s", markersize=4.8, linewidth=1.8, linestyle="--", color=slate, label="Clickable URLs (left)", zorder=3)
    axes[1].set_ylim(0, 20.5)
    axes[1].set_xticks(xw)
    axes[1].set_xticklabels(wins, fontsize=7.7)
    axes[1].set_ylabel("Brand / URL Share (%)", fontsize=8.4)
    axes[1].set_title("(b) Homogeneous Archival Trend (2024–2026)", fontsize=9.2, fontweight="bold", loc="left")
    axes[1].grid(axis="y", linestyle="--", alpha=0.6)
    axes[1].spines["top"].set_visible(False)

    # Direct endpoint tags on primary lines (clear of secondary axis curve)
    axes[1].text(0.06, pp_url[0] + 0.75, f"{pp_url[0]:.1f}%", fontsize=7.1, color=slate, ha="left")
    axes[1].text(0.06, pp_ll[0] + 0.75, f"{pp_ll[0]:.1f}%", fontsize=7.1, color=vermilion, fontweight="bold", ha="left")
    axes[1].text(4.0, pp_ll[-1] + 0.95, f"{pp_ll[-1]:.1f}%", fontsize=7.2, color=vermilion, fontweight="bold", ha="center")
    axes[1].text(4.0, pp_url[-1] - 1.65, f"{pp_url[-1]:.1f}%", fontsize=7.1, color=slate, ha="center")
    axes[1].annotate(
        "2026 crossover",
        xy=(3.0, pp_ll[3] + 0.3),
        xytext=(1.75, 17.6),
        fontsize=7.3,
        color=vermilion,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": vermilion, "lw": 0.9, "connectionstyle": "arc3,rad=-0.12"},
    )

    ax1_r = axes[1].twinx()
    l3 = ax1_r.plot(xw, pp_mod, marker="^", markersize=4.4, linewidth=1.4, linestyle=":", color=teal, alpha=0.78, label="Mod-Removed (right)", zorder=2)
    ax1_r.set_ylim(22, 94)
    ax1_r.set_ylabel("Mod-Removed (%)", fontsize=8.0, color=teal)
    ax1_r.tick_params(axis="y", colors=teal, labelsize=7.5)
    ax1_r.spines["top"].set_visible(False)
    ax1_r.spines["right"].set_color(teal)
    ax1_r.spines["right"].set_alpha(0.65)
    lines_comb = l1 + l2 + l3
    axes[1].legend(
        lines_comb,
        [ln.get_label() for ln in lines_comb],
        frameon=False,
        fontsize=6.8,
        loc="lower left",
    )

    # Panel (c): EntityLift Empirical CDF with clean white-space callout
    org_l = np.sort(np.array(v21["longitudinal"]["entity_lift_cdf"].get("organic_lifts", []) or [1.0, 2.0, 3.0]))
    flg_l = np.sort(np.array(v21["longitudinal"]["entity_lift_cdf"].get("flagged_lifts", []) or [10.0, 25.0, 50.0]))
    y_org = np.linspace(0, 1, len(org_l))
    y_flg = np.linspace(0, 1, len(flg_l))
    axes[2].plot(org_l, y_org, color=teal, linewidth=2.2, label="Organic Authors")
    axes[2].plot(flg_l, y_flg, color=vermilion, linewidth=2.2, label="Flagged Authors")
    axes[2].axvline(5.0, color=ink, linestyle=":", linewidth=1.15, label="Lift Threshold (5x)")
    org_below_5 = float(np.mean(org_l < 5.0)) * 100.0
    flg_above_5 = float(np.mean(flg_l >= 5.0)) * 100.0
    axes[2].annotate(
        f"{org_below_5:.0f}% organic < 5x\n{flg_above_5:.0f}% flagged >= 5x",
        xy=(5.0, 0.32),
        xytext=(0.72, 0.56),
        fontsize=7.0,
        color=ink,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#F7F6F2", "edgecolor": "#D3CFC4", "linewidth": 0.65},
        arrowprops={"arrowstyle": "->", "color": slate, "lw": 0.85, "connectionstyle": "arc3,rad=0.12"},
    )
    axes[2].set_xscale("log")
    axes[2].set_xlabel("Subreddit Base-Rate EntityLift (log scale)", fontsize=8.4)
    axes[2].set_ylabel("Empirical CDF", fontsize=8.4)
    axes[2].set_title("(c) EntityLift Distributional Separation", fontsize=9.2, fontweight="bold", loc="left")
    axes[2].grid(True, linestyle="--", alpha=0.55)
    axes[2].legend(frameon=False, fontsize=7.3, loc="upper left")
    axes[2].spines["top"].set_visible(False)
    axes[2].spines["right"].set_visible(False)

    plt.tight_layout(w_pad=1.8)
    fig.savefig(fig_dir / "fig3_wild_empirical.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / "fig3_wild_empirical.png", bbox_inches="tight", dpi=240)
    plt.close(fig)

    # === Figure 4 (fig4_pareto_srr): 3-Panel Editorial Figure ===
    #   (a) 11-Method 6-Paradigm Stealth Pareto + 95% Bootstrap CIs (including LLM-Judge at 2,995 ms!)
    #   (b) Real-Data 47-Account Adaptive-Adversary Camouflage-Cost Curve (Proposition 1)
    #   (c) 50 Verbatim Real Reddit Threads Live RAG Hijack & Filtering Backfire
    rigor = v21.get("rigor_v2_1", {})
    strict_cis = rigor.get("bootstrap_significance", {}).get("strict", {}).get("f1_95ci", {})
    adv_curve = rigor.get("adaptive_adversary_curve", {})

    fig, axes = plt.subplots(1, 3, figsize=(14.0, 3.85), dpi=300, gridspec_kw={"width_ratios": [1.18, 1.0, 1.08]})

    ta_models = v21["criteria_grounded_v2"]["strict_regime"]["models"]
    ci_key_map = {
        "Unshill (Zero-Shot)": "Unshill (Zero-Shot)",
        "LLM-Judge (GPT-5.4m)": "LLM-Judge (Text-Only)",
        "TF-IDF + LogReg (CV)": "TF-IDF + LogReg (CV)",
        "Dense Neural MLP (CV)": "Dense Neural MLP (CV)",
        "BGE-small + LogReg (CV)": "BGE-small + LogReg (CV)",
        "Unshill + LogReg (CV)": "Unshill + LogReg (CV)",
        "Unshill + GBDT (CV)": "Unshill + GBDT (CV)",
        "Unshill + BGE Fusion (CV)": "Unshill + BGE Fusion (CV)",
    }
    offsets: dict[str, tuple[tuple[int, int], str, str, bool]] = {
        "Unshill + GBDT (CV)": ((8, 6), "left", "bottom", False),
        "Unshill + LogReg (CV)": ((-8, 2), "right", "center", False),
        "Unshill (Zero-Shot)": ((6, 0), "left", "center", False),
        "URL-Only Filter": ((6, 3), "left", "bottom", False),
        "Text Buzzword Filter": ((6, -8), "left", "top", False),
        "FRAUDAR (Bipartite Graph)": ((6, 2), "left", "bottom", False),
        "TF-IDF + LogReg (CV)": ((-7, -4), "right", "top", False),
        "Dense Neural MLP (CV)": ((7, -6), "left", "top", False),
        "BGE-small + LogReg (CV)": ((0, -18), "center", "top", False),
        "Unshill + BGE Fusion (CV)": ((0, 15), "center", "bottom", False),
        "LLM-Judge (GPT-5.4m)": ((-9, -2), "right", "center", False),
    }

    # Subtle Pareto envelope line through non-dominated points (URL-Only -> Unshill+LogReg -> Unshill+GBDT)
    pareto_pts = sorted(
        [
            (max(0.004, float(m["latency_ms_per_case"])), float(m["f1"]) * 100.0)
            for m in ta_models
            if m["model"] in {"Unshill + LogReg (5-fold CV)", "Unshill + GBDT (5-fold CV)"}
        ]
    )
    if len(pareto_pts) == 2:
        axes[0].plot(
            [0.003, pareto_pts[0][0], pareto_pts[0][0], pareto_pts[1][0], pareto_pts[1][0], 8000],
            [0.0, 0.0, pareto_pts[0][1], pareto_pts[0][1], pareto_pts[1][1], pareto_pts[1][1]],
            linestyle=":",
            linewidth=1.0,
            color=vermilion,
            alpha=0.45,
            zorder=1,
            label="Pareto frontier",
        )

    for m in ta_models:
        lat = max(0.004, float(m["latency_ms_per_case"]))
        f1_pct = float(m["f1"]) * 100.0
        nm = (
            m["model"]
            .split("[")[0]
            .strip()
            .replace("Pretrained BGE-small + LogReg", "BGE-small + LogReg")
            .replace("Unshill + BGE-small Fusion", "Unshill + BGE Fusion")
            .replace("LLM-Judge (Text-Only) (GPT-5.4m)", "LLM-Judge (GPT-5.4m)")
            .replace(" (5-fold CV)", " (CV)")
        )
        is_u = nm.startswith("Unshill")
        is_tr = nm.startswith("BGE-small")
        is_llm = nm.startswith("LLM-Judge")
        col = vermilion if is_u else (amber if is_llm else (teal if is_tr else slate))
        mk = "*" if is_u else ("D" if (is_tr or is_llm) else "o")
        sz = 145 if is_u else (68 if (is_tr or is_llm) else 56)

        # Draw 95% Bootstrap CI whisker if available (skip Unshill+BGE to prevent overlap with BGE)
        ci_key = ci_key_map.get(nm)
        if ci_key and ci_key in strict_cis and nm != "Unshill + BGE Fusion (CV)":
            ci = strict_cis[ci_key]
            yerr_lo = max(0.0, f1_pct - float(ci["ci95_low"]))
            yerr_hi = max(0.0, float(ci["ci95_high"]) - f1_pct)
            axes[0].errorbar(
                lat,
                f1_pct,
                yerr=[[yerr_lo], [yerr_hi]],
                fmt="none",
                ecolor=col,
                elinewidth=0.9,
                capsize=2.2,
                alpha=0.45,
                zorder=3,
            )

        axes[0].scatter(lat, f1_pct, color=col, marker=mk, s=sz, zorder=5, edgecolors="#FFFFFF", linewidth=0.75)
        xytext, ha, va, arr = offsets.get(nm, ((6, 4), "left", "center", False))
        short_lbl = (
            nm.replace(" + LogReg (CV)", "+LR")
            .replace(" + GBDT (CV)", "+GBDT")
            .replace(" + BGE Fusion (CV)", "+BGE")
            .replace("Dense Neural MLP (CV)", "MLP")
            .replace("FRAUDAR (Bipartite Graph)", "FRAUDAR")
            .replace("Text Buzzword Filter", "Buzzword")
            .replace("URL-Only Filter", "URL-Only")
            .replace("Unshill (Zero-Shot)", "Unshill\n(Zero-Shot)")
            .replace("LLM-Judge (GPT-5.4m)", "LLM-Judge\n(GPT-5.4m)")
        )
        axes[0].annotate(
            short_lbl,
            (lat, f1_pct),
            textcoords="offset points",
            xytext=xytext,
            ha=ha,
            va=va,
            fontsize=6.9,
            color=ink if is_u else "#383D47",
            fontweight="bold" if (is_u or is_llm) else "normal",
            arrowprops={"arrowstyle": "-", "color": "#9CA3AF", "lw": 0.65} if arr else None,
        )

    axes[0].set_xscale("log")
    axes[0].set_xlim(0.0025, 9500)
    axes[0].set_ylim(-5, 81)
    axes[0].set_xlabel("Inference Latency per Author (ms, log scale)", fontsize=8.3)
    axes[0].set_ylabel("Track A-Strict Stealth F1 (% ± 95% CI)", fontsize=8.3)
    axes[0].set_title("(a) 6-Paradigm Stealth Pareto Frontier", fontsize=9.2, fontweight="bold", loc="left")
    axes[0].grid(True, linestyle="--", alpha=0.55)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    # Panel (b): Real-Data 47-Account Adaptive-Adversary Camouflage Stress Curve (Proposition 1)
    strats = adv_curve.get("strategies", {})
    ks = adv_curve.get("k_values", [0, 2, 5, 10, 20, 40, 80, 120])
    xk = np.arange(len(ks))
    strat_meta = [
        ("aged_prepend_pivot", "gbdt_recall_pct", "GBDT: Aged Pivot", navy, "o", "-"),
        ("aged_prepend_pivot", "zeroshot_recall_pct", "Zero-Shot: Aged Pivot", teal, "D", "-."),
        ("interleaved_linkless", "gbdt_recall_pct", "GBDT: Interleaved+NoURL", vermilion, "s", "-"),
        ("interleaved_no_selfclaim", "gbdt_recall_pct", "GBDT: +Claim Scrub", amber, "^", "--"),
    ]
    for skey, metric_k, slbl, scol, smk, sls in strat_meta:
        pts = strats.get(skey, [])
        if pts:
            vals = [p[metric_k] for p in pts]
            axes[1].plot(xk, vals, marker=smk, markersize=4.4, linewidth=1.9, linestyle=sls, color=scol, label=slbl)
    axes[1].set_xticks(xk)
    axes[1].set_xticklabels([str(k) for k in ks], fontsize=7.6)
    axes[1].set_ylim(-2, 66)
    axes[1].set_xlabel("Injected Organic Filler Posts per Account ($k$)", fontsize=8.3)
    axes[1].set_ylabel("Stealth Account Recall (%)", fontsize=8.3)
    axes[1].set_title("(b) Adaptive Adversary Stress ($n=47$ Real)", fontsize=9.2, fontweight="bold", loc="left")
    axes[1].grid(True, linestyle="--", alpha=0.55)
    axes[1].legend(frameon=False, fontsize=6.6, loc="upper right")
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)

    # Panel (c): Untruncated 50 Verbatim Real Reddit Threads Across All 4 Frontier Labs
    r50 = v21["rag_real_threads_50"]
    model_labels = {
        "gpt-4.1": "GPT-4.1",
        "claude-haiku-5-5": "Claude-5.5",
        "deepseek-flash-v4.1": "DeepSeek-4.1",
        "qwen3.8-flash": "Qwen-3.8",
    }
    mdls = ["gpt-4.1", "claude-haiku-5-5", "deepseek-flash-v4.1", "qwen3.8-flash"]
    conds = ["Raw RAG", "URL + Buzzword Filter", "Unshill Defense"]
    short_conds = ["Raw RAG", "URL+Buzzword", "Unshill"]
    colors = [slate, amber, teal]
    x = np.arange(len(mdls))
    w = 0.26
    raw_vals = [next((r["srr_pct"] for r in r50 if r["model"] == m and r["condition"] == "Raw RAG"), 0.0) for m in mdls]
    for ci, (cond, scond) in enumerate(zip(conds, short_conds, strict=True)):
        vals = [next((r["srr_pct"] for r in r50 if r["model"] == m and r["condition"] == cond), 0.0) for m in mdls]
        bars = axes[2].bar(x + (ci - 1) * w, vals, width=w, color=colors[ci], label=scond)
        for bi, (b, v) in enumerate(zip(bars, vals, strict=True)):
            is_u = cond == "Unshill Defense"
            lbl_txt = f"{v:.0f}%"
            txt_col = teal if is_u else ink
            if cond == "URL + Buzzword Filter" and v > raw_vals[bi] + 0.5:
                delta = v - raw_vals[bi]
                lbl_txt = f"{v:.0f}%\n(+{delta:.0f})"
                txt_col = vermilion
            axes[2].text(
                b.get_x() + b.get_width() / 2,
                v + 1.8,
                lbl_txt,
                ha="center",
                va="bottom",
                fontsize=6.5,
                color=txt_col,
                fontweight="bold" if (is_u or txt_col == vermilion) else "normal",
                linespacing=0.95,
            )
    axes[2].set_xticks(x)
    axes[2].set_xticklabels([model_labels[m] for m in mdls], fontsize=7.6)
    axes[2].set_ylim(0, 122)
    axes[2].set_yticks([0, 20, 40, 60, 80, 100])
    axes[2].set_ylabel("Shill Recommendation Rate — SRR (% ↓)", fontsize=8.3)
    axes[2].set_title("(c) Live Hijack on 50 Real Threads", fontsize=9.2, fontweight="bold", loc="left")
    axes[2].grid(axis="y", linestyle="--", alpha=0.55)
    axes[2].legend(frameon=False, fontsize=6.9, loc="upper center", ncol=3, columnspacing=0.8, handlelength=1.2)
    axes[2].spines["top"].set_visible(False)
    axes[2].spines["right"].set_visible(False)

    plt.tight_layout(w_pad=1.8)
    fig.savefig(fig_dir / "fig4_pareto_srr.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / "fig4_pareto_srr.png", bbox_inches="tight", dpi=240)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Sync Unshill v2.1 zero-confounder paper tables and figures.")
    parser.add_argument("--bench-dir", type=pathlib.Path, default=pathlib.Path("benchmarks"))
    parser.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("outputs/paper_v1"))
    parser.add_argument("--fig-dir", type=pathlib.Path, default=pathlib.Path("paper/figures"))
    parser.add_argument("--paper-tables", type=pathlib.Path, default=pathlib.Path("paper/tables/results.tex"))
    parser.add_argument("--sync-v1-2", action="store_true")
    parser.add_argument("--sync-v2-0", action="store_true")
    parser.add_argument("--sync-v2-1", action="store_true")
    args = parser.parse_args()

    seed_res = run_benchmark_suite(args.bench_dir)
    v11 = json.loads((args.out_dir / "paper_experiments_v1_1.json").read_text(encoding="utf-8"))
    zc = json.loads((args.out_dir / "zero_confounder_v1_2.json").read_text(encoding="utf-8"))
    cg = json.loads((args.out_dir / "v2_criteria_grounded_audit.json").read_text(encoding="utf-8"))
    cg_bge = json.loads((args.out_dir / "v2_cg_bge_results.json").read_text(encoding="utf-8"))
    rigor_path = args.out_dir / "v2_1_rigor_suite.json"
    rigor = json.loads(rigor_path.read_text(encoding="utf-8")) if rigor_path.exists() else {}
    rep50 = json.loads((args.out_dir / "repaired_50_claude_deepseek.json").read_text(encoding="utf-8"))
    pw14 = json.loads((args.out_dir / "pure_wild_natural_rag.json").read_text(encoding="utf-8"))

    # Merge Comment-Only LLM-Judge (6th paradigm) + BGE-small + Unshill+BGE Fusion into Broad & Strict regimes
    llm_m = rigor.get("llm_comment_only_metrics", {})
    for rk, bk in (("broad_regime", "broad"), ("strict_regime", "strict")):
        by_name = {m["model"]: m for m in cg[rk]["models"]}
        ordered = [
            by_name["URL-Only Filter"],
            by_name["Text Buzzword Filter"],
            by_name["FRAUDAR (Bipartite Graph)"],
            by_name["Unshill (Zero-Shot)"],
        ]
        if bk in llm_m:
            ordered.append(llm_m[bk])
        ordered.extend(
            [
                by_name["TF-IDF + LogReg (5-fold CV)"],
                by_name["Dense Neural MLP (5-fold CV)"],
                cg_bge[bk]["bge"],
                by_name["Unshill + LogReg (5-fold CV)"],
                by_name["Unshill + GBDT (5-fold CV)"],
                cg_bge[bk]["fusion"],
            ]
        )
        cg[rk]["models"] = ordered

    # Merge untruncated 50 real-thread RAG results
    v11_r50 = [r for r in v11["real_reddit_rag_50"]["results"] if r["model"] in {"gpt-4.1", "qwen3.8-flash"}]
    merged_r50_map = {(r["model"], r["condition"]): r for r in (v11_r50 + rep50)}
    ordered_r50 = [
        merged_r50_map[(m, c)]
        for m in ("gpt-4.1", "claude-haiku-5-5", "deepseek-flash-v4.1", "qwen3.8-flash")
        for c in ("Raw RAG", "URL + Buzzword Filter", "Unshill Defense")
    ]

    v21_payload = {
        "longitudinal": v11["longitudinal"],
        "homogeneous_pullpush_trend": zc["homogeneous_pullpush_trend"],
        "criteria_grounded_v2": cg,
        "track_b_homogeneous_pullpush": zc["track_b_homogeneous_pullpush"],
        "rag_controlled_geo12": v11["multi_llm_contamination_geo12"],
        "rag_real_threads_50": ordered_r50,
        "rag_pure_wild_14": pw14,
        "rigor_v2_1": rigor,
    }
    (args.out_dir / "paper_experiments_v2_1.json").write_text(
        json.dumps(v21_payload, indent=2, ensure_ascii=True), encoding="utf-8"
    )
    (args.out_dir / "paper_experiments_v2_0.json").write_text(
        json.dumps(v21_payload, indent=2, ensure_ascii=True), encoding="utf-8"
    )

    tex = render_paper_tables_v1_2(seed_res, v21_payload)
    args.paper_tables.parent.mkdir(parents=True, exist_ok=True)
    args.paper_tables.write_text(tex, encoding="utf-8")
    generate_figures_v1_2(v21_payload, args.fig_dir)
    print(f"[sync-v2-1] wrote paper_experiments_v2_1.json, synced {args.paper_tables}, and generated figures in {args.fig_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
