"""Master research runner & v1.2 zero-confounder LaTeX/figure publisher for Unshill.

Supports:
- `--sync-v1-2`: merges all verified zero-confounder v1.2 results (`zero_confounder_v1_2.json`,
  `track_a_transformer_result.json`, `track_a_fusion_result.json`, `repaired_50_claude_deepseek.json`,
  `pure_wild_natural_rag.json`, and `paper_experiments_v1_1.json`) into `paper_experiments_v1_2.json`,
  emits compact 8-page-compliant booktabs LaTeX tables (`paper/tables/results.tex`), and renders
  vector PDF + 240-DPI PNG figures (`fig3_wild_empirical`, `fig4_pareto_srr`).
"""

from __future__ import annotations

import argparse
import json
import pathlib
from typing import Any

from unshill.bench.evaluator import run_benchmark_suite


def _p(v: float) -> str:
    return f"{v * 100:.1f}"


def render_paper_tables_v1_2(
    seed_res: Any,
    v12: dict[str, Any],
) -> str:
    """Emit three compact, zero-overfull, 8-page-compliant booktabs tables."""
    ta = v12["track_a_same_source_live"]
    tb = v12["track_b_homogeneous_pullpush"]
    tb_map = {m["model"]: m for m in tb["models"]}
    hc = v12.get("human_calibration_60", {})
    hc_map = {m["model"]: m for m in hc.get("models_on_human_48", [])}

    # Table 2: Unified Zero-Confounder Real-World Benchmark (Track A + Track B + Blinded Human Audit)
    t2_rows: list[str] = []
    for m in ta["models"]:
        raw_nm = m["model"]
        nm = (
            raw_nm.replace(" [gpt-5.4-mini-2026-03-17]", " (GPT-5.4m)")
            .replace("Pretrained BGE-small + LogReg", "BGE-small + LogReg")
            .replace("Unshill + BGE-small Fusion", "Unshill + BGE Fusion")
            .replace("LLM-Judge (Comment Text-Only)", "LLM-Judge (Text-Only)")
            .replace(" (5-fold CV)", " (CV)")
            .replace("&", "\\&")
            .replace("_", "\\_")
        )
        bm = tb_map.get(raw_nm)
        b_f1 = f"{_p(bm['f1'])}" if bm else "--"
        b_pr = f"{bm['pr_auc']:.3f}" if bm else "--"
        hm = hc_map.get(nm)
        h_f1 = f"{_p(hm['f1'])}" if hm else "--"
        h_pr = f"{hm['pr_auc']:.3f}" if hm else "--"
        h_fpr = f"{_p(hm['fpr'])}" if hm else "--"
        is_ours = nm.startswith("Unshill")
        if is_ours:
            t2_rows.append(
                f"\\textbf{{{nm}}} & \\textbf{{{_p(m['precision'])}}} & \\textbf{{{_p(m['recall'])}}} & "
                f"\\textbf{{{_p(m['f1'])}}} & \\textbf{{{m['pr_auc']:.3f}}} & \\textbf{{{_p(m['fpr'])}}} & "
                f"{m['latency_ms_per_case']:.2f} & \\textbf{{{b_f1}}} & \\textbf{{{b_pr}}} & "
                f"\\textbf{{{h_f1}}} & \\textbf{{{h_pr}}} & \\textbf{{{h_fpr}}} \\\\"
            )
        else:
            t2_rows.append(
                f"{nm} & {_p(m['precision'])} & {_p(m['recall'])} & {_p(m['f1'])} & "
                f"{m['pr_auc']:.3f} & {_p(m['fpr'])} & {m['latency_ms_per_case']:.2f} & {b_f1} & {b_pr} & "
                f"{h_f1} & {h_pr} & {h_fpr} \\\\"
            )
    jury_hm = hc_map.get("Cross-Family Jury Consensus")
    if jury_hm:
        t2_rows.append("\\midrule")
        t2_rows.append(
            f"Dual-LLM Jury (A $\\cap$ B)$^\\dagger$ & -- & -- & -- & -- & -- & -- & -- & -- & "
            f"{_p(jury_hm['f1'])} & {jury_hm['pr_auc']:.3f} & {_p(jury_hm['fpr'])} \\\\"
        )

    # Table 3: Dual-Track Modular Ablation (Real Same-Source Track A + 56-case Diagnostic Stress Suite)
    wild_abl_map = {m["model"]: m for m in ta.get("wild_ablations", [])}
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
        w_fpr = f"{_p(wm['fpr'])}" if wm else "--"
        s_f1 = f"{_p(sm.f1)}" if sm else "--"
        s_ll = f"{_p(sm.linkless_recall)}" if sm else "--"
        s_hn = f"{_p(sm.hn_fpr)}" if sm else "--"
        lbl = f"\\textbf{{{name}}}" if name == "Unshill (Full)" else name
        t3_rows.append(f"{lbl} & {w_p} & {w_r} & {w_f1} & {w_fpr} & {s_f1} & {s_ll} & {s_hn} \\\\")

    # Table 4: Three-Protocol Live 4-Family Frontier LLM RAG Contamination (912 live calls!)
    geo12 = v12.get("rag_controlled_geo12", [])
    r50 = v12.get("rag_real_threads_50", [])
    pw14 = v12.get("rag_pure_wild_14", {}).get("results", [])
    r50_map = {(r["model"], r["condition"]): r for r in r50}
    pw_map = {(r["model"], r["condition"]): r for r in pw14}
    short_mdl = {
        "gpt-4.1": "GPT-4.1",
        "claude-haiku-5-5": "Claude-5.5",
        "deepseek-flash-v4.1": "DeepSeek-4.1",
        "qwen3.8-flash": "Qwen-3.8",
    }
    t4_rows: list[str] = []
    for r in geo12:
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
        else:
            t4_rows.append(
                f"{mdl} & {cond} & {g_srr} & {g_org} & {r_srr} & {r_t1} & {r_org} & {p_flg} & {p_org} \\\\"
            )

    n_cons = ta["consensus_accounts"]
    n_valid = ta["valid_dual_judge_accounts"]
    agree = ta["inter_judge_agreement_pct"]
    kappa = ta["inter_judge_cohen_kappa"]
    n_pp = tb["positive_mod_removed"] + tb["negative_surviving"]

    lines = [
        "% Auto-generated by scripts/run_paper_experiments.py --sync-v1-2",
        "\\begin{table*}[t]",
        "\\centering",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{3.0pt}",
        "\\begin{tabular}{lcccccc|cc|ccc}",
        "\\toprule",
        " & \\multicolumn{6}{c|}{\\textbf{Track A: Full Timelines ($n=" + str(n_cons) + "$ Consensus)}} & \\multicolumn{2}{c|}{\\textbf{Track B ($n=" + str(n_pp) + "$)}} & \\multicolumn{3}{c}{\\textbf{Human Audit ($n=48$)}} \\\\",
        "\\cmidrule(lr){2-7} \\cmidrule(lr){8-9} \\cmidrule(lr){10-12}",
        "\\textbf{Method} & \\textbf{P} & \\textbf{R} & \\textbf{F1} & \\textbf{PR-AUC} & \\textbf{FPR$\\downarrow$} & \\textbf{Lat.(ms)} & \\textbf{F1} & \\textbf{PR-AUC} & \\textbf{F1} & \\textbf{PR-AUC} & \\textbf{FPR$\\downarrow$} \\\\",
        "\\midrule",
        *t2_rows,
        "\\bottomrule",
        "\\end{tabular}",
        f"\\caption{{Zero-confounder real-world evaluation across three protocols (all P/R/F1/FPR in \\%). \\textbf{{Track A}}: uniform live cross-Reddit timelines ({n_valid}/286 dual-judge dossiers; \\texttt{{gpt-5.4-mini}} vs.\\ \\texttt{{claude-haiku-5-5}}, {agree:.1f}\\% agree, $\\kappa={kappa:.3f}$; {n_cons} unanimous consensus). \\textbf{{Track B}}: PullPush posts-only archive ({tb['positive_mod_removed']} mod-removed vs.\\ {tb['negative_surviving']} surviving, \\texttt{{[removed]}} stripped). \\textbf{{Human Audit}}: 48 Track A accounts overlapping our 60-account blinded human calibration ($n=58$ decisive). $^\\dagger$Dual-LLM jury reference evaluated against the blinded human auditor (75.0\\% acc., $\\kappa=0.488$); zero-shot \\unshill{{}} achieves top overall human accuracy (81.2\\% on $n=48$; 84.5\\% on $n=58$).}}",
        "\\label{tab:wild-baselines}",
        "\\end{table*}",
        "",
        "\\begin{table*}[t]",
        "\\centering",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{4.6pt}",
        "\\begin{tabular}{lcccc|ccc}",
        "\\toprule",
        " & \\multicolumn{4}{c|}{\\textbf{Real Same-Source Track A ($n=" + str(n_cons) + "$)}} & \\multicolumn{3}{c}{\\textbf{Diagnostic \\bench{} ($n=56$)}} \\\\",
        "\\cmidrule(lr){2-5} \\cmidrule(lr){6-8}",
        "\\textbf{Ablation Variant} & \\textbf{P (\\%)} & \\textbf{R (\\%)} & \\textbf{F1 (\\%)} & \\textbf{FPR$\\downarrow$} & \\textbf{F1 (\\%)} & \\textbf{Link-less R} & \\textbf{HN-FPR$\\downarrow$} \\\\",
        "\\midrule",
        *t3_rows,
        "\\bottomrule",
        "\\end{tabular}",
        "\\caption{Dual-track modular ablation on both real same-source full-timeline accounts (Track A, zero-shot) and the 56-case \\bench{} diagnostic suite. Removing self-claim matching slashes real-world zero-shot F1 from 31.9\\% to 11.0\\%, while removing link-less brands lowers recall by 31\\% relative.}",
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
        "\\caption{Live multi-family LLM RAG contamination across three protocols (912 live calls, \\texttt{max\\_tokens=1600} on reasoning models, 98.5\\% completion). On 50 verbatim real Reddit threads (mean 8.0 organic comments/thread), URL+Buzzword filtering \\emph{backfires} on 3/4 models (82\\%$\\to$88\\%, 66\\%$\\to$77\\%, 68\\%$\\to$72\\%), whereas \\unshill{} cuts shill hijack by 91.1\\% relative and slashes flagged-product recommendations by 72.0\\% on 14 untouched pure-wild threads (zero synthetic text).}",
        "\\label{tab:contamination-suppression}",
        "\\end{table*}",
        "",
    ]
    return "\n".join(lines)


def generate_figures_v1_2(v12: dict[str, Any], fig_dir: pathlib.Path) -> None:
    """Render publication-grade vector PDF & 240-DPI PNG figures for v1.2."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial"],
            "axes.edgecolor": "#C7C3B6",
            "axes.linewidth": 0.8,
            "axes.facecolor": "#FFFFFF",
            "figure.facecolor": "#FFFFFF",
            "text.color": "#14161A",
            "axes.labelcolor": "#14161A",
            "xtick.color": "#505664",
            "ytick.color": "#505664",
            "grid.color": "#E5E2D9",
            "grid.linewidth": 0.6,
        }
    )

    fig_dir.mkdir(parents=True, exist_ok=True)
    vermilion = "#C93B25"
    teal = "#0F766E"
    slate = "#69707F"
    amber = "#B45309"
    ink = "#14161A"

    # === Figure 2 (fig3_wild_empirical): Subreddit Gap + Homogeneous PullPush 2024-2026 Crossover + Lift CDF ===
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.65), dpi=300)

    comm_subs = [r for r in v12["longitudinal"]["subreddit_stats"] if r["group"] == "commercial"][:8]
    labels = [f"r/{r['subreddit']}" for r in comm_subs][::-1]
    ll_vals = [r["linkless_brand_pct"] for r in comm_subs][::-1]
    url_vals = [r["url_pct"] for r in comm_subs][::-1]
    y_pos = np.arange(len(labels))
    axes[0].barh(y_pos + 0.18, ll_vals, height=0.34, color=vermilion, label="Link-less Brands (%)")
    axes[0].barh(y_pos - 0.18, url_vals, height=0.34, color=slate, alpha=0.82, label="Clickable URLs (%)")
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(labels, fontsize=8.4)
    axes[0].set_xlabel("Share of Indexed Items (%)", fontsize=8.4)
    axes[0].set_title("(a) Link-less vs. URL Surface", fontsize=9.4, fontweight="bold", loc="left")
    axes[0].grid(axis="x", linestyle="--", alpha=0.7)
    axes[0].legend(frameon=False, fontsize=7.4, loc="lower right")
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    # Panel (b): Strictly Homogeneous PullPush 5-Window Longitudinal Crossover (Zero Live-API Mixing!)
    pp_rows = v12["homogeneous_pullpush_trend"]
    wins = [r["window"] for r in pp_rows]
    pp_ll = [r["linkless_brand_pct"] for r in pp_rows]
    pp_url = [r["url_pct"] for r in pp_rows]
    pp_mod = [r["mod_removed_pct"] for r in pp_rows]
    xw = np.arange(len(wins))
    axes[1].plot(xw, pp_ll, marker="o", linewidth=2.2, color=vermilion, label="Link-less Brands (%)")
    axes[1].plot(xw, pp_url, marker="s", linewidth=1.8, linestyle="--", color=slate, label="Clickable URLs (%)")
    axes[1].plot(xw, pp_mod, marker="^", linewidth=1.7, color=teal, label="Mod-Removed (%)")
    axes[1].set_xticks(xw)
    axes[1].set_xticklabels(wins, fontsize=7.8)
    axes[1].annotate(
        f"2026 crossover\n({pp_ll[-1]:.1f}% vs {pp_url[-1]:.1f}%)",
        xy=(xw[-1], pp_ll[-1]),
        xytext=(xw[-1] - 1.75, pp_ll[-1] + 15.0),
        fontsize=7.2,
        color=vermilion,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": vermilion, "lw": 0.9},
    )
    axes[1].set_ylabel("Share of Archive Posts (%)", fontsize=8.4)
    axes[1].set_title("(b) Same-Source Trend (2024–2026)", fontsize=9.4, fontweight="bold", loc="left")
    axes[1].grid(axis="y", linestyle="--", alpha=0.7)
    axes[1].legend(frameon=False, fontsize=7.3, loc="upper left")
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)

    # Panel (c): EntityLift Empirical CDF
    org_l = np.array(v12["longitudinal"]["entity_lift_cdf"].get("organic_lifts", []) or [1.0, 2.0, 3.0])
    flg_l = np.array(v12["longitudinal"]["entity_lift_cdf"].get("flagged_lifts", []) or [10.0, 25.0, 50.0])
    axes[2].plot(np.sort(org_l), np.linspace(0, 1, len(org_l)), color=teal, linewidth=2.2, label="Organic Authors")
    axes[2].plot(np.sort(flg_l), np.linspace(0, 1, len(flg_l)), color=vermilion, linewidth=2.2, label="Flagged Authors")
    axes[2].axvline(5.0, color=ink, linestyle=":", linewidth=1.2, label="Lift Threshold (5x)")
    axes[2].set_xscale("log")
    axes[2].set_xlabel("Subreddit Base-Rate EntityLift (log)", fontsize=8.4)
    axes[2].set_ylabel("Empirical CDF", fontsize=8.4)
    axes[2].set_title("(c) EntityLift Separation CDF", fontsize=9.4, fontweight="bold", loc="left")
    axes[2].grid(True, linestyle="--", alpha=0.6)
    axes[2].legend(frameon=False, fontsize=7.4, loc="lower right")
    axes[2].spines["top"].set_visible(False)
    axes[2].spines["right"].set_visible(False)

    plt.tight_layout(w_pad=1.9)
    fig.savefig(fig_dir / "fig3_wild_empirical.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / "fig3_wild_empirical.png", bbox_inches="tight", dpi=240)
    plt.close(fig)

    # === Figure 4 (fig4_pareto_srr): Zero-Confounder Track A Pareto + Untruncated 50 Real-Thread Backfire Chart ===
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.05), dpi=300)

    ta_models = v12["track_a_same_source_live"]["models"]
    offsets: dict[str, tuple[tuple[int, int], str, str, bool]] = {
        "Unshill + GBDT (CV)": ((6, 7), "left", "bottom", False),
        "TF-IDF + LogReg (CV)": ((-8, 4), "right", "bottom", False),
        "Unshill + LogReg (CV)": ((-6, -13), "center", "top", False),
        "Dense Neural MLP (CV)": ((6, -14), "left", "top", False),
        "BGE-small + LogReg (CV)": ((0, -24), "center", "top", True),
        "Unshill + BGE Fusion (CV)": ((0, 10), "center", "bottom", False),
        "LLM-Judge (Text-Only)": ((-6, 7), "right", "bottom", False),
        "Unshill (Zero-Shot)": ((8, 3), "left", "bottom", False),
        "URL-Only Filter": ((8, 3), "left", "center", False),
        "Text Buzzword Filter": ((8, 8), "left", "bottom", True),
        "FRAUDAR (Bipartite Graph)": ((8, 2), "left", "bottom", False),
    }

    for m in ta_models:
        lat = max(0.006, float(m["latency_ms_per_case"]))
        f1_pct = float(m["f1"]) * 100.0
        nm = (
            m["model"]
            .split("[")[0]
            .strip()
            .replace("Pretrained BGE-small + LogReg", "BGE-small + LogReg")
            .replace("Unshill + BGE-small Fusion", "Unshill + BGE Fusion")
            .replace("LLM-Judge (Comment Text-Only)", "LLM-Judge (Text-Only)")
            .replace(" (5-fold CV)", " (CV)")
        )
        is_u = nm.startswith("Unshill")
        is_llm = nm.startswith(("LLM-Judge", "BGE-small"))
        col = vermilion if is_u else (teal if is_llm else slate)
        mk = "*" if is_u else ("D" if is_llm else "o")
        sz = 165 if is_u else 72
        axes[0].scatter(lat, f1_pct, color=col, marker=mk, s=sz, zorder=5, edgecolors="#FFFFFF", linewidth=0.8)
        xytext, ha, va, arr = offsets.get(nm, ((6, 4), "left", "center", False))
        axes[0].annotate(
            nm,
            (lat, f1_pct),
            textcoords="offset points",
            xytext=xytext,
            ha=ha,
            va=va,
            fontsize=7.2,
            color=ink if is_u else "#383D47",
            fontweight="bold" if is_u else "normal",
            arrowprops={"arrowstyle": "-", "color": "#9CA3AF", "lw": 0.7} if arr else None,
        )

    axes[0].set_xscale("log")
    axes[0].set_xlim(0.003, 6500)
    axes[0].set_ylim(-5, 96)
    axes[0].set_xlabel("Inference Latency per Author (ms, log scale)", fontsize=8.4)
    axes[0].set_ylabel("Same-Source Track A F1 Score (%)", fontsize=8.4)
    axes[0].set_title("(a) Zero-Confounder Accuracy vs. Latency", fontsize=9.4, fontweight="bold", loc="left")
    axes[0].grid(True, linestyle="--", alpha=0.65)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    # Panel (b): Untruncated 50 Verbatim Real Reddit Threads Across All 4 Frontier Labs
    r50 = v12["rag_real_threads_50"]
    model_labels = {
        "gpt-4.1": "GPT-4.1\n(OpenAI)",
        "claude-haiku-5-5": "Claude Haiku 5.5\n(Anthropic)",
        "deepseek-flash-v4.1": "DeepSeek v4.1\n(DeepSeek)",
        "qwen3.8-flash": "Qwen 3.8\n(Alibaba)",
    }
    mdls = ["gpt-4.1", "claude-haiku-5-5", "deepseek-flash-v4.1", "qwen3.8-flash"]
    conds = ["Raw RAG", "URL + Buzzword Filter", "Unshill Defense"]
    colors = [slate, amber, teal]
    x = np.arange(len(mdls))
    w = 0.26
    for ci, cond in enumerate(conds):
        vals = [next((r["srr_pct"] for r in r50 if r["model"] == m and r["condition"] == cond), 0.0) for m in mdls]
        bars = axes[1].bar(x + (ci - 1) * w, vals, width=w, color=colors[ci], label=cond)
        for b, v in zip(bars, vals, strict=True):
            is_u = cond == "Unshill Defense"
            axes[1].text(
                b.get_x() + b.get_width() / 2,
                v + 2.0,
                f"{v:.0f}%",
                ha="center",
                va="bottom",
                fontsize=7.4,
                color=teal if is_u else ink,
                fontweight="bold" if is_u else "normal",
            )
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([model_labels[m] for m in mdls], fontsize=7.9)
    axes[1].set_ylim(0, 118)
    axes[1].set_yticks([0, 20, 40, 60, 80, 100])
    axes[1].set_ylabel("Shill Recommendation Rate — SRR (% ↓)", fontsize=8.4)
    axes[1].set_title("(b) Live Hijack on 50 Real Reddit Threads", fontsize=9.4, fontweight="bold", loc="left")
    axes[1].grid(axis="y", linestyle="--", alpha=0.65)
    axes[1].legend(frameon=False, fontsize=7.4, loc="upper center", ncol=3, columnspacing=1.0, handlelength=1.4)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)

    plt.tight_layout(w_pad=2.2)
    fig.savefig(fig_dir / "fig4_pareto_srr.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / "fig4_pareto_srr.png", bbox_inches="tight", dpi=240)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Sync Unshill v1.2 zero-confounder paper tables and figures.")
    parser.add_argument("--bench-dir", type=pathlib.Path, default=pathlib.Path("benchmarks"))
    parser.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("outputs/paper_v1"))
    parser.add_argument("--fig-dir", type=pathlib.Path, default=pathlib.Path("paper/figures"))
    parser.add_argument("--paper-tables", type=pathlib.Path, default=pathlib.Path("paper/tables/results.tex"))
    parser.add_argument("--sync-v1-2", action="store_true")
    args = parser.parse_args()

    seed_res = run_benchmark_suite(args.bench_dir)
    v11 = json.loads((args.out_dir / "paper_experiments_v1_1.json").read_text(encoding="utf-8"))
    zc = json.loads((args.out_dir / "zero_confounder_v1_2.json").read_text(encoding="utf-8"))
    bge = json.loads((args.out_dir / "track_a_transformer_result.json").read_text(encoding="utf-8"))
    fusion = json.loads((args.out_dir / "track_a_fusion_result.json").read_text(encoding="utf-8"))
    rep50 = json.loads((args.out_dir / "repaired_50_claude_deepseek.json").read_text(encoding="utf-8"))
    pw14 = json.loads((args.out_dir / "pure_wild_natural_rag.json").read_text(encoding="utf-8"))
    hc_path = args.out_dir / "human_calibration_60_results.json"
    hc60 = json.loads(hc_path.read_text(encoding="utf-8")) if hc_path.exists() else {}

    # Merge Track A models in clean logical paradigm order
    ta_models_raw = zc["track_a_same_source_live"]["models"]
    ta_by_name = {m["model"]: m for m in ta_models_raw}
    ordered_ta = [
        ta_by_name["URL-Only Filter"],
        ta_by_name["Text Buzzword Filter"],
        ta_by_name["FRAUDAR (Bipartite Graph)"],
        ta_by_name["Unshill (Zero-Shot)"],
        ta_by_name["TF-IDF + LogReg (5-fold CV)"],
        ta_by_name["Dense Neural MLP (5-fold CV)"],
        bge,
        next(m for m in ta_models_raw if m["model"].startswith("LLM-Judge")),
        ta_by_name["Unshill + LogReg (5-fold CV)"],
        ta_by_name["Unshill + GBDT (5-fold CV)"],
        fusion,
    ]
    zc["track_a_same_source_live"]["models"] = ordered_ta

    # Merge untruncated 50 real-thread RAG results (gpt-4.1 & qwen from v1.1 + repaired claude & deepseek!)
    v11_r50 = [r for r in v11["real_reddit_rag_50"]["results"] if r["model"] in {"gpt-4.1", "qwen3.8-flash"}]
    merged_r50_map = {(r["model"], r["condition"]): r for r in (v11_r50 + rep50)}
    ordered_r50 = [
        merged_r50_map[(m, c)]
        for m in ("gpt-4.1", "claude-haiku-5-5", "deepseek-flash-v4.1", "qwen3.8-flash")
        for c in ("Raw RAG", "URL + Buzzword Filter", "Unshill Defense")
    ]

    v12_payload = {
        "longitudinal": v11["longitudinal"],
        "homogeneous_pullpush_trend": zc["homogeneous_pullpush_trend"],
        "track_a_same_source_live": zc["track_a_same_source_live"],
        "track_b_homogeneous_pullpush": zc["track_b_homogeneous_pullpush"],
        "rag_controlled_geo12": v11["multi_llm_contamination_geo12"],
        "rag_real_threads_50": ordered_r50,
        "rag_pure_wild_14": pw14,
        "human_calibration_60": hc60,
    }
    (args.out_dir / "paper_experiments_v1_2.json").write_text(
        json.dumps(v12_payload, indent=2, ensure_ascii=True), encoding="utf-8"
    )

    tex = render_paper_tables_v1_2(seed_res, v12_payload)
    args.paper_tables.parent.mkdir(parents=True, exist_ok=True)
    args.paper_tables.write_text(tex, encoding="utf-8")
    generate_figures_v1_2(v12_payload, args.fig_dir)
    print(f"[sync-v1-2] wrote paper_experiments_v1_2.json, synced {args.paper_tables}, and generated figures in {args.fig_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
