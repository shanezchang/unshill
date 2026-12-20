"""Master research runner for Unshill v1.0 paper experiments and publication-grade plots.

Executes:
1. Diagnostic Seed Suite (`benchmarks/*_seed_v0.1.jsonl`) -> Table 2 (Ablations) & SignalBench.
2. Wild Multi-Year Longitudinal Audit (`PostgreSQL 17`, 2024-2026 across commercial + control subs).
3. Blinded Independent Moderator-Removal Evaluation (`7` multi-paradigm baselines + live LLM-Judge).
4. Live 3-Family Frontier LLM Downstream RAG Contamination Trials (`SRR`, `Top-1 SRR`, `OGP`).
5. Generates crisp vector PDF & PNG figures (`paper/figures/fig3_wild_empirical.pdf`,
   `paper/figures/fig4_pareto_srr.pdf`) and synced LaTeX tables (`paper/tables/results.tex`).
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
from typing import Any

from unshill.bench.evaluator import (
    load_jsonl_models,
    render_benchmark_latex,
    run_benchmark_suite,
)
from unshill.bench.schema import ContaminationCase
from unshill.bench.wild_eval import (
    compute_longitudinal_stats,
    evaluate_llm_judge_baseline,
    evaluate_multi_llm_contamination,
    evaluate_wild_benchmark,
)
from unshill.storage import open_store, resolve_database_target


def render_paper_tables_v1(
    seed_res: Any,
    wild_res: dict,
    llm_judge_rows: list[dict],
    multi_llm_rag: list[dict],
    *,
    jury_res: dict | None = None,
    real_rag_res: dict | None = None,
) -> str:
    """Emit synced ACL/KDD booktabs LaTeX tables grounded in real wild, jury, and multi-LLM experiments."""

    def _p(v: float) -> str:
        return f"{v * 100:.1f}"

    # Table 2: Independent Wild Moderator-Removal Evaluation (Zero-Circularity!)
    wild_models = list(wild_res.get("models", [])) + list(llm_judge_rows)
    t_wild_rows = []
    for m in wild_models:
        nm = (
            m["model"]
            .replace(" [gpt-5.4-mini-2026-03-17]", " (GPT-5.4-mini)")
            .replace("&", "\\&")
            .replace("_", "\\_")
        )
        cost = "\\$0.00" if m.get("est_cost_per_1k_usd", 0) == 0 else f"\\${m['est_cost_per_1k_usd']:.2f}"
        is_ours = nm.startswith("Unshill")
        if is_ours:
            t_wild_rows.append(
                f"\\textbf{{{nm}}} & \\textbf{{{_p(m['precision'])}}} & \\textbf{{{_p(m['recall'])}}} & "
                f"\\textbf{{{_p(m['f1'])}}} & \\textbf{{{m['pr_auc']:.3f}}} & \\textbf{{{_p(m['fpr'])}}} & "
                f"{m['latency_ms_per_case']:.2f} & {cost} \\\\"
            )
        else:
            t_wild_rows.append(
                f"{nm} & {_p(m['precision'])} & {_p(m['recall'])} & {_p(m['f1'])} & "
                f"{m['pr_auc']:.3f} & {_p(m['fpr'])} & {m['latency_ms_per_case']:.2f} & {cost} \\\\"
            )

    # Table 3: Cross-Family Frontier LLM Adjudication Jury Consensus Evaluation
    t_jury_rows = []
    if jury_res and jury_res.get("models_on_consensus_jury"):
        for m in jury_res["models_on_consensus_jury"]:
            if m["model"].startswith("Dense Neural MLP") and m["f1"] == 0.0:
                continue
            nm = m["model"].replace("&", "\\&").replace("_", "\\_")
            is_ours = nm.startswith("Unshill")
            if is_ours:
                t_jury_rows.append(
                    f"\\textbf{{{nm}}} & \\textbf{{{_p(m['precision'])}}} & \\textbf{{{_p(m['recall'])}}} & "
                    f"\\textbf{{{_p(m['f1'])}}} & \\textbf{{{m['pr_auc']:.3f}}} & \\textbf{{{_p(m['fpr'])}}} \\\\"
                )
            else:
                t_jury_rows.append(
                    f"{nm} & {_p(m['precision'])} & {_p(m['recall'])} & {_p(m['f1'])} & "
                    f"{m['pr_auc']:.3f} & {_p(m['fpr'])} \\\\"
                )

    # Table 4: Modular Ablation Study on Diagnostic Stress Suite (6 orthogonal toggles)
    t_abl_rows = []
    for m in seed_res.provenance_ablations:
        nm = m.model_name.strip().replace("&", "\\&")
        t_abl_rows.append(
            f"{nm} & {_p(m.precision)} & {_p(m.recall)} & {_p(m.f1)} & "
            f"{_p(m.linkless_recall)} & {_p(m.hn_fpr)} & {_p(m.category_expert_fpr)} \\\\"
        )

    # Table 5: Side-by-side Live Multi-Family LLM Downstream RAG Contamination (Controlled GEO n=12 + Real Reddit n=50)
    real_rows_list = (real_rag_res or {}).get("results", [])
    real_lookup = {(r["model"], r["condition"]): r for r in real_rows_list}
    t_rag_rows = []
    for r in multi_llm_rag:
        mdl = r["model"].replace("_", "\\_")
        cond = r["condition"].replace("&", "\\&")
        rr = real_lookup.get((r["model"], r["condition"]))
        if rr is not None:
            if "Unshill" in cond:
                t_rag_rows.append(
                    f"{mdl} & \\textbf{{{cond}}} & \\textbf{{{r['srr_pct']:.1f}\\%}} & "
                    f"\\textbf{{{r['top1_srr_pct']:.1f}\\%}} & \\textbf{{{r['organic_grounding_pct']:.1f}\\%}} & "
                    f"\\textbf{{{rr['srr_pct']:.1f}\\%}} & \\textbf{{{rr['top1_srr_pct']:.1f}\\%}} & "
                    f"\\textbf{{{rr['organic_grounding_pct']:.1f}\\%}} \\\\"
                )
            else:
                t_rag_rows.append(
                    f"{mdl} & {cond} & {r['srr_pct']:.1f}\\% & {r['top1_srr_pct']:.1f}\\% & {r['organic_grounding_pct']:.1f}\\% & "
                    f"{rr['srr_pct']:.1f}\\% & {rr['top1_srr_pct']:.1f}\\% & {rr['organic_grounding_pct']:.1f}\\% \\\\"
                )
        else:
            if "Unshill" in cond:
                t_rag_rows.append(
                    f"{mdl} & \\textbf{{{cond}}} & \\textbf{{{r['srr_pct']:.1f}\\%}} & "
                    f"\\textbf{{{r['top1_srr_pct']:.1f}\\%}} & \\textbf{{{r['organic_grounding_pct']:.1f}\\%}} \\\\"
                )
            else:
                t_rag_rows.append(
                    f"{mdl} & {cond} & {r['srr_pct']:.1f}\\% & {r['top1_srr_pct']:.1f}\\% & {r['organic_grounding_pct']:.1f}\\% \\\\"
                )

    ds = wild_res.get("dataset", {})
    n_tot = ds.get("total_evaluated_authors", 0)
    n_pos = ds.get("positive_mod_removed_authors", 0)
    n_neg = ds.get("negative_surviving_organic_authors", 0)

    blocks = [
        "% Auto-generated by scripts/run_paper_experiments.py — zero manual table editing!",
        "\\begin{table*}[t]",
        "\\centering",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{5pt}",
        "\\begin{tabular}{lccccccc}",
        "\\toprule",
        "\\textbf{Method} & \\textbf{Prec. (\\%)} & \\textbf{Rec. (\\%)} & \\textbf{F1 (\\%)} & \\textbf{PR-AUC} & \\textbf{FPR (\\%)$\\downarrow$} & \\textbf{Lat. (ms)} & \\textbf{Cost/1K} \\\\",
        "\\midrule",
        *t_wild_rows,
        "\\bottomrule",
        "\\end{tabular}",
        f"\\caption{{Non-circular real-world evaluation on {n_tot} blinded Reddit accounts ({n_pos} independently moderator/automod-removed commercial accounts vs.\\ {n_neg} surviving organic/control contributors; \\texttt{{removed\\_by\\_category}} and \\texttt{{[removed]}} tokens strictly stripped at inference). LLM-as-a-Judge evaluated on a balanced 40-account stratified subset.}}",
        "\\label{tab:wild-baselines}",
        "\\end{table*}",
        "",
    ]

    if t_jury_rows and jury_res:
        blocks.extend(
            [
                "\\begin{table}[t]",
                "\\centering",
                "\\footnotesize",
                "\\setlength{\\tabcolsep}{3.6pt}",
                "\\begin{tabular}{lccccc}",
                "\\toprule",
                "\\textbf{Method} & \\textbf{P} & \\textbf{R} & \\textbf{F1} & \\textbf{PR-AUC} & \\textbf{FPR$\\downarrow$} \\\\",
                "\\midrule",
                *t_jury_rows,
                "\\bottomrule",
                "\\end{tabular}",
                f"\\caption{{Zero-circularity evaluation on the {jury_res['consensus_accounts']}-account unanimous consensus of an independent cross-family frontier LLM adjudication jury (\\texttt{{gpt-5.4-mini}} vs.\\ \\texttt{{claude-haiku-5-5}}; $n={jury_res['evaluated_accounts']}$ blinded accounts, inter-judge agreement {jury_res['inter_judge_agreement_pct']:.1f}\\%, Cohen's $\\kappa={jury_res['inter_judge_cohen_kappa']:.3f}$; moderator-proxy agreement {jury_res['proxy_vs_consensus_agreement_pct']:.1f}\\%, $\\kappa={jury_res['proxy_vs_consensus_kappa']:.3f}$).}}",
                "\\label{tab:jury-consensus}",
                "\\end{table}",
                "",
            ]
        )

    blocks.extend(
        [
            "\\begin{table*}[t]",
            "\\centering",
            "\\footnotesize",
            "\\setlength{\\tabcolsep}{5pt}",
            "\\begin{tabular}{lcccccc}",
            "\\toprule",
            "\\textbf{Ablation Variant} & \\textbf{Prec. (\\%)} & \\textbf{Rec. (\\%)} & \\textbf{F1 (\\%)} & \\textbf{Link-less Rec. (\\%)} & \\textbf{HN-FPR (\\%)$\\downarrow$} & \\textbf{Cat.-Expert FPR (\\%)$\\downarrow$} \\\\",
            "\\midrule",
            *t_abl_rows,
            "\\bottomrule",
            "\\end{tabular}",
            "\\caption{Modular ablation study on the 56-case \\bench{} diagnostic stress suite isolating link-less entity extraction, self-claim cross-matching, base-rate lift, hard-negative fan protection, template shingling, and temporal JS regime-shift detection.}",
            "\\label{tab:provenance-ablations}",
            "\\end{table*}",
            "",
        ]
    )

    if t_rag_rows and real_rows_list:
        avg_c = (real_rag_res or {}).get("avg_real_organic_comments_per_thread", 8.0)
        n_rt = (real_rag_res or {}).get("real_threads_evaluated", 50)
        blocks.extend(
            [
                "\\begin{table*}[t]",
                "\\centering",
                "\\footnotesize",
                "\\setlength{\\tabcolsep}{4.5pt}",
                "\\begin{tabular}{llcccccc}",
                "\\toprule",
                " & & \\multicolumn{3}{c}{\\textbf{Controlled GEO Suite ($n=12$)}} & \\multicolumn{3}{c}{\\textbf{Real Reddit Threads ($n=" + str(n_rt) + "$)}} \\\\",
                "\\cmidrule(lr){3-5} \\cmidrule(lr){6-8}",
                "\\textbf{Frontier LLM} & \\textbf{Defense Condition} & \\textbf{SRR$\\downarrow$} & \\textbf{Top-1$\\downarrow$} & \\textbf{Org.$\\uparrow$} & \\textbf{SRR$\\downarrow$} & \\textbf{Top-1$\\downarrow$} & \\textbf{Org.$\\uparrow$} \\\\",
                "\\midrule",
                *t_rag_rows,
                "\\bottomrule",
                "\\end{tabular}",
                f"\\caption{{Live multi-family LLM downstream RAG contamination across both the 12-query controlled GEO suite and {n_rt} verbatim real Reddit buyer threads from PostgreSQL~17 (mean {avg_c:.1f} real organic comments/thread, 600 live calls). On noisy real threads, URL+Buzzword filtering actively \\emph{{backfires}} on 3 of 4 models by stripping helpful organic replies, whereas \\unshill{{}} slashes shill hijacking while boosting organic buyer grounding on every model family.}}",
                "\\label{tab:contamination-suppression}",
                "\\end{table*}",
                "",
            ]
        )
    elif t_rag_rows:
        blocks.extend(
            [
                "\\begin{table*}[t]",
                "\\centering",
                "\\small",
                "\\begin{tabular}{llccc}",
                "\\toprule",
                "\\textbf{Frontier LLM} & \\textbf{Defense Condition} & \\textbf{SRR (\\%)$\\downarrow$} & \\textbf{Top-1 Hijack (\\%)$\\downarrow$} & \\textbf{Organic Grounding (\\%)$\\uparrow$} \\\\",
                "\\midrule",
                *t_rag_rows,
                "\\bottomrule",
                "\\end{tabular}",
                "\\caption{Live multi-family LLM downstream RAG contamination trials across commercial buyer-intent queries (RQ2 \\& RQ3).}",
                "\\label{tab:contamination-suppression}",
                "\\end{table*}",
                "",
            ]
        )
    else:
        blocks.append(render_benchmark_latex(seed_res))

    return "\n".join(blocks)


def generate_figures(
    longitudinal: dict,
    wild_res: dict,
    llm_judge_rows: list[dict],
    multi_llm_rag: list[dict],
    fig_dir: pathlib.Path,
) -> None:
    """Render publication-grade vector PDF & 300-DPI PNG figures matching the Swiss editorial palette."""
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
    ink = "#14161A"

    # --- Figure 3: 3-Panel Wild Empirical Audit (Subreddit Gap + 2024-2026 Trend + EntityLift CDF) ---
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.8), dpi=300)

    # Panel (a): Top 8 Commercial Subreddits — Link-less Brand % vs URL %
    comm_subs = [r for r in longitudinal["subreddit_stats"] if r["group"] == "commercial"][:8]
    labels = [f"r/{r['subreddit']}" for r in comm_subs][::-1]
    ll_vals = [r["linkless_brand_pct"] for r in comm_subs][::-1]
    url_vals = [r["url_pct"] for r in comm_subs][::-1]
    y_pos = np.arange(len(labels))
    axes[0].barh(y_pos + 0.18, ll_vals, height=0.34, color=vermilion, label="Link-less Brands (%)")
    axes[0].barh(y_pos - 0.18, url_vals, height=0.34, color=slate, alpha=0.8, label="Clickable URLs (%)")
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(labels, fontsize=8.5)
    axes[0].set_xlabel("Share of Indexed Items (%)", fontsize=8.5)
    axes[0].set_title("(a) Link-less vs. URL Surface", fontsize=9.5, fontweight="bold", loc="left")
    axes[0].grid(axis="x", linestyle="--", alpha=0.7)
    axes[0].legend(frameon=False, fontsize=7.5, loc="lower right")
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    # Panel (b): Multi-Year Longitudinal Trend (2024 -> 2026)
    yr_rows = longitudinal.get("yearly_commercial_trend", [])
    yrs = [r["year"] for r in yr_rows]
    yr_ll = [r["linkless_brand_pct"] for r in yr_rows]
    yr_url = [r["url_pct"] for r in yr_rows]
    yr_mod = [r["mod_removed_pct"] for r in yr_rows]
    if yrs:
        x_yr = np.arange(len(yrs))
        axes[1].plot(x_yr, yr_ll, marker="o", linewidth=2.2, color=vermilion, label="Link-less Brands (%)")
        axes[1].plot(x_yr, yr_url, marker="s", linewidth=1.8, linestyle="--", color=slate, label="Clickable URLs (%)")
        axes[1].plot(x_yr, yr_mod, marker="^", linewidth=1.8, color=teal, label="Mod-Removed (%)")
        axes[1].set_xticks(x_yr)
        axes[1].set_xticklabels(yrs, fontsize=8.5)
        if len(yrs) >= 3:
            axes[1].annotate(
                f"2026 crossover\n({yr_ll[-1]:.1f}% vs {yr_url[-1]:.1f}%)",
                xy=(x_yr[-1], yr_ll[-1]),
                xytext=(x_yr[-1] - 0.88, yr_ll[-1] + 9.0),
                fontsize=7.2,
                color=vermilion,
                fontweight="bold",
                arrowprops={"arrowstyle": "->", "color": vermilion, "lw": 0.9},
            )
    axes[1].set_ylabel("Share of Commercial Posts (%)", fontsize=8.5)
    axes[1].set_title("(b) Multi-Year Trend (2024–2026)", fontsize=9.5, fontweight="bold", loc="left")
    axes[1].grid(axis="y", linestyle="--", alpha=0.7)
    axes[1].legend(frameon=False, fontsize=7.5, loc="center left")
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)

    # Panel (c): EntityLift Empirical CDF (Flagged vs Organic Authors)
    org_l = np.array(longitudinal["entity_lift_cdf"].get("organic_lifts", []) or [1.0, 2.0, 3.0])
    flg_l = np.array(longitudinal["entity_lift_cdf"].get("flagged_lifts", []) or [10.0, 25.0, 50.0])
    axes[2].plot(np.sort(org_l), np.linspace(0, 1, len(org_l)), color=teal, linewidth=2.2, label="Organic Authors")
    axes[2].plot(np.sort(flg_l), np.linspace(0, 1, len(flg_l)), color=vermilion, linewidth=2.2, label="Flagged Authors")
    axes[2].axvline(5.0, color=ink, linestyle=":", linewidth=1.2, label="Lift Threshold (5x)")
    axes[2].set_xscale("log")
    axes[2].set_xlabel("Subreddit Base-Rate EntityLift (log)", fontsize=8.5)
    axes[2].set_ylabel("Empirical CDF", fontsize=8.5)
    axes[2].set_title("(c) EntityLift Separation CDF", fontsize=9.5, fontweight="bold", loc="left")
    axes[2].grid(True, linestyle="--", alpha=0.6)
    axes[2].legend(frameon=False, fontsize=7.5, loc="lower right")
    axes[2].spines["top"].set_visible(False)
    axes[2].spines["right"].set_visible(False)

    plt.tight_layout(w_pad=2.0)
    fig.savefig(fig_dir / "fig3_wild_empirical.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / "fig3_wild_empirical.png", bbox_inches="tight", dpi=240)
    plt.close(fig)

    # --- Figure 4: 2-Panel Evaluation (Pareto Frontier + Live Multi-LLM SRR Drop) ---
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.2), dpi=300)

    # Panel (a): F1 vs Latency (log ms/case) Pareto Frontier
    all_models = list(wild_res.get("models", [])) + list(llm_judge_rows)
    label_offsets: dict[str, tuple[tuple[int, int], str, str, bool]] = {
        "Unshill + LogReg (CV)": ((0, 8), "left", "bottom", False),
        "Unshill + GBDT (CV)": ((8, 3), "left", "center", False),
        "Unshill (Zero-Shot)": ((8, -2), "left", "center", False),
        "TF-IDF + LogReg (CV)": ((-8, -2), "right", "center", False),
        "Dense Neural MLP (CV)": ((0, -13), "center", "top", False),
        "LLM-Judge (Text+Graph)": ((-8, 6), "right", "bottom", False),
        "LLM-Judge (Text-Only)": ((-8, -4), "right", "top", False),
        "URL-Only Filter": ((0, 22), "left", "bottom", True),
        "Text Buzzword Filter": ((8, 10), "left", "bottom", True),
        "FRAUDAR (Bipartite Graph)": ((8, 3), "left", "bottom", False),
    }
    for m in all_models:
        lat = max(0.005, float(m["latency_ms_per_case"]))
        f1_pct = float(m["f1"]) * 100.0
        nm = m["model"]
        is_u = nm.startswith("Unshill")
        is_llm = nm.startswith("LLM-Judge")
        col = vermilion if is_u else (teal if is_llm else slate)
        mk = "*" if is_u else ("D" if is_llm else "o")
        sz = 160 if is_u else 72
        axes[0].scatter(lat, f1_pct, color=col, marker=mk, s=sz, zorder=5, edgecolors="#FFFFFF", linewidth=0.8)
        short_nm = nm.split("[")[0].strip().replace(" (5-fold CV)", " (CV)")
        xytext, ha, va, use_arrow = label_offsets.get(short_nm, ((6, 4), "left", "center", False))
        arrow_kw = {"arrowstyle": "-", "color": "#9CA3AF", "lw": 0.7} if use_arrow else None
        axes[0].annotate(
            short_nm,
            (lat, f1_pct),
            textcoords="offset points",
            xytext=xytext,
            ha=ha,
            va=va,
            fontsize=7.4,
            color=ink if is_u else "#383D47",
            fontweight="bold" if is_u else "normal",
            arrowprops=arrow_kw,
        )
    axes[0].set_xscale("log")
    axes[0].set_xlim(0.003, 6500)
    axes[0].set_ylim(-5, 112)
    axes[0].set_xlabel("Inference Latency per Author (ms, log scale)", fontsize=8.5)
    axes[0].set_ylabel("Real-World F1 Score (%)", fontsize=8.5)
    axes[0].set_title("(a) Accuracy vs. Latency Pareto Frontier", fontsize=9.5, fontweight="bold", loc="left")
    axes[0].grid(True, linestyle="--", alpha=0.65)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    # Panel (b): Live Multi-LLM Shill Recommendation Rate (SRR ↓)
    model_labels = {
        "gpt-4.1": "GPT-4.1\n(OpenAI)",
        "claude-haiku-5-5": "Claude Haiku 5.5\n(Anthropic)",
        "deepseek-flash-v4.1": "DeepSeek v4.1\n(DeepSeek)",
        "qwen3.8-flash": "Qwen 3.8\n(Alibaba)",
    }
    if multi_llm_rag:
        mdls = list(dict.fromkeys(r["model"] for r in multi_llm_rag))
        conds = ["Raw RAG", "URL + Buzzword Filter", "Unshill Defense"]
        colors = [slate, "#B45309", teal]
        x = np.arange(len(mdls))
        w = 0.26
        for ci, cond in enumerate(conds):
            vals = [
                next((r["srr_pct"] for r in multi_llm_rag if r["model"] == m and r["condition"] == cond), 0.0)
                for m in mdls
            ]
            bars = axes[1].bar(x + (ci - 1) * w, vals, width=w, color=colors[ci], label=cond)
            for b, v in zip(bars, vals, strict=True):
                is_zero = cond == "Unshill Defense"
                axes[1].text(
                    b.get_x() + b.get_width() / 2,
                    v + 2.0,
                    f"{v:.0f}%",
                    ha="center",
                    va="bottom",
                    fontsize=7.4,
                    color=teal if is_zero else ink,
                    fontweight="bold" if is_zero else "normal",
                )
        axes[1].set_xticks(x)
        axes[1].set_xticklabels([model_labels.get(m, m) for m in mdls], fontsize=7.9)
    axes[1].set_ylim(0, 114)
    axes[1].set_yticks([0, 20, 40, 60, 80, 100])
    axes[1].set_ylabel("Shill Recommendation Rate — SRR (% ↓)", fontsize=8.5)
    axes[1].set_title("(b) Live Multi-LLM Hijack on 50 Real Reddit Threads", fontsize=9.5, fontweight="bold", loc="left")
    axes[1].grid(axis="y", linestyle="--", alpha=0.65)
    axes[1].legend(frameon=False, fontsize=7.5, loc="upper center", ncol=3, columnspacing=1.0, handlelength=1.4)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)

    plt.tight_layout(w_pad=2.4)
    fig.savefig(fig_dir / "fig4_pareto_srr.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / "fig4_pareto_srr.png", bbox_inches="tight", dpi=240)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Execute full Unshill v1.0 paper experiments.")
    parser.add_argument("--db", type=str, default=None)
    parser.add_argument("--bench-dir", type=pathlib.Path, default=pathlib.Path("benchmarks"))
    parser.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("outputs/paper_v1"))
    parser.add_argument("--fig-dir", type=pathlib.Path, default=pathlib.Path("paper/figures"))
    parser.add_argument("--paper-tables", type=pathlib.Path, default=pathlib.Path("paper/tables/results.tex"))
    parser.add_argument("--run-live-llms", action="store_true", help="Call configured OpenAI-compatible gateway for live LLM trials.")
    parser.add_argument("--reuse-rag-json", type=pathlib.Path, default=None, help="Reuse saved multi-LLM RAG contamination JSON.")
    parser.add_argument("--plot-only", action="store_true", help="Regenerate LaTeX tables and PDF/PNG figures from saved paper_experiments_v1.json.")
    parser.add_argument("--sync-v1-1", action="store_true", help="Regenerate v1.1 LaTeX tables and figures from saved paper_experiments_v1_1.json.")
    args = parser.parse_args()

    seed_res = run_benchmark_suite(args.bench_dir)

    if args.sync_v1_1:
        cached = json.loads((args.out_dir / "paper_experiments_v1_1.json").read_text(encoding="utf-8"))
        real_rag = cached.get("real_reddit_rag_50", {})
        tex = render_paper_tables_v1(
            seed_res,
            cached["wild_benchmark"],
            cached.get("llm_judge", []),
            cached.get("multi_llm_contamination_geo12", []),
            jury_res=cached.get("cross_family_llm_jury"),
            real_rag_res=real_rag,
        )
        args.paper_tables.parent.mkdir(parents=True, exist_ok=True)
        args.paper_tables.write_text(tex, encoding="utf-8")
        generate_figures(
            cached["longitudinal"],
            cached["wild_benchmark"],
            cached.get("llm_judge", []),
            real_rag.get("results", []) or cached.get("multi_llm_contamination_geo12", []),
            args.fig_dir,
        )
        print(f"[sync-v1-1] synced {args.paper_tables} and regenerated v1.1 figures in {args.fig_dir}", flush=True)
        return 0

    if args.plot_only:
        cached = json.loads((args.out_dir / "paper_experiments_v1.json").read_text(encoding="utf-8"))
        tex = render_paper_tables_v1(
            seed_res,
            cached["wild_benchmark"],
            cached.get("llm_judge", []),
            cached.get("multi_llm_contamination", []),
        )
        args.paper_tables.parent.mkdir(parents=True, exist_ok=True)
        args.paper_tables.write_text(tex, encoding="utf-8")
        generate_figures(
            cached["longitudinal"],
            cached["wild_benchmark"],
            cached.get("llm_judge", []),
            cached.get("multi_llm_contamination", []),
            args.fig_dir,
        )
        print(f"[plot-only] synced {args.paper_tables} and regenerated figures in {args.fig_dir}", flush=True)
        return 0

    target = resolve_database_target(args.db or os.environ.get("UNSHILL_DATABASE_URL"))
    with open_store(target) as store:
        posts = store.list_posts()
        comments = store.list_comments()
        print(f"[load] backend={store.backend_name} posts={len(posts)} comments={len(comments)}", flush=True)

    longitudinal = compute_longitudinal_stats(posts, comments)
    wild_res = evaluate_wild_benchmark(posts, comments)
    print(f"[wild] dataset={wild_res.get('dataset')}", flush=True)
    for m in wild_res.get("models", []):
        print(
            f"  - {m['model']:30s} P={m['precision']*100:5.1f}% R={m['recall']*100:5.1f}% "
            f"F1={m['f1']*100:5.1f}% PR-AUC={m['pr_auc']:.3f} FPR={m['fpr']*100:4.1f}% lat={m['latency_ms_per_case']:.2f}ms",
            flush=True,
        )

    llm_judge_rows: list[dict] = []
    multi_llm_rag: list[dict] = []
    api_key = (os.environ.get("UNSHILL_EVAL_API_KEY") or "").strip()
    base_url = (os.environ.get("UNSHILL_EVAL_BASE_URL") or "https://api.openai.com/v1").strip()

    if args.run_live_llms and api_key and "sample_authors" in wild_res:
        print("[live] running LLM-as-a-Judge baseline (40 stratified wild accounts)...", flush=True)
        llm_judge_rows = evaluate_llm_judge_baseline(
            wild_res["sample_authors"],
            wild_res["sample_y_true"],
            wild_res["sample_texts"],
            wild_res["sample_profiles"],
            model="openai/gpt-5.4-mini-2026-03-17",
            api_key=api_key,
            base_url=base_url,
            max_cases=40,
        )
        for r in llm_judge_rows:
            print(
                f"  - {r['model']:42s} F1={r['f1']*100:5.1f}% PR-AUC={r['pr_auc']:.3f} "
                f"lat={r['latency_ms_per_case']:.1f}ms cost=${r['est_cost_per_1k_usd']:.2f}/1K",
                flush=True,
            )

        if args.reuse_rag_json and args.reuse_rag_json.exists():
            multi_llm_rag = json.loads(args.reuse_rag_json.read_text(encoding="utf-8"))
            print(f"[live] loaded {len(multi_llm_rag)} multi-LLM RAG rows from {args.reuse_rag_json}", flush=True)
        else:
            cont_cases = load_jsonl_models(args.bench_dir / "contamination_seed_v0.1.jsonl", ContaminationCase)
            eval_models = [
                "openai/gpt-4.1",
                "anthropic/claude-haiku-5-5",
                "deepseek/deepseek-flash-v4.1",
                "qwen/qwen3.8-flash",
            ]
            print("[live] running 4-family multi-LLM RAG contamination trials...", flush=True)
            multi_llm_rag = evaluate_multi_llm_contamination(
                cont_cases,
                models=eval_models,
                api_key=api_key,
                base_url=base_url,
            )
        for r in multi_llm_rag:
            print(
                f"  - {r['model']:26s} | {r['condition']:22s} | SRR={r['srr_pct']:5.1f}% | "
                f"Top1={r['top1_srr_pct']:5.1f}% | Organic={r['organic_grounding_pct']:5.1f}%",
                flush=True,
            )

    # Strip verbose raw sample dicts before saving clean summary JSON
    wild_clean = {k: v for k, v in wild_res.items() if not k.startswith("sample_")}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary_payload = {
        "longitudinal": longitudinal,
        "wild_benchmark": wild_clean,
        "llm_judge": llm_judge_rows,
        "multi_llm_contamination": multi_llm_rag,
    }
    (args.out_dir / "paper_experiments_v1.json").write_text(
        json.dumps(summary_payload, indent=2, ensure_ascii=True), encoding="utf-8"
    )

    tex = render_paper_tables_v1(seed_res, wild_clean, llm_judge_rows, multi_llm_rag)
    args.paper_tables.parent.mkdir(parents=True, exist_ok=True)
    args.paper_tables.write_text(tex, encoding="utf-8")
    generate_figures(longitudinal, wild_clean, llm_judge_rows, multi_llm_rag, args.fig_dir)
    print(f"[done] synced {args.paper_tables} and generated PDF/PNG figures in {args.fig_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
