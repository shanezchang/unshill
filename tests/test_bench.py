"""Tests for UnshillBench metrics, seed dataset integrity, baselines, and ablation deltas."""

from __future__ import annotations

import pathlib

from unshill.analysis import compute_js_divergence, fraudar_bipartite_peeling
from unshill.bench import (
    compute_cohen_kappa,
    compute_pr_auc,
    compute_roc_auc,
    render_benchmark_latex,
    render_benchmark_markdown,
    run_benchmark_suite,
)


def test_graph_primitives_js_divergence_and_fraudar_peeling() -> None:
    assert compute_js_divergence({"nba": 3}, {"saas": 1}) == 1.0
    assert compute_js_divergence({"saas": 2, "sales": 2}, {"saas": 2, "sales": 2}) == 0.0

    # Two shills densely pushing one niche entity vs three organic users spread across hubs
    weights = {
        "shill_1": {"niche_tool": 4.0},
        "shill_2": {"niche_tool": 4.0},
        "org_1": {"hub_a": 0.4, "hub_b": 0.3},
        "org_2": {"hub_b": 0.4},
        "org_3": {"hub_a": 0.3},
    }
    best_u, best_e, scores = fraudar_bipartite_peeling(weights)
    assert {"shill_1", "shill_2"}.issubset(best_u)
    assert "niche_tool" in best_e
    assert scores["shill_1"] > scores["org_1"]


def test_ranking_and_agreement_metrics() -> None:
    assert compute_roc_auc([True, True, False, False], [0.9, 0.8, 0.2, 0.1]) == 1.0
    assert compute_pr_auc([True, True, False, False], [0.9, 0.8, 0.2, 0.1]) == 1.0
    assert compute_cohen_kappa(["a", "a", "b", "b"], ["a", "a", "b", "b"]) == 1.0
    kappa_partial = compute_cohen_kappa(["a", "a", "b", "b", "a"], ["a", "b", "b", "b", "a"])
    assert 0.5 <= kappa_partial < 1.0


def test_unshillbench_seed_baselines_and_ablations() -> None:
    root = pathlib.Path(__file__).resolve().parents[1]
    bench_dir = root / "benchmarks"
    res = run_benchmark_suite(bench_dir)

    assert res.dataset_stats["provenance_cases"] == 56
    assert res.dataset_stats["signal_cases"] == 24
    assert res.dataset_stats["contamination_queries"] == 12

    by_baseline = {m.model_name: m for m in res.provenance_baselines}
    full = by_baseline["Unshill (Full)"]
    url_only = by_baseline["URL-Only Filter"]
    promo_only = by_baseline["Promo-Subreddit Only"]
    single_post = by_baseline["Single-Comment Heuristic"]

    # Unshill dominates every baseline on F1, Link-less Recall, and Hard-Negative FPR.
    assert full.f1 >= 0.95
    assert full.linkless_recall >= 0.90
    assert full.hn_fpr <= 0.05
    assert url_only.linkless_recall == 0.0
    assert promo_only.hn_fpr >= 0.40
    assert full.f1 > single_post.f1

    # Verify EVERY ablation produces a real, measurable degradation.
    by_ablation = {m.model_name.strip(): m for m in res.provenance_ablations}
    assert by_ablation["w/o Link-less Brands"].linkless_recall < full.linkless_recall
    assert by_ablation["w/o Self-Claim Match"].recall < full.recall
    assert by_ablation["w/o Base-Rate Lift"].category_expert_fpr > full.category_expert_fpr
    assert by_ablation["w/o Fan Hard-Neg Guard"].hn_fpr > full.hn_fpr
    assert by_ablation["w/o Template Shingles"].recall < full.recall
    assert by_ablation["w/o Temporal Shift (JS)"].recall < full.recall

    # SignalBench & Trap Guard
    assert res.signal_metrics.signal_f1 >= 0.90
    assert res.signal_metrics.brand_f1 >= 0.90
    assert res.signal_metrics.churn_edge_f1 >= 0.90
    assert res.signal_metrics.trap_fpr == 0.0

    # Contamination suppression outperforms Raw RAG and URL+Buzzword filter
    by_cond = {c.condition: c for c in res.contamination_metrics}
    assert by_cond["Unshill Provenance Defense"].contamination_suppression_pct >= 90.0
    assert (
        by_cond["Unshill Provenance Defense"].contamination_suppression_pct
        > by_cond["URL + Buzzword Filter"].contamination_suppression_pct
    )

    # Paper table renderers produce clean Markdown and LaTeX booktabs
    md = render_benchmark_markdown(res)
    tex = render_benchmark_latex(res)
    assert "## Table 1:" in md
    assert "\\begin{table*}[t]" in tex
    assert "\\toprule" in tex
