"""UnshillBench: reproducible provenance, signal, and RAG contamination benchmark suite."""

from .baselines import get_ablation_scorers, get_baseline_scorers
from .builder import (
    export_candidates_jsonl,
    mine_real_annotation_candidates,
    write_seed_benchmark_files,
)
from .contamination import evaluate_contamination_suite, run_live_llm_contamination_eval
from .evaluator import (
    compute_cohen_kappa,
    compute_pr_auc,
    compute_roc_auc,
    render_benchmark_latex,
    render_benchmark_markdown,
    run_benchmark_suite,
)
from .schema import (
    BenchmarkSuiteResult,
    ContaminationCase,
    ContaminationMetrics,
    ProvenanceCase,
    ProvenanceMetrics,
    SignalCase,
    SignalMetrics,
)

__all__ = [
    "BenchmarkSuiteResult",
    "ContaminationCase",
    "ContaminationMetrics",
    "ProvenanceCase",
    "ProvenanceMetrics",
    "SignalCase",
    "SignalMetrics",
    "compute_cohen_kappa",
    "compute_pr_auc",
    "compute_roc_auc",
    "evaluate_contamination_suite",
    "export_candidates_jsonl",
    "get_ablation_scorers",
    "get_baseline_scorers",
    "mine_real_annotation_candidates",
    "render_benchmark_latex",
    "render_benchmark_markdown",
    "run_benchmark_suite",
    "run_live_llm_contamination_eval",
    "write_seed_benchmark_files",
]
