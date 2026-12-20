"""Deterministic provenance scoring, graph peeling, temporal shift, diagnostics, and audits."""

from .cohort import run_cohort_audit
from .diagnostic import DiagnosticFinding, DiagnosticResult, diagnose_records, diagnose_text
from .entities import BRAND_ALIASES, extract_brands, extract_churn_pairs
from .graph_scorer import (
    compute_js_divergence,
    compute_log_odds_trust,
    compute_temporal_regime_shift,
    feature_dict_to_vector,
    fraudar_bipartite_peeling,
)
from .provenance import compute_author_provenance, detect_coordinated_clusters
from .signals import extract_churn_edges, extract_tree_signals

__all__ = [
    "BRAND_ALIASES",
    "DiagnosticFinding",
    "DiagnosticResult",
    "compute_author_provenance",
    "compute_js_divergence",
    "compute_log_odds_trust",
    "compute_temporal_regime_shift",
    "detect_coordinated_clusters",
    "diagnose_records",
    "diagnose_text",
    "extract_brands",
    "extract_churn_edges",
    "extract_churn_pairs",
    "extract_tree_signals",
    "feature_dict_to_vector",
    "fraudar_bipartite_peeling",
    "run_cohort_audit",
]
