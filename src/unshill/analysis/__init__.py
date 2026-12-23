"""Deterministic provenance scoring, graph peeling, temporal shift, diagnostics, and audits."""

from .cohort import run_cohort_audit
from .diagnostic import DiagnosticFinding, DiagnosticResult, diagnose_records, diagnose_text
from .entities import BRAND_ALIASES, extract_brands, extract_churn_pairs
from .graph_scorer import (
    compute_js_divergence,
    compute_log_odds_trust,
    compute_temporal_regime_shift,
    feature_dict_to_vector,
    fit_bipartite_reference,
    fraudar_bipartite_peeling,
    score_inductive_bipartite_author,
)
from .provenance import (
    ProvenanceReference,
    compute_author_provenance,
    detect_coordinated_clusters,
    fit_provenance_reference,
    should_quarantine_comment,
)
from .signals import extract_churn_edges, extract_tree_signals

__all__ = [
    "BRAND_ALIASES",
    "DiagnosticFinding",
    "DiagnosticResult",
    "ProvenanceReference",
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
    "fit_bipartite_reference",
    "fit_provenance_reference",
    "fraudar_bipartite_peeling",
    "run_cohort_audit",
    "score_inductive_bipartite_author",
    "should_quarantine_comment",
]
