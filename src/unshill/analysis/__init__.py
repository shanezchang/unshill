"""Deterministic provenance scoring, link-less brand extraction, diagnostics, and cohort audits."""

from .cohort import run_cohort_audit
from .diagnostic import DiagnosticFinding, DiagnosticResult, diagnose_records, diagnose_text
from .entities import BRAND_ALIASES, extract_brands, extract_churn_pairs
from .provenance import compute_author_provenance, detect_coordinated_clusters
from .signals import extract_churn_edges, extract_tree_signals

__all__ = [
    "BRAND_ALIASES",
    "DiagnosticFinding",
    "DiagnosticResult",
    "compute_author_provenance",
    "detect_coordinated_clusters",
    "diagnose_records",
    "diagnose_text",
    "extract_brands",
    "extract_churn_edges",
    "extract_churn_pairs",
    "extract_tree_signals",
    "run_cohort_audit",
]
