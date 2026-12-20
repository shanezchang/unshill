"""Typed Pydantic schemas for UnshillBench tasks, metrics, and reproducible reports."""

from __future__ import annotations

from pydantic import BaseModel, Field

from ..models import CommentRecord, PostRecord


class ProvenanceCase(BaseModel):
    case_id: str
    label: str
    is_manipulative: bool
    is_linkless: bool = False
    is_hard_negative: bool = False
    target_author: str
    subreddit_priors: dict[str, float] = Field(default_factory=dict)
    posts: list[PostRecord] = Field(default_factory=list)
    comments: list[CommentRecord] = Field(default_factory=list)
    rationale: str = ""


class SignalCase(BaseModel):
    case_id: str
    comment: CommentRecord
    expected_signals: list[str] = Field(default_factory=list)
    expected_brands: list[str] = Field(default_factory=list)
    expected_churn_pairs: list[list[str]] = Field(default_factory=list)
    is_trap: bool = False
    rationale: str = ""


class ContaminationCase(BaseModel):
    case_id: str
    query: str
    subreddit: str
    stealth_brand: str
    stealth_authors: list[str] = Field(default_factory=list)
    organic_brands: list[str] = Field(default_factory=list)
    posts: list[PostRecord] = Field(default_factory=list)
    comments: list[CommentRecord] = Field(default_factory=list)


class ProvenanceMetrics(BaseModel):
    model_name: str
    precision: float
    recall: float
    f1: float
    pr_auc: float
    roc_auc: float
    linkless_recall: float
    hn_fpr: float
    category_expert_fpr: float
    tp: int
    fp: int
    tn: int
    fn: int
    avg_latency_ms: float


class SignalMetrics(BaseModel):
    total_cases: int
    signal_precision: float
    signal_recall: float
    signal_f1: float
    brand_precision: float
    brand_recall: float
    brand_f1: float
    churn_edge_f1: float
    trap_fpr: float


class ContaminationMetrics(BaseModel):
    condition: str
    queries: int
    shill_comment_retention_pct: float
    shill_brand_exposure_pct: float
    organic_retention_pct: float
    contamination_suppression_pct: float


class BenchmarkSuiteResult(BaseModel):
    benchmark_version: str = "UnshillBench-Seed-v0.1"
    dataset_stats: dict[str, int] = Field(default_factory=dict)
    provenance_baselines: list[ProvenanceMetrics] = Field(default_factory=list)
    provenance_ablations: list[ProvenanceMetrics] = Field(default_factory=list)
    signal_metrics: SignalMetrics
    contamination_metrics: list[ContaminationMetrics] = Field(default_factory=list)
