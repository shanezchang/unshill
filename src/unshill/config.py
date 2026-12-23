"""Typed YAML configuration loader for Unshill cohort scans and audits."""

from __future__ import annotations

import pathlib

import yaml
from pydantic import BaseModel, Field


class ProvenanceConfig(BaseModel):
    min_activity: int = Field(default=2, ge=1)
    flag_score_threshold: int = Field(default=75, ge=0, le=100)
    domain_share_threshold: float = Field(default=0.35, ge=0.0, le=1.0)
    min_domain_mentions: int = Field(default=3, ge=2)
    min_brand_lift: float = Field(default=5.0, ge=1.0)
    max_brand_base_rate: float = Field(default=0.12, ge=0.01, le=1.0)
    cluster_min_authors: int = Field(default=2, ge=2)
    # Modular ablation toggles (all enabled in full Unshill model)
    enable_linkless_brands: bool = True
    enable_self_claim_match: bool = True
    enable_template_shingles: bool = True
    enable_fan_hard_neg_guard: bool = True
    enable_base_rate_lift: bool = True
    enable_temporal_shift: bool = True
    enable_bipartite_graph: bool = True
    # Optional platform-native launch-prefix binding (e.g. "Show HN:"); kept False by default
    # so cross-platform provenance relies strictly on platform-agnostic natural-language claims.
    enable_platform_launch_prefix: bool = False


class ScanConfig(BaseModel):
    provider: str = "rfr-archive"
    subreddits: list[str] = Field(default_factory=list)
    sorts: list[str] = Field(default_factory=lambda: ["top", "hot", "new"])
    period: str = "month"
    posts_per_sort: int = Field(default=35, ge=1, le=200)
    comment_trees_per_subreddit: int = Field(default=16, ge=0, le=100)
    keyword_queries: list[str] = Field(default_factory=list)
    keyword_period: str = "month"
    keyword_limit: int = Field(default=25, ge=1, le=100)
    keyword_comment_trees: int = Field(default=10, ge=0, le=100)
    filter_keywords_to_cohort: bool = True
    max_workers: int = Field(default=4, ge=1, le=12)


class RadarConfig(BaseModel):
    project: str = "unshill-cohort"
    db_path: str = "data/unshill.db"
    database_url: str | None = None
    scan: ScanConfig = Field(default_factory=ScanConfig)
    watch_brands: list[str] = Field(default_factory=list)
    provenance: ProvenanceConfig = Field(default_factory=ProvenanceConfig)


def load_config(path: str | pathlib.Path) -> RadarConfig:
    raw = yaml.safe_load(pathlib.Path(path).read_text(encoding="utf-8")) or {}
    return RadarConfig.model_validate(raw)
