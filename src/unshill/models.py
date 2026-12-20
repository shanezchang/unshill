"""Canonical platform-agnostic domain models for threads, graphs, and audit reports."""

from __future__ import annotations

from pydantic import BaseModel, Field


class PostRecord(BaseModel):
    id: str
    subreddit: str
    author: str
    title: str
    body: str = ""
    score: int = 0
    num_comments: int = 0
    created_utc: float = 0.0
    permalink: str = ""
    url: str = ""
    removed_by_category: str | None = None
    source_provider: str = "unknown"
    domains: list[str] = Field(default_factory=list)


class CommentRecord(BaseModel):
    id: str
    link_id: str
    parent_id: str
    subreddit: str
    author: str
    body: str = ""
    score: int = 0
    depth: int = 0
    created_utc: float = 0.0
    permalink: str = ""
    removed_by_category: str | None = None
    source_provider: str = "unknown"
    domains: list[str] = Field(default_factory=list)


class AuthorProvenance(BaseModel):
    author: str
    total_posts: int
    total_comments: int
    unique_subreddits: int
    non_promo_subreddits: int = 0
    activity_span_days: float
    promo_sub_ratio: float
    top_domain: str | None = None
    top_domain_mentions: int = 0
    top_domain_share: float = 0.0
    top_brand: str | None = None
    top_brand_mentions: int = 0
    top_brand_share: float = 0.0
    top_brand_lift: float = 0.0
    domain_hhi: float = 0.0
    claimed_entities: list[str] = Field(default_factory=list)
    undisclosed_self_promo_hits: int = 0
    template_duplication_ratio: float = 0.0
    title_duplication_ratio: float = 0.0
    broadcast_ratio: float = 0.0
    burst_24h: bool = False
    temporal_shift_js: float = 0.0
    bipartite_suspicion: float = 0.0
    mod_removed_count: int = 0
    risk_probability: float = 0.0
    authenticity_score: int = Field(ge=0, le=100)
    feature_vector: dict[str, float] = Field(default_factory=dict)
    flags: list[str] = Field(default_factory=list)


class CoordinatedCluster(BaseModel):
    entity: str
    entity_kind: str = "domain"  # "domain" | "brand"
    author_count: int
    total_mentions: int
    subreddits: list[str] = Field(default_factory=list)
    authors: list[str] = Field(default_factory=list)
    flagged_author_ratio: float = 0.0


class ChurnEdge(BaseModel):
    from_brand: str
    to_brand: str
    count: int
    verified_count: int
    sample_quote: str = ""
    subreddits: list[str] = Field(default_factory=list)


class BrandStat(BaseModel):
    brand: str
    total_mentions: int
    linkless_mentions: int
    url_mentions: int
    flagged_author_mentions: int
    unique_authors: int
    subreddits: list[str] = Field(default_factory=list)


class TreeSignal(BaseModel):
    post_id: str
    comment_id: str
    subreddit: str
    author: str
    signal_type: str  # "churn_intent" | "wtp_signal" | "peer_dissent"
    evidence_quote: str
    permalink: str = ""
    mentioned_domains: list[str] = Field(default_factory=list)
    mentioned_brands: list[str] = Field(default_factory=list)
    author_authenticity_score: int | None = None


class SubredditStat(BaseModel):
    subreddit: str
    posts: int
    comments: int
    unique_authors: int
    flagged_authors: int
    flagged_rate_pct: float
    domain_bearing_items: int
    brand_bearing_items: int = 0
    churn_signals: int
    wtp_signals: int
    peer_dissent_signals: int


class CohortAuditSummary(BaseModel):
    total_posts: int
    total_comments: int
    total_unique_authors: int
    authors_audited: int
    flagged_authors: int
    flagged_rate_pct: float
    url_bearing_comment_pct: float = 0.0
    linkless_brand_comment_pct: float = 0.0
    undisclosed_self_promo_authors: int
    single_entity_spam_authors: int
    template_dup_authors: int
    top_brands: list[BrandStat] = Field(default_factory=list)
    churn_edges: list[ChurnEdge] = Field(default_factory=list)
    coordinated_clusters: list[CoordinatedCluster] = Field(default_factory=list)
    subreddit_breakdown: list[SubredditStat] = Field(default_factory=list)
    tree_signal_counts: dict[str, int] = Field(default_factory=dict)
    top_flagged_authors: list[AuthorProvenance] = Field(default_factory=list)
    high_trust_signals: list[TreeSignal] = Field(default_factory=list)
    low_trust_signals: list[TreeSignal] = Field(default_factory=list)
