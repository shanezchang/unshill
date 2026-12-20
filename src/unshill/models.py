"""Canonical platform-agnostic schemas for threads, comment trees, and provenance audits."""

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
    activity_span_days: float
    promo_sub_ratio: float
    top_domain: str | None = None
    top_domain_mentions: int = 0
    top_domain_share: float = 0.0
    domain_hhi: float = 0.0
    claimed_domains: list[str] = Field(default_factory=list)
    undisclosed_self_promo_hits: int = 0
    template_duplication_ratio: float = 0.0
    mod_removed_count: int = 0
    authenticity_score: int = Field(ge=0, le=100)
    flags: list[str] = Field(default_factory=list)


class TreeSignal(BaseModel):
    post_id: str
    comment_id: str
    subreddit: str
    author: str
    signal_type: str  # "churn_intent" | "wtp_signal" | "peer_dissent"
    evidence_quote: str
    permalink: str = ""
    author_authenticity_score: int | None = None
