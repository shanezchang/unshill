"""Cross-subreddit cohort aggregator combining provenance, clusters, and tree signals."""

from __future__ import annotations

import collections

from ..config import ProvenanceConfig
from ..models import (
    CohortAuditSummary,
    CommentRecord,
    PostRecord,
    SubredditStat,
)
from .provenance import IGNORED_AUTHORS, compute_author_provenance, detect_coordinated_clusters
from .signals import extract_tree_signals


def run_cohort_audit(
    posts: list[PostRecord],
    comments: list[CommentRecord],
    *,
    config: ProvenanceConfig | None = None,
) -> CohortAuditSummary:
    cfg = config or ProvenanceConfig()
    provenance = compute_author_provenance(posts, comments, config=cfg)
    score_map = {a.author: a.authenticity_score for a in provenance}
    flagged = [a for a in provenance if a.authenticity_score <= cfg.flag_score_threshold]
    flagged_set = {a.author for a in flagged}

    clusters = detect_coordinated_clusters(posts, comments, provenance, config=cfg)
    signals = extract_tree_signals(comments, author_scores=score_map)

    all_authors = {
        x.author
        for x in [*posts, *comments]
        if x.author not in IGNORED_AUTHORS
    }

    # Subreddit-level breakdown
    sub_posts: dict[str, list[PostRecord]] = collections.defaultdict(list)
    sub_comments: dict[str, list[CommentRecord]] = collections.defaultdict(list)
    sub_signals: dict[str, list] = collections.defaultdict(list)
    for p in posts:
        sub_posts[p.subreddit].append(p)
    for c in comments:
        sub_comments[c.subreddit].append(c)
    for s in signals:
        sub_signals[s.subreddit].append(s)

    breakdown: list[SubredditStat] = []
    for sub in sorted(set(sub_posts) | set(sub_comments), key=str.lower):
        sp = sub_posts[sub]
        sc = sub_comments[sub]
        s_authors = {x.author for x in [*sp, *sc] if x.author not in IGNORED_AUTHORS}
        s_flagged = s_authors & flagged_set
        dom_items = sum(1 for x in [*sp, *sc] if x.domains)
        ss = sub_signals[sub]
        breakdown.append(
            SubredditStat(
                subreddit=sub,
                posts=len(sp),
                comments=len(sc),
                unique_authors=len(s_authors),
                flagged_authors=len(s_flagged),
                flagged_rate_pct=round(100.0 * len(s_flagged) / max(1, len(s_authors)), 1),
                domain_bearing_items=dom_items,
                churn_signals=sum(1 for x in ss if x.signal_type == "churn_intent"),
                wtp_signals=sum(1 for x in ss if x.signal_type == "wtp_signal"),
                peer_dissent_signals=sum(1 for x in ss if x.signal_type == "peer_dissent"),
            )
        )
    breakdown.sort(key=lambda x: -(x.posts + x.comments))

    high_trust = [
        s
        for s in signals
        if (s.author_authenticity_score is None or s.author_authenticity_score > cfg.flag_score_threshold)
    ]
    low_trust = [
        s
        for s in signals
        if (s.author_authenticity_score is not None and s.author_authenticity_score <= cfg.flag_score_threshold)
    ]

    return CohortAuditSummary(
        total_posts=len(posts),
        total_comments=len(comments),
        total_unique_authors=len(all_authors),
        authors_audited=len(provenance),
        flagged_authors=len(flagged),
        flagged_rate_pct=round(100.0 * len(flagged) / max(1, len(provenance)), 1),
        undisclosed_self_promo_authors=sum(1 for a in provenance if a.undisclosed_self_promo_hits > 0),
        single_domain_spam_authors=sum(
            1 for a in provenance if any(f.startswith("single_domain_concentration:") for f in a.flags)
        ),
        template_dup_authors=sum(
            1 for a in provenance if any(f.startswith("cross_thread_template_dup:") for f in a.flags)
        ),
        coordinated_clusters=clusters[:20],
        subreddit_breakdown=breakdown,
        tree_signal_counts={
            "total": len(signals),
            "churn_intent": sum(1 for s in signals if s.signal_type == "churn_intent"),
            "wtp_signal": sum(1 for s in signals if s.signal_type == "wtp_signal"),
            "peer_dissent": sum(1 for s in signals if s.signal_type == "peer_dissent"),
        },
        top_flagged_authors=flagged[:15],
        high_trust_signals=high_trust[:20],
        low_trust_signals=low_trust[:15],
    )
