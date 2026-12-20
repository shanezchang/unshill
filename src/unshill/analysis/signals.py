"""Deterministic comment-tree signal miner for churn, WTP, peer dissent, and brand flows."""

from __future__ import annotations

import collections
import re
from collections.abc import Iterable

from ..models import ChurnEdge, CommentRecord, PostRecord, TreeSignal
from .entities import extract_brands, extract_churn_pairs
from .provenance import IGNORED_AUTHORS

_CHURN_RE = re.compile(
    r"\b(?:switched\s+from|moved\s+from|migrated\s+from|cancelled\s+(?:our|my)|canceled\s+(?:our|my)|dumped\s+\w+\s+for|alternatives?\s+to|replaced\s+\w+\s+with)\b",
    re.IGNORECASE,
)

_WTP_RE = re.compile(
    r"(?:\$\s?\d{2,5}\s*(?:/\s*(?:mo|month|yr|year|seat)|k\b)|willing\s+to\s+pay|we\s+pay\s+\$|paying\s+\$|our\s+(?:team|company|agency)\s+of\s+\d+|enterprise\s+plan|credit\s+system|overages?)",
    re.IGNORECASE,
)

_DISSENT_RE = re.compile(
    r"\b(?:astroturf(?:ing)?|shill(?:ing)?|self[- ]promo|you(?:'re|\s+are)\s+the\s+founder|nice\s+ad|disguised\s+ad|spam\s+account|bot\s+account|ai\s+slop)\b",
    re.IGNORECASE,
)


def extract_tree_signals(
    comments: Iterable[CommentRecord],
    *,
    author_scores: dict[str, int] | None = None,
) -> list[TreeSignal]:
    scores = author_scores or {}
    signals: list[TreeSignal] = []

    for c in comments:
        if c.author in IGNORED_AUTHORS:
            continue
        body = (c.body or "").strip()
        if len(body) < 35:
            continue
        post_id = c.link_id.removeprefix("t3_")
        auth_score = scores.get(c.author)
        quote = " ".join(body.split())[:240]
        brands = extract_brands(body)

        for sig_type, pattern in (
            ("peer_dissent", _DISSENT_RE),
            ("churn_intent", _CHURN_RE),
            ("wtp_signal", _WTP_RE),
        ):
            if pattern.search(body):
                signals.append(
                    TreeSignal(
                        post_id=post_id,
                        comment_id=c.id,
                        subreddit=c.subreddit,
                        author=c.author,
                        signal_type=sig_type,
                        evidence_quote=quote,
                        permalink=c.permalink,
                        mentioned_domains=list(c.domains),
                        mentioned_brands=brands,
                        author_authenticity_score=auth_score,
                    )
                )
    return signals


def extract_churn_edges(
    comments: Iterable[CommentRecord],
    *,
    posts: Iterable[PostRecord] = (),
    author_scores: dict[str, int] | None = None,
    flag_threshold: int = 75,
) -> list[ChurnEdge]:
    scores = author_scores or {}
    counts: collections.Counter[tuple[str, str]] = collections.Counter()
    verified_counts: collections.Counter[tuple[str, str]] = collections.Counter()
    quotes: dict[tuple[str, str], str] = {}
    subs: dict[tuple[str, str], set[str]] = collections.defaultdict(set)

    items: list[tuple[str, str, str]] = []
    for p in posts:
        if p.author not in IGNORED_AUTHORS:
            items.append((p.author, p.subreddit, f"{p.title}. {p.body}".strip()))
    for c in comments:
        if c.author not in IGNORED_AUTHORS:
            items.append((c.author, c.subreddit, c.body or ""))

    for author, subreddit, text in items:
        pairs = extract_churn_pairs(text)
        if not pairs:
            continue
        is_verified = scores.get(author, 100) > flag_threshold
        quote = " ".join(text.split())[:220]
        for pair in pairs:
            counts[pair] += 1
            if is_verified:
                verified_counts[pair] += 1
            subs[pair].add(subreddit)
            quotes.setdefault(pair, quote)

    edges = [
        ChurnEdge(
            from_brand=src,
            to_brand=dst,
            count=cnt,
            verified_count=verified_counts[(src, dst)],
            sample_quote=quotes[(src, dst)],
            subreddits=sorted(subs[(src, dst)]),
        )
        for (src, dst), cnt in counts.most_common(25)
    ]
    return edges
