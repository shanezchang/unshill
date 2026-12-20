"""Deterministic comment-tree signal miner for churn, WTP, and peer dissent."""

from __future__ import annotations

import re
from collections.abc import Iterable

from ..models import CommentRecord, TreeSignal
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
                        author_authenticity_score=auth_score,
                    )
                )
    return signals
