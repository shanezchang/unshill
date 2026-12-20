"""Deterministic pre-filter for competitor churn, willingness-to-pay, and peer dissent."""

from __future__ import annotations

import re
from collections.abc import Iterable

from ..models import CommentRecord, TreeSignal

_CHURN_RE = re.compile(
    r"\b(?:switched\s+from|moved\s+from|migrated\s+from|cancelled\s+our|canceled\s+our|dumped|alternatives?\s+to|leaving\s+[a-z0-9]+|replacing\s+[a-z0-9]+)\b",
    re.IGNORECASE,
)

_WTP_RE = re.compile(
    r"(?:\$\s?\d{2,5}\s*(?:/\s*(?:mo|month|yr|year|seat)|k\b)|willing\s+to\s+pay|we\s+pay\s+\$|paying\s+\$|our\s+(?:team|company|agency)\s+of\s+\d+|enterprise\s+plan|credit\s+system|overages?)",
    re.IGNORECASE,
)

_DISSENT_RE = re.compile(
    r"\b(?:astroturf(?:ing)?|shill(?:ing)?|self[- ]promo|you(?:'re|\s+are)\s+the\s+founder|nice\s+ad|disguised\s+ad|spam\s+account|bot\s+account)\b",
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
        body = (c.body or "").strip()
        if len(body) < 35:
            continue
        post_id = c.link_id.removeprefix("t3_")
        auth_score = scores.get(c.author)
        quote = " ".join(body.split())[:240]

        if _DISSENT_RE.search(body):
            signals.append(
                TreeSignal(
                    post_id=post_id,
                    comment_id=c.id,
                    subreddit=c.subreddit,
                    author=c.author,
                    signal_type="peer_dissent",
                    evidence_quote=quote,
                    permalink=c.permalink,
                    author_authenticity_score=auth_score,
                )
            )
        if _CHURN_RE.search(body):
            signals.append(
                TreeSignal(
                    post_id=post_id,
                    comment_id=c.id,
                    subreddit=c.subreddit,
                    author=c.author,
                    signal_type="churn_intent",
                    evidence_quote=quote,
                    permalink=c.permalink,
                    author_authenticity_score=auth_score,
                )
            )
        if _WTP_RE.search(body):
            signals.append(
                TreeSignal(
                    post_id=post_id,
                    comment_id=c.id,
                    subreddit=c.subreddit,
                    author=c.author,
                    signal_type="wtp_signal",
                    evidence_quote=quote,
                    permalink=c.permalink,
                    author_authenticity_score=auth_score,
                )
            )
    return signals
