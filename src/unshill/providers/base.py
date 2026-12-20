"""Base provider protocol and canonical domain extraction."""

from __future__ import annotations

import re
from typing import Protocol

from ..models import CommentRecord, PostRecord

GENERIC_DOMAINS = frozenset(
    {
        "reddit.com",
        "redd.it",
        "i.redd.it",
        "v.redd.it",
        "google.com",
        "docs.google.com",
        "github.com",
        "youtube.com",
        "youtu.be",
        "linkedin.com",
        "twitter.com",
        "x.com",
        "imgur.com",
        "medium.com",
        "wikipedia.org",
        "arxiv.org",
        "openai.com",
        "anthropic.com",
        "discord.gg",
        "apple.com",
        "pages.dev",
        "vercel.app",
        "netlify.app",
        "substack.com",
        "notion.so",
    }
)

_DOMAIN_RE = re.compile(
    r"(?:https?://)?(?:www\.)?([a-z0-9][a-z0-9-]{1,61}\.(?:ai|io|com|co|app|dev|so|net|org|gg|xyz|tools))\b",
    re.IGNORECASE,
)


def extract_domains(*texts: str) -> list[str]:
    """Extract normalized, non-generic commercial domains mentioned in text."""
    found: list[str] = []
    seen: set[str] = set()
    for text in texts:
        if not text:
            continue
        for match in _DOMAIN_RE.findall(text):
            dom = match.lower().strip(".")
            if dom in GENERIC_DOMAINS or dom in seen:
                continue
            seen.add(dom)
            found.append(dom)
    return found


class ProviderError(RuntimeError):
    """Structured upstream provider error (never includes secret tokens)."""

    def __init__(self, code: str, message: str = ""):
        self.code = code
        super().__init__(f"{code}: {message}" if message else code)


class CommunityProvider(Protocol):
    name: str

    def fetch_subreddit_posts(
        self,
        subreddit: str,
        *,
        sort: str = "new",
        period: str = "week",
        limit: int = 25,
    ) -> list[PostRecord]: ...

    def fetch_post_comments(self, permalink: str) -> list[CommentRecord]: ...
