"""Compliant official Reddit Data API OAuth2 adapter (requires user-supplied approved credentials).

Operates strictly against `https://oauth.reddit.com` using credentials granted by Reddit under
its Data API Terms / Responsible Builder Policy (`REDDIT_CLIENT_ID`, `REDDIT_CLIENT_SECRET`,
`REDDIT_USER_AGENT`). Contains zero scraping or unofficial third-party endpoints.
"""

from __future__ import annotations

import os
import time
from typing import Any, Self

import httpx

from ..models import CommentRecord, PostRecord
from .base import ProviderError, extract_domains

TOKEN_URL = "https://www.reddit.com/api/v1/access_token"
OAUTH_BASE = "https://oauth.reddit.com"


def _flatten_oauth_comments(
    nodes: list[dict[str, Any]],
    *,
    link_id: str,
    subreddit: str,
    depth: int = 0,
) -> list[CommentRecord]:
    out: list[CommentRecord] = []
    for item in nodes:
        if not isinstance(item, dict) or item.get("kind") != "t1":
            continue
        d = item.get("data") or {}
        cid = str(d.get("id") or "")
        if not cid:
            continue
        body = str(d.get("body") or "")
        out.append(
            CommentRecord(
                id=cid,
                link_id=str(d.get("link_id") or link_id),
                parent_id=str(d.get("parent_id") or link_id),
                subreddit=str(d.get("subreddit") or subreddit),
                author=str(d.get("author") or "[deleted]"),
                body=body,
                score=int(d.get("score") or 0),
                depth=depth,
                created_utc=float(d.get("created_utc") or 0.0),
                permalink=str(d.get("permalink") or ""),
                removed_by_category=d.get("removed_by_category"),
                source_provider="reddit-oauth",
                domains=extract_domains(body),
            )
        )
        replies = d.get("replies")
        if isinstance(replies, dict):
            children = (replies.get("data") or {}).get("children") or []
            if isinstance(children, list):
                out.extend(
                    _flatten_oauth_comments(
                        children,
                        link_id=link_id,
                        subreddit=subreddit,
                        depth=depth + 1,
                    )
                )
    return out


class OfficialRedditOAuthProvider:
    """Official Reddit OAuth2 read-only client for authorized Data API / institutional licensees."""

    name = "reddit-oauth"

    def __init__(
        self,
        *,
        client_id: str | None = None,
        client_secret: str | None = None,
        user_agent: str | None = None,
        timeout: float = 30.0,
        polite_delay: float = 0.65,
    ) -> None:
        self._client_id = (client_id if client_id is not None else os.environ.get("REDDIT_CLIENT_ID", "")).strip()
        self._client_secret = (
            client_secret if client_secret is not None else os.environ.get("REDDIT_CLIENT_SECRET", "")
        ).strip()
        self._user_agent = (
            user_agent
            if user_agent is not None
            else os.environ.get("REDDIT_USER_AGENT", "unshill-academic-research/4.3")
        ).strip()
        self._polite_delay = polite_delay
        self._access_token: str | None = None
        self.requests_made = 0
        self._client = httpx.Client(
            timeout=timeout,
            follow_redirects=False,
            headers={"Accept": "application/json", "User-Agent": self._user_agent},
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    @property
    def configured(self) -> bool:
        return bool(self._client_id and self._client_secret)

    def _ensure_token(self) -> str:
        if not self.configured:
            raise ProviderError(
                "provider_disabled",
                "Official Reddit OAuth credentials (REDDIT_CLIENT_ID and REDDIT_CLIENT_SECRET) are not configured. "
                "Use `hn-algolia` for open public live data or `rfr-archive` for Reddit for Researchers BigQuery exports.",
            )
        if self._access_token:
            return self._access_token
        try:
            resp = self._client.post(
                TOKEN_URL,
                auth=(self._client_id, self._client_secret),
                data={"grant_type": "client_credentials"},
                headers={"User-Agent": self._user_agent},
            )
            self.requests_made += 1
        except httpx.HTTPError:
            raise ProviderError("network_error", "OAuth token request failed") from None
        if resp.status_code != 200:
            raise ProviderError("oauth_error", f"OAuth token endpoint returned HTTP {resp.status_code}")
        tok = str((resp.json() or {}).get("access_token") or "").strip()
        if not tok:
            raise ProviderError("oauth_error", "Missing access_token in OAuth response")
        self._access_token = tok
        return tok

    def _get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        tok = self._ensure_token()
        if self._polite_delay > 0 and self.requests_made > 1:
            time.sleep(self._polite_delay)
        try:
            resp = self._client.get(
                f"{OAUTH_BASE}{path}",
                params=params,
                headers={"Authorization": f"bearer {tok}", "User-Agent": self._user_agent},
            )
            self.requests_made += 1
        except httpx.HTTPError:
            raise ProviderError("network_error", f"OAuth GET failed on {path}") from None
        if resp.status_code == 429:
            raise ProviderError("rate_limited", path)
        if resp.status_code >= 400:
            raise ProviderError("provider_http_error", f"{path} returned HTTP {resp.status_code}")
        return resp.json()

    def fetch_subreddit_posts(
        self,
        subreddit: str,
        *,
        sort: str = "new",
        period: str = "week",
        limit: int = 25,
    ) -> list[PostRecord]:
        payload = self._get(
            f"/r/{subreddit}/{sort}",
            {"t": period, "limit": max(1, min(100, limit)), "raw_json": 1},
        )
        children = ((payload or {}).get("data") or {}).get("children") or []
        out: list[PostRecord] = []
        for item in children:
            d = (item or {}).get("data") or {}
            pid = str(d.get("id") or "")
            if not pid:
                continue
            title = str(d.get("title") or "")
            body = str(d.get("selftext") or "")
            url = str(d.get("url") or "")
            out.append(
                PostRecord(
                    id=pid,
                    subreddit=str(d.get("subreddit") or subreddit),
                    author=str(d.get("author") or "[deleted]"),
                    title=title,
                    body=body,
                    score=int(d.get("score") or 0),
                    num_comments=int(d.get("num_comments") or 0),
                    created_utc=float(d.get("created_utc") or 0.0),
                    permalink=str(d.get("permalink") or ""),
                    url=url,
                    removed_by_category=d.get("removed_by_category"),
                    source_provider=self.name,
                    domains=extract_domains(title, body, url),
                )
            )
        return out

    def fetch_post_comments(self, permalink: str) -> list[CommentRecord]:
        clean = permalink.rstrip("/")
        if not clean.startswith("/"):
            clean = "/" + clean
        payload = self._get(clean, {"raw_json": 1, "limit": 200})
        if not isinstance(payload, list) or len(payload) < 2:
            return []
        post_children = ((payload[0] or {}).get("data") or {}).get("children") or []
        post_data = ((post_children[0] or {}).get("data") or {}) if post_children else {}
        post_id = str(post_data.get("id") or "")
        subreddit = str(post_data.get("subreddit") or "")
        comm_children = ((payload[1] or {}).get("data") or {}).get("children") or []
        return _flatten_oauth_comments(
            comm_children,
            link_id=f"t3_{post_id}" if post_id else "",
            subreddit=subreddit,
            depth=0,
        )
