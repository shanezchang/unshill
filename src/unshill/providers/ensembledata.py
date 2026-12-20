"""Live Reddit provider backed by EnsembleData (retryable, redacted, cursor-paginated)."""

from __future__ import annotations

import os
import time
from typing import Any, Self

import httpx

from ..models import CommentRecord, PostRecord
from .base import ProviderError, extract_domains

DEFAULT_BASE_URL = "https://ensembledata.com/apis"


def _flatten_comment_listing(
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
                source_provider="ensembledata",
                domains=extract_domains(body),
            )
        )
        replies = d.get("replies")
        if isinstance(replies, dict):
            children = (replies.get("data") or {}).get("children") or []
            if isinstance(children, list):
                out.extend(
                    _flatten_comment_listing(
                        children,
                        link_id=link_id,
                        subreddit=subreddit,
                        depth=depth + 1,
                    )
                )
    return out


class EnsembleDataProvider:
    """Real-time Reddit adapter using EnsembleData's Reddit endpoints.

    Reads credentials strictly from `ENSEMBLEDATA_API_TOKEN` unless explicitly passed.
    Never logs query URLs containing the API token.
    """

    name = "reddit-api"

    def __init__(
        self,
        *,
        token: str | None = None,
        base_url: str | None = None,
        timeout: float = 40.0,
        max_retries: int = 2,
    ):
        self._token = (
            token
            if token is not None
            else (
                os.environ.get("REDDIT_API_TOKEN", "")
                or os.environ.get("ENSEMBLEDATA_API_TOKEN", "")
            )
        ).strip()
        self._base_url = (
            base_url
            if base_url is not None
            else (
                os.environ.get("REDDIT_API_BASE_URL", "")
                or os.environ.get("ENSEMBLEDATA_API_BASE_URL", DEFAULT_BASE_URL)
            )
        ).rstrip("/")
        self._timeout = timeout
        self._max_retries = max_retries
        self.requests_made = 0
        self._client = httpx.Client(
            timeout=self._timeout,
            follow_redirects=False,
            headers={"Accept": "application/json", "User-Agent": "unshill/0.2"},
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    @property
    def configured(self) -> bool:
        return bool(self._token)

    def _get(self, path: str, params: dict[str, Any]) -> dict[str, Any]:
        if not self.configured:
            raise ProviderError("provider_disabled", "REDDIT_API_TOKEN is not set")
        query = {**params, "token": self._token}
        last_err: ProviderError | None = None

        for attempt in range(self._max_retries + 1):
            try:
                resp = self._client.get(f"{self._base_url}{path}", params=query)
                self.requests_made += 1
            except httpx.HTTPError:
                last_err = ProviderError("network_error", f"transport failed on {path}")
                if attempt < self._max_retries:
                    time.sleep(1.0 * (attempt + 1))
                    continue
                raise last_err from None

            code = resp.status_code
            if code == 429:
                last_err = ProviderError("rate_limited", path)
                if attempt < self._max_retries:
                    time.sleep(2.0 * (attempt + 1))
                    continue
                raise last_err
            if code in (493, 495):
                raise ProviderError("quota_exhausted", path)
            if code in (491, 492):
                raise ProviderError("provider_disabled", path)
            if code in (500, 502, 503, 504):
                last_err = ProviderError("upstream_transient", f"{path} returned HTTP {code}")
                if attempt < self._max_retries:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                raise last_err
            if code >= 400:
                raise ProviderError("provider_http_error", f"{path} returned HTTP {code}")

            try:
                payload = resp.json()
            except ValueError:
                raise ProviderError("invalid_json", path) from None
            if not isinstance(payload, dict) or "data" not in payload:
                raise ProviderError("invalid_response", path)
            return payload

        raise last_err or ProviderError("unknown_error", path)

    def _parse_posts(self, raw_posts: list[Any], fallback_sub: str = "") -> list[PostRecord]:
        out: list[PostRecord] = []
        for item in raw_posts:
            d = item.get("data") if isinstance(item, dict) and "data" in item else item
            if not isinstance(d, dict) or not d.get("id"):
                continue
            title = str(d.get("title") or "")
            body = str(d.get("selftext") or "")
            url = str(d.get("url") or "")
            out.append(
                PostRecord(
                    id=str(d["id"]),
                    subreddit=str(d.get("subreddit") or fallback_sub),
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

    def fetch_subreddit_posts(
        self,
        subreddit: str,
        *,
        sort: str = "new",
        period: str = "week",
        limit: int = 25,
    ) -> list[PostRecord]:
        results: list[PostRecord] = []
        seen_ids: set[str] = set()
        cursor = ""
        while len(results) < limit:
            payload = self._get(
                "/reddit/subreddit/posts",
                {"name": subreddit, "sort": sort, "period": period, "cursor": cursor},
            )
            data = payload.get("data") or {}
            raw_posts = data.get("posts") if isinstance(data, dict) else []
            if not raw_posts:
                break
            parsed = self._parse_posts(raw_posts, fallback_sub=subreddit)
            added = 0
            for post in parsed:
                if post.id in seen_ids:
                    continue
                seen_ids.add(post.id)
                results.append(post)
                added += 1
                if len(results) >= limit:
                    break
            next_cursor = data.get("nextCursor") if isinstance(data, dict) else None
            if not next_cursor or added == 0:
                break
            cursor = str(next_cursor)
        return results

    def search_posts(
        self,
        keyword: str,
        *,
        sort: str = "relevance",
        period: str = "month",
        limit: int = 25,
    ) -> list[PostRecord]:
        results: list[PostRecord] = []
        seen_ids: set[str] = set()
        cursor = ""
        while len(results) < limit:
            payload = self._get(
                "/reddit/keyword/search",
                {"name": keyword, "sort": sort, "period": period, "cursor": cursor},
            )
            data = payload.get("data") or {}
            raw_posts = data.get("posts") if isinstance(data, dict) else []
            if not raw_posts:
                break
            parsed = self._parse_posts(raw_posts)
            added = 0
            for post in parsed:
                if post.id in seen_ids:
                    continue
                seen_ids.add(post.id)
                results.append(post)
                added += 1
                if len(results) >= limit:
                    break
            next_cursor = data.get("nextCursor") if isinstance(data, dict) else None
            if not next_cursor or added == 0:
                break
            cursor = str(next_cursor)
        return results

    def fetch_user_posts(
        self,
        username: str,
        *,
        sort: str = "new",
        period: str = "all",
        limit: int = 25,
    ) -> list[PostRecord]:
        """Fetch an author's cross-Reddit submission history uniformly across all subreddits."""
        results: list[PostRecord] = []
        seen_ids: set[str] = set()
        cursor = ""
        while len(results) < limit:
            payload = self._get(
                "/reddit/user/posts",
                {"name": username, "sort": sort, "period": period, "cursor": cursor},
            )
            data = payload.get("data") or {}
            raw_posts = data.get("posts") if isinstance(data, dict) else []
            if not raw_posts:
                break
            parsed = self._parse_posts(raw_posts)
            added = 0
            for post in parsed:
                if post.id in seen_ids:
                    continue
                seen_ids.add(post.id)
                results.append(post.model_copy(update={"source_provider": "user-timeline"}))
                added += 1
                if len(results) >= limit:
                    break
            next_cursor = data.get("nextCursor") if isinstance(data, dict) else None
            if not next_cursor or added == 0:
                break
            cursor = str(next_cursor)
        return results

    def fetch_post_comments(self, permalink: str) -> list[CommentRecord]:
        payload = self._get("/reddit/post/comments", {"permalink": permalink, "cursor": ""})
        data = payload.get("data") or {}
        comments = data.get("comments") if isinstance(data, dict) else []
        info = data.get("info") if isinstance(data, dict) else {}
        post_id = str((info or {}).get("id") or "")
        subreddit = str((info or {}).get("subreddit") or "")
        link_id = f"t3_{post_id}" if post_id else ""
        if not isinstance(comments, list):
            return []
        return _flatten_comment_listing(comments, link_id=link_id, subreddit=subreddit, depth=0)
