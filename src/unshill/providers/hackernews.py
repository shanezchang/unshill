"""Official public Hacker News Algolia API provider (zero auth required, policy-compliant)."""

from __future__ import annotations

import html
import re
import time
from typing import Any, Self

import httpx

from ..models import CommentRecord, PostRecord
from .base import ProviderError, extract_domains

ALGOLIA_BASE = "https://hn.algolia.com/api/v1"


def _strip_html(raw: str) -> str:
    txt = re.sub(r"<p>", "\n", raw or "", flags=re.IGNORECASE)
    txt = re.sub(r"<[^>]+>", " ", txt)
    txt = html.unescape(txt)
    return re.sub(r"[ \t]+", " ", txt).strip()


class HackerNewsAlgoliaProvider:
    """Open, policy-compliant live provider using Hacker News's public Algolia API."""

    name = "hn-algolia"

    def __init__(
        self,
        *,
        timeout: float = 20.0,
        max_retries: int = 4,
        polite_delay: float = 0.15,
    ) -> None:
        self._timeout = timeout
        self._max_retries = max_retries
        self._polite_delay = polite_delay
        self.requests_made = 0
        self._client = httpx.Client(
            timeout=self._timeout,
            headers={"Accept": "application/json", "User-Agent": "unshill-research/4.3"},
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _get(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        if self._polite_delay > 0 and self.requests_made > 0:
            time.sleep(self._polite_delay)
        last_err: ProviderError | None = None
        for attempt in range(self._max_retries + 1):
            try:
                resp = self._client.get(f"{ALGOLIA_BASE}{path}", params=params)
                self.requests_made += 1
            except httpx.HTTPError:
                last_err = ProviderError("network_error", f"transport failed on {path}")
                if attempt < self._max_retries:
                    time.sleep(0.8 * (2**attempt))
                    continue
                raise last_err from None

            if resp.status_code == 200:
                try:
                    data = resp.json()
                except ValueError:
                    raise ProviderError("invalid_json", path) from None
                if isinstance(data, dict):
                    return data
                raise ProviderError("invalid_response", path)
            if resp.status_code in (429, 500, 502, 503, 504):
                last_err = ProviderError("rate_limited" if resp.status_code == 429 else "upstream_transient", path)
                if attempt < self._max_retries:
                    wait_s = float(resp.headers.get("Retry-After") or (0.8 * (2**attempt)))
                    time.sleep(min(wait_s, 12.0))
                    continue
                raise last_err
            raise ProviderError("provider_http_error", f"{path} returned HTTP {resp.status_code}")
        raise last_err or ProviderError("unknown_error", path)

    def fetch_subreddit_posts(
        self,
        subreddit: str = "ask_hn",
        *,
        sort: str = "new",
        period: str = "week",
        limit: int = 25,
    ) -> list[PostRecord]:
        """Fetch public HN stories filtered by tag (e.g., `ask_hn`, `show_hn`, `story`)."""
        del period  # Algolia search_by_date orders newest first cleanly
        tag = subreddit if subreddit in {"ask_hn", "show_hn", "story"} else "story"
        endpoint = "/search" if sort in {"top", "hot"} else "/search_by_date"
        payload = self._get(endpoint, {"tags": tag, "hitsPerPage": max(1, min(100, limit))})
        out: list[PostRecord] = []
        for h in payload.get("hits") or []:
            sid = str(h.get("objectID") or "").strip()
            if not sid:
                continue
            title = str(h.get("title") or "")
            body = _strip_html(str(h.get("story_text") or ""))
            url = str(h.get("url") or "")
            out.append(
                PostRecord(
                    id=f"hn_s_{sid}",
                    subreddit="hn_general",
                    author=str(h.get("author") or "[deleted]"),
                    title=title,
                    body=body,
                    score=int(h.get("points") or 0),
                    num_comments=int(h.get("num_comments") or 0),
                    created_utc=float(h.get("created_at_i") or 0.0),
                    permalink=f"/item?id={sid}",
                    url=url,
                    removed_by_category=None,
                    source_provider=self.name,
                    domains=extract_domains(title, body, url),
                )
            )
            if len(out) >= limit:
                break
        return out

    def fetch_post_comments(self, permalink: str) -> list[CommentRecord]:
        """Fetch the full nested comment tree for a Hacker News item ID or URL."""
        m = re.search(r"(?:id=|^hn_s_|^)(\d+)\b", (permalink or "").strip())
        if not m:
            raise ProviderError("invalid_item_id", f"Could not parse numeric HN item id from '{permalink}'")
        story_id = m.group(1)
        item = self._get(f"/items/{story_id}")
        out: list[CommentRecord] = []

        def _walk(children: list[dict[str, Any]], parent_id: str, depth: int) -> None:
            for ch in children or []:
                cid = str(ch.get("id") or "").strip()
                author = str(ch.get("author") or "").strip()
                body = _strip_html(str(ch.get("text") or ""))
                if cid and author and body:
                    out.append(
                        CommentRecord(
                            id=f"hn_c_{cid}",
                            link_id=f"hn_s_{story_id}",
                            parent_id=parent_id,
                            subreddit="hn_general",
                            author=author,
                            body=body,
                            score=int(ch.get("points") or 1),
                            depth=depth,
                            created_utc=float(ch.get("created_at_i") or 0.0),
                            permalink=f"/item?id={cid}",
                            removed_by_category=None,
                            source_provider=self.name,
                            domains=extract_domains(body),
                        )
                    )
                next_parent = f"hn_c_{cid}" if cid else parent_id
                _walk(ch.get("children") or [], next_parent, depth + 1)

        _walk(item.get("children") or [], f"hn_s_{story_id}", 0)
        return out

    def fetch_author_history(
        self,
        author: str,
        *,
        max_stories: int = 50,
        max_comments: int = 100,
    ) -> tuple[list[PostRecord], list[CommentRecord]]:
        """Fetch an author's public Hacker News story and comment timeline uniformly."""
        posts: list[PostRecord] = []
        comments: list[CommentRecord] = []
        st_payload = self._get(
            "/search_by_date",
            {"tags": f"story,author_{author}", "hitsPerPage": max(1, min(100, max_stories))},
        )
        for h in st_payload.get("hits") or []:
            sid = str(h.get("objectID") or "").strip()
            if not sid:
                continue
            title = str(h.get("title") or "")
            body = _strip_html(str(h.get("story_text") or ""))
            url = str(h.get("url") or "")
            posts.append(
                PostRecord(
                    id=f"hn_s_{sid}",
                    subreddit="hn_general",
                    author=author,
                    title=title,
                    body=body,
                    score=int(h.get("points") or 0),
                    num_comments=int(h.get("num_comments") or 0),
                    created_utc=float(h.get("created_at_i") or 0.0),
                    permalink=f"/item?id={sid}",
                    url=url,
                    removed_by_category=None,
                    source_provider=self.name,
                    domains=extract_domains(title, body, url),
                )
            )
        cm_payload = self._get(
            "/search_by_date",
            {"tags": f"comment,author_{author}", "hitsPerPage": max(1, min(100, max_comments))},
        )
        for h in cm_payload.get("hits") or []:
            cid = str(h.get("objectID") or "").strip()
            if not cid:
                continue
            sid = str(h.get("story_id") or "").strip()
            body = _strip_html(str(h.get("comment_text") or ""))
            comments.append(
                CommentRecord(
                    id=f"hn_c_{cid}",
                    link_id=f"hn_s_{sid}" if sid else "",
                    parent_id=f"hn_s_{sid}" if sid else "",
                    subreddit="hn_general",
                    author=author,
                    body=body,
                    score=1,
                    depth=1,
                    created_utc=float(h.get("created_at_i") or 0.0),
                    permalink=f"/item?id={cid}",
                    removed_by_category=None,
                    source_provider=self.name,
                    domains=extract_domains(body),
                )
            )
        return posts, comments
