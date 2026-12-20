"""Offline streaming reader for Arctic Shift JSONL and .zst monthly Reddit archives."""

from __future__ import annotations

import io
import json
import pathlib
from collections.abc import Iterator

from ..models import CommentRecord, PostRecord
from .base import ProviderError, extract_domains


def _iter_lines(path: pathlib.Path) -> Iterator[str]:
    if path.suffix.lower() == ".zst":
        try:
            import zstandard as zstd  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ProviderError(
                "missing_dependency",
                "Install optional extra `uv sync --extra archive` to read .zst files",
            ) from exc
        with path.open("rb") as fh:
            dctx = zstd.ZstdDecompressor(max_window_size=2**31)
            with dctx.stream_reader(fh) as reader:
                text_stream = io.TextIOWrapper(reader, encoding="utf-8", errors="replace")
                yield from text_stream
    else:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            yield from fh


class ArcticShiftArchiveProvider:
    """Reproducible offline archive reader for UnshillBench research pipelines."""

    name = "arctic_shift_archive"

    def stream_posts(
        self,
        archive_path: str | pathlib.Path,
        *,
        subreddits: set[str] | None = None,
        limit: int | None = None,
    ) -> Iterator[PostRecord]:
        allow = {s.lower() for s in subreddits} if subreddits else None
        emitted = 0
        for line in _iter_lines(pathlib.Path(archive_path)):
            if not line.strip():
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            sub = str(d.get("subreddit") or "")
            if allow is not None and sub.lower() not in allow:
                continue
            pid = str(d.get("id") or "")
            if not pid:
                continue
            title = str(d.get("title") or "")
            body = str(d.get("selftext") or "")
            url = str(d.get("url") or "")
            yield PostRecord(
                id=pid,
                subreddit=sub,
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
            emitted += 1
            if limit is not None and emitted >= limit:
                break

    def stream_comments(
        self,
        archive_path: str | pathlib.Path,
        *,
        subreddits: set[str] | None = None,
        authors: set[str] | None = None,
        limit: int | None = None,
    ) -> Iterator[CommentRecord]:
        allow_subs = {s.lower() for s in subreddits} if subreddits else None
        allow_authors = {a.lower() for a in authors} if authors else None
        emitted = 0
        for line in _iter_lines(pathlib.Path(archive_path)):
            if not line.strip():
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            sub = str(d.get("subreddit") or "")
            author = str(d.get("author") or "[deleted]")
            if allow_subs is not None and sub.lower() not in allow_subs:
                continue
            if allow_authors is not None and author.lower() not in allow_authors:
                continue
            cid = str(d.get("id") or "")
            if not cid:
                continue
            body = str(d.get("body") or "")
            yield CommentRecord(
                id=cid,
                link_id=str(d.get("link_id") or ""),
                parent_id=str(d.get("parent_id") or ""),
                subreddit=sub,
                author=author,
                body=body,
                score=int(d.get("score") or 0),
                depth=0,
                created_utc=float(d.get("created_utc") or 0.0),
                permalink=str(d.get("permalink") or ""),
                removed_by_category=d.get("removed_by_category"),
                source_provider=self.name,
                domains=extract_domains(body),
            )
            emitted += 1
            if limit is not None and emitted >= limit:
                break
