"""Authorized local archive & Reddit for Researchers (RFR) BigQuery export loader.

Supports streaming `.jsonl`, `.jsonl.gz`, `.zst`, and `.parquet` exports generated from:
- Official Reddit for Researchers (RFR) BigQuery datasets (institutional IRB-approved access), or
- Peer-reviewed public academic corpora (e.g., Pushshift/ConvoKit archives) supplied locally.
"""

from __future__ import annotations

import gzip
import io
import json
import pathlib
from collections.abc import Iterator
from datetime import UTC, datetime
from typing import Any

from ..models import CommentRecord, PostRecord
from .base import ProviderError, extract_domains


def _parse_timestamp(raw: Any) -> float:
    if raw is None or raw == "":
        return 0.0
    if isinstance(raw, (int, float)):
        return float(raw)
    s = str(raw).strip()
    try:
        return float(s)
    except ValueError:
        pass
    try:
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        return dt.timestamp()
    except ValueError:
        return 0.0


def _iter_records(path: pathlib.Path) -> Iterator[dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        try:
            import duckdb  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ProviderError(
                "missing_dependency",
                "Install `duckdb` to stream official RFR BigQuery .parquet exports directly",
            ) from exc
        con = duckdb.connect()
        try:
            rel = con.execute("SELECT * FROM read_parquet(?)", [path.as_posix()])
            cols = [desc[0] for desc in (rel.description or [])]
            while True:
                batch = rel.fetchmany(2048)
                if not batch:
                    break
                for row in batch:
                    yield dict(zip(cols, row, strict=True))
        finally:
            con.close()
        return

    if suffix == ".zst":
        try:
            import zstandard as zstd  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ProviderError(
                "missing_dependency",
                "Install optional extra `uv sync --extra archive` to read .zst archives",
            ) from exc
        with path.open("rb") as fh:
            dctx = zstd.ZstdDecompressor(max_window_size=2**31)
            with dctx.stream_reader(fh) as reader:
                for line in io.TextIOWrapper(reader, encoding="utf-8", errors="replace"):
                    if line.strip():
                        try:
                            obj = json.loads(line)
                            if isinstance(obj, dict):
                                yield obj
                        except json.JSONDecodeError:
                            continue
        return

    if suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if line.strip():
                    try:
                        obj = json.loads(line)
                        if isinstance(obj, dict):
                            yield obj
                    except json.JSONDecodeError:
                        continue
        return

    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.strip():
                try:
                    obj = json.loads(line)
                    if isinstance(obj, dict):
                        yield obj
                except json.JSONDecodeError:
                    continue


class RFRArchiveProvider:
    """Plug-and-play reader for official Reddit for Researchers (RFR) BigQuery exports & local archives."""

    name = "rfr-archive"

    def stream_posts(
        self,
        archive_path: str | pathlib.Path,
        *,
        subreddits: set[str] | None = None,
        limit: int | None = None,
    ) -> Iterator[PostRecord]:
        allow = {s.lower().removeprefix("r/") for s in subreddits} if subreddits else None
        emitted = 0
        for d in _iter_records(pathlib.Path(archive_path)):
            sub = str(d.get("subreddit") or "").removeprefix("r/")
            if allow is not None and sub.lower() not in allow:
                continue
            pid = str(d.get("id") or d.get("post_id") or "")
            if not pid:
                continue
            title = str(d.get("title") or "")
            body = str(d.get("selftext") if d.get("selftext") is not None else (d.get("body") or ""))
            url = str(d.get("url") or "")
            rem = d.get("removed_by_category")
            yield PostRecord(
                id=pid,
                subreddit=sub,
                author=str(d.get("author") or "[deleted]"),
                title=title,
                body=body,
                score=int(d.get("score") or 0),
                num_comments=int(d.get("num_comments") or 0),
                created_utc=_parse_timestamp(d.get("created_utc") or d.get("created_at")),
                permalink=str(d.get("permalink") or ""),
                url=url,
                removed_by_category=str(rem) if rem else None,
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
        allow_subs = {s.lower().removeprefix("r/") for s in subreddits} if subreddits else None
        allow_authors = {a.lower() for a in authors} if authors else None
        emitted = 0
        for d in _iter_records(pathlib.Path(archive_path)):
            sub = str(d.get("subreddit") or "").removeprefix("r/")
            author = str(d.get("author") or "[deleted]")
            if allow_subs is not None and sub.lower() not in allow_subs:
                continue
            if allow_authors is not None and author.lower() not in allow_authors:
                continue
            cid = str(d.get("id") or d.get("comment_id") or "")
            if not cid:
                continue
            body = str(d.get("body") or "")
            rem = d.get("removed_by_category")
            yield CommentRecord(
                id=cid,
                link_id=str(d.get("link_id") or ""),
                parent_id=str(d.get("parent_id") or ""),
                subreddit=sub,
                author=author,
                body=body,
                score=int(d.get("score") or 0),
                depth=int(d.get("depth") or 0),
                created_utc=_parse_timestamp(d.get("created_utc") or d.get("created_at")),
                permalink=str(d.get("permalink") or ""),
                removed_by_category=str(rem) if rem else None,
                source_provider=self.name,
                domains=extract_domains(body),
            )
            emitted += 1
            if limit is not None and emitted >= limit:
                break
