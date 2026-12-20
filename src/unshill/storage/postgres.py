"""PostgreSQL 17+ storage backend (psycopg v3, JSONB columns, indexed cohort queries)."""

from __future__ import annotations

import json
import sys
from collections.abc import Iterable
from typing import Self
from urllib.parse import urlsplit, urlunsplit

import psycopg
from psycopg.rows import dict_row

from ..models import CommentRecord, PostRecord

PG_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS posts (
    id TEXT PRIMARY KEY,
    subreddit TEXT NOT NULL,
    author TEXT NOT NULL,
    title TEXT NOT NULL,
    body TEXT NOT NULL DEFAULT '',
    score INTEGER NOT NULL DEFAULT 0,
    num_comments INTEGER NOT NULL DEFAULT 0,
    created_utc DOUBLE PRECISION NOT NULL DEFAULT 0,
    permalink TEXT NOT NULL DEFAULT '',
    url TEXT NOT NULL DEFAULT '',
    removed_by_category TEXT,
    source_provider TEXT NOT NULL DEFAULT 'unknown',
    domains_json JSONB NOT NULL DEFAULT '[]'::jsonb
);

CREATE TABLE IF NOT EXISTS comments (
    id TEXT PRIMARY KEY,
    link_id TEXT NOT NULL,
    parent_id TEXT NOT NULL,
    subreddit TEXT NOT NULL,
    author TEXT NOT NULL,
    body TEXT NOT NULL DEFAULT '',
    score INTEGER NOT NULL DEFAULT 0,
    depth INTEGER NOT NULL DEFAULT 0,
    created_utc DOUBLE PRECISION NOT NULL DEFAULT 0,
    permalink TEXT NOT NULL DEFAULT '',
    removed_by_category TEXT,
    source_provider TEXT NOT NULL DEFAULT 'unknown',
    domains_json JSONB NOT NULL DEFAULT '[]'::jsonb
);

CREATE TABLE IF NOT EXISTS ingest_runs (
    run_id BIGSERIAL PRIMARY KEY,
    started_utc DOUBLE PRECISION NOT NULL,
    provider TEXT NOT NULL,
    scope TEXT NOT NULL,
    posts_ingested INTEGER NOT NULL DEFAULT 0,
    comments_ingested INTEGER NOT NULL DEFAULT 0,
    meta_json JSONB NOT NULL DEFAULT '{}'::jsonb
);

CREATE INDEX IF NOT EXISTS idx_posts_author ON posts(author);
CREATE INDEX IF NOT EXISTS idx_posts_sub_ts ON posts(subreddit, created_utc DESC);
CREATE INDEX IF NOT EXISTS idx_comments_author ON comments(author);
CREATE INDEX IF NOT EXISTS idx_comments_link ON comments(link_id);
CREATE INDEX IF NOT EXISTS idx_comments_sub_ts ON comments(subreddit, created_utc DESC);
"""


def _coerce_domains(val: object) -> list[str]:
    if isinstance(val, list):
        return [str(x) for x in val]
    if isinstance(val, str):
        return json.loads(val)
    return []


_INITIALIZED_DSNS: set[str] = set()


def _normalize_dsn(dsn: str) -> str:
    """Avoid Windows 21s IPv6 ::1 fallback delay when connecting to local Docker Postgres."""
    if sys.platform != "win32":
        return dsn
    parts = urlsplit(dsn)
    if parts.hostname == "localhost":
        netloc = parts.netloc.replace("@localhost", "@127.0.0.1", 1)
        if "@" not in parts.netloc:
            netloc = parts.netloc.replace("localhost", "127.0.0.1", 1)
        return urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))
    return dsn


class PostgresStore:
    backend_name = "postgresql"

    def __init__(self, dsn: str):
        self.dsn = _normalize_dsn(dsn)
        self.conn = psycopg.connect(self.dsn, row_factory=dict_row, connect_timeout=10)
        if self.dsn not in _INITIALIZED_DSNS:
            with self.conn.cursor() as cur:
                for stmt in [s.strip() for s in PG_SCHEMA_SQL.split(";") if s.strip()]:
                    cur.execute(stmt)
            self.conn.commit()
            _INITIALIZED_DSNS.add(self.dsn)

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def record_run(
        self,
        *,
        started_utc: float,
        provider: str,
        scope: str,
        posts_ingested: int,
        comments_ingested: int,
        meta: dict | None = None,
    ) -> None:
        with self.conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO ingest_runs (started_utc, provider, scope, posts_ingested, comments_ingested, meta_json)
                VALUES (%s, %s, %s, %s, %s, %s::jsonb)
                """,
                (
                    started_utc,
                    provider,
                    scope,
                    posts_ingested,
                    comments_ingested,
                    json.dumps(meta or {}, ensure_ascii=False),
                ),
            )
        self.conn.commit()

    def upsert_posts(self, posts: Iterable[PostRecord]) -> int:
        rows = [
            (
                p.id,
                p.subreddit,
                p.author,
                p.title,
                p.body,
                p.score,
                p.num_comments,
                p.created_utc,
                p.permalink,
                p.url,
                p.removed_by_category,
                p.source_provider,
                json.dumps(p.domains, ensure_ascii=False),
            )
            for p in posts
        ]
        if not rows:
            return 0
        with self.conn.cursor() as cur:
            cur.executemany(
                """
                INSERT INTO posts (
                    id, subreddit, author, title, body, score, num_comments,
                    created_utc, permalink, url, removed_by_category, source_provider, domains_json
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb)
                ON CONFLICT(id) DO UPDATE SET
                    score = EXCLUDED.score,
                    num_comments = EXCLUDED.num_comments,
                    body = CASE WHEN EXCLUDED.body != '' THEN EXCLUDED.body ELSE posts.body END,
                    removed_by_category = COALESCE(EXCLUDED.removed_by_category, posts.removed_by_category),
                    domains_json = EXCLUDED.domains_json
                """,
                rows,
            )
        self.conn.commit()
        return len(rows)

    def upsert_comments(self, comments: Iterable[CommentRecord]) -> int:
        rows = [
            (
                c.id,
                c.link_id,
                c.parent_id,
                c.subreddit,
                c.author,
                c.body,
                c.score,
                c.depth,
                c.created_utc,
                c.permalink,
                c.removed_by_category,
                c.source_provider,
                json.dumps(c.domains, ensure_ascii=False),
            )
            for c in comments
        ]
        if not rows:
            return 0
        with self.conn.cursor() as cur:
            cur.executemany(
                """
                INSERT INTO comments (
                    id, link_id, parent_id, subreddit, author, body, score, depth,
                    created_utc, permalink, removed_by_category, source_provider, domains_json
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb)
                ON CONFLICT(id) DO UPDATE SET
                    score = EXCLUDED.score,
                    body = CASE WHEN EXCLUDED.body != '' THEN EXCLUDED.body ELSE comments.body END,
                    removed_by_category = COALESCE(EXCLUDED.removed_by_category, comments.removed_by_category),
                    domains_json = EXCLUDED.domains_json
                """,
                rows,
            )
        self.conn.commit()
        return len(rows)

    def list_posts(self, subreddit: str | None = None) -> list[PostRecord]:
        with self.conn.cursor() as cur:
            if subreddit:
                cur.execute(
                    "SELECT * FROM posts WHERE lower(subreddit) = lower(%s) ORDER BY created_utc DESC",
                    (subreddit,),
                )
            else:
                cur.execute("SELECT * FROM posts ORDER BY created_utc DESC")
            rows = cur.fetchall()
        return [
            PostRecord(
                id=r["id"],
                subreddit=r["subreddit"],
                author=r["author"],
                title=r["title"],
                body=r["body"],
                score=r["score"],
                num_comments=r["num_comments"],
                created_utc=r["created_utc"],
                permalink=r["permalink"],
                url=r["url"],
                removed_by_category=r["removed_by_category"],
                source_provider=r["source_provider"],
                domains=_coerce_domains(r["domains_json"]),
            )
            for r in rows
        ]

    def list_comments(self, subreddit: str | None = None) -> list[CommentRecord]:
        with self.conn.cursor() as cur:
            if subreddit:
                cur.execute(
                    "SELECT * FROM comments WHERE lower(subreddit) = lower(%s) ORDER BY created_utc DESC",
                    (subreddit,),
                )
            else:
                cur.execute("SELECT * FROM comments ORDER BY created_utc DESC")
            rows = cur.fetchall()
        return [
            CommentRecord(
                id=r["id"],
                link_id=r["link_id"],
                parent_id=r["parent_id"],
                subreddit=r["subreddit"],
                author=r["author"],
                body=r["body"],
                score=r["score"],
                depth=r["depth"],
                created_utc=r["created_utc"],
                permalink=r["permalink"],
                removed_by_category=r["removed_by_category"],
                source_provider=r["source_provider"],
                domains=_coerce_domains(r["domains_json"]),
            )
            for r in rows
        ]

    def fetched_post_ids_with_comments(self) -> set[str]:
        with self.conn.cursor() as cur:
            cur.execute("SELECT DISTINCT replace(link_id, 't3_', '') AS pid FROM comments")
            return {str(r["pid"]) for r in cur.fetchall() if r["pid"]}

    def counts(self) -> dict[str, int]:
        with self.conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) AS n FROM posts")
            p = cur.fetchone()["n"]
            cur.execute("SELECT COUNT(*) AS n FROM comments")
            c = cur.fetchone()["n"]
            cur.execute(
                """
                SELECT COUNT(*) AS n FROM (
                    SELECT author FROM posts
                    UNION
                    SELECT author FROM comments
                ) t WHERE author NOT IN ('[deleted]', '[removed]', 'AutoModerator', '')
                """
            )
            u = cur.fetchone()["n"]
            cur.execute("SELECT COUNT(DISTINCT lower(subreddit)) AS n FROM posts WHERE subreddit != ''")
            s = cur.fetchone()["n"]
        return {"posts": int(p), "comments": int(c), "authors": int(u), "subreddits": int(s)}
