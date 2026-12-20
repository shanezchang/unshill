"""Local SQLite WAL repository with run telemetry and salted anonymization."""

from __future__ import annotations

import hashlib
import json
import pathlib
import sqlite3
from collections.abc import Iterable
from typing import Self

from ..models import CommentRecord, PostRecord

SCHEMA_SQL = """
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;

CREATE TABLE IF NOT EXISTS posts (
    id TEXT PRIMARY KEY,
    subreddit TEXT NOT NULL,
    author TEXT NOT NULL,
    title TEXT NOT NULL,
    body TEXT NOT NULL DEFAULT '',
    score INTEGER NOT NULL DEFAULT 0,
    num_comments INTEGER NOT NULL DEFAULT 0,
    created_utc REAL NOT NULL DEFAULT 0,
    permalink TEXT NOT NULL DEFAULT '',
    url TEXT NOT NULL DEFAULT '',
    removed_by_category TEXT,
    source_provider TEXT NOT NULL DEFAULT 'unknown',
    domains_json TEXT NOT NULL DEFAULT '[]'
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
    created_utc REAL NOT NULL DEFAULT 0,
    permalink TEXT NOT NULL DEFAULT '',
    removed_by_category TEXT,
    source_provider TEXT NOT NULL DEFAULT 'unknown',
    domains_json TEXT NOT NULL DEFAULT '[]'
);

CREATE TABLE IF NOT EXISTS ingest_runs (
    run_id INTEGER PRIMARY KEY AUTOINCREMENT,
    started_utc REAL NOT NULL,
    provider TEXT NOT NULL,
    scope TEXT NOT NULL,
    posts_ingested INTEGER NOT NULL DEFAULT 0,
    comments_ingested INTEGER NOT NULL DEFAULT 0,
    meta_json TEXT NOT NULL DEFAULT '{}'
);

CREATE INDEX IF NOT EXISTS idx_posts_author ON posts(author);
CREATE INDEX IF NOT EXISTS idx_posts_sub_ts ON posts(subreddit, created_utc DESC);
CREATE INDEX IF NOT EXISTS idx_comments_author ON comments(author);
CREATE INDEX IF NOT EXISTS idx_comments_link ON comments(link_id);
CREATE INDEX IF NOT EXISTS idx_comments_sub_ts ON comments(subreddit, created_utc DESC);
"""


def hash_author(username: str, salt: str) -> str:
    """Deterministic one-way salted hash for UnshillBench public dataset exports."""
    digest = hashlib.sha256(f"{salt}:{username.strip().lower()}".encode()).hexdigest()
    return f"u_{digest[:12]}"


def anonymize_domain(domain: str, salt: str) -> str:
    """Deterministic anonymized vendor alias for ethical public reporting."""
    digest = hashlib.sha256(f"{salt}:dom:{domain.strip().lower()}".encode()).hexdigest()
    return f"vendor_{digest[:8]}"


class SQLiteStore:
    backend_name = "sqlite"

    def __init__(self, db_path: str | pathlib.Path):
        self.db_path = pathlib.Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path))
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA_SQL)
        self.conn.commit()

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
        self.conn.execute(
            """
            INSERT INTO ingest_runs (started_utc, provider, scope, posts_ingested, comments_ingested, meta_json)
            VALUES (?, ?, ?, ?, ?, ?)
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
        self.conn.executemany(
            """
            INSERT INTO posts (
                id, subreddit, author, title, body, score, num_comments,
                created_utc, permalink, url, removed_by_category, source_provider, domains_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                score = excluded.score,
                num_comments = excluded.num_comments,
                body = CASE WHEN excluded.body != '' THEN excluded.body ELSE posts.body END,
                removed_by_category = COALESCE(excluded.removed_by_category, posts.removed_by_category),
                domains_json = excluded.domains_json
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
        self.conn.executemany(
            """
            INSERT INTO comments (
                id, link_id, parent_id, subreddit, author, body, score, depth,
                created_utc, permalink, removed_by_category, source_provider, domains_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                score = excluded.score,
                body = CASE WHEN excluded.body != '' THEN excluded.body ELSE comments.body END,
                removed_by_category = COALESCE(excluded.removed_by_category, comments.removed_by_category),
                domains_json = excluded.domains_json
            """,
            rows,
        )
        self.conn.commit()
        return len(rows)

    def list_posts(self, subreddit: str | None = None) -> list[PostRecord]:
        if subreddit:
            cur = self.conn.execute(
                "SELECT * FROM posts WHERE lower(subreddit) = lower(?) ORDER BY created_utc DESC",
                (subreddit,),
            )
        else:
            cur = self.conn.execute("SELECT * FROM posts ORDER BY created_utc DESC")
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
                domains=json.loads(r["domains_json"]),
            )
            for r in cur.fetchall()
        ]

    def list_comments(self, subreddit: str | None = None) -> list[CommentRecord]:
        if subreddit:
            cur = self.conn.execute(
                "SELECT * FROM comments WHERE lower(subreddit) = lower(?) ORDER BY created_utc DESC",
                (subreddit,),
            )
        else:
            cur = self.conn.execute("SELECT * FROM comments ORDER BY created_utc DESC")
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
                domains=json.loads(r["domains_json"]),
            )
            for r in cur.fetchall()
        ]

    def fetched_post_ids_with_comments(self) -> set[str]:
        cur = self.conn.execute("SELECT DISTINCT replace(link_id, 't3_', '') FROM comments")
        return {str(r[0]) for r in cur.fetchall() if r[0]}

    def counts(self) -> dict[str, int]:
        p = self.conn.execute("SELECT COUNT(*) FROM posts").fetchone()[0]
        c = self.conn.execute("SELECT COUNT(*) FROM comments").fetchone()[0]
        u = self.conn.execute(
            """
            SELECT COUNT(*) FROM (
                SELECT author FROM posts
                UNION
                SELECT author FROM comments
            ) WHERE author NOT IN ('[deleted]', '[removed]', 'AutoModerator', '')
            """
        ).fetchone()[0]
        s = self.conn.execute(
            "SELECT COUNT(DISTINCT lower(subreddit)) FROM posts WHERE subreddit != ''"
        ).fetchone()[0]
        return {"posts": p, "comments": c, "authors": u, "subreddits": s}
