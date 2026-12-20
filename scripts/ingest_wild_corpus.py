"""Ingest a large multi-year, multi-community wild Reddit corpus into PostgreSQL 17.

Combines three complementary real-world tracks:
1. Historical multi-year submissions (2024-2026) preserving independent `removed_by_category`
   moderator-removal labels for non-circular ground-truth evaluation.
2. Live nested comment trees across 4 non-promo organic control subreddits (`selfhosted`,
   `webdev`, `smallbusiness`, `PKMS`) plus deeper annual commercial threads.
3. Optional public HuggingFace founder/SaaS parquet snapshot into local gitignored cache.
"""

from __future__ import annotations

import argparse
import os
import pathlib
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime

import httpx

from unshill.models import CommentRecord, PostRecord
from unshill.providers import ProviderError, RedditAPIProvider
from unshill.providers.base import extract_domains
from unshill.storage import open_store, resolve_database_target

COMMERCIAL_SUBS = [
    "SaaS",
    "Entrepreneur",
    "marketing",
    "sales",
    "ecommerce",
    "microsaas",
    "SideProject",
    "startups",
]

CONTROL_SUBS = [
    "selfhosted",
    "webdev",
    "smallbusiness",
    "PKMS",
]

# Multi-year UTC checkpoints to quantify longitudinal 2024 -> 2026 trends
TIME_ANCHORS = [
    ("2024-06", int(datetime(2024, 6, 30, tzinfo=UTC).timestamp())),
    ("2025-01", int(datetime(2025, 1, 31, tzinfo=UTC).timestamp())),
    ("2025-09", int(datetime(2025, 9, 30, tzinfo=UTC).timestamp())),
    ("2026-06", int(datetime(2026, 6, 30, tzinfo=UTC).timestamp())),
    ("2026-12", int(datetime(2026, 12, 19, tzinfo=UTC).timestamp())),
]


def fetch_historical_submissions(
    subreddits: list[str],
    anchors: list[tuple[str, int]],
    *,
    size: int = 100,
) -> list[PostRecord]:
    """Pull multi-year submissions with preserved `removed_by_category` metadata."""
    out: list[PostRecord] = []
    seen: set[str] = set()
    with httpx.Client(timeout=25.0, headers={"User-Agent": "unshill-research/0.3"}) as client:
        for sub in subreddits:
            sub_cnt = 0
            sub_mod_rem = 0
            for label, before_ts in anchors:
                url = "https://api.pullpush.io/reddit/search/submission/"
                params = {"subreddit": sub, "size": size, "before": before_ts}
                rows: list[dict] = []
                for attempt in range(3):
                    try:
                        resp = client.get(url, params=params)
                        if resp.status_code == 200:
                            rows = resp.json().get("data") or []
                            break
                        if resp.status_code == 429:
                            time.sleep(2.0 * (attempt + 1))
                            continue
                    except (httpx.HTTPError, ValueError):
                        time.sleep(1.5 * (attempt + 1))
                for d in rows:
                    pid = str(d.get("id") or "")
                    if not pid or pid in seen:
                        continue
                    seen.add(pid)
                    title = str(d.get("title") or "")
                    body = str(d.get("selftext") or "")
                    link_url = str(d.get("url") or "")
                    rem = d.get("removed_by_category")
                    if rem in {"moderator", "automod_filtered", "reddit", "content_takedown"}:
                        sub_mod_rem += 1
                    out.append(
                        PostRecord(
                            id=pid,
                            subreddit=str(d.get("subreddit") or sub),
                            author=str(d.get("author") or "[deleted]"),
                            title=title,
                            body=body,
                            score=int(d.get("score") or 0),
                            num_comments=int(d.get("num_comments") or 0),
                            created_utc=float(d.get("created_utc") or 0.0),
                            permalink=str(d.get("permalink") or ""),
                            url=link_url,
                            removed_by_category=str(rem) if rem else None,
                            source_provider=f"pullpush:{label}",
                            domains=extract_domains(title, body, link_url),
                        )
                    )
                    sub_cnt += 1
                time.sleep(0.45)
            print(f"[hist] r/{sub}: {sub_cnt} posts ({sub_mod_rem} mod/auto-removed)", flush=True)
    return out


def fetch_hf_founder_corpus(cache_dir: pathlib.Path) -> list[PostRecord]:
    """Download public founder/SaaS parquet snapshot from HuggingFace if available."""
    try:
        import duckdb
    except ImportError:
        return []
    cache_dir.mkdir(parents=True, exist_ok=True)
    pq_path = cache_dir / "reddit_sre_corpus.parquet"
    if not pq_path.exists():
        url = "https://huggingface.co/datasets/quantranger/reddit-sre-corpus/resolve/main/data/train-00000-of-00001.parquet"
        try:
            with httpx.Client(timeout=60.0, follow_redirects=True) as client:
                resp = client.get(url)
                if resp.status_code != 200:
                    print(f"[hf] skipped HTTP {resp.status_code}", flush=True)
                    return []
                pq_path.write_bytes(resp.content)
        except (httpx.HTTPError, OSError) as exc:
            print(f"[hf] skipped: {exc}", flush=True)
            return []

    con = duckdb.connect()
    cols = [r[0] for r in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{pq_path.as_posix()}')").fetchall()]
    print(f"[hf] loaded {pq_path.name} columns={cols}", flush=True)
    rows = con.execute(f"SELECT * FROM read_parquet('{pq_path.as_posix()}')").fetchall()
    con.close()

    col_idx = {c.lower(): i for i, c in enumerate(cols)}
    posts: list[PostRecord] = []
    for idx, row in enumerate(rows):
        def _get(*names: str, default: str = "", r: tuple = row) -> str:
            for nm in names:
                if nm in col_idx and r[col_idx[nm]] is not None:
                    return str(r[col_idx[nm]])
            return default

        sub = _get("subreddit", "sub", default="SaaS").removeprefix("r/")
        title = _get("title", default="")
        body = _get("selftext", "body", "text", "content", default="")
        pid = _get("id", "post_id", default=f"hf_{idx:06d}")
        author = _get("author", "username", default="[deleted]")
        url_val = _get("url", default="")
        score_raw = _get("score", "upvotes", default="0")
        created_raw = _get("created_utc", "timestamp", default="0")
        try:
            score = int(float(score_raw))
        except ValueError:
            score = 0
        try:
            created = float(created_raw)
        except ValueError:
            created = 0.0
        if not title and not body:
            continue
        posts.append(
            PostRecord(
                id=pid,
                subreddit=sub,
                author=author,
                title=title[:300] or body[:120],
                body=body,
                score=score,
                num_comments=0,
                created_utc=created,
                permalink=_get("permalink", default=""),
                url=url_val,
                source_provider="hf:reddit-sre-corpus",
                domains=extract_domains(title, body, url_val),
            )
        )
    print(f"[hf] parsed {len(posts)} real founder/SaaS posts", flush=True)
    return posts


def _fetch_trees(posts: list[PostRecord], max_workers: int = 4) -> list[CommentRecord]:
    if not posts:
        return []
    out: list[CommentRecord] = []

    def _job(post: PostRecord) -> list[CommentRecord]:
        with RedditAPIProvider() as api:
            return api.fetch_post_comments(post.permalink)

    with ThreadPoolExecutor(max_workers=max(1, min(max_workers, len(posts)))) as pool:
        futs = {pool.submit(_job, p): p for p in posts}
        for fut in as_completed(futs):
            post = futs[fut]
            try:
                out.extend(fut.result())
            except ProviderError as exc:
                print(f"[warn] tree r/{post.subreddit}/{post.id}: {exc}", file=sys.stderr)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Scale Unshill real-world wild corpus in PG17.")
    parser.add_argument("--db", type=str, default=None)
    parser.add_argument("--skip-live-control", action="store_true")
    parser.add_argument("--skip-historical", action="store_true")
    parser.add_argument("--skip-hf", action="store_true")
    args = parser.parse_args()

    target = resolve_database_target(args.db or os.environ.get("UNSHILL_DATABASE_URL"))
    started = time.time()

    with open_store(target) as store:
        print(f"[store] backend={store.backend_name} initial={store.counts()}", flush=True)
        added_posts = 0
        added_comments = 0

        if not args.skip_historical:
            hist_comm = fetch_historical_submissions(COMMERCIAL_SUBS, TIME_ANCHORS, size=100)
            added_posts += store.upsert_posts(hist_comm)
            hist_ctrl = fetch_historical_submissions(CONTROL_SUBS, TIME_ANCHORS[-2:], size=100)
            added_posts += store.upsert_posts(hist_ctrl)
            print(f"[hist] upserted total={len(hist_comm) + len(hist_ctrl)} historical posts", flush=True)

        if not args.skip_hf:
            hf_posts = fetch_hf_founder_corpus(pathlib.Path("data/hf"))
            if hf_posts:
                added_posts += store.upsert_posts(hf_posts)

        if not args.skip_live_control:
            fetched_ids = store.fetched_post_ids_with_comments()
            with RedditAPIProvider() as api:
                # 1. Non-promo control subreddits (essential for organic multi-community baselines)
                for sub in CONTROL_SUBS:
                    batch: list[PostRecord] = []
                    seen_ids: set[str] = set()
                    for sort in ("top", "hot"):
                        try:
                            for p in api.fetch_subreddit_posts(sub, sort=sort, period="month", limit=35):
                                if p.id not in seen_ids:
                                    seen_ids.add(p.id)
                                    batch.append(p)
                        except ProviderError as exc:
                            print(f"[warn] r/{sub} ({sort}): {exc}", file=sys.stderr)
                    added_posts += store.upsert_posts(batch)
                    cands = sorted(
                        [p for p in batch if p.permalink and p.num_comments > 0 and p.id not in fetched_ids],
                        key=lambda p: -p.num_comments,
                    )[:14]
                    cs = _fetch_trees(cands, max_workers=4)
                    added_comments += store.upsert_comments(cs)
                    fetched_ids.update(p.id for p in cands)
                    print(f"[ctrl] r/{sub}: {len(batch)} posts, {len(cs)} comments ({len(cands)} trees)", flush=True)

                # 2. Deeper annual top trees across commercial subreddits
                for sub in COMMERCIAL_SUBS:
                    try:
                        yr_posts = api.fetch_subreddit_posts(sub, sort="top", period="year", limit=35)
                    except ProviderError as exc:
                        print(f"[warn] r/{sub} year-top: {exc}", file=sys.stderr)
                        continue
                    added_posts += store.upsert_posts(yr_posts)
                    cands = sorted(
                        [p for p in yr_posts if p.permalink and p.num_comments > 0 and p.id not in fetched_ids],
                        key=lambda p: -p.num_comments,
                    )[:10]
                    cs = _fetch_trees(cands, max_workers=4)
                    added_comments += store.upsert_comments(cs)
                    fetched_ids.update(p.id for p in cands)
                    print(f"[year] r/{sub}: {len(yr_posts)} posts, {len(cs)} comments ({len(cands)} trees)", flush=True)

        store.record_run(
            started_utc=started,
            provider="wild-corpus-scaleup",
            scope="12-subs-2024-2026",
            posts_ingested=added_posts,
            comments_ingested=added_comments,
        )
        print(f"[done] final_totals={store.counts()}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
