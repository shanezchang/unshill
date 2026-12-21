"""Expand the homogeneous zero-LLM Track B moderator-removal archive via PullPush.

Adds intermediate 2024-2026 submission slices across the exact same 8 commercial
subreddits (`source_provider = pullpush:v4-<label>`) without altering the original
5 longitudinal slices (`pullpush:2024-06` .. `pullpush:2026-12`) used in Figure 2b.
"""

from __future__ import annotations

import argparse
import collections
import os
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime

import httpx

from unshill.analysis.provenance import IGNORED_AUTHORS
from unshill.models import PostRecord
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

# Six fresh intermediate checkpoints across 2024-2026 (non-overlapping with original 5 slices)
V4_ANCHORS = [
    ("v4-2024-09", int(datetime(2024, 9, 30, tzinfo=UTC).timestamp())),
    ("v4-2025-04", int(datetime(2025, 4, 30, tzinfo=UTC).timestamp())),
    ("v4-2025-07", int(datetime(2025, 7, 15, tzinfo=UTC).timestamp())),
    ("v4-2025-12", int(datetime(2025, 12, 15, tzinfo=UTC).timestamp())),
    ("v4-2026-03", int(datetime(2026, 3, 31, tzinfo=UTC).timestamp())),
    ("v4-2026-09", int(datetime(2026, 9, 30, tzinfo=UTC).timestamp())),
]


def _fetch_slice(task: tuple[str, str, int, int]) -> tuple[str, str, list[PostRecord], str]:
    sub, label, before_ts, size = task
    url = "https://api.pullpush.io/reddit/search/submission/"
    params = {"subreddit": sub, "size": size, "before": before_ts}
    rows: list[dict] = []
    status = "ok"
    with httpx.Client(timeout=32.0, headers={"User-Agent": "unshill-academic-research/0.4"}) as client:
        for attempt in range(3):
            try:
                resp = client.get(url, params=params)
                if resp.status_code == 200:
                    rows = resp.json().get("data") or []
                    status = "ok"
                    break
                status = f"http_{resp.status_code}"
                time.sleep(2.0 * (attempt + 1))
            except (httpx.HTTPError, ValueError) as exc:
                status = type(exc).__name__
                time.sleep(2.0 * (attempt + 1))

    posts: list[PostRecord] = []
    for d in rows:
        pid = str(d.get("id") or "")
        if not pid:
            continue
        title = str(d.get("title") or "")
        body = str(d.get("selftext") or "")
        link_url = str(d.get("url") or "")
        rem = d.get("removed_by_category")
        posts.append(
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
    return sub, label, posts, status


def main() -> int:
    parser = argparse.ArgumentParser(description="Expand homogeneous PullPush Track B moderation archive.")
    parser.add_argument("--db", type=str, default=None)
    parser.add_argument("--size", type=int, default=100)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    target = resolve_database_target(args.db or os.environ.get("UNSHILL_DATABASE_URL"))
    with open_store(target) as st:
        existing_ids = {p.id for p in st.list_posts()}

    tasks = [(sub, label, ts, args.size) for label, ts in V4_ANCHORS for sub in COMMERCIAL_SUBS]
    print(f"[start] fetching {len(tasks)} PullPush slices (existing_posts={len(existing_ids)})...", flush=True)
    t0 = time.perf_counter()
    new_posts: list[PostRecord] = []
    ok_slices = 0
    err_slices = 0
    seen_new: set[str] = set()

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, (sub, label, posts, st_code) in enumerate(pool.map(_fetch_slice, tasks), start=1):
            if st_code == "ok" and posts:
                ok_slices += 1
                added = 0
                for p in posts:
                    if p.id not in existing_ids and p.id not in seen_new:
                        seen_new.add(p.id)
                        new_posts.append(p)
                        added += 1
            else:
                err_slices += 1
            if i % 8 == 0 or i == len(tasks):
                print(
                    f"  [{i:2d}/{len(tasks)}] ok={ok_slices} err={err_slices} new_unique_posts={len(new_posts)} ({time.perf_counter()-t0:.1f}s)",
                    flush=True,
                )

    if new_posts:
        with open_store(target) as st:
            upserted = st.upsert_posts(new_posts)
            all_posts = st.list_posts()
        print(f"[store] upserted={upserted}, total_posts_in_db={len(all_posts)}", flush=True)
    else:
        with open_store(target) as st:
            all_posts = st.list_posts()

    # Count eligible Track B homogeneous PullPush authors (removed >= 2 vs surviving == 0 with >= 2 posts)
    pp_posts = [p for p in all_posts if p.source_provider.startswith("pullpush:") and p.author not in IGNORED_AUTHORS]
    by_a: dict[str, list[PostRecord]] = collections.defaultdict(list)
    for p in pp_posts:
        by_a[p.author].append(p)
    rem_cats = {"moderator", "automod_filtered", "reddit", "content_takedown"}
    n_rem2 = sum(1 for ps in by_a.values() if sum(1 for p in ps if p.removed_by_category in rem_cats) >= 2)
    n_surv2 = sum(1 for ps in by_a.values() if len(ps) >= 2 and all(p.removed_by_category not in rem_cats for p in ps))
    print(
        f"[track_b] total_pullpush_posts={len(pp_posts)}, unique_authors={len(by_a)}, "
        f"eligible_track_b={n_rem2 + n_surv2} (removed>=2: {n_rem2}, surviving>=2: {n_surv2})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
