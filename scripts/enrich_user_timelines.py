"""Enrich a homogeneous cohort of live Reddit commenters with full cross-Reddit post timelines.

Eliminates collection-source confounding by querying `/reddit/user/posts` uniformly across
every evaluated commenter from our live nested comment-tree corpus, persisting full multi-subreddit
histories (both commercial and non-promotional hobby subreddits) into PostgreSQL 17 / SQLite.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import pathlib
import time
from concurrent.futures import ThreadPoolExecutor

from unshill.analysis.entities import extract_brands
from unshill.analysis.provenance import IGNORED_AUTHORS, PROMO_HEAVY_SUBREDDITS
from unshill.models import PostRecord
from unshill.providers import ProviderError, RedditAPIProvider
from unshill.storage import open_store, resolve_database_target


def main() -> int:
    parser = argparse.ArgumentParser(description="Uniformly enrich live commenters with cross-Reddit post histories.")
    parser.add_argument("--db", type=str, default=None)
    parser.add_argument("--max-commercial", type=int, default=300)
    parser.add_argument("--max-control", type=int, default=100)
    parser.add_argument("--posts-per-user", type=int, default=25)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--manifest",
        type=pathlib.Path,
        default=pathlib.Path("outputs/paper_v1/enriched_cohort_manifest.json"),
    )
    args = parser.parse_args()

    target = resolve_database_target(args.db or os.environ.get("UNSHILL_DATABASE_URL"))
    with open_store(target) as st:
        comments = st.list_comments()
        existing_posts = st.list_posts()

    already_enriched = {p.author for p in existing_posts if p.source_provider == "user-timeline"}
    comm_by_a: dict[str, list] = collections.defaultdict(list)
    for c in comments:
        if c.author not in IGNORED_AUTHORS:
            comm_by_a[c.author].append(c)

    # Select uniform brand/URL commenters + multi-comment contributors strictly from live comment trees
    comm_commercial: list[str] = []
    comm_control: list[str] = []
    for a, cs in sorted(comm_by_a.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        has_ent = any(extract_brands(c.body) or c.domains for c in cs)
        if not has_ent and len(cs) < 2:
            continue
        in_promo = any(c.subreddit.lower() in PROMO_HEAVY_SUBREDDITS for c in cs)
        if in_promo:
            comm_commercial.append(a)
        else:
            comm_control.append(a)

    # Prioritize brand/URL commenters first inside each group
    def _ent_priority(a: str) -> tuple[int, int, str]:
        cs = comm_by_a[a]
        ent_hits = sum(1 for c in cs if extract_brands(c.body) or c.domains)
        return (-ent_hits, -len(cs), a)

    comm_commercial.sort(key=_ent_priority)
    comm_control.sort(key=_ent_priority)
    selected = comm_commercial[: args.max_commercial] + comm_control[: args.max_control]
    to_fetch = [a for a in selected if a not in already_enriched]

    print(
        f"[select] total_cohort={len(selected)} (commercial={min(len(comm_commercial), args.max_commercial)}, "
        f"control={min(len(comm_control), args.max_control)}), already_enriched={len(selected) - len(to_fetch)}, "
        f"to_fetch={len(to_fetch)}",
        flush=True,
    )

    t0 = time.perf_counter()
    fetched_posts: list[PostRecord] = []
    ok_users = 0
    empty_users = 0
    err_users = 0

    def _fetch_one(username: str) -> tuple[str, list[PostRecord], str]:
        with RedditAPIProvider(timeout=25.0, max_retries=2) as provider:
            try:
                ps = provider.fetch_user_posts(username, sort="new", period="all", limit=args.posts_per_user)
                return username, ps, "ok"
            except ProviderError as exc:
                return username, [], exc.code

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, (uname, ps, status) in enumerate(pool.map(_fetch_one, to_fetch), start=1):
            if status == "ok":
                if ps:
                    ok_users += 1
                    fetched_posts.extend(ps)
                else:
                    empty_users += 1
            else:
                err_users += 1
            if i % 50 == 0 or i == len(to_fetch):
                print(
                    f"  [progress] {i}/{len(to_fetch)} ok_with_posts={ok_users} empty={empty_users} "
                    f"err={err_users} total_posts={len(fetched_posts)} ({time.perf_counter() - t0:.1f}s)",
                    flush=True,
                )

    if fetched_posts:
        with open_store(target) as st:
            n_up = st.upsert_posts(fetched_posts)
            counts = st.counts()
        print(f"[store] upserted={n_up} new totals={counts}", flush=True)

    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(
        json.dumps(
            {
                "cohort_authors": selected,
                "commercial_count": min(len(comm_commercial), args.max_commercial),
                "control_count": min(len(comm_control), args.max_control),
                "fetched_with_posts": ok_users,
                "fetched_empty": empty_users,
                "fetched_errors": err_users,
                "new_posts_collected": len(fetched_posts),
            },
            indent=2,
            ensure_ascii=True,
        ),
        encoding="utf-8",
    )
    print(f"[done] saved manifest -> {args.manifest}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
