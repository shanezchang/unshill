"""Reusable end-to-end research script: ingest cohort, audit provenance, export reports."""

from __future__ import annotations

import argparse
import os
import pathlib
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from unshill.analysis import run_cohort_audit
from unshill.config import load_config
from unshill.models import CommentRecord, PostRecord
from unshill.providers import OfficialRedditOAuthProvider, ProviderError
from unshill.reporting import render_html_report, render_markdown_report
from unshill.storage import open_store, resolve_database_target


def _fetch_trees(posts: list[PostRecord], max_workers: int) -> tuple[list[CommentRecord], list[str], int]:
    if not posts:
        return [], [], 0
    comments: list[CommentRecord] = []
    done_ids: list[str] = []
    reqs = 0

    def _job(post: PostRecord) -> tuple[str, list[CommentRecord], int]:
        with OfficialRedditOAuthProvider() as client:
            return post.id, client.fetch_post_comments(post.permalink), client.requests_made

    with ThreadPoolExecutor(max_workers=max(1, min(max_workers, len(posts)))) as pool:
        futs = {pool.submit(_job, p): p for p in posts}
        for fut in as_completed(futs):
            post = futs[fut]
            try:
                pid, cs, n_req = fut.result()
                comments.extend(cs)
                done_ids.append(pid)
                reqs += n_req
            except ProviderError as exc:
                print(f"[warn] r/{post.subreddit}/{post.id}: {exc}", file=sys.stderr)
    return comments, done_ids, reqs


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Unshill multi-subreddit cohort audit.")
    parser.add_argument(
        "--config",
        type=pathlib.Path,
        default=pathlib.Path("configs/commercial_cohort.yaml"),
        help="YAML cohort configuration path.",
    )
    parser.add_argument(
        "--db",
        type=str,
        default=None,
        help="PostgreSQL DSN or SQLite path (overrides config and UNSHILL_DATABASE_URL).",
    )
    parser.add_argument("--skip-ingest", action="store_true", help="Audit existing DB without API calls.")
    parser.add_argument(
        "--keywords-only",
        action="store_true",
        help="Skip subreddit listing scan and run only cohort-filtered keyword enrichment.",
    )
    parser.add_argument(
        "--out-dir",
        type=pathlib.Path,
        default=pathlib.Path("outputs"),
        help="Directory for generated JSON, Markdown, and interactive HTML reports.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    target = resolve_database_target(
        args.db or os.environ.get("UNSHILL_DATABASE_URL") or cfg.database_url or cfg.db_path
    )
    cohort_subs = {s.lower() for s in cfg.scan.subreddits}
    started = time.time()

    with open_store(target) as store:
        backend = store.backend_name
        print(f"[store] backend={backend}", flush=True)

        if not args.skip_ingest:
            fetched_ids = store.fetched_post_ids_with_comments()
            total_posts_in = 0
            total_comments_in = 0
            total_reqs = 0

            with OfficialRedditOAuthProvider() as client:
                for sub in ([] if args.keywords_only else cfg.scan.subreddits):
                    posts: list[PostRecord] = []
                    seen: set[str] = set()
                    for sort in cfg.scan.sorts:
                        try:
                            batch = client.fetch_subreddit_posts(
                                sub,
                                sort=sort,
                                period=cfg.scan.period,
                                limit=cfg.scan.posts_per_sort,
                            )
                        except ProviderError as exc:
                            print(f"[warn] r/{sub} ({sort}): {exc}", file=sys.stderr)
                            continue
                        for post in batch:
                            if post.id not in seen:
                                seen.add(post.id)
                                posts.append(post)

                    total_posts_in += store.upsert_posts(posts)
                    cands = sorted(
                        [
                            p
                            for p in posts
                            if p.permalink and p.num_comments > 0 and p.id not in fetched_ids
                        ],
                        key=lambda p: -p.num_comments,
                    )[: cfg.scan.comment_trees_per_subreddit]

                    cs, done_ids, n_req = _fetch_trees(cands, cfg.scan.max_workers)
                    c_total = store.upsert_comments(cs)
                    fetched_ids.update(done_ids)
                    total_comments_in += c_total
                    total_reqs += n_req
                    print(
                        f"[ok] r/{sub}: {len(posts)} posts, {c_total} comments ({len(done_ids)}/{len(cands)} trees)",
                        flush=True,
                    )

                for kw in cfg.scan.keyword_queries:
                    try:
                        kw_posts = client.search_posts(
                            kw,
                            sort="relevance",
                            period=cfg.scan.keyword_period,
                            limit=cfg.scan.keyword_limit,
                        )
                    except ProviderError as exc:
                        print(f"[warn] keyword '{kw}': {exc}", file=sys.stderr)
                        continue
                    if cfg.scan.filter_keywords_to_cohort and cohort_subs:
                        kw_posts = [p for p in kw_posts if p.subreddit.lower() in cohort_subs]
                    total_posts_in += store.upsert_posts(kw_posts)
                    cands = sorted(
                        [
                            p
                            for p in kw_posts
                            if p.permalink and p.num_comments > 0 and p.id not in fetched_ids
                        ],
                        key=lambda p: -p.num_comments,
                    )[: cfg.scan.keyword_comment_trees]
                    cs, done_ids, n_req = _fetch_trees(cands, cfg.scan.max_workers)
                    c_total = store.upsert_comments(cs)
                    fetched_ids.update(done_ids)
                    total_comments_in += c_total
                    total_reqs += n_req
                    print(
                        f"[ok] keyword '{kw}': {len(kw_posts)} cohort posts, {c_total} comments ({len(done_ids)}/{len(cands)} trees)",
                        flush=True,
                    )

                total_reqs += client.requests_made

            store.record_run(
                started_utc=started,
                provider=cfg.scan.provider,
                scope=f"cohort:{cfg.project}",
                posts_ingested=total_posts_in,
                comments_ingested=total_comments_in,
                meta={"requests_made": total_reqs, "subreddits": cfg.scan.subreddits},
            )

        posts = store.list_posts()
        comments = store.list_comments()

    summary = run_cohort_audit(posts, comments, config=cfg.provenance)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.out_dir / f"{cfg.project}_audit.json"
    md_path = args.out_dir / f"{cfg.project}_audit.md"
    html_path = args.out_dir / f"{cfg.project}_audit.html"
    json_path.write_text(summary.model_dump_json(indent=2), encoding="utf-8")
    md_path.write_text(render_markdown_report(summary, anonymize=True), encoding="utf-8")
    html_path.write_text(
        render_html_report(summary, anonymize=True, backend=backend, project=cfg.project),
        encoding="utf-8",
    )

    print(
        f"[done] backend={backend} posts={summary.total_posts} comments={summary.total_comments} "
        f"authors={summary.total_unique_authors} audited={summary.authors_audited} "
        f"flagged={summary.flagged_authors} ({summary.flagged_rate_pct}%) "
        f"url_pct={summary.url_bearing_comment_pct}% linkless_brand_pct={summary.linkless_brand_comment_pct}% "
        f"brands={len(summary.top_brands)} churn_edges={len(summary.churn_edges)}"
    )
    print(f"[out]  {json_path}")
    print(f"[out]  {md_path}")
    print(f"[out]  {html_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
