"""Reusable end-to-end research script: ingest cohort, audit provenance, export reports."""

from __future__ import annotations

import argparse
import pathlib
import sys

from unshill.analysis import run_cohort_audit
from unshill.config import load_config
from unshill.providers import EnsembleDataProvider, ProviderError
from unshill.reporting import render_markdown_report
from unshill.storage import SQLiteStore


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Unshill multi-subreddit cohort audit.")
    parser.add_argument(
        "--config",
        type=pathlib.Path,
        default=pathlib.Path("configs/commercial_cohort.yaml"),
        help="YAML cohort configuration path.",
    )
    parser.add_argument("--skip-ingest", action="store_true", help="Audit existing DB without API calls.")
    parser.add_argument(
        "--out-dir",
        type=pathlib.Path,
        default=pathlib.Path("outputs"),
        help="Directory for generated JSON and Markdown reports.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    with SQLiteStore(cfg.db_path) as store:
        if not args.skip_ingest:
            fetched_ids = store.fetched_post_ids_with_comments()
            with EnsembleDataProvider() as ed:
                for sub in cfg.scan.subreddits:
                    posts = []
                    seen: set[str] = set()
                    for sort in cfg.scan.sorts:
                        try:
                            batch = ed.fetch_subreddit_posts(
                                sub, sort=sort, period=cfg.scan.period, limit=cfg.scan.posts_per_sort
                            )
                        except ProviderError as exc:
                            print(f"[warn] r/{sub} ({sort}): {exc}", file=sys.stderr)
                            continue
                        for post in batch:
                            if post.id not in seen:
                                seen.add(post.id)
                                posts.append(post)
                    store.upsert_posts(posts)
                    cands = sorted(
                        [p for p in posts if p.permalink and p.num_comments > 0 and p.id not in fetched_ids],
                        key=lambda p: -p.num_comments,
                    )[: cfg.scan.comment_trees_per_subreddit]
                    c_total = 0
                    for post in cands:
                        try:
                            c_total += store.upsert_comments(ed.fetch_post_comments(post.permalink))
                            fetched_ids.add(post.id)
                        except ProviderError as exc:
                            print(f"[warn] r/{sub}/{post.id}: {exc}", file=sys.stderr)
                    print(f"[ok] r/{sub}: {len(posts)} posts, {c_total} comments ({len(cands)} trees)", flush=True)

                for kw in cfg.scan.keyword_queries:
                    try:
                        kw_posts = ed.search_posts(
                            kw, sort="relevance", period=cfg.scan.keyword_period, limit=cfg.scan.keyword_limit
                        )
                    except ProviderError as exc:
                        print(f"[warn] keyword '{kw}': {exc}", file=sys.stderr)
                        continue
                    store.upsert_posts(kw_posts)
                    cands = sorted(
                        [p for p in kw_posts if p.permalink and p.num_comments > 0 and p.id not in fetched_ids],
                        key=lambda p: -p.num_comments,
                    )[: cfg.scan.keyword_comment_trees]
                    c_total = 0
                    for post in cands:
                        try:
                            c_total += store.upsert_comments(ed.fetch_post_comments(post.permalink))
                            fetched_ids.add(post.id)
                        except ProviderError as exc:
                            print(f"[warn] kw/{post.id}: {exc}", file=sys.stderr)
                    print(f"[ok] keyword '{kw}': {len(kw_posts)} posts, {c_total} comments")

        posts = store.list_posts()
        comments = store.list_comments()

    summary = run_cohort_audit(posts, comments, config=cfg.provenance)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.out_dir / f"{cfg.project}_audit.json"
    md_path = args.out_dir / f"{cfg.project}_audit.md"
    json_path.write_text(summary.model_dump_json(indent=2), encoding="utf-8")
    md_path.write_text(render_markdown_report(summary, anonymize=True), encoding="utf-8")

    print(
        f"[done] posts={summary.total_posts} comments={summary.total_comments} "
        f"authors={summary.total_unique_authors} audited={summary.authors_audited} "
        f"flagged={summary.flagged_authors} ({summary.flagged_rate_pct}%)"
    )
    print(f"[out]  {json_path}")
    print(f"[out]  {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
