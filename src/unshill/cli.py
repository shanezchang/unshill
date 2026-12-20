"""Command-line interface for Unshill."""

from __future__ import annotations

import json
import os
import pathlib
import time

import click

from .analysis import run_cohort_audit
from .config import ProvenanceConfig, load_config
from .providers import ArcticShiftArchiveProvider, EnsembleDataProvider, ProviderError
from .reporting import render_markdown_report
from .storage import SQLiteStore


@click.group()
def main() -> None:
    """Unshill -- Anti-astroturfing Reddit market intelligence and provenance auditor."""


@main.command()
def doctor() -> None:
    """Check local runtime and configured data providers (never prints secret tokens)."""
    ed_ready = bool(os.environ.get("ENSEMBLEDATA_API_TOKEN", "").strip())
    reddit_ready = bool(
        os.environ.get("REDDIT_CLIENT_ID", "").strip()
        and os.environ.get("REDDIT_CLIENT_SECRET", "").strip()
    )
    try:
        import zstandard  # noqa: F401

        zst_ready = True
    except ImportError:
        zst_ready = False

    status = {
        "providers": {
            "ensembledata_live": "ready" if ed_ready else "missing ENSEMBLEDATA_API_TOKEN",
            "arctic_shift_archive": (
                "ready (.jsonl + .zst)"
                if zst_ready
                else "ready (.jsonl only; install --extra archive for .zst)"
            ),
            "reddit_oauth": "ready" if reddit_ready else "optional (not configured)",
        }
    }
    click.echo(json.dumps(status, indent=2))


@main.command()
@click.option("--provider", type=click.Choice(["ensembledata", "archive"]), default="ensembledata")
@click.option("--subreddit", required=True, help="Target subreddit name (without r/).")
@click.option("--sort", type=click.Choice(["new", "hot", "top", "rising"]), default="new")
@click.option(
    "--period", type=click.Choice(["hour", "day", "week", "month", "year", "all"]), default="week"
)
@click.option("--limit", type=int, default=25, show_default=True)
@click.option(
    "--with-comments",
    type=int,
    default=5,
    show_default=True,
    help="Top N posts (by comment count) to fetch full nested comment trees for.",
)
@click.option(
    "--archive-posts",
    type=click.Path(exists=True, path_type=pathlib.Path),
    default=None,
    help="Offline Arctic Shift posts .jsonl/.zst path.",
)
@click.option(
    "--archive-comments",
    type=click.Path(exists=True, path_type=pathlib.Path),
    default=None,
    help="Offline Arctic Shift comments .jsonl/.zst path.",
)
@click.option(
    "--db",
    type=click.Path(path_type=pathlib.Path),
    default=pathlib.Path("data/unshill.db"),
    show_default=True,
)
def ingest(
    provider: str,
    subreddit: str,
    sort: str,
    period: str,
    limit: int,
    with_comments: int,
    archive_posts: pathlib.Path | None,
    archive_comments: pathlib.Path | None,
    db: pathlib.Path,
) -> None:
    """Ingest a single subreddit's posts and nested comment trees into SQLite WAL storage."""
    started = time.time()
    with SQLiteStore(db) as store:
        if provider == "ensembledata":
            with EnsembleDataProvider() as ed:
                try:
                    posts = ed.fetch_subreddit_posts(
                        subreddit, sort=sort, period=period, limit=limit
                    )
                except ProviderError as exc:
                    raise click.ClickException(str(exc)) from exc
                n_posts = store.upsert_posts(posts)

                already_fetched = store.fetched_post_ids_with_comments()
                n_comments = 0
                rich_posts = sorted(
                    [
                        p
                        for p in posts
                        if p.permalink and p.num_comments > 0 and p.id not in already_fetched
                    ],
                    key=lambda p: -p.num_comments,
                )[: max(0, with_comments)]
                for p in rich_posts:
                    try:
                        cs = ed.fetch_post_comments(p.permalink)
                        n_comments += store.upsert_comments(cs)
                    except ProviderError as exc:
                        click.echo(f"[warn] skipped comments for {p.id}: {exc}", err=True)

                store.record_run(
                    started_utc=started,
                    provider=provider,
                    scope=f"r/{subreddit}:{sort}",
                    posts_ingested=n_posts,
                    comments_ingested=n_comments,
                    meta={"requests_made": ed.requests_made},
                )
            click.echo(
                json.dumps(
                    {
                        "provider": provider,
                        "subreddit": subreddit,
                        "ingested_posts": n_posts,
                        "ingested_comments": n_comments,
                        "totals": store.counts(),
                        "db": str(db),
                    },
                    indent=2,
                )
            )
            return

        arc = ArcticShiftArchiveProvider()
        n_posts = 0
        n_comments = 0
        if archive_posts:
            n_posts = store.upsert_posts(
                arc.stream_posts(archive_posts, subreddits={subreddit}, limit=limit)
            )
        if archive_comments:
            n_comments = store.upsert_comments(
                arc.stream_comments(archive_comments, subreddits={subreddit}, limit=limit * 20)
            )
        store.record_run(
            started_utc=started,
            provider=provider,
            scope=f"archive:r/{subreddit}",
            posts_ingested=n_posts,
            comments_ingested=n_comments,
        )
        click.echo(
            json.dumps(
                {
                    "provider": provider,
                    "subreddit": subreddit,
                    "ingested_posts": n_posts,
                    "ingested_comments": n_comments,
                    "totals": store.counts(),
                    "db": str(db),
                },
                indent=2,
            )
        )


@main.command()
@click.option(
    "--config",
    "config_path",
    required=True,
    type=click.Path(exists=True, path_type=pathlib.Path),
    help="Path to declarative YAML cohort scan configuration.",
)
@click.option("--skip-existing-comments/--refresh-comments", default=True, show_default=True)
def scan(config_path: pathlib.Path, skip_existing_comments: bool) -> None:
    """Execute a multi-subreddit cohort scan defined in a YAML configuration."""
    cfg = load_config(config_path)
    started = time.time()
    total_new_posts = 0
    total_new_comments = 0

    with SQLiteStore(cfg.db_path) as store, EnsembleDataProvider() as ed:
        fetched_ids = store.fetched_post_ids_with_comments() if skip_existing_comments else set()

        for sub in cfg.scan.subreddits:
            sub_posts = []
            seen_sub_ids: set[str] = set()
            for sort in cfg.scan.sorts:
                try:
                    batch = ed.fetch_subreddit_posts(
                        sub,
                        sort=sort,
                        period=cfg.scan.period,
                        limit=cfg.scan.posts_per_sort,
                    )
                except ProviderError as exc:
                    click.echo(f"[warn] r/{sub} ({sort}) failed: {exc}", err=True)
                    continue
                for post in batch:
                    if post.id not in seen_sub_ids:
                        seen_sub_ids.add(post.id)
                        sub_posts.append(post)

            n_p = store.upsert_posts(sub_posts)
            total_new_posts += n_p

            candidates = sorted(
                [
                    p
                    for p in sub_posts
                    if p.permalink and p.num_comments > 0 and p.id not in fetched_ids
                ],
                key=lambda p: -p.num_comments,
            )[: cfg.scan.comment_trees_per_subreddit]

            sub_comments = 0
            for post in candidates:
                try:
                    cs = ed.fetch_post_comments(post.permalink)
                    sub_comments += store.upsert_comments(cs)
                    fetched_ids.add(post.id)
                except ProviderError as exc:
                    click.echo(f"[warn] comments r/{sub}/{post.id} failed: {exc}", err=True)

            total_new_comments += sub_comments
            click.echo(
                f"[scan] r/{sub}: {len(sub_posts)} posts, {sub_comments} comments "
                f"({len(candidates)} trees)"
            )

        for kw in cfg.scan.keyword_queries:
            try:
                kw_posts = ed.search_posts(
                    kw,
                    sort="relevance",
                    period=cfg.scan.keyword_period,
                    limit=cfg.scan.keyword_limit,
                )
            except ProviderError as exc:
                click.echo(f"[warn] keyword '{kw}' failed: {exc}", err=True)
                continue
            total_new_posts += store.upsert_posts(kw_posts)

            kw_cands = sorted(
                [
                    p
                    for p in kw_posts
                    if p.permalink and p.num_comments > 0 and p.id not in fetched_ids
                ],
                key=lambda p: -p.num_comments,
            )[: cfg.scan.keyword_comment_trees]

            kw_comments = 0
            for post in kw_cands:
                try:
                    cs = ed.fetch_post_comments(post.permalink)
                    kw_comments += store.upsert_comments(cs)
                    fetched_ids.add(post.id)
                except ProviderError as exc:
                    click.echo(f"[warn] kw comments {post.id} failed: {exc}", err=True)
            total_new_comments += kw_comments
            click.echo(
                f"[keyword] '{kw}': {len(kw_posts)} posts, {kw_comments} comments "
                f"({len(kw_cands)} trees)"
            )

        store.record_run(
            started_utc=started,
            provider=cfg.scan.provider,
            scope=f"cohort:{cfg.project}",
            posts_ingested=total_new_posts,
            comments_ingested=total_new_comments,
            meta={
                "subreddits": cfg.scan.subreddits,
                "keywords": cfg.scan.keyword_queries,
                "requests_made": ed.requests_made,
            },
        )
        click.echo(
            json.dumps(
                {
                    "project": cfg.project,
                    "db": cfg.db_path,
                    "requests_made": ed.requests_made,
                    "totals": store.counts(),
                },
                indent=2,
            )
        )


@main.command()
@click.option(
    "--db",
    type=click.Path(exists=True, path_type=pathlib.Path),
    default=pathlib.Path("data/unshill.db"),
    show_default=True,
)
@click.option("--min-activity", type=int, default=2, show_default=True)
@click.option("--flag-threshold", type=int, default=75, show_default=True)
@click.option("--json-out", type=click.Path(path_type=pathlib.Path), default=None)
def audit(
    db: pathlib.Path,
    min_activity: int,
    flag_threshold: int,
    json_out: pathlib.Path | None,
) -> None:
    """Run zero-LLM account-graph provenance, cluster, and comment-tree signal audit."""
    with SQLiteStore(db) as store:
        posts = store.list_posts()
        comments = store.list_comments()

    cfg = ProvenanceConfig(min_activity=min_activity, flag_score_threshold=flag_threshold)
    summary = run_cohort_audit(posts, comments, config=cfg)
    payload = summary.model_dump_json(indent=2)
    if json_out:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(payload, encoding="utf-8")
        click.echo(f"Wrote audit JSON to {json_out}")
    else:
        click.echo(payload)


@main.command()
@click.option(
    "--db",
    type=click.Path(exists=True, path_type=pathlib.Path),
    default=pathlib.Path("data/unshill.db"),
    show_default=True,
)
@click.option(
    "--out",
    type=click.Path(path_type=pathlib.Path),
    default=pathlib.Path("outputs/cohort_audit.md"),
    show_default=True,
)
@click.option("--anonymize/--raw", default=True, show_default=True)
@click.option("--min-activity", type=int, default=2, show_default=True)
def report(db: pathlib.Path, out: pathlib.Path, anonymize: bool, min_activity: int) -> None:
    """Render an English Markdown audit report from the local SQLite database."""
    with SQLiteStore(db) as store:
        posts = store.list_posts()
        comments = store.list_comments()

    summary = run_cohort_audit(posts, comments, config=ProvenanceConfig(min_activity=min_activity))
    md = render_markdown_report(summary, anonymize=anonymize)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md, encoding="utf-8")
    click.echo(f"Wrote Markdown report to {out}")
