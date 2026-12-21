"""Command-line interface for Unshill."""

from __future__ import annotations

import json
import os
import pathlib
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import click
import uvicorn

from .analysis import run_cohort_audit
from .api import create_app
from .bench import (
    export_candidates_jsonl,
    mine_real_annotation_candidates,
    render_benchmark_latex,
    render_benchmark_markdown,
    run_benchmark_suite,
    write_seed_benchmark_files,
)
from .config import ProvenanceConfig, load_config
from .models import CommentRecord, PostRecord
from .providers import (
    HackerNewsAlgoliaProvider,
    OfficialRedditOAuthProvider,
    ProviderError,
    RFRArchiveProvider,
)
from .reporting import render_html_report, render_markdown_report
from .storage import open_store, resolve_database_target


def _fetch_comment_trees_concurrent(
    posts: list[PostRecord],
    *,
    provider_name: str = "hn-algolia",
    max_workers: int = 4,
) -> tuple[list[CommentRecord], list[str], int]:
    """Fetch nested comment trees concurrently using worker-local policy-compliant HTTP clients."""
    if not posts:
        return [], [], 0

    all_comments: list[CommentRecord] = []
    fetched_post_ids: list[str] = []
    requests_made = 0

    def _worker(post: PostRecord) -> tuple[str, list[CommentRecord], int]:
        if provider_name == "reddit-oauth":
            with OfficialRedditOAuthProvider() as client:
                cs = client.fetch_post_comments(post.permalink)
                return post.id, cs, client.requests_made
        with HackerNewsAlgoliaProvider() as client:
            cs = client.fetch_post_comments(post.permalink)
            return post.id, cs, client.requests_made

    workers = max(1, min(max_workers, len(posts)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        future_map = {pool.submit(_worker, p): p for p in posts}
        for fut in as_completed(future_map):
            post = future_map[fut]
            try:
                pid, cs, reqs = fut.result()
                all_comments.extend(cs)
                fetched_post_ids.append(pid)
                requests_made += reqs
            except ProviderError as exc:
                click.echo(f"[warn] comments r/{post.subreddit}/{post.id} failed: {exc}", err=True)

    return all_comments, fetched_post_ids, requests_made


def _mask_dsn(target: str) -> str:
    if target.startswith(("postgresql://", "postgres://")) and "@" in target:
        scheme, rest = target.split("://", 1)
        creds, host = rest.rsplit("@", 1)
        user = creds.split(":", 1)[0]
        return f"{scheme}://{user}:***@{host}"
    return target


@click.group()
def main() -> None:
    """Unshill -- Anti-astroturfing Reddit market intelligence and provenance auditor."""


@main.command()
def doctor() -> None:
    """Check local runtime, storage backend, and configured compliant data providers (never prints secrets)."""
    reddit_oauth_ready = bool(
        os.environ.get("REDDIT_CLIENT_ID", "").strip()
        and os.environ.get("REDDIT_CLIENT_SECRET", "").strip()
    )
    try:
        import zstandard  # noqa: F401

        zst_ready = True
    except ImportError:
        zst_ready = False

    try:
        import duckdb  # noqa: F401

        parquet_ready = True
    except ImportError:
        parquet_ready = False

    try:
        import psycopg  # noqa: F401

        pg_ready = True
    except ImportError:
        pg_ready = False

    resolved_db = resolve_database_target()
    rfr_formats = [".jsonl", ".jsonl.gz"]
    if zst_ready:
        rfr_formats.append(".zst")
    if parquet_ready:
        rfr_formats.append(".parquet")
    status = {
        "storage": {
            "default_target": _mask_dsn(resolved_db),
            "postgresql_driver": "ready (psycopg v3)" if pg_ready else "missing",
            "sqlite_wal": "ready",
        },
        "providers": {
            "hn_algolia": "ready (public Hacker News Algolia API)",
            "rfr_archive": f"ready ({', '.join(rfr_formats)})",
            "reddit_oauth": (
                "ready (official OAuth2 credentials configured)"
                if reddit_oauth_ready
                else "optional (requires official REDDIT_CLIENT_ID + REDDIT_CLIENT_SECRET)"
            ),
        },
    }
    click.echo(json.dumps(status, indent=2))


@main.command()
@click.option(
    "--provider",
    type=click.Choice(["hn-algolia", "rfr-archive", "reddit-oauth"]),
    default="hn-algolia",
    show_default=True,
)
@click.option("--subreddit", default="ask_hn", show_default=True, help="Target subreddit or HN tag (ask_hn/show_hn/story).")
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
@click.option("--max-workers", type=int, default=4, show_default=True)
@click.option(
    "--archive-posts",
    type=click.Path(exists=True, path_type=pathlib.Path),
    default=None,
    help="Authorized Reddit for Researchers (RFR) BigQuery posts export (.jsonl/.jsonl.gz/.zst/.parquet).",
)
@click.option(
    "--archive-comments",
    type=click.Path(exists=True, path_type=pathlib.Path),
    default=None,
    help="Authorized Reddit for Researchers (RFR) BigQuery comments export (.jsonl/.jsonl.gz/.zst/.parquet).",
)
@click.option(
    "--db",
    type=str,
    default=None,
    help="PostgreSQL DSN or SQLite file path (defaults to UNSHILL_DATABASE_URL or data/unshill.db).",
)
def ingest(
    provider: str,
    subreddit: str,
    sort: str,
    period: str,
    limit: int,
    with_comments: int,
    max_workers: int,
    archive_posts: pathlib.Path | None,
    archive_comments: pathlib.Path | None,
    db: str | None,
) -> None:
    """Ingest posts and nested comment trees from compliant live or RFR archive providers."""
    started = time.time()
    target = resolve_database_target(db)
    with open_store(target) as store:
        if provider in ("hn-algolia", "reddit-oauth"):
            client_ctx = OfficialRedditOAuthProvider() if provider == "reddit-oauth" else HackerNewsAlgoliaProvider()
            with client_ctx as client:
                try:
                    posts = client.fetch_subreddit_posts(
                        subreddit, sort=sort, period=period, limit=limit
                    )
                except ProviderError as exc:
                    raise click.ClickException(str(exc)) from exc
                n_posts = store.upsert_posts(posts)
                list_reqs = client.requests_made

            already_fetched = store.fetched_post_ids_with_comments()
            rich_posts = sorted(
                [
                    p
                    for p in posts
                    if p.permalink and p.num_comments > 0 and p.id not in already_fetched
                ],
                key=lambda p: -p.num_comments,
            )[: max(0, with_comments)]
            cs, _, tree_reqs = _fetch_comment_trees_concurrent(
                rich_posts, provider_name=provider, max_workers=max_workers
            )
            n_comments = store.upsert_comments(cs)

            store.record_run(
                started_utc=started,
                provider=provider,
                scope=f"{provider}:{subreddit}:{sort}",
                posts_ingested=n_posts,
                comments_ingested=n_comments,
                meta={"requests_made": list_reqs + tree_reqs},
            )
            click.echo(
                json.dumps(
                    {
                        "provider": provider,
                        "backend": store.backend_name,
                        "subreddit": subreddit,
                        "ingested_posts": n_posts,
                        "ingested_comments": n_comments,
                        "totals": store.counts(),
                        "target": _mask_dsn(target),
                    },
                    indent=2,
                )
            )
            return

        rfr = RFRArchiveProvider()
        n_posts = 0
        n_comments = 0
        sub_filter = {subreddit} if subreddit and subreddit != "all" else None
        if archive_posts:
            n_posts = store.upsert_posts(
                rfr.stream_posts(archive_posts, subreddits=sub_filter, limit=limit)
            )
        if archive_comments:
            n_comments = store.upsert_comments(
                rfr.stream_comments(archive_comments, subreddits=sub_filter, limit=limit * 20)
            )
        store.record_run(
            started_utc=started,
            provider=provider,
            scope=f"rfr-archive:{subreddit}",
            posts_ingested=n_posts,
            comments_ingested=n_comments,
        )
        click.echo(
            json.dumps(
                {
                    "provider": provider,
                    "backend": store.backend_name,
                    "subreddit": subreddit,
                    "ingested_posts": n_posts,
                    "ingested_comments": n_comments,
                    "totals": store.counts(),
                    "target": _mask_dsn(target),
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
@click.option("--db", type=str, default=None, help="Override PostgreSQL DSN or SQLite path.")
@click.option("--skip-existing-comments/--refresh-comments", default=True, show_default=True)
def scan(config_path: pathlib.Path, db: str | None, skip_existing_comments: bool) -> None:
    """Execute a multi-community cohort scan using configured compliant providers (hn-algolia or reddit-oauth)."""
    cfg = load_config(config_path)
    target = resolve_database_target(db or cfg.database_url or os.environ.get("UNSHILL_DATABASE_URL") or cfg.db_path)
    provider_name = cfg.scan.provider
    if provider_name not in {"hn-algolia", "reddit-oauth"}:
        raise click.ClickException(
            f"Unsupported live scan provider '{provider_name}'. Use 'hn-algolia', 'reddit-oauth', "
            "or `unshill ingest --provider rfr-archive` for Reddit for Researchers exports."
        )
    started = time.time()
    total_new_posts = 0
    total_new_comments = 0
    total_requests = 0

    client_ctx = OfficialRedditOAuthProvider() if provider_name == "reddit-oauth" else HackerNewsAlgoliaProvider()
    with open_store(target) as store, client_ctx as client:
        fetched_ids = store.fetched_post_ids_with_comments() if skip_existing_comments else set()

        for sub in cfg.scan.subreddits:
            sub_posts: list[PostRecord] = []
            seen_sub_ids: set[str] = set()
            for sort in cfg.scan.sorts:
                try:
                    batch = client.fetch_subreddit_posts(
                        sub,
                        sort=sort,
                        period=cfg.scan.period,
                        limit=cfg.scan.posts_per_sort,
                    )
                except ProviderError as exc:
                    click.echo(f"[warn] {sub} ({sort}) failed: {exc}", err=True)
                    continue
                for post in batch:
                    if post.id not in seen_sub_ids:
                        seen_sub_ids.add(post.id)
                        sub_posts.append(post)

            total_new_posts += store.upsert_posts(sub_posts)

            candidates = sorted(
                [
                    p
                    for p in sub_posts
                    if p.permalink and p.num_comments > 0 and p.id not in fetched_ids
                ],
                key=lambda p: -p.num_comments,
            )[: cfg.scan.comment_trees_per_subreddit]

            cs, done_ids, reqs = _fetch_comment_trees_concurrent(
                candidates, provider_name=provider_name, max_workers=cfg.scan.max_workers
            )
            sub_comments = store.upsert_comments(cs)
            fetched_ids.update(done_ids)
            total_new_comments += sub_comments
            total_requests += reqs
            click.echo(
                f"[scan] {sub}: {len(sub_posts)} posts, {sub_comments} comments "
                f"({len(done_ids)}/{len(candidates)} trees)"
            )

        total_requests += client.requests_made
        store.record_run(
            started_utc=started,
            provider=provider_name,
            scope=f"cohort:{cfg.project}",
            posts_ingested=total_new_posts,
            comments_ingested=total_new_comments,
            meta={
                "subreddits": cfg.scan.subreddits,
                "requests_made": total_requests,
            },
        )
        click.echo(
            json.dumps(
                {
                    "project": cfg.project,
                    "backend": store.backend_name,
                    "target": _mask_dsn(target),
                    "requests_made": total_requests,
                    "totals": store.counts(),
                },
                indent=2,
            )
        )


@main.command()
@click.option("--db", type=str, default=None, help="PostgreSQL DSN or SQLite file path.")
@click.option("--min-activity", type=int, default=2, show_default=True)
@click.option("--flag-threshold", type=int, default=75, show_default=True)
@click.option("--json-out", type=click.Path(path_type=pathlib.Path), default=None)
def audit(
    db: str | None,
    min_activity: int,
    flag_threshold: int,
    json_out: pathlib.Path | None,
) -> None:
    """Run zero-LLM account-graph provenance, brand, churn, and signal audit."""
    with open_store(db) as store:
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
@click.option("--db", type=str, default=None, help="PostgreSQL DSN or SQLite file path.")
@click.option(
    "--format",
    "fmt",
    type=click.Choice(["md", "html"]),
    default="md",
    show_default=True,
    help="Output report format (Markdown or standalone interactive HTML).",
)
@click.option(
    "--out",
    type=click.Path(path_type=pathlib.Path),
    default=None,
    help="Output path (defaults to outputs/cohort_audit.md or .html).",
)
@click.option("--anonymize/--raw", default=True, show_default=True)
@click.option("--min-activity", type=int, default=2, show_default=True)
def report(
    db: str | None,
    fmt: str,
    out: pathlib.Path | None,
    anonymize: bool,
    min_activity: int,
) -> None:
    """Render an English Markdown or standalone interactive HTML audit report."""
    with open_store(db) as store:
        posts = store.list_posts()
        comments = store.list_comments()
        backend = store.backend_name

    summary = run_cohort_audit(posts, comments, config=ProvenanceConfig(min_activity=min_activity))
    out_path = out or pathlib.Path(f"outputs/cohort_audit.{fmt}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "html":
        rendered = render_html_report(summary, anonymize=anonymize, backend=backend)
        out_path.write_text(rendered, encoding="utf-8")
        click.echo(f"Wrote interactive HTML report to {out_path}")
    else:
        rendered = render_markdown_report(summary, anonymize=anonymize)
        out_path.write_text(rendered, encoding="utf-8")
        click.echo(f"Wrote Markdown report to {out_path}")


@main.command()
@click.option("--db", type=str, default=None, help="PostgreSQL DSN or SQLite file path.")
@click.option("--host", type=str, default="127.0.0.1", show_default=True)
@click.option("--port", type=int, default=8765, show_default=True)
@click.option("--anonymize/--raw", default=True, show_default=True)
def serve(db: str | None, host: str, port: int, anonymize: bool) -> None:
    """Launch the local FastAPI workbench UI and live thread diagnostic server."""
    target = resolve_database_target(db)
    click.echo(f"Starting Unshill Workbench on http://{host}:{port} (storage: {_mask_dsn(target)})")
    app = create_app(db_target=target, anonymize=anonymize)
    uvicorn.run(app, host=host, port=port, log_level="warning")


@main.group()
def bench() -> None:
    """Run UnshillBench baselines, ablations, and real-corpus candidate mining."""


@bench.command("build-seed")
@click.option(
    "--out-dir",
    type=click.Path(path_type=pathlib.Path),
    default=pathlib.Path("benchmarks"),
    show_default=True,
)
def bench_build_seed(out_dir: pathlib.Path) -> None:
    """Generate deterministic UnshillBench-Seed v0.1 JSONL benchmark files."""
    counts = write_seed_benchmark_files(out_dir)
    click.echo(json.dumps({"out_dir": str(out_dir), "counts": counts}, indent=2))


@bench.command("run")
@click.option(
    "--bench-dir",
    type=click.Path(exists=True, path_type=pathlib.Path),
    default=pathlib.Path("benchmarks"),
    show_default=True,
)
@click.option(
    "--out-dir",
    type=click.Path(path_type=pathlib.Path),
    default=pathlib.Path("outputs/bench"),
    show_default=True,
)
def bench_run(bench_dir: pathlib.Path, out_dir: pathlib.Path) -> None:
    """Execute full baseline, ablation, signal, and RAG contamination benchmark suite."""
    res = run_benchmark_suite(bench_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "unshillbench_results.json"
    md_path = out_dir / "unshillbench_results.md"
    tex_path = out_dir / "unshillbench_tables.tex"

    json_path.write_text(res.model_dump_json(indent=2), encoding="utf-8")
    md_path.write_text(render_benchmark_markdown(res), encoding="utf-8")
    tex_path.write_text(render_benchmark_latex(res), encoding="utf-8")

    click.echo(render_benchmark_markdown(res))
    click.echo(f"[out] {json_path}")
    click.echo(f"[out] {md_path}")
    click.echo(f"[out] {tex_path}")


@bench.command("mine")
@click.option("--db", type=str, default=None, help="PostgreSQL DSN or SQLite file path.")
@click.option(
    "--out",
    type=click.Path(path_type=pathlib.Path),
    default=pathlib.Path("data/unshillbench/real_candidates.jsonl"),
    show_default=True,
)
@click.option("--max-per-stratum", type=int, default=15, show_default=True)
def bench_mine(db: str | None, out: pathlib.Path, max_per_stratum: int) -> None:
    """Mine stratified, salted real-corpus candidates from PostgreSQL/SQLite for human labeling."""
    with open_store(db) as store:
        posts = store.list_posts()
        comments = store.list_comments()
        backend = store.backend_name

    cands = mine_real_annotation_candidates(posts, comments, max_per_stratum=max_per_stratum)
    n = export_candidates_jsonl(cands, out)
    click.echo(
        json.dumps(
            {
                "backend": backend,
                "exported_candidates": n,
                "out": str(out),
            },
            indent=2,
        )
    )
