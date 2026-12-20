"""Command-line interface for Unshill."""

from __future__ import annotations

import json
import os
import pathlib

import click

from .graph.provenance import compute_author_provenance
from .miner.tree import extract_tree_signals
from .providers import ArcticShiftArchiveProvider, EnsembleDataProvider, ProviderError
from .store import UnshillStore


@click.group()
def main() -> None:
    """Unshill — Anti-astroturfing Reddit market intelligence & provenance auditor."""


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
            "arctic_shift_archive": "ready (.jsonl + .zst)" if zst_ready else "ready (.jsonl only; install --extra archive for .zst)",
            "reddit_oauth": "ready" if reddit_ready else "optional (not configured)",
        }
    }
    click.echo(json.dumps(status, indent=2))


@main.command()
@click.option("--provider", type=click.Choice(["ensembledata", "archive"]), default="ensembledata")
@click.option("--subreddit", required=True, help="Target subreddit name (without r/).")
@click.option("--sort", type=click.Choice(["new", "hot", "top", "rising"]), default="new")
@click.option("--period", type=click.Choice(["hour", "day", "week", "month", "year", "all"]), default="week")
@click.option("--limit", type=int, default=25, show_default=True)
@click.option("--with-comments", type=int, default=5, show_default=True, help="Top N posts (by comment count) to fetch full nested comment trees for.")
@click.option("--archive-posts", type=click.Path(exists=True, path_type=pathlib.Path), default=None, help="Offline Arctic Shift posts .jsonl/.zst path.")
@click.option("--archive-comments", type=click.Path(exists=True, path_type=pathlib.Path), default=None, help="Offline Arctic Shift comments .jsonl/.zst path.")
@click.option("--db", type=click.Path(path_type=pathlib.Path), default=pathlib.Path("data/unshill.db"), show_default=True)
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
    """Ingest subreddit posts and nested comment trees into local SQLite WAL storage."""
    with UnshillStore(db) as store:
        if provider == "ensembledata":
            ed = EnsembleDataProvider()
            try:
                posts = ed.fetch_subreddit_posts(subreddit, sort=sort, period=period, limit=limit)
            except ProviderError as exc:
                raise click.ClickException(str(exc)) from exc
            n_posts = store.upsert_posts(posts)

            n_comments = 0
            rich_posts = sorted(
                [p for p in posts if p.permalink and p.num_comments > 0],
                key=lambda p: -p.num_comments,
            )[: max(0, with_comments)]
            for p in rich_posts:
                try:
                    cs = ed.fetch_post_comments(p.permalink)
                    n_comments += store.upsert_comments(cs)
                except ProviderError as exc:
                    click.echo(f"[warn] skipped comments for {p.id}: {exc}", err=True)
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
@click.option("--db", type=click.Path(exists=True, path_type=pathlib.Path), default=pathlib.Path("data/unshill.db"), show_default=True)
@click.option("--min-activity", type=int, default=2, show_default=True)
@click.option("--flag-threshold", type=int, default=75, show_default=True)
def audit(db: pathlib.Path, min_activity: int, flag_threshold: int) -> None:
    """Run zero-LLM account-graph provenance & comment-tree signal audit."""
    with UnshillStore(db) as store:
        posts = store.list_posts()
        comments = store.list_comments()
        totals = store.counts()

    provenance = compute_author_provenance(posts, comments, min_activity=min_activity)
    score_map = {a.author: a.authenticity_score for a in provenance}
    signals = extract_tree_signals(comments, author_scores=score_map)
    flagged = [a for a in provenance if a.authenticity_score <= flag_threshold]

    summary = {
        "totals": totals,
        "authors_audited": len(provenance),
        "flagged_authors": len(flagged),
        "tree_signals": {
            "total": len(signals),
            "churn_intent": sum(1 for s in signals if s.signal_type == "churn_intent"),
            "wtp_signal": sum(1 for s in signals if s.signal_type == "wtp_signal"),
            "peer_dissent": sum(1 for s in signals if s.signal_type == "peer_dissent"),
        },
        "top_flagged_examples": [a.model_dump() for a in flagged[:10]],
        "sample_tree_signals": [s.model_dump() for s in signals[:8]],
    }
    click.echo(json.dumps(summary, ensure_ascii=False, indent=2))
