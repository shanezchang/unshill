"""Unit tests for policy-compliant RFRArchiveProvider, OfficialRedditOAuthProvider, and HackerNewsAlgoliaProvider."""

from __future__ import annotations

import gzip
import json
import pathlib

import pytest

from unshill.providers import (
    HackerNewsAlgoliaProvider,
    OfficialRedditOAuthProvider,
    ProviderError,
    RFRArchiveProvider,
)


def test_rfr_archive_provider_reads_bigquery_jsonl_and_gzip(tmp_path: pathlib.Path) -> None:
    posts_jsonl = tmp_path / "rfr_posts.jsonl"
    posts_jsonl.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "id": "p1",
                        "subreddit": "r/SaaS",
                        "author": "founder_a",
                        "title": "Show r/SaaS: launched MetricPipe",
                        "selftext": "Built https://metricpipe.io for telemetry.",
                        "score": 14,
                        "num_comments": 5,
                        "created_utc": "2026-06-01T12:00:00Z",
                        "permalink": "/r/SaaS/comments/p1/metricpipe/",
                        "url": "https://metricpipe.io",
                        "removed_by_category": None,
                    }
                ),
                json.dumps(
                    {
                        "id": "p2",
                        "subreddit": "cooking",
                        "author": "chef_b",
                        "title": "Cast iron seasoning",
                        "selftext": "Thin oil layer.",
                        "score": 9,
                        "num_comments": 2,
                        "created_utc": 1_780_000_000,
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    comments_gz = tmp_path / "rfr_comments.jsonl.gz"
    with gzip.open(comments_gz, "wt", encoding="utf-8") as fh:
        fh.write(
            json.dumps(
                {
                    "id": "c1",
                    "link_id": "t3_p1",
                    "parent_id": "t3_p1",
                    "subreddit": "SaaS",
                    "author": "founder_a",
                    "body": "Try MetricPipe for this workflow.",
                    "score": 3,
                    "created_utc": 1_780_001_000,
                }
            )
            + "\n"
        )

    rfr = RFRArchiveProvider()
    saas_posts = list(rfr.stream_posts(posts_jsonl, subreddits={"SaaS"}))
    assert len(saas_posts) == 1
    assert saas_posts[0].id == "p1"
    assert saas_posts[0].subreddit == "SaaS"
    assert saas_posts[0].source_provider == "rfr-archive"
    assert "metricpipe.io" in saas_posts[0].domains
    assert saas_posts[0].created_utc > 1_700_000_000

    comments = list(rfr.stream_comments(comments_gz, subreddits={"SaaS"}))
    assert len(comments) == 1
    assert comments[0].id == "c1"
    assert comments[0].author == "founder_a"


def test_official_reddit_oauth_requires_explicit_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("REDDIT_CLIENT_ID", raising=False)
    monkeypatch.delenv("REDDIT_CLIENT_SECRET", raising=False)
    with OfficialRedditOAuthProvider() as provider:
        assert provider.configured is False
        with pytest.raises(ProviderError, match="provider_disabled"):
            provider.fetch_subreddit_posts("SaaS")


def test_hn_algolia_invalid_item_id_raises() -> None:
    with HackerNewsAlgoliaProvider() as hn, pytest.raises(ProviderError, match="invalid_item_id"):
        hn.fetch_post_comments("not-a-valid-item")
