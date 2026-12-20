"""Integration tests for config loading, SQLite WAL persistence, cohort audit, and reporting."""

from __future__ import annotations

import pathlib

from unshill.analysis import run_cohort_audit
from unshill.config import load_config
from unshill.models import CommentRecord, PostRecord
from unshill.reporting import render_markdown_report
from unshill.storage import SQLiteStore, anonymize_domain, hash_author


def test_store_cohort_audit_and_anonymized_markdown_report(tmp_path: pathlib.Path) -> None:
    db = tmp_path / "cohort.db"
    posts = [
        PostRecord(
            id="p10",
            subreddit="SaaS",
            author="buyer_ops",
            title="Alternatives to Wiza?",
            body="Paying $200/mo and losing unused credits.",
            created_utc=1_790_000_000,
            num_comments=2,
            permalink="/r/SaaS/comments/p10/alternatives_to_wiza/",
        )
    ]
    comments = [
        CommentRecord(
            id="c10",
            link_id="t3_p10",
            parent_id="t3_p10",
            subreddit="SaaS",
            author="real_buyer",
            body="We switched from Wiza after paying $400/mo for our team of 8 because unused credits expired.",
            created_utc=1_790_001_000,
            depth=0,
        ),
        CommentRecord(
            id="c11",
            link_id="t3_p10",
            parent_id="t1_c10",
            subreddit="SaaS",
            author="skeptic",
            body="Careful, the commenter above looks like undisclosed self-promo astroturfing.",
            created_utc=1_790_002_000,
            depth=1,
        ),
        CommentRecord(
            id="c12",
            link_id="t3_p10",
            parent_id="t3_p10",
            subreddit="SaaS",
            author="AutoModerator",
            body="Welcome! Please read our community rules: no self-promo or spam.",
            created_utc=1_790_000_050,
            depth=0,
        ),
    ]

    with SQLiteStore(db) as store:
        assert store.upsert_posts(posts) == 1
        assert store.upsert_comments(comments) == 3
        assert store.counts() == {"posts": 1, "comments": 3, "authors": 3, "subreddits": 1}
        loaded_posts = store.list_posts()
        loaded_comments = store.list_comments()

    summary = run_cohort_audit(loaded_posts, loaded_comments)
    assert summary.tree_signal_counts["churn_intent"] == 1
    assert summary.tree_signal_counts["wtp_signal"] == 1
    assert summary.tree_signal_counts["peer_dissent"] == 1

    md = render_markdown_report(summary, anonymize=True, salt="test-salt")
    assert "real_buyer" not in md
    assert hash_author("real_buyer", "test-salt") in md
    assert anonymize_domain("Example.IO", "test-salt").startswith("vendor_")


def test_commercial_cohort_yaml_config_loads() -> None:
    root = pathlib.Path(__file__).resolve().parents[1]
    cfg = load_config(root / "configs" / "commercial_cohort.yaml")
    assert len(cfg.scan.subreddits) == 8
    assert cfg.scan.provider == "ensembledata"
