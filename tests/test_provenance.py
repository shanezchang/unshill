"""Unit tests for account-graph provenance scoring, hard negatives, and SQLite WAL storage."""

from __future__ import annotations

import pathlib

from unshill.graph.provenance import compute_author_provenance
from unshill.miner.tree import extract_tree_signals
from unshill.models import CommentRecord, PostRecord
from unshill.providers.base import extract_domains
from unshill.store import UnshillStore, hash_author


def test_undisclosed_founder_self_promotion_is_flagged() -> None:
    posts = [
        PostRecord(
            id="p1",
            subreddit="SaaS",
            author="stealth_founder",
            title="I built fastlead.ai over the weekend",
            body="Launching my tool fastlead.ai for cold outreach.",
            created_utc=1_700_000_000,
            domains=extract_domains("I built fastlead.ai over the weekend"),
        )
    ]
    comments = [
        CommentRecord(
            id="c1",
            link_id="t3_other1",
            parent_id="t3_other1",
            subreddit="marketing",
            author="stealth_founder",
            body="Honestly just try fastlead.ai, it completely replaced Apollo for us and saved hours every week.",
            created_utc=1_700_086_400,
            domains=extract_domains("Honestly just try fastlead.ai"),
        ),
        CommentRecord(
            id="c2",
            link_id="t3_other2",
            parent_id="t3_other2",
            subreddit="sales",
            author="stealth_founder",
            body="We had the exact same problem and fastlead.ai solved it in 5 minutes.",
            created_utc=1_700_172_800,
            domains=extract_domains("fastlead.ai solved it"),
        ),
    ]
    res = compute_author_provenance(posts, comments, min_activity=2)
    assert len(res) == 1
    row = res[0]
    assert row.undisclosed_self_promo_hits == 2
    assert row.authenticity_score <= 55
    assert any(f.startswith("undisclosed_self_promo:") for f in row.flags)


def test_loyal_multi_community_fan_hard_negative_stays_high_score() -> None:
    comments = [
        CommentRecord(
            id="f1",
            link_id="t3_a",
            parent_id="t3_a",
            subreddit="PKMS",
            author="real_nerd",
            body="I really like obsidian.md for local notes, though sync pricing is a bit annoying.",
            created_utc=1_680_000_000,
            domains=["obsidian.md"],
        ),
        CommentRecord(
            id="f2",
            link_id="t3_b",
            parent_id="t3_b",
            subreddit="mechanicalkeyboards",
            author="real_nerd",
            body="Lubing tactile switches lightly works much better than over-lubing the stem legs.",
            created_utc=1_690_000_000,
            domains=[],
        ),
        CommentRecord(
            id="f3",
            link_id="t3_c",
            parent_id="t3_c",
            subreddit="cooking",
            author="real_nerd",
            body="Cast iron needs preheating on medium-low for five minutes before searing steak.",
            created_utc=1_700_000_000,
            domains=[],
        ),
        CommentRecord(
            id="f4",
            link_id="t3_d",
            parent_id="t3_d",
            subreddit="selfhosted",
            author="real_nerd",
            body="Pair obsidian.md with Syncthing if you want free cross-device markdown syncing.",
            created_utc=1_710_000_000,
            domains=["obsidian.md"],
        ),
    ]
    res = compute_author_provenance([], comments, min_activity=2)
    assert len(res) == 1
    assert res[0].authenticity_score >= 90
    assert res[0].flags == []


def test_store_wal_roundtrip_and_tree_signals(tmp_path: pathlib.Path) -> None:
    db = tmp_path / "test.db"
    post = PostRecord(
        id="p10",
        subreddit="SaaS",
        author="buyer_ops",
        title="Alternatives to Wiza?",
        body="Paying $200/mo and losing unused credits.",
        created_utc=1_790_000_000,
        num_comments=2,
        permalink="/r/SaaS/comments/p10/alternatives_to_wiza/",
    )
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
    ]

    with UnshillStore(db) as store:
        assert store.upsert_posts([post]) == 1
        assert store.upsert_comments(comments) == 2
        assert store.counts() == {"posts": 1, "comments": 2, "authors": 3}
        loaded_comments = store.list_comments("SaaS")

    signals = extract_tree_signals(loaded_comments)
    types = {s.signal_type for s in signals}
    assert {"churn_intent", "wtp_signal", "peer_dissent"} <= types
    assert hash_author("Real_Buyer", "salt123") == hash_author("real_buyer", "salt123")
    assert hash_author("real_buyer", "salt123").startswith("u_")
