"""Integration tests for storage backends, cohort audit, HTML/MD reports, and FastAPI workbench."""

from __future__ import annotations

import json
import os
import pathlib

import pytest
from fastapi.testclient import TestClient

from unshill.analysis import run_cohort_audit
from unshill.api import create_app
from unshill.config import load_config
from unshill.models import CommentRecord, PostRecord
from unshill.reporting import render_html_report, render_markdown_report
from unshill.storage import anonymize_domain, hash_author, open_store


def test_store_cohort_audit_reports_and_workbench_api(tmp_path: pathlib.Path) -> None:
    db = tmp_path / "cohort.db"
    posts = [
        PostRecord(
            id="p10",
            subreddit="SaaS",
            author="buyer_ops",
            title="Alternatives to Wiza?",
            body="Paying $200/mo and losing unused credits.",
            created_utc=1_790_000_000,
            num_comments=3,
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
            body="We switched from Wiza to Clay after paying $400/mo for our team of 8 because unused credits expired.",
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

    with open_store(db) as store:
        assert store.backend_name == "sqlite"
        assert store.upsert_posts(posts) == 1
        assert store.upsert_comments(comments) == 3
        assert store.counts() == {"posts": 1, "comments": 3, "authors": 3, "subreddits": 1}
        loaded_posts = store.list_posts()
        loaded_comments = store.list_comments()

    summary = run_cohort_audit(loaded_posts, loaded_comments)
    assert summary.tree_signal_counts["churn_intent"] == 1
    assert summary.tree_signal_counts["wtp_signal"] == 1
    assert summary.tree_signal_counts["peer_dissent"] == 1
    assert summary.linkless_brand_comment_pct > 0
    assert any(e.from_brand == "Wiza" and e.to_brand == "Clay" for e in summary.churn_edges)

    md = render_markdown_report(summary, anonymize=True, salt="test-salt")
    assert "real_buyer" not in md
    assert hash_author("real_buyer", "test-salt") in md
    assert anonymize_domain("Example.IO", "test-salt").startswith("vendor_")

    html = render_html_report(summary, anonymize=True, salt="test-salt", backend="sqlite")
    assert "window.__UNSHILL_BOOTSTRAP__" in html
    assert "real_buyer" not in html
    assert "Wiza" in html

    # FastAPI workbench endpoints
    app = create_app(db_target=db, anonymize=True, salt="test-salt")
    client = TestClient(app)
    assert client.get("/").status_code == 200
    assert client.get("/fonts/geist-latin.woff2").status_code == 200

    health = client.get("/api/health").json()
    assert health["status"] == "ok"
    assert health["backend"] == "sqlite"

    api_sum = client.get("/api/summary").json()
    assert api_sum["summary"]["total_posts"] == 1
    assert "real_buyer" not in str(api_sum)

    diag = client.post(
        "/api/diagnose",
        json={
            "mode": "snippet",
            "subreddit": "sales",
            "text": "u/ops: We switched from Apollo to Smartlead after paying $300/mo.",
        },
    ).json()
    assert diag["verdict"] == "Clean Signal"
    assert ["Apollo", "Smartlead"] in diag["churn_pairs"]


def test_blinded_human_calibration_workbench_endpoints(tmp_path: pathlib.Path) -> None:
    db = tmp_path / "cal.db"
    cal_dir = tmp_path / "cal"
    cal_dir.mkdir()
    queue_rows = [
        {"case_id": "cal_001", "author_hash": "u_aaa", "posts_count": 3, "comments_count": 0, "duplicate_titles": 2, "burst_24h_posts": 2, "subreddits": {"SaaS": 3}, "external_domains": {}, "brand_mentions": {"Klaviyo": 3}, "snippets": ["[POST r/SaaS] Try Klaviyo"]},
        {"case_id": "cal_002", "author_hash": "u_bbb", "posts_count": 1, "comments_count": 4, "duplicate_titles": 0, "burst_24h_posts": 0, "subreddits": {"webdev": 5}, "external_domains": {}, "brand_mentions": {}, "snippets": ["[COMMENT r/webdev] Normal debugging help."]},
    ]
    (cal_dir / "human_calibration_60.jsonl").write_text(
        "\n".join(json.dumps(r) for r in queue_rows) + "\n", encoding="utf-8"
    )
    (cal_dir / "human_calibration_60_key.json").write_text(
        json.dumps(
            {
                "cal_001": {"mod_proxy_label": True, "judge_a_label": True, "judge_b_label": True, "jury_consensus": True, "unshill_pred": True, "unshill_prob": 0.91},
                "cal_002": {"mod_proxy_label": False, "judge_a_label": False, "judge_b_label": False, "jury_consensus": False, "unshill_pred": False, "unshill_prob": 0.08},
            }
        ),
        encoding="utf-8",
    )

    app = create_app(db_target=db, calibration_dir=cal_dir)
    client = TestClient(app)
    assert client.get("/annotate").status_code == 200
    q = client.get("/api/annotate/queue").json()
    assert len(q["items"]) == 2
    assert "unshill_pred" not in str(q)

    assert client.post("/api/annotate/label", json={"case_id": "cal_001", "label": "promo"}).status_code == 200
    assert client.post("/api/annotate/label", json={"case_id": "cal_002", "label": "organic"}).status_code == 200

    rep = client.get("/api/annotate/report").json()
    assert rep["decisive_human_labels"] == 2
    assert rep["human_vs_mod"]["agreement_pct"] == 100.0
    assert rep["human_vs_jury"]["cohen_kappa"] == 1.0
    assert rep["unshill_on_human"]["f1_pct"] == 100.0


def test_3class_multi_annotator_double_blind_iaa_and_import(tmp_path: pathlib.Path) -> None:
    db = tmp_path / "cal3.db"
    cal_dir = tmp_path / "cal3"
    cal_dir.mkdir()
    rows = [
        {"case_id": "aud_001", "tier": "iaa_core_60", "author_hash": "u_001", "posts_count": 4, "comments_count": 1, "unique_subreddits": 2, "span_days": 12.0, "duplicate_titles": 2, "burst_24h_posts": 2, "subreddits": {"SaaS": 5}, "external_domains": {"spam.example": 4}, "brand_mentions": {}, "snippets": ["[POST r/SaaS] Stealth drop"]},
        {"case_id": "aud_002", "tier": "iaa_core_60", "author_hash": "u_002", "posts_count": 3, "comments_count": 1, "unique_subreddits": 3, "span_days": 20.0, "duplicate_titles": 0, "burst_24h_posts": 0, "subreddits": {"SideProject": 3}, "external_domains": {}, "brand_mentions": {}, "snippets": ["[POST r/SideProject] Disclosure: I built this"]},
        {"case_id": "aud_003", "tier": "iaa_core_60", "author_hash": "u_003", "posts_count": 1, "comments_count": 5, "unique_subreddits": 4, "span_days": 120.0, "duplicate_titles": 0, "burst_24h_posts": 0, "subreddits": {"webdev": 4}, "external_domains": {}, "brand_mentions": {}, "snippets": ["[COMMENT r/webdev] Organic reply"]},
    ]
    (cal_dir / "human_audit_150_3class.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    (cal_dir / "human_audit_150_3class_key.json").write_text(
        json.dumps(
            {
                "aud_001": {"author": "a1", "tier": "iaa_core_60", "judge_a_label": True, "judge_b_label": True, "jury_consensus": True, "unshill_pred": True, "unshill_prob": 0.92},
                "aud_002": {"author": "a2", "tier": "iaa_core_60", "judge_a_label": True, "judge_b_label": True, "jury_consensus": True, "unshill_pred": False, "unshill_prob": 0.06},
                "aud_003": {"author": "a3", "tier": "iaa_core_60", "judge_a_label": False, "judge_b_label": False, "jury_consensus": False, "unshill_pred": False, "unshill_prob": 0.02},
            }
        ),
        encoding="utf-8",
    )

    app = create_app(db_target=db, calibration_dir=cal_dir)
    client = TestClient(app)
    q1 = client.get("/api/annotate/queue?annotator=ann1").json()
    assert q1["mode"] == "3class"
    assert len(q1["items"]) == 3
    assert "unshill_pred" not in str(q1)

    for cid, lbl in [("aud_001", "undisclosed_promo"), ("aud_002", "disclosed_founder"), ("aud_003", "organic")]:
        assert client.post("/api/annotate/label", json={"case_id": cid, "label": lbl, "annotator_id": "ann1"}).status_code == 200

    # Peer 2 stays strictly blind to Peer 1's labels
    q2 = client.get("/api/annotate/queue?annotator=ann2").json()
    assert q2["labels"] == {}

    # Import Peer 2 + Peer 3 offline JSON exports to verify pairwise Cohen's kappa and 3-way Fleiss' kappa
    imp2 = client.post(
        "/api/annotate/import",
        json={"annotator_id": "ann2", "labels": {"aud_001": {"label": "undisclosed_promo"}, "aud_002": {"label": "disclosed_founder"}, "aud_003": {"label": "organic"}}},
    )
    assert imp2.status_code == 200
    imp3 = client.post(
        "/api/annotate/import",
        json={"annotator_id": "ann3", "labels": {"aud_001": {"label": "undisclosed_promo"}, "aud_002": {"label": "disclosed_founder"}, "aud_003": {"label": "organic"}}},
    )
    assert imp3.status_code == 200

    rep = client.get("/api/annotate/report?annotator=ann1").json()
    assert rep["mode"] == "3class"
    assert len(rep["per_annotator"]) == 3
    assert rep["pairwise_human_iaa"][0]["kappa_3class"] == 1.0
    assert rep["fleiss_kappa_3class"] == 1.0
    assert rep["strict_undisclosed_only"]["unshill_zero_shot"]["f1_pct"] == 100.0
    assert rep["broad_all_commercial"]["jury_consensus"]["f1_pct"] == 100.0


def test_commercial_cohort_yaml_config_loads() -> None:
    root = pathlib.Path(__file__).resolve().parents[1]
    cfg = load_config(root / "configs" / "commercial_cohort.yaml")
    assert len(cfg.scan.subreddits) == 8
    assert cfg.scan.provider == "rfr-archive"
    assert cfg.scan.filter_keywords_to_cohort is True


def test_postgres_store_roundtrip_when_dsn_provided() -> None:
    dsn = os.environ.get("UNSHILL_TEST_PG_DSN", "").strip()
    if not dsn:
        pytest.skip("Set UNSHILL_TEST_PG_DSN to run live PostgreSQL integration checks.")
    with open_store(dsn) as store:
        assert store.backend_name == "postgresql"
        counts = store.counts()
        assert {"posts", "comments", "authors", "subreddits"}.issubset(counts.keys())
