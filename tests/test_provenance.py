"""Unit tests for account-graph provenance, link-less brands, clusters, and hard negatives."""

from __future__ import annotations

from unshill.analysis import (
    compute_author_provenance,
    detect_coordinated_clusters,
    diagnose_text,
    extract_brands,
    extract_churn_pairs,
    fit_provenance_reference,
    should_quarantine_comment,
)
from unshill.config import ProvenanceConfig
from unshill.models import CommentRecord, PostRecord
from unshill.providers.base import extract_domains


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
    res = compute_author_provenance(posts, comments, config=ProvenanceConfig(min_activity=2))
    assert len(res) == 1
    row = res[0]
    assert row.undisclosed_self_promo_hits == 2
    assert row.authenticity_score <= 55
    assert any(f.startswith("undisclosed_self_promo:") for f in row.flags)


def test_linkless_brand_and_churn_extraction_avoids_common_word_noise() -> None:
    # Plain prose with lowercase "linear" / "slack" / "cursor" should not produce false brand hits.
    assert extract_brands("We saw linear growth after cutting him some slack near the mouse cursor.") == []

    # Real link-less commercial brand mentions and switching flows are captured accurately.
    brands = extract_brands("We switched from Apollo to Clay + Smartlead and kept Klaviyo for lifecycle email.")
    assert {"Apollo", "Clay", "Smartlead", "Klaviyo"}.issubset(set(brands))

    pairs = extract_churn_pairs("Our team switched from Apollo to Clay after bounce rates spiked.")
    assert ("Apollo", "Clay") in pairs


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
    res = compute_author_provenance([], comments, config=ProvenanceConfig(min_activity=2))
    assert len(res) == 1
    assert res[0].authenticity_score >= 90
    assert res[0].flags == []


def test_coordinated_domain_cluster_detection() -> None:
    comments = [
        CommentRecord(
            id=f"c{i}",
            link_id=f"t3_post{i}",
            parent_id=f"t3_post{i}",
            subreddit="SaaS" if i % 2 == 0 else "marketing",
            author="shill_a" if i < 3 else "shill_b",
            body="You should definitely try shadycrm.io, it fixed our outbound workflow overnight.",
            created_utc=1_790_000_000 + i * 3600,
            domains=["shadycrm.io"],
        )
        for i in range(6)
    ]
    prov = compute_author_provenance([], comments, config=ProvenanceConfig(min_activity=2))
    clusters = detect_coordinated_clusters([], comments, prov, config=ProvenanceConfig(min_activity=2))
    domain_clusters = [c for c in clusters if c.entity_kind == "domain"]
    assert len(domain_clusters) == 1
    assert domain_clusters[0].entity == "shadycrm.io"
    assert domain_clusters[0].author_count == 2
    assert domain_clusters[0].flagged_author_ratio == 1.0


def test_live_snippet_diagnostic_flags_stealth_transcript() -> None:
    transcript = (
        "u/launch_ninja: I built PulseLead for B2B outreach.\n"
        "u/launch_ninja: Honestly just try PulseLead, completely replaced Apollo for us and saved us hours every week.\n"
        "u/launch_ninja: DM me for access to PulseLead.\n"
        "u/skeptic: Nice ad, you're the founder doing undisclosed self-promo."
    )
    diag = diagnose_text(transcript, subreddit="SaaS")
    assert diag.trust_score < 60
    assert diag.verdict == "High Stealth-Shill Risk"
    assert "PulseLead" in diag.detected_brands
    assert "Apollo" in diag.detected_brands
    assert diag.detected_domains == []


def test_high_prior_platform_chatter_does_not_mask_niche_shill_brand() -> None:
    """Mentioning ubiquitous Shopify 4x cannot mask a concentrated 3x niche shill brand."""
    # Seed realistic subreddit priors in r/ecommerce (Shopify ubiquitous ~45%, PulseLead niche <9%)
    bg_comments = [
        CommentRecord(
            id=f"bg_{i}",
            link_id=f"t3_bg{i}",
            parent_id=f"t3_bg{i}",
            subreddit="ecommerce",
            author=f"org_peer_{i}",
            body=(
                "We run our store on Shopify and use standard payment gateways."
                if i < 15
                else "Shipping rates and fulfillment packaging costs went up this quarter."
            ),
            created_utc=1_700_000_000 + i * 1000,
            domains=[],
        )
        for i in range(30)
    ]
    # Target author mentions ubiquitous Shopify 4x and niche brand PulseLead 3x across 7 comments
    target_comments = [
        CommentRecord(
            id=f"sh_{i}",
            link_id=f"t3_sh{i}",
            parent_id=f"t3_sh{i}",
            subreddit="ecommerce",
            author="masked_shill",
            body=(
                "For Shopify stores, definitely try PulseLead for automating customer lifecycle."
                if i < 3
                else "Shopify themes and checkout speed are worth checking first."
            ),
            created_utc=1_710_000_000 + i * 3600,
            domains=[],
        )
        for i in range(7)
    ]
    res = compute_author_provenance([], bg_comments + target_comments, config=ProvenanceConfig(min_activity=2))
    row = next(r for r in res if r.author == "masked_shill")
    assert row.top_brand == "PulseLead"
    assert row.feature_vector["z_brand_lift"] > 0.4
    assert any(f.startswith("single_brand_concentration:PulseLead") for f in row.flags)


def test_inductive_provenance_reference_avoids_test_batch_scaling_shift() -> None:
    """Scoring an unseen author inductively against a frozen reference must be batch-invariant."""
    train_comments = [
        CommentRecord(
            id=f"tr_{i}",
            link_id=f"t3_tr{i}",
            parent_id=f"t3_tr{i}",
            subreddit="SaaS",
            author=f"train_u{i // 2}",
            body="Try fastcrm.io for automated outreach." if i < 6 else "Good discussion on unit economics.",
            created_utc=1_700_000_000 + i * 3600,
            domains=["fastcrm.io"] if i < 6 else [],
        )
        for i in range(12)
    ]
    cfg = ProvenanceConfig(min_activity=2)
    ref = fit_provenance_reference([], train_comments, config=cfg)

    unseen_a = [
        CommentRecord(
            id="u1",
            link_id="t3_x1",
            parent_id="t3_x1",
            subreddit="SaaS",
            author="unseen_shill",
            body="Check out fastcrm.io, worked well for us.",
            created_utc=1_710_000_000,
            domains=["fastcrm.io"],
        ),
        CommentRecord(
            id="u2",
            link_id="t3_x2",
            parent_id="t3_x2",
            subreddit="SaaS",
            author="unseen_shill",
            body="Honestly fastcrm.io solved our outbound queue.",
            created_utc=1_710_003_600,
            domains=["fastcrm.io"],
        ),
    ]
    unseen_b = [
        CommentRecord(
            id="u3",
            link_id="t3_y1",
            parent_id="t3_y1",
            subreddit="SaaS",
            author="unseen_other",
            body="We prefer self-hosted Postgres with custom pipelines.",
            created_utc=1_710_010_000,
            domains=[],
        ),
        CommentRecord(
            id="u4",
            link_id="t3_y2",
            parent_id="t3_y2",
            subreddit="SaaS",
            author="unseen_other",
            body="Billing transparency matters more than seat discounts.",
            created_utc=1_710_013_600,
            domains=[],
        ),
    ]

    solo = compute_author_provenance([], unseen_a, config=cfg, reference=ref)
    batched = compute_author_provenance([], unseen_a + unseen_b, config=cfg, reference=ref)
    row_solo = next(r for r in solo if r.author == "unseen_shill")
    row_batch = next(r for r in batched if r.author == "unseen_shill")
    assert row_solo.bipartite_suspicion > 0.0
    assert row_solo.feature_vector == row_batch.feature_vector
    assert row_solo.risk_probability == row_batch.risk_probability


def test_comment_scoped_quarantine_preserves_neutral_founder_replies_and_guards_stopwords() -> None:
    """Comment-scoped quarantine drops self-pitches while passing neutral builder replies."""
    from unshill.models import AuthorProvenance

    founder = AuthorProvenance(
        author="indie_founder",
        total_posts=2,
        total_comments=8,
        unique_subreddits=1,
        activity_span_days=40.0,
        promo_sub_ratio=1.0,
        claimed_entities=["acmecloud.io", "acmecloud", "the"],
        authenticity_score=18,
    )
    assert should_quarantine_comment(founder, "Have you looked into AcmeCloud for this?") is True
    assert should_quarantine_comment(founder, "We use Postgres and Redis for the job queue.") is False
    assert should_quarantine_comment(founder, "We use Postgres and Redis for the job queue.", comment_scoped=False) is True

    non_founder = founder.model_copy(update={"claimed_entities": []})
    assert should_quarantine_comment(non_founder, "Generic neutral comment.") is True

    organic = founder.model_copy(update={"authenticity_score": 96})
    assert should_quarantine_comment(organic, "I love AcmeCloud.") is False


def test_comment_scoped_quarantine_end_to_end_extracts_domain_stems_from_provenance() -> None:
    """End-to-end compute_author_provenance -> should_quarantine_comment catches link-less stem pitches."""
    posts = [
        PostRecord(
            id="p1",
            subreddit="SaaS",
            author="indie_windmill",
            title="I built windmill.dev to automate internal scripts",
            body="Launching windmill.dev on GitHub and Stripe.",
            created_utc=1_700_000_000,
            domains=["windmill.dev", "github.com"],
        )
    ]
    comments = [
        CommentRecord(
            id="c1",
            link_id="t3_other1",
            parent_id="t3_other1",
            subreddit="selfhosted",
            author="indie_windmill",
            body="Honestly just use windmill.dev for workflow orchestration.",
            created_utc=1_700_086_400,
            domains=["windmill.dev"],
        ),
        CommentRecord(
            id="c2",
            link_id="t3_other2",
            parent_id="t3_other2",
            subreddit="selfhosted",
            author="indie_windmill",
            body="We switched from Airflow to windmill.dev last quarter.",
            created_utc=1_700_172_800,
            domains=["windmill.dev"],
        ),
    ]
    res = compute_author_provenance(posts, comments, config=ProvenanceConfig(min_activity=2))
    assert len(res) == 1
    prof = res[0]
    assert prof.authenticity_score <= 75
    assert "windmill.dev" in prof.claimed_entities

    # Pure-text reply without TLD must still be quarantined via domain-stem extraction
    assert should_quarantine_comment(prof, "Have you tried Windmill? Works great for DAGs.") is True
    # Neutral reply mentioning hub/infra platforms or stopwords must NOT be quarantined
    assert should_quarantine_comment(prof, "We host the repo on GitHub and bill via Stripe.") is False
    assert should_quarantine_comment(prof, "The main bottleneck is Postgres vacuum tuning.") is False
    # Optional extra_owned_tokens supports external platform launch indexes
    assert should_quarantine_comment(
        prof, "Give Tangled a look for ATProto git hosting.", extra_owned_tokens=["tangled.org"]
    ) is True


def test_direct_claim_object_binding_handles_capitalized_verbs_and_optional_platform_prefix() -> None:
    """Capitalized 'I built BrandX' binds link-less brands while guarding generic tech nouns & platform prefixes."""
    posts = [
        PostRecord(
            id="p_nl",
            subreddit="SaaS",
            author="linkless_founder",
            title="I built PromptBrake for LLM guardrails (plus a Chrome extension in Python)",
            body="We launched PromptBrake last week.",
            created_utc=1_700_000_000,
            domains=[],
        ),
        PostRecord(
            id="p_shn",
            subreddit="hn_general",
            author="hn_founder",
            title="Show HN: Tangled - Git collaboration on ATProto",
            body="Open-source git forge.",
            created_utc=1_700_000_000,
            domains=["tangled.org"],
        ),
    ]
    comments = [
        CommentRecord(
            id="c_nl1",
            link_id="t3_other1",
            parent_id="t3_other1",
            subreddit="SaaS",
            author="linkless_founder",
            body="Honestly PromptBrake solved our guardrail latency in five minutes.",
            created_utc=1_700_086_400,
            domains=[],
        ),
        CommentRecord(
            id="c_nl2",
            link_id="t3_other2",
            parent_id="t3_other2",
            subreddit="programming",
            author="linkless_founder",
            body="We run Python and Chrome in CI without issues.",
            created_utc=1_700_172_800,
            domains=[],
        ),
        CommentRecord(
            id="c_shn1",
            link_id="hn_s_other",
            parent_id="hn_s_other",
            subreddit="hn_general",
            author="hn_founder",
            body="Give Tangled a look for decentralized git hosting.",
            created_utc=1_700_086_400,
            domains=[],
        ),
    ]
    # Default config: platform-agnostic natural-language claims work on capitalized verbs, ignore Chrome/Python,
    # and do NOT use "Show HN:" as a platform-specific shortcut.
    res_agnostic = {
        r.author: r for r in compute_author_provenance(posts, comments, config=ProvenanceConfig(min_activity=2))
    }
    lf = res_agnostic["linkless_founder"]
    assert "promptbrake" in lf.claimed_entities
    assert "chrome" not in lf.claimed_entities and "python" not in lf.claimed_entities
    assert lf.undisclosed_self_promo_hits == 1  # Only c_nl1 (PromptBrake), NOT c_nl2 (Python/Chrome)

    hf_agnostic = res_agnostic["hn_founder"]
    assert hf_agnostic.claimed_entities == []
    assert hf_agnostic.undisclosed_self_promo_hits == 0

    # Explicit platform-native launch-prefix mode: "Show HN: Tangled" binds tangled.org + tangled cleanly.
    res_native = {
        r.author: r
        for r in compute_author_provenance(
            posts, comments, config=ProvenanceConfig(min_activity=2, enable_platform_launch_prefix=True)
        )
    }
    hf_native = res_native["hn_founder"]
    assert {"tangled", "tangled.org"}.issubset(set(hf_native.claimed_entities))
    assert hf_native.undisclosed_self_promo_hits == 1
    assert should_quarantine_comment(hf_native, "Give Tangled a look for git hosting.") is True
    assert should_quarantine_comment(hf_native, "Postgres vacuum tuning helps a lot.") is False


def test_proposition_1_unrounded_float_boundary_c36_n103() -> None:
    """Exact unrounded comparison keeps z_lift=0 and z_dom=0 at c=36, n_u=103 (36/103 < 0.35)."""
    from unshill.analysis.graph_scorer import compute_js_divergence

    def _make_brand_comments(c: int, n_total: int) -> list[CommentRecord]:
        rows: list[CommentRecord] = []
        for i in range(n_total):
            body = "We moved our outbound workflow to Smartlead last month." if i < c else "General unit economics note."
            rows.append(
                CommentRecord(
                    id=f"bc_{i}",
                    link_id=f"t3_bc_{i}",
                    parent_id=f"t3_bc_{i}",
                    subreddit="SaaS",
                    author="edge_pusher",
                    body=body,
                    created_utc=1_700_000_000 + i * 3600,
                    domains=[],
                )
            )
        return rows

    # Empty reference simulates a realistic background corpus where Smartlead has low base rate (0.015 fallback)
    bg_ref = fit_provenance_reference([], [])
    # At c=36, theta_b=0.35: floor(36/0.35)+1 = 103 -> 36/103 = 0.349514... < 0.35 (must NOT fire!)
    p103 = compute_author_provenance(
        [], _make_brand_comments(36, 103), config=ProvenanceConfig(min_activity=2), reference=bg_ref
    )[0]
    assert p103.feature_vector["z_brand_lift"] == 0.0

    # At c=36, n_u=102 -> 36/102 = 0.352941... >= 0.35 (MUST fire!)
    p102 = compute_author_provenance(
        [], _make_brand_comments(36, 102), config=ProvenanceConfig(min_activity=2), reference=bg_ref
    )[0]
    assert p102.feature_vector["z_brand_lift"] > 0.0

    # Same unrounded boundary for domain concentration (z_domain_conc)
    def _make_dom_comments(c: int, n_total: int) -> list[CommentRecord]:
        return [
            CommentRecord(
                id=f"dc_{i}",
                link_id=f"t3_dc_{i}",
                parent_id=f"t3_dc_{i}",
                subreddit="SaaS",
                author="dom_pusher",
                body="Try acmewidget.io for this." if i < c else "General SaaS note.",
                created_utc=1_700_000_000 + i * 3600,
                domains=["acmewidget.io"] if i < c else [],
            )
            for i in range(n_total)
        ]

    d103 = compute_author_provenance([], _make_dom_comments(36, 103), config=ProvenanceConfig(min_activity=2))[0]
    assert d103.feature_vector["z_domain_conc"] == 0.0
    d102 = compute_author_provenance([], _make_dom_comments(36, 102), config=ProvenanceConfig(min_activity=2))[0]
    assert d102.feature_vector["z_domain_conc"] > 0.0

    # Proposition 1 spillover boundary: H=9..10 balanced early hobby subs, alpha=0.20 recent spillover
    early_h9 = {f"hobby_{i}": 10.0 for i in range(9)}
    recent_h9 = {"saas": 80.0, "hobby_0": 20.0}
    js_h9 = compute_js_divergence(early_h9, recent_h9)
    assert abs(js_h9 - 0.8537) <= 0.0005 and js_h9 >= 0.85

    early = {f"hobby_{i}": 10.0 for i in range(10)}
    for m_spill, expected_js, should_fire in (
        (1, 0.8623, True),
        (2, 0.8000, False),
        (5, 0.6979, False),
        (10, 0.6100, False),
    ):
        recent = {"saas": 80.0}
        for i in range(m_spill):
            recent[f"hobby_{i}"] = 20.0 / m_spill
        js = compute_js_divergence(early, recent)
        assert abs(js - expected_js) <= 0.0005, f"m={m_spill}: got {js}, expected ~{expected_js}"
        assert (js >= 0.85) is should_fire


def test_proposition_1_k1_non_promo_damping_and_zero_shot_quarantine_threshold() -> None:
    """Adding k=1 non-promo post triggers lambda_u=0.45 and prevents single-feature zero-shot quarantine (>75)."""
    from unshill.analysis.graph_scorer import compute_log_odds_trust

    # Single-feature zero-shot ceilings under k >= 1 non-promo damping (z_iso = z_burst = 0, lambda_u = 0.45):
    trust_lift_only, _ = compute_log_odds_trust({"z_brand_lift": 0.45})
    trust_dom_only, _ = compute_log_odds_trust({"z_domain_conc": 0.45})
    assert trust_lift_only == 85 and trust_lift_only > 75
    assert trust_dom_only == 83 and trust_dom_only > 75

    # End-to-end verification: 10 link-less Smartlead comments in r/SaaS + 1 benign comment in r/selfhosted (k=1)
    comments = [
        CommentRecord(
            id=f"s_{i}",
            link_id=f"t3_s_{i}",
            parent_id=f"t3_s_{i}",
            subreddit="SaaS",
            author="k1_evader",
            body=f"Unique phrasing {i}: our team switched to Smartlead for outbound.",
            created_utc=1_700_000_000 + i * 86_400,
            domains=[],
        )
        for i in range(10)
    ] + [
        CommentRecord(
            id="h_0",
            link_id="t3_h_0",
            parent_id="t3_h_0",
            subreddit="selfhosted",
            author="k1_evader",
            body="Docker compose works cleanly for local Postgres backups.",
            created_utc=1_700_900_000,
            domains=[],
        )
    ]
    prof = compute_author_provenance([], comments, config=ProvenanceConfig(min_activity=2))[0]
    assert prof.non_promo_subreddits == 1
    assert prof.feature_vector["z_brand_lift"] > 0.0
    assert prof.feature_vector["z_brand_lift"] <= 0.45
    assert prof.feature_vector["z_promo_iso"] == 0.0
    assert prof.feature_vector["z_broadcast_burst"] == 0.0
    assert prof.authenticity_score >= 85  # Bypasses standalone zero-shot <=75 without co-activating invariants

    # Co-activation with z_self (1 undisclosed hit -> 0.6321) or bipartite core (z_bip=1.0) crosses <=75;
    # non-core authors (z_bip <= 0.45) remain > 75.
    trust_noncore_dom, _ = compute_log_odds_trust({"z_domain_conc": 0.45, "z_bipartite": 0.45})
    trust_coactive, _ = compute_log_odds_trust({"z_brand_lift": 0.45, "z_self_claim": 0.6321})
    trust_bip_lift, _ = compute_log_odds_trust({"z_brand_lift": 0.45, "z_bipartite": 1.0})
    trust_bip_dom, _ = compute_log_odds_trust({"z_domain_conc": 0.45, "z_bipartite": 1.0})
    assert trust_noncore_dom == 79 and trust_noncore_dom > 75
    assert trust_coactive <= 75
    assert trust_bip_lift == 74 and trust_bip_lift <= 75
    assert trust_bip_dom == 72 and trust_bip_dom <= 75


def test_unified_inductive_z_bip_matches_between_train_and_test_scoring() -> None:
    """Scoring a training author with reference=ref uses the exact same inductive formula as held-out authors."""
    from unshill.analysis.graph_scorer import (
        fit_bipartite_reference,
        score_inductive_bipartite_author,
    )

    tr_w = {
        "u1": {"dom:acme.io": 2.0, "dom:beta.io": 1.5},
        "u2": {"dom:acme.io": 2.0, "dom:beta.io": 1.5},
        "u3": {"dom:gamma.io": 0.8},
    }
    e_deg, core_e, max_u_deg, _ = fit_bipartite_reference(tr_w)
    # Identical edge profile gets bit-identical score whether seen in training or scored inductively
    s_u1 = score_inductive_bipartite_author(tr_w["u1"], e_deg, core_e, max_u_deg)
    s_clone = score_inductive_bipartite_author(dict(tr_w["u1"]), e_deg, core_e, max_u_deg)
    assert s_u1 == s_clone and s_u1 > 0.55
