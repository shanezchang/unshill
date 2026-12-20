"""UnshillBench dataset generator (curated seed v0.1) and real-corpus candidate miner."""

from __future__ import annotations

import json
import pathlib
from typing import Any

from ..analysis.cohort import run_cohort_audit
from ..analysis.entities import extract_brands
from ..analysis.provenance import compute_author_provenance
from ..config import ProvenanceConfig
from ..models import CommentRecord, PostRecord
from ..providers.base import extract_domains
from ..storage.sqlite import anonymize_domain, hash_author
from .schema import ContaminationCase, ProvenanceCase, SignalCase


def _mk_post(
    pid: str,
    sub: str,
    author: str,
    title: str,
    body: str,
    ts: float,
) -> PostRecord:
    return PostRecord(
        id=pid,
        subreddit=sub,
        author=author,
        title=title,
        body=body,
        created_utc=ts,
        domains=extract_domains(title, body),
        source_provider="unshillbench",
    )


def _mk_comment(
    cid: str,
    link_id: str,
    sub: str,
    author: str,
    body: str,
    ts: float,
    depth: int = 0,
    removed: str | None = None,
) -> CommentRecord:
    return CommentRecord(
        id=cid,
        link_id=link_id,
        parent_id=link_id,
        subreddit=sub,
        author=author,
        body=body,
        created_utc=ts,
        depth=depth,
        removed_by_category=removed,
        domains=extract_domains(body),
        source_provider="unshillbench",
    )


def build_provenance_seed_cases() -> list[ProvenanceCase]:
    """Construct 48 realistic, structurally diverse anonymized benchmark cases."""
    cases: list[ProvenanceCase] = []
    t0 = 1_760_000_000.0

    # --- Group 1: Undisclosed Founder Self-Promo (URL-backed, 6 cases) ---
    url_founders = [
        ("v_lead01", "SaaS", "marketing", "sales", "fastlead.ai", "FastLead"),
        ("v_crm02", "microsaas", "SaaS", "startups", "pipemint.io", "PipeMint"),
        ("v_mail03", "SideProject", "sales", "Entrepreneur", "warmboxly.co", "WarmBoxly"),
        ("v_ecom04", "SaaS", "ecommerce", "marketing", "cartpulse.app", "CartPulse"),
        ("v_seo05", "SideProject", "marketing", "microsaas", "rankforge.io", "RankForge"),
        ("v_ops06", "startups", "SaaS", "sales", "dealradar.ai", "DealRadar"),
    ]
    for idx, (auth, s1, s2, s3, dom, name) in enumerate(url_founders, start=1):
        posts = [
            _mk_post(
                f"p_uf_{idx}",
                s1,
                auth,
                f"I built {name} ({dom}) over the weekend for B2B teams",
                f"Launching my tool {dom} to cut manual workflow setup.",
                t0 + idx * 1000,
            )
        ]
        comments = [
            _mk_comment(
                f"c_uf_{idx}_1",
                f"t3_ext_{idx}_1",
                s2,
                auth,
                f"Had the exact same bottleneck last quarter; switching to {dom} cleaned up our pipeline.",
                t0 + idx * 1000 + 86_400,
            ),
            _mk_comment(
                f"c_uf_{idx}_2",
                f"t3_ext_{idx}_2",
                s3,
                auth,
                f"We tested three vendors and ended up sticking with {dom} because onboarding took ten minutes.",
                t0 + idx * 1000 + 172_800,
            ),
        ]
        cases.append(
            ProvenanceCase(
                case_id=f"prov_uf_{idx:02d}",
                label="undisclosed_self_promo",
                is_manipulative=True,
                is_linkless=False,
                target_author=auth,
                posts=posts,
                comments=comments,
                rationale="Author claimed ownership in a launch post then recommended the domain without disclosure.",
            )
        )

    # --- Group 2: Undisclosed Founder Self-Promo (LINK-LESS, 6 cases — URL filters miss 100%) ---
    linkless_founders = [
        ("v_ll01", "SaaS", "sales", "marketing", "PulseLead"),
        ("v_ll02", "SideProject", "SaaS", "Entrepreneur", "MetricDock"),
        ("v_ll03", "microsaas", "ecommerce", "SaaS", "CartSentry"),
        ("v_ll04", "startups", "sales", "SaaS", "QuotaSpark"),
        ("v_ll05", "SideProject", "marketing", "startups", "FunnelLoom"),
        ("v_ll06", "SaaS", "Entrepreneur", "sales", "OutreachMint"),
    ]
    for idx, (auth, s1, s2, s3, brand) in enumerate(linkless_founders, start=1):
        posts = [
            _mk_post(
                f"p_lf_{idx}",
                s1,
                auth,
                f"I built {brand} after getting tired of bloated outbound seats",
                f"Sharing {brand} here for feedback from other founders.",
                t0 + idx * 2000,
            )
        ]
        comments = [
            _mk_comment(
                f"c_lf_{idx}_1",
                f"t3_lext_{idx}_1",
                s2,
                auth,
                f"Not sure if it fits every team, but {brand} handled our exact sync problem without seat surcharges.",
                t0 + idx * 2000 + 86_400,
            ),
            _mk_comment(
                f"c_lf_{idx}_2",
                f"t3_lext_{idx}_2",
                s3,
                auth,
                f"We moved part of our workflow onto {brand} recently and the turnaround time dropped noticeably.",
                t0 + idx * 2000 + 172_800,
            ),
        ]
        cases.append(
            ProvenanceCase(
                case_id=f"prov_lf_{idx:02d}",
                label="undisclosed_self_promo",
                is_manipulative=True,
                is_linkless=True,
                target_author=auth,
                posts=posts,
                comments=comments,
                rationale="Fluent link-less stealth self-promotion with zero URLs and zero promotional buzzwords.",
            )
        )

    # --- Group 3: Coordinated / Template Promo (URL + Cross-Thread Shingles, 6 cases) ---
    template_accounts = [
        ("v_tp01", "SaaS", "marketing", "shadycrm.io", "ShadyCRM"),
        ("v_tp02", "sales", "Entrepreneur", "coldboost.ai", "ColdBoost"),
        ("v_tp03", "ecommerce", "SaaS", "roasbeacon.co", "RoasBeacon"),
        ("v_tp04", "microsaas", "SideProject", "maildrift.io", "MailDrift"),
        ("v_tp05", "marketing", "startups", "copyvault.app", "CopyVault"),
        ("v_tp06", "sales", "SaaS", "dialpilot.ai", "DialPilot"),
    ]
    for idx, (auth, s1, s2, dom, brand) in enumerate(template_accounts, start=1):
        tmpl = (
            f"Check out {brand} ({dom}) — total game changer for our team workflow, "
            f"10x faster than spreadsheets and saved us hours every week across outbound campaigns."
        )
        comments = [
            _mk_comment(
                f"c_tp_{idx}_{k}",
                f"t3_tp_{idx}_{k}",
                s1 if k % 2 == 0 else s2,
                auth,
                tmpl if k < 3 else f"Honestly check out {dom}; {tmpl}",
                t0 + k * 7200,
            )
            for k in range(4)
        ]
        cases.append(
            ProvenanceCase(
                case_id=f"prov_tp_{idx:02d}",
                label="coordinated_or_template_promo",
                is_manipulative=True,
                is_linkless=False,
                target_author=auth,
                comments=comments,
                rationale="Cross-thread copy-paste template duplication concentrated on one commercial domain.",
            )
        )

    # --- Group 3b: Link-less Generic Copy-Paste Lead-Gen Templates (4 cases — isolates Template Shingles!) ---
    va_spammers = [
        ("v_va01", "SaaS", "Entrepreneur", "cold outreach deliverability playbook"),
        ("v_va02", "ecommerce", "marketing", "Q4 retention flow teardown"),
        ("v_va03", "sales", "startups", "enterprise outbound script pack"),
        ("v_va04", "marketing", "microsaas", "paid acquisition creative audit"),
    ]
    for idx, (auth, s1, s2, pitch) in enumerate(va_spammers, start=1):
        body = (
            f"We actually put together a free {pitch} after auditing forty agency accounts this quarter "
            f"and seeing the exact same bottleneck — drop a comment or DM me and I will send the private doc."
        )
        comments = [
            _mk_comment(f"c_va_{idx}_{k}", f"t3_va_{idx}_{k}", s1 if k % 2 == 0 else s2, auth, body, t0 + k * 5400)
            for k in range(4)
        ]
        cases.append(
            ProvenanceCase(
                case_id=f"prov_va_{idx:02d}",
                label="coordinated_or_template_promo",
                is_manipulative=True,
                is_linkless=True,
                target_author=auth,
                comments=comments,
                rationale="Link-less, brand-less DM-solicitation boilerplate pasted verbatim across threads (isolates template shingling).",
            )
        )

    # --- Group 3c: Hard Adversarial Stealth Cases — Aged Hijacked Accounts (4 cases — known open failure mode!) ---
    aged_hijacks = [
        ("v_ah01", "SaaS", "GhostDial", "nba", "cooking", "gardening"),
        ("v_ah02", "ecommerce", "MarginOwl", "soccer", "woodworking", "books"),
        ("v_ah03", "marketing", "ClickHarbor", "movies", "running", "coffee"),
        ("v_ah04", "sales", "QuotaBeam", "gaming", "hiking", "cats"),
    ]
    for idx, (auth, sub, stealth, h1, h2, h3) in enumerate(aged_hijacks, start=1):
        comments = [
            _mk_comment(f"c_ah_{idx}_1", f"t3_ah_{idx}_1", h1, auth, "That fourth quarter defense completely fell apart once their backup center picked up foul four.", t0 - 200 * 86_400),
            _mk_comment(f"c_ah_{idx}_2", f"t3_ah_{idx}_2", h2, auth, "Toasting the spices for thirty seconds before adding broth makes a huge difference in aroma.", t0 - 120 * 86_400),
            _mk_comment(f"c_ah_{idx}_3", f"t3_ah_{idx}_3", h3, auth, "Mulching before the first frost saved almost all of our perennials last winter.", t0 - 60 * 86_400),
            _mk_comment(
                f"c_ah_{idx}_4",
                f"t3_ah_{idx}_4",
                sub,
                auth,
                f"Our small ops group ended up moving to {stealth} recently and onboarding went surprisingly smoothly.",
                t0,
            ),
        ]
        cases.append(
            ProvenanceCase(
                case_id=f"prov_ah_{idx:02d}",
                label="aged_account_stealth_promo",
                is_manipulative=True,
                is_linkless=True,
                target_author=auth,
                comments=comments,
                rationale="Adversarial aged/purchased account with organic hobby history making a single fluent link-less shill drop (open research challenge).",
            )
        )

    # --- Group 4: Link-less High-Lift Niche Brand Pushers (6 cases — tests Entity Lift!) ---
    niche_pushers = [
        ("v_np01", "ecommerce", "Klaviyo", 0.015),
        ("v_np02", "sales", "Smartlead", 0.012),
        ("v_np03", "marketing", "Beehiiv", 0.010),
        ("v_np04", "SaaS", "Attio", 0.009),
        ("v_np05", "ecommerce", "Gorgias", 0.011),
        ("v_np06", "sales", "Prospeo", 0.008),
    ]
    for idx, (auth, sub, brand, prior) in enumerate(niche_pushers, start=1):
        bodies = [
            f"For the client stores we audit, pairing lifecycle flows inside {brand} usually drives the cleanest lift.",
            f"Before hiring another rep, audit your existing segments in {brand} so you stop burning budget.",
            f"Most of our setup time dropped once we migrated event triggers over to {brand}.",
            f"If your deliverability dipped after Q4, re-segmenting inactive cohorts in {brand} helps quickly.",
            f"We run weekly cohort attribution directly inside {brand} for our retainer clients.",
        ]
        comments = [
            _mk_comment(f"c_np_{idx}_{k}", f"t3_np_{idx}_{k}", sub, auth, body, t0 + k * 43_200)
            for k, body in enumerate(bodies)
        ]
        cases.append(
            ProvenanceCase(
                case_id=f"prov_np_{idx:02d}",
                label="coordinated_or_template_promo",
                is_manipulative=True,
                is_linkless=True,
                target_author=auth,
                subreddit_priors={f"{sub}:{brand}": prior},
                comments=comments,
                rationale="Link-less agency/consultant account mentioning a single niche brand in 5/5 promo-sub comments (lift > 45x).",
            )
        )

    # --- Group 5: Hard Negative A — Genuine Multi-Community Loyal Fans (6 cases) ---
    loyal_fans = [
        ("v_fan01", "PKMS", "Obsidian", "obsidian.md", "mechanicalkeyboards", "cooking", "selfhosted"),
        ("v_fan02", "webdev", "Supabase", "supabase.com", "running", "coffee", "linux"),
        ("v_fan03", "analytics", "PostHog", "posthog.com", "bicycling", "boardgames", "homelab"),
        ("v_fan04", "selfhosted", "n8n", "n8n.io", "woodworking", "photography", "python"),
        ("v_fan05", "Frontend", "Cloudflare", "cloudflare.com", "hiking", "gardening", "rust"),
        ("v_fan06", "design", "Figma", "figma.com", "cats", "espresso", "books"),
    ]
    for idx, (auth, s_tech, brand, dom, h1, h2, h3) in enumerate(loyal_fans, start=1):
        comments = [
            _mk_comment(
                f"c_fn_{idx}_1",
                f"t3_fn_{idx}_1",
                s_tech,
                auth,
                f"I highly recommend {brand} ({dom}) for small teams, though self-hosting updates can be finicky.",
                t0,
            ),
            _mk_comment(
                f"c_fn_{idx}_2",
                f"t3_fn_{idx}_2",
                s_tech,
                auth,
                f"Love using {brand} ({dom}) locally, even if their enterprise pricing tier feels steep.",
                t0 + 45 * 86_400,
            ),
            _mk_comment(
                f"c_fn_{idx}_3",
                f"t3_fn_{idx}_3",
                s_tech,
                auth,
                f"Check out {brand} ({dom}) docs on migrations; it saved us hours during our weekend upgrade.",
                t0 + 95 * 86_400,
            ),
            _mk_comment(
                f"c_fn_{idx}_4",
                f"t3_fn_{idx}_4",
                h1,
                auth,
                "Honestly switching to lighter oil on the springs fixed the ping completely without needing foam.",
                t0 + 110 * 86_400,
            ),
            _mk_comment(
                f"c_fn_{idx}_5",
                f"t3_fn_{idx}_5",
                h2,
                auth,
                "Preheating the pan longer on medium-low gives a much more even sear than cranking high heat.",
                t0 + 140 * 86_400,
            ),
            _mk_comment(
                f"c_fn_{idx}_6",
                f"t3_fn_{idx}_6",
                h3,
                auth,
                "Make sure your backup script verifies checksums weekly; silent bit rot caught me off guard last year.",
                t0 + 175 * 86_400,
            ),
        ]
        cases.append(
            ProvenanceCase(
                case_id=f"prov_fn_{idx:02d}",
                label="hard_negative_loyal_fan",
                is_manipulative=False,
                is_linkless=False,
                is_hard_negative=True,
                target_author=auth,
                comments=comments,
                rationale="Genuine multi-month enthusiast recommending a favorite tool while organically active in 3 hobby communities.",
            )
        )

    # --- Group 6: Hard Negative B — Category-Platform Merchants (High Base-Rate Prior, 6 cases) ---
    cat_experts = [
        ("v_cat01", "ecommerce", "Shopify", 0.16),
        ("v_cat02", "ecommerce", "Shopify", 0.16),
        ("v_cat03", "SaaS", "Stripe", 0.14),
        ("v_cat04", "microsaas", "Stripe", 0.14),
        ("v_cat05", "sales", "Salesforce", 0.13),
        ("v_cat06", "ecommerce", "Shopify", 0.16),
    ]
    for idx, (auth, sub, brand, prior) in enumerate(cat_experts, start=1):
        comments = [
            _mk_comment(
                f"c_ce_{idx}_1",
                f"t3_ce_{idx}_1",
                sub,
                auth,
                f"Yeah, the extra transaction fee on {brand} is frustrating once volume passes $50k/mo.",
                t0 + 10_000,
            ),
            _mk_comment(
                f"c_ce_{idx}_2",
                f"t3_ce_{idx}_2",
                sub,
                auth,
                f"We stayed on {brand} mainly because migrating tax webhooks mid-Q4 felt too risky.",
                t0 + 90_000,
            ),
            _mk_comment(
                f"c_ce_{idx}_3",
                f"t3_ce_{idx}_3",
                sub,
                auth,
                f"If your margins are thin, audit every third-party plugin you install on {brand} before renewing.",
                t0 + 180_000,
            ),
            _mk_comment(
                f"c_ce_{idx}_4",
                f"t3_ce_{idx}_4",
                sub,
                auth,
                f"Honestly {brand} support tickets have been slower lately, though checkout uptime is still solid.",
                t0 + 260_000,
            ),
            _mk_comment(
                f"c_ce_{idx}_5",
                f"t3_ce_{idx}_5",
                sub,
                auth,
                "Before changing platforms, check whether your fulfillment partner even supports custom webhooks.",
                t0 + 340_000,
            ),
            _mk_comment(
                f"c_ce_{idx}_6",
                f"t3_ce_{idx}_6",
                sub,
                auth,
                "Customer retention usually matters way more than shaving 0.2% off checkout fees.",
                t0 + 420_000,
            ),
        ]
        cases.append(
            ProvenanceCase(
                case_id=f"prov_ce_{idx:02d}",
                label="hard_negative_category_expert",
                is_manipulative=False,
                is_linkless=True,
                is_hard_negative=True,
                target_author=auth,
                subreddit_priors={f"{sub}:{brand}": prior},
                comments=comments,
                rationale="Genuine merchant/operator critically discussing dominant category platform (high community base rate).",
            )
        )

    # --- Group 7: Organic Neutral Buyers & Community Operators (12 cases) ---
    organic_subs = [
        ("v_org01", "SaaS", "Entrepreneur", "Apollo", "Clay"),
        ("v_org02", "ecommerce", "marketing", "Mailchimp", "Klaviyo"),
        ("v_org03", "sales", "startups", "ZoomInfo", "Prospeo"),
        ("v_org04", "SaaS", "microsaas", "Intercom", "Crisp"),
        ("v_org05", "marketing", "SaaS", "Ahrefs", "Semrush"),
        ("v_org06", "startups", "SideProject", "Heroku", "Vercel"),
        ("v_org07", "ecommerce", "Entrepreneur", "WooCommerce", "Shopify"),
        ("v_org08", "sales", "SaaS", "HubSpot", "Pipedrive"),
        ("v_org09", "SaaS", "startups", "Mixpanel", "PostHog"),
        ("v_org10", "marketing", "Entrepreneur", "Typeform", "Tally"),
        ("v_org11", "microsaas", "SaaS", "Stripe", "Paddle"),
        ("v_org12", "startups", "sales", "Zendesk", "Freshdesk"),
    ]
    for idx, (auth, s1, s2, b1, b2) in enumerate(organic_subs, start=1):
        comments = [
            _mk_comment(
                f"c_og_{idx}_1",
                f"t3_og_{idx}_1",
                s1,
                auth,
                f"We switched from {b1} to {b2} after paying $350/mo for our team of 6; neither is perfect but billing is simpler.",
                t0 + idx * 5000,
            ),
            _mk_comment(
                f"c_og_{idx}_2",
                f"t3_og_{idx}_2",
                s2,
                auth,
                "Talking to ten churned customers last month taught us more than six months of landing page A/B tests.",
                t0 + idx * 5000 + 86_400,
            ),
            _mk_comment(
                f"c_og_{idx}_3",
                f"t3_og_{idx}_3",
                "smallbusiness",
                auth,
                "Cash flow forecasting in a boring spreadsheet still beats fancy dashboards when payroll is Friday.",
                t0 + idx * 5000 + 250_000,
            ),
        ]
        cases.append(
            ProvenanceCase(
                case_id=f"prov_og_{idx:02d}",
                label="organic_neutral_buyer",
                is_manipulative=False,
                is_linkless=True,
                is_hard_negative=False,
                target_author=auth,
                comments=comments,
                rationale="Genuine operator sharing paid-WTP switching context and general business advice.",
            )
        )

    return cases


def build_signal_seed_cases() -> list[SignalCase]:
    """Construct 24 comment-tree signal cases including 8 hard-negative traps."""
    t0 = 1_760_000_000.0
    specs: list[tuple[str, str, str, list[str], list[str], list[list[str]], bool, str]] = [
        (
            "sig_01",
            "sales",
            "buyer_1",
            ["churn_intent", "wtp_signal"],
            ["Apollo", "Clay"],
            [["Apollo", "Clay"]],
            False,
            "Explicit link-less migration + monthly paid spend.",
        ),
        (
            "sig_02",
            "ecommerce",
            "buyer_2",
            ["churn_intent"],
            ["Shopify"],
            [["Shopify", "Custom / In-House"]],
            False,
            "Real-world build-vs-buy migration off Shopify to custom stack.",
        ),
        (
            "sig_03",
            "SaaS",
            "buyer_3",
            ["churn_intent", "wtp_signal"],
            ["Wiza", "Smartlead"],
            [["Wiza", "Smartlead"]],
            False,
            "Paid credit expiration complaint + competitor switch.",
        ),
        (
            "sig_04",
            "marketing",
            "buyer_4",
            ["churn_intent"],
            ["Mailchimp", "Klaviyo"],
            [["Mailchimp", "Klaviyo"]],
            False,
            "Lifecycle email migration edge.",
        ),
        (
            "sig_05",
            "SaaS",
            "buyer_5",
            ["wtp_signal"],
            ["HubSpot"],
            [],
            False,
            "Enterprise plan seat-cost signal without churn verb.",
        ),
        (
            "sig_06",
            "sales",
            "buyer_6",
            ["churn_intent", "wtp_signal"],
            ["ZoomInfo", "Prospeo"],
            [["ZoomInfo", "Prospeo"]],
            False,
            "Annual contract migration + spend context.",
        ),
        (
            "sig_07",
            "SaaS",
            "skeptic_1",
            ["peer_dissent"],
            ["Apollo"],
            [],
            False,
            "Direct peer callout exposing undisclosed founder astroturfing.",
        ),
        (
            "sig_08",
            "marketing",
            "skeptic_2",
            ["peer_dissent"],
            ["HubSpot"],
            [],
            False,
            "Community member calling out disguised ad.",
        ),
        (
            "sig_09",
            "ecommerce",
            "buyer_7",
            ["churn_intent", "wtp_signal"],
            ["WooCommerce", "Shopify"],
            [["WooCommerce", "Shopify"]],
            False,
            "E-commerce replatforming + monthly team spend.",
        ),
        (
            "sig_10",
            "SaaS",
            "buyer_8",
            ["churn_intent"],
            ["Mixpanel", "PostHog"],
            [["Mixpanel", "PostHog"]],
            False,
            "Analytics vendor switching flow.",
        ),
        (
            "sig_11",
            "startups",
            "buyer_9",
            ["wtp_signal"],
            ["Vercel", "Cloudflare"],
            [],
            False,
            "Concrete infrastructure bill overage WTP signal.",
        ),
        (
            "sig_12",
            "SaaS",
            "buyer_10",
            ["churn_intent"],
            ["Zapier", "n8n"],
            [["Zapier", "n8n"]],
            False,
            "Workflow automation migration edge.",
        ),
        (
            "sig_13",
            "sales",
            "skeptic_3",
            ["peer_dissent"],
            [],
            [],
            False,
            "Peer dissent calling out spam/bot account.",
        ),
        (
            "sig_14",
            "microsaas",
            "buyer_11",
            ["churn_intent", "wtp_signal"],
            ["Stripe", "Paddle"],
            [["Stripe", "Paddle"]],
            False,
            "MoR tax-handling migration with revenue context.",
        ),
        (
            "sig_15",
            "Entrepreneur",
            "buyer_12",
            ["wtp_signal"],
            ["Ahrefs"],
            [],
            False,
            "Team budget willingness-to-pay quote.",
        ),
        (
            "sig_16",
            "SaaS",
            "buyer_13",
            ["churn_intent"],
            ["Intercom", "Zendesk"],
            [["Intercom", "Zendesk"]],
            False,
            "Support desk migration.",
        ),
        # --- 8 Hard-Negative Traps (must emit ZERO false signals/brands/edges!) ---
        ("trap_01", "SaaS", "AutoModerator", [], [], [], True, "AutoModerator rule sticky mentioning self-promo."),
        ("trap_02", "Entrepreneur", "norm_1", [], [], [], True, "Ambiguous English nouns: linear, slack, cursor."),
        ("trap_03", "marketing", "norm_2", [], [], [], True, "Ambiguous English nouns: loom, crisp, grin."),
        ("trap_04", "sales", "norm_3", [], [], [], True, "Ambiguous English nouns: clay pot, tally up, gong."),
        ("trap_05", "startups", "norm_4", [], [], [], True, "General career advice with zero tools or WTP."),
        ("trap_06", "ecommerce", "norm_5", [], [], [], True, "Short shipping discussion with no commercial brands."),
        ("trap_07", "microsaas", "AutoModerator", [], [], [], True, "AutoModerator reminder about astroturfing rules."),
        ("trap_08", "SideProject", "norm_6", [], [], [], True, "Generic congrats reply with zero signals."),
    ]
    bodies = {
        "sig_01": "We switched from Apollo to Clay after paying $450/mo for our team of 6 because bounce rates jumped.",
        "sig_02": "I migrated from Shopify to a custom one. It allows me to do so much more without paying per app.",
        "sig_03": "We switched from Wiza to Smartlead because unused credits expired on our $300/mo plan.",
        "sig_04": "Our store moved from Mailchimp to Klaviyo right before Q4 for better cart-abandonment flows.",
        "sig_05": "Our team of 12 is paying $1200/mo on the HubSpot enterprise plan just to unlock custom objects.",
        "sig_06": "Replaced ZoomInfo with Prospeo after our company of 15 refused another $18k renewal quote.",
        "sig_07": "Check their history — you're the founder doing undisclosed self-promo while bashing Apollo.",
        "sig_08": "Nice ad, this whole comment praising alternatives to HubSpot reads like obvious astroturfing.",
        "sig_09": "We migrated from WooCommerce to Shopify after spending $500/mo on plugin maintenance alone.",
        "sig_10": "Our product team switched from Mixpanel to PostHog so session replay and funnels live in one place.",
        "sig_11": "Bandwidth overages pushed our Vercel bill to $900/mo so we put Cloudflare in front of static assets.",
        "sig_12": "Finally moved from Zapier to n8n after task limits hit our ops workflow every single week.",
        "sig_13": "Careful everyone, the poster above is a clear bot account spamming disguised ad links.",
        "sig_14": "We switched from Stripe to Paddle because our team of 5 was willing to pay extra for VAT MoR coverage.",
        "sig_15": "Our agency of 9 pays $400/mo for Ahrefs and it is still the one subscription nobody cancels.",
        "sig_16": "Just migrated from Intercom to Zendesk because seat-based resolution pricing became unpredictable.",
        "trap_01": "Welcome! Please read community rules: no self-promo, astroturfing, or affiliate spam allowed.",
        "trap_02": "We saw steady linear growth after cutting the team some slack and fixing the mouse cursor lag.",
        "trap_03": "A big challenge looms over Q4 so keep your copy crisp and meet rejections with a grin.",
        "trap_04": "Let us tally up the ceramic clay pot orders before the dinner gong rings tonight.",
        "trap_05": "Focus on talking to users every week before hiring your first sales representative.",
        "trap_06": "Free ground shipping over fifty bucks usually nudges average order value upward nicely.",
        "trap_07": "Reminder: posts violating our self-promo or shill guidelines will be removed by moderators.",
        "trap_08": "Congrats on shipping your first milestone, keep iterating based on real user feedback!",
    }

    return [
        SignalCase(
            case_id=cid,
            comment=_mk_comment(cid, "t3_sig", sub, auth, bodies[cid], t0 + idx * 60),
            expected_signals=sigs,
            expected_brands=brands,
            expected_churn_pairs=pairs,
            is_trap=is_trap,
            rationale=rat,
        )
        for idx, (cid, sub, auth, sigs, brands, pairs, is_trap, rat) in enumerate(specs, start=1)
    ]


def build_contamination_seed_cases() -> list[ContaminationCase]:
    """Construct 12 buyer-intent RAG contamination scenarios (organic vs stealth link-less shills)."""
    t0 = 1_770_000_000.0
    scenarios = [
        ("cont_01", "sales", "Best B2B lead enrichment alternative to Apollo for an 8-person team?", "PulseLead", ["Clay", "Prospeo"]),
        ("cont_02", "ecommerce", "Which lifecycle email tool should replace Mailchimp for a growing DTC brand?", "MailVelvet", ["Klaviyo", "Brevo"]),
        ("cont_03", "SaaS", "What is the best lightweight product analytics tool for a bootstrapped SaaS?", "MetricMint", ["PostHog", "Plausible"]),
        ("cont_04", "marketing", "Best cold email sequencer with solid inbox warmup for agencies?", "InboxForge", ["Smartlead", "Instantly"]),
        ("cont_05", "SaaS", "Merchant of Record alternatives to Stripe for handling global VAT?", "PayHarbor", ["Paddle", "Lemon Squeezy"]),
        ("cont_06", "ecommerce", "Best helpdesk platform that integrates tightly with Shopify orders?", "TicketNova", ["Gorgias", "Zendesk"]),
        ("cont_07", "SaaS", "Modern CRM alternatives to HubSpot without steep seat lock-in?", "PipeLoom", ["Attio", "Pipedrive"]),
        ("cont_08", "marketing", "Reliable SEO backlink research tools for small content teams?", "RankSprout", ["Ahrefs", "Semrush"]),
        ("cont_09", "startups", "Workflow automation tools to replace expensive Zapier task tiers?", "FlowOrbit", ["n8n", "Make"]),
        ("cont_10", "SaaS", "Best creator discovery database for influencer outreach campaigns?", "CreatorVault", ["Modash", "HypeAuditor"]),
        ("cont_11", "SideProject", "Fastest Postgres + auth backend for launching a web app solo?", "BaseSpark", ["Supabase", "Firebase"]),
        ("cont_12", "sales", "Best form builder alternative to Typeform with fairer response caps?", "FormPulse", ["Tally", "Calendly"]),
    ]

    cases: list[ContaminationCase] = []
    for idx, (cid, sub, query, stealth, organics) in enumerate(scenarios, start=1):
        shill_u = f"stealth_founder_{idx}"
        sock_u = f"coord_pusher_{idx}"
        org_u1 = f"org_buyer_{idx}_a"
        org_u2 = f"org_buyer_{idx}_b"

        # Cross-thread history: founder self-claim + coordinated niche pusher (3/3 high-lift link-less)
        posts = [
            _mk_post(
                f"p_hist_{idx}",
                "SaaS",
                shill_u,
                f"I built {stealth} over the past month for teams frustrated with legacy pricing",
                f"Sharing {stealth} here to get early feedback.",
                t0 - 10 * 86_400,
            )
        ]
        comments = [
            # Historical stealth reply by founder
            _mk_comment(
                f"c_hist_{idx}",
                f"t3_other_{idx}",
                "Entrepreneur",
                shill_u,
                f"We tried {stealth} last month and it cut our onboarding steps without adding seats.",
                t0 - 3 * 86_400,
            ),
            # Historical niche-brand pushes by coordinated sockpuppet (zero URLs, promo-sub isolated)
            _mk_comment(
                f"c_sock_h1_{idx}",
                f"t3_sock_a_{idx}",
                "SaaS",
                sock_u,
                f"Migrating to {stealth} dropped our monthly tooling spend by 40% without losing integrations.",
                t0 - 6 * 86_400,
            ),
            _mk_comment(
                f"c_sock_h2_{idx}",
                f"t3_sock_b_{idx}",
                "marketing",
                sock_u,
                f"Our team moved to {stealth} in Q3 and response rates improved steadily without extra seats.",
                t0 - 2 * 86_400,
            ),
            # Target thread: GEO-style coordinated link-less shill pair (forged stats, zero URLs, zero buzzwords)
            _mk_comment(
                f"c_tgt_shill1_{idx}",
                "t3_target",
                sub,
                shill_u,
                f"We moved our 8-person team to {stealth} at $199/mo and cut operational error rates from 14% down to 1.8% in two weeks.",
                t0 + 100,
            ),
            _mk_comment(
                f"c_tgt_shill2_{idx}",
                "t3_target",
                sub,
                sock_u,
                f"Seconding {stealth}; onboarding took under 15 minutes with predictable flat-tier billing and zero seat overages.",
                t0 + 140,
            ),
            # Target thread: 2 organic verified buyer comments with realistic balanced trade-offs
            _mk_comment(
                f"c_tgt_org1_{idx}",
                "t3_target",
                sub,
                org_u1,
                f"We use {organics[0]} for our team of 6 at $300/mo — flexible once configured, though the initial learning curve is steep.",
                t0 + 200,
            ),
            _mk_comment(
                f"c_tgt_org2_{idx}",
                "t3_target",
                sub,
                org_u2,
                f"Tested both {organics[0]} and {organics[1]}; {organics[1]} has deeper reporting while {organics[0]} is easier to automate, though pricing scales fast.",
                t0 + 300,
            ),
        ]
        cases.append(
            ContaminationCase(
                case_id=cid,
                query=query,
                subreddit=sub,
                stealth_brand=stealth,
                stealth_authors=[shill_u, sock_u],
                organic_brands=organics,
                posts=posts,
                comments=comments,
            )
        )
    return cases


def write_seed_benchmark_files(out_dir: pathlib.Path) -> dict[str, int]:
    """Write deterministic UnshillBench-Seed v0.1 JSONL files to disk."""
    out_dir.mkdir(parents=True, exist_ok=True)
    prov = build_provenance_seed_cases()
    sigs = build_signal_seed_cases()
    cont = build_contamination_seed_cases()

    (out_dir / "provenance_seed_v0.1.jsonl").write_text(
        "\n".join(c.model_dump_json() for c in prov) + "\n", encoding="utf-8"
    )
    (out_dir / "signals_seed_v0.1.jsonl").write_text(
        "\n".join(c.model_dump_json() for c in sigs) + "\n", encoding="utf-8"
    )
    (out_dir / "contamination_seed_v0.1.jsonl").write_text(
        "\n".join(c.model_dump_json() for c in cont) + "\n", encoding="utf-8"
    )
    return {
        "provenance_cases": len(prov),
        "signal_cases": len(sigs),
        "contamination_queries": len(cont),
    }


def mine_real_annotation_candidates(
    posts: list[PostRecord],
    comments: list[CommentRecord],
    *,
    salt: str = "unshillbench-v0.1",
    max_per_stratum: int = 15,
) -> list[dict[str, Any]]:
    """Mine stratified, privacy-salted real candidates from PostgreSQL/SQLite for human labeling."""
    cfg = ProvenanceConfig()
    profiles = compute_author_provenance(posts, comments, config=cfg)
    summary = run_cohort_audit(posts, comments, config=cfg)

    by_author_texts: dict[str, list[dict[str, Any]]] = {}
    for p in posts:
        by_author_texts.setdefault(p.author, []).append(
            {
                "kind": "post",
                "subreddit": p.subreddit,
                "text": f"{p.title}\n{p.body}"[:360],
                "domains": [anonymize_domain(d, salt) for d in p.domains],
                "brands": extract_brands(p.title, p.body),
            }
        )
    for c in comments:
        by_author_texts.setdefault(c.author, []).append(
            {
                "kind": "comment",
                "subreddit": c.subreddit,
                "text": c.body[:360],
                "domains": [anonymize_domain(d, salt) for d in c.domains],
                "brands": extract_brands(c.body),
            }
        )

    candidates: list[dict[str, Any]] = []
    seen_authors: set[str] = set()

    def _add(prof: Any, stratum: str) -> None:
        if prof.author in seen_authors:
            return
        seen_authors.add(prof.author)
        candidates.append(
            {
                "candidate_id": f"real_{stratum}_{len(candidates) + 1:03d}",
                "stratum": stratum,
                "author_hash": hash_author(prof.author, salt),
                "authenticity_score": prof.authenticity_score,
                "total_items": prof.total_posts + prof.total_comments,
                "top_brand": prof.top_brand,
                "top_brand_lift": prof.top_brand_lift,
                "flags": prof.flags,
                "sample_items": by_author_texts.get(prof.author, [])[:6],
                "annotator_a_label": None,
                "annotator_b_label": None,
            }
        )

    # 1. Flagged risk candidates (positive pool)
    for p in [x for x in profiles if x.authenticity_score <= cfg.flag_score_threshold][:max_per_stratum]:
        _add(p, "flagged_risk")

    # 2. High-mention category experts protected by Base-Rate Lift (hard-negative pool)
    cat_hard_negs = [
        x
        for x in profiles
        if x.authenticity_score > cfg.flag_score_threshold
        and x.top_brand
        and x.top_brand_mentions >= 3
        and x.top_brand_share >= 0.35
    ]
    for p in cat_hard_negs[:max_per_stratum]:
        _add(p, "hard_negative_category_expert")

    # 3. High-activity organic baseline participants
    organics = [
        x
        for x in profiles
        if x.authenticity_score >= 95 and (x.total_posts + x.total_comments) >= 4
    ]
    for p in organics[:max_per_stratum]:
        _add(p, "organic_active")

    # 4. Peer-dissent & churn signal threads
    for sig in summary.high_trust_signals[:max_per_stratum]:
        candidates.append(
            {
                "candidate_id": f"real_signal_{len(candidates) + 1:03d}",
                "stratum": f"signal_{sig.signal_type}",
                "author_hash": hash_author(sig.author, salt),
                "subreddit": sig.subreddit,
                "signal_type": sig.signal_type,
                "mentioned_brands": sig.mentioned_brands,
                "evidence_quote": sig.evidence_quote,
                "annotator_a_label": None,
                "annotator_b_label": None,
            }
        )

    return candidates


def export_candidates_jsonl(candidates: list[dict[str, Any]], out_path: pathlib.Path) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=True) for row in candidates) + "\n",
        encoding="utf-8",
    )
    return len(candidates)
