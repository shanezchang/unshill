"""Link-less SaaS & commercial brand entity extractor.

Empirical field audits show that >95% of Reddit comments omit clickable URLs to evade
AutoModerator filters, mentioning product names in plain text instead. This module
extracts canonical commercial brand entities alongside contextual churn pairs while
guarding ambiguous English words against false-positive matches.
"""

from __future__ import annotations

import re

# Unambiguous SaaS, marketing, sales, creator, and e-commerce product lexicon
# (case-insensitive word-boundary matching).
UNAMBIGUOUS_BRAND_ALIASES: dict[str, str] = {
    "apollo.io": "Apollo",
    "apollo": "Apollo",
    "clay.com": "Clay",
    "wiza": "Wiza",
    "wiza.co": "Wiza",
    "instantly.ai": "Instantly",
    "smartlead": "Smartlead",
    "smartlead.ai": "Smartlead",
    "lemlist": "Lemlist",
    "hubspot": "HubSpot",
    "salesforce": "Salesforce",
    "pipedrive": "Pipedrive",
    "attio": "Attio",
    "close crm": "Close",
    "zoominfo": "ZoomInfo",
    "lusha": "Lusha",
    "hunter.io": "Hunter",
    "snov": "Snov.io",
    "snov.io": "Snov.io",
    "prospeo": "Prospeo",
    "findymail": "Findymail",
    "bettercontact": "BetterContact",
    "millionverifier": "MillionVerifier",
    "zerobounce": "ZeroBounce",
    "outreach.io": "Outreach",
    "salesloft": "Salesloft",
    "gong.io": "Gong",
    "heyreach": "HeyReach",
    "expandi": "Expandi",
    "lagrowthmachine": "LaGrowthMachine",
    "reply.io": "Reply.io",
    "woodpecker.co": "Woodpecker",
    "mailshake": "Mailshake",
    "stripe": "Stripe",
    "paddle.com": "Paddle",
    "lemon squeezy": "Lemon Squeezy",
    "lemonsqueezy": "Lemon Squeezy",
    "polar.sh": "Polar",
    "dodo payments": "Dodo Payments",
    "chargebee": "Chargebee",
    "supabase": "Supabase",
    "firebase": "Firebase",
    "vercel": "Vercel",
    "cloudflare": "Cloudflare",
    "railway.app": "Railway",
    "render.com": "Render",
    "fly.io": "Fly.io",
    "posthog": "PostHog",
    "mixpanel": "Mixpanel",
    "amplitude": "Amplitude",
    "plausible.io": "Plausible",
    "intercom": "Intercom",
    "zendesk": "Zendesk",
    "crisp.chat": "Crisp",
    "freshdesk": "Freshdesk",
    "gorgias": "Gorgias",
    "shopify": "Shopify",
    "woocommerce": "WooCommerce",
    "bigcommerce": "BigCommerce",
    "klaviyo": "Klaviyo",
    "mailchimp": "Mailchimp",
    "beehiiv": "Beehiiv",
    "convertkit": "Kit",
    "brevo": "Brevo",
    "resend": "Resend",
    "activecampaign": "ActiveCampaign",
    "gohighlevel": "GoHighLevel",
    "ghl": "GoHighLevel",
    "webflow": "Webflow",
    "framer.com": "Framer",
    "wordpress": "WordPress",
    "squarespace": "Squarespace",
    "wix": "Wix",
    "ahrefs": "Ahrefs",
    "semrush": "Semrush",
    "modash": "Modash",
    "hypeauditor": "HypeAuditor",
    "grin.co": "GRIN",
    "upfluence": "Upfluence",
    "zapier": "Zapier",
    "n8n": "n8n",
    "make.com": "Make",
    "airtable": "Airtable",
    "notion": "Notion",
    "obsidian": "Obsidian",
    "linear.app": "Linear",
    "jira": "Jira",
    "clickup": "ClickUp",
    "asana": "Asana",
    "monday.com": "Monday.com",
    "trello": "Trello",
    "figma": "Figma",
    "canva": "Canva",
    "loom.com": "Loom",
    "calendly": "Calendly",
    "cal.com": "Cal.com",
    "typeform": "Typeform",
    "tally.so": "Tally",
    "apify": "Apify",
    "firecrawl": "Firecrawl",
    "phantombuster": "PhantomBuster",
    "cursor.sh": "Cursor",
    "cursor.com": "Cursor",
    "windsurf": "Windsurf",
    "claude code": "Claude Code",
    "replit": "Replit",
    "lovable": "Lovable",
    "bolt.new": "Bolt",
    "retool": "Retool",
    "clerk.com": "Clerk",
    "triple whale": "Triple Whale",
    "northbeam": "Northbeam",
    "printful": "Printful",
    "printify": "Printify",
    "autods": "AutoDS",
    "helium 10": "Helium 10",
    "jungle scout": "Jungle Scout",
    "keepa": "Keepa",
    "manychat": "ManyChat",
    "slack.com": "Slack",
    "perplexity": "Perplexity",
    "coldiq": "ColdIQ",
    "quickbooks": "QuickBooks",
    "xero": "Xero",
    "gumroad": "Gumroad",
    "substack": "Substack",
    "skool": "Skool",
    "whop": "Whop",
}

# Ambiguous English nouns that are real SaaS brands when explicitly capitalized
# in non-sentence-initial commercial contexts.
CONTEXTUAL_BRAND_NAMES: dict[str, str] = {
    "Clay": "Clay",
    "Instantly": "Instantly",
    "Paddle": "Paddle",
    "Slack": "Slack",
    "Loom": "Loom",
    "Framer": "Framer",
    "Cursor": "Cursor",
    "Linear": "Linear",
    "Clerk": "Clerk",
    "Gong": "Gong",
    "Railway": "Railway",
    "Plausible": "Plausible",
}

# Backward-compatible merged alias table
BRAND_ALIASES: dict[str, str] = {
    **UNAMBIGUOUS_BRAND_ALIASES,
    **{k.lower(): v for k, v in CONTEXTUAL_BRAND_NAMES.items()},
}

_UNAMBIGUOUS_LOWER = {k.lower(): v for k, v in UNAMBIGUOUS_BRAND_ALIASES.items()}
_UNAMBIGUOUS_UNION_RE = re.compile(
    r"(?<![a-z0-9])("
    + "|".join(re.escape(alias) for alias in sorted(UNAMBIGUOUS_BRAND_ALIASES, key=len, reverse=True))
    + r")(?![a-z0-9])",
    re.IGNORECASE,
)

# Require capitalized token preceded by whitespace/punctuation other than sentence start,
# or immediately paired with SaaS product context words.
_CONTEXTUAL_UNION_RE = re.compile(
    r"(?:(?<=[a-z,/(]\s)|(?<=via\s)|(?<=use\s)|(?<=using\s)|(?<=with\s)|(?<=from\s)|(?<=to\s)|(?<=for\s)|(?<=on\s)|(?<=vs\s)|(?<=vs\.\s))("
    + "|".join(re.escape(name) for name in sorted(CONTEXTUAL_BRAND_NAMES, key=len, reverse=True))
    + r")(?![A-Za-z0-9])"
)

# Context-driven open-vocabulary product extraction for indie startups outside the curated lexicon.
# Inline (?i:...) matches launch/recommendation frames while requiring a Capitalized brand token.
_NOVEL_CLAIM_RE = re.compile(
    r"\b(?i:i\s+(?:built|created|launched|made)|we\s+(?:built|launched)|check\s+out|switched\s+to|moved\s+to|moving\s+to|migrated\s+to|migrating\s+to|seconding|recommend|try|tried)\s+([A-Z][A-Za-z0-9]{2,22}(?:\.(?:ai|io|com|co|app|dev|so))?)\b"
)

_NOVEL_STOPWORDS = frozenset(
    {
        "This",
        "That",
        "These",
        "Those",
        "Some",
        "Many",
        "More",
        "Most",
        "Your",
        "Their",
        "There",
        "Here",
        "What",
        "When",
        "Where",
        "Why",
        "How",
        "The",
        "Just",
        "Also",
        "Even",
        "Still",
        "Only",
        "Back",
        "After",
        "Before",
        "Over",
        "Into",
        "From",
        "With",
        "Google",
        "Reddit",
        "LinkedIn",
        "YouTube",
        "Twitter",
        "Facebook",
        "Instagram",
        "TikTok",
        "Amazon",
        "Apple",
        "Microsoft",
        "OpenAI",
        "Claude",
        "ChatGPT",
        "Gemini",
        "Python",
        "React",
        "Next",
        "Node",
        "Linux",
        "Windows",
        "Android",
        "English",
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday",
        "SaaS",
        "CRM",
        "SEO",
        "B2B",
        "B2C",
        "API",
        "MVP",
        "ROI",
        "ARR",
        "MRR",
        "Stripe",
    }
)

_CHURN_PAIR_RE = re.compile(
    r"\b(?:switched|moved|migrated|left|dumped|replaced|leaving|moving\s+off|dropped)\s+(?:from\s+)?([A-Za-z0-9. ]{2,28}?)\s+(?:to|for|with)\s+([A-Za-z0-9. \-]{2,28}?)(?:[.,;!?)\n]|$|\s+(?:because|since|after|and|last))",
    re.IGNORECASE,
)

_CUSTOM_BUILD_RE = re.compile(
    r"\b(?:custom(?:\s+(?:one|stack|solution|build|store|app))?|in[- ]house|self[- ]hosted|our\s+own)\b",
    re.IGNORECASE,
)


def extract_brands(*texts: str) -> list[str]:
    """Extract canonical commercial product/brand names even when no URL is present."""
    found: list[str] = []
    seen: set[str] = set()
    joined = "\n".join(t for t in texts if t)
    if not joined:
        return found

    for match in _UNAMBIGUOUS_UNION_RE.finditer(joined):
        canonical = _UNAMBIGUOUS_LOWER[match.group(1).lower()]
        if canonical not in seen:
            seen.add(canonical)
            found.append(canonical)

    for match in _CONTEXTUAL_UNION_RE.finditer(joined):
        canonical = CONTEXTUAL_BRAND_NAMES[match.group(1)]
        if canonical not in seen:
            seen.add(canonical)
            found.append(canonical)

    for m in _NOVEL_CLAIM_RE.findall(joined):
        token = m.strip(".")
        if token in _NOVEL_STOPWORDS or len(token) < 3:
            continue
        low = token.lower()
        canonical = BRAND_ALIASES.get(low, token)
        if canonical not in seen:
            seen.add(canonical)
            found.append(canonical)

    return found


def extract_churn_pairs(text: str) -> list[tuple[str, str]]:
    """Extract explicit (from_brand, to_brand) competitor switching pairs from text."""
    if not text:
        return []
    pairs: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for raw_from, raw_to in _CHURN_PAIR_RE.findall(text):
        # Prefix a neutral preposition so contextual brand patterns match inside extracted spans.
        from_brands = extract_brands(f"from {raw_from.strip()}")
        to_brands = extract_brands(f"to {raw_to.strip()}")
        if from_brands and not to_brands and _CUSTOM_BUILD_RE.search(raw_to):
            to_brands = ["Custom / In-House"]
        if from_brands and to_brands and from_brands[0] != to_brands[0]:
            pair = (from_brands[0], to_brands[0])
            if pair not in seen:
                seen.add(pair)
                pairs.append(pair)
    return pairs
