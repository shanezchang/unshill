"""Zero-LLM principled Account-Graph Provenance Scorer and Cluster Detector.

Combines:
- Explicit domains & link-less commercial brand entities (with open-vocabulary discovery),
- Subreddit Base-Rate Entity Lift (FRAUDAR-aligned inverse community prior weighting),
- Cross-thread ownership self-claim matching & 5-gram shingle duplication,
- Temporal Jensen-Shannon regime-shift detection for aged/hijacked accounts,
- FRAUDAR column-weighted greedy bipartite peeling over Author x Entity graphs, and
- Smooth dimensionless log-odds risk aggregation (zero arbitrary integer steps).
"""

from __future__ import annotations

import collections
import math
import re
from collections.abc import Iterable
from dataclasses import dataclass

from ..config import ProvenanceConfig
from ..models import AuthorProvenance, CommentRecord, CoordinatedCluster, PostRecord
from .entities import _NOVEL_STOPWORDS, extract_brands
from .graph_scorer import (
    compute_log_odds_trust,
    compute_temporal_regime_shift,
    fit_bipartite_reference,
    fraudar_bipartite_peeling,
    score_inductive_bipartite_author,
)


@dataclass(frozen=True)
class ProvenanceReference:
    """Frozen training/corpus statistics for strictly leak-free inductive provenance scoring."""

    brand_priors: dict[tuple[str, str], float]
    entity_degrees: dict[str, int]
    core_entities: frozenset[str]
    max_u_deg: float

IGNORED_AUTHORS = frozenset({"[deleted]", "[removed]", "AutoModerator", ""})

PROMO_HEAVY_SUBREDDITS = frozenset(
    {
        "saas",
        "entrepreneur",
        "sideproject",
        "startups",
        "microsaas",
        "indiehackers",
        "marketing",
        "b2bmarketing",
        "coldemail",
        "sales",
        "leadgeneration",
        "digital_marketing",
        "growthhacking",
        "roastmystartup",
        "ecommerce",
        "shopify",
        "dropship",
    }
)

# Fallback empirical priors for dominant category platforms when evaluating isolated
# bundles (auto-estimated directly from corpus whenever a subreddit has >= 25 indexed items).
DEFAULT_CATEGORY_PRIORS: dict[tuple[str, str], float] = {
    ("ecommerce", "shopify"): 0.15,
    ("shopify", "shopify"): 0.45,
    ("saas", "stripe"): 0.12,
    ("microsaas", "stripe"): 0.12,
    ("sales", "salesforce"): 0.12,
    ("wordpress", "wordpress"): 0.45,
}

_OWNERSHIP_CLAIM_RE = re.compile(
    r"\b(?:i\s+(?:built|created|made|launched|founded)|we\s+(?:built|launched|created)|my\s+(?:saas|tool|app|startup|product)|i['’]?m\s+the\s+(?:founder|creator|maker))\b",
    re.IGNORECASE,
)

# Optional platform-native launch prefix (e.g., Hacker News "Show HN:"), gated behind
# ProvenanceConfig.enable_platform_launch_prefix (default False for platform-agnostic scoring).
_PLATFORM_LAUNCH_CLAIM_RE = re.compile(r"\bshow\s+hn\s*:", re.IGNORECASE)

# Direct-object ownership binding: inline (?i:...) matches launch verbs & modifiers regardless of
# capitalization while requiring a proper-cased brand token or commercial domain as the direct object,
# avoiding false attribution of stack tools preceded by "using/with/on/for/in" ("I built a store on Shopify").
_DIRECT_CLAIM_OBJ_RE = re.compile(
    r"\b(?i:i\s+(?:built|created|made|launched|founded)|we\s+(?:built|launched|created)|my\s+(?:own\s+)?(?:saas|tool|app|startup|product)|i['’]?m\s+the\s+(?:founder|creator|maker)\s+of|i\s+work\s+at)\b"
    r"\s+(?i:a\s+|an\s+|the\s+|this\s+)?(?i:free\s+|open[- ]source\s+|small\s+|simple\s+|new\s+)?(?i:saas\s+|tool\s+|app\s+|platform\s+)?(?i:called\s+|named\s+)?"
    r"([A-Z][A-Za-z0-9.\-]{2,26}|[a-z0-9][a-z0-9\-]{2,24}\.(?:com|io|ai|app|dev|co|org|net|so))\b"
)

_PLATFORM_DIRECT_CLAIM_OBJ_RE = re.compile(
    r"\b(?i:show\s+hn\s*:)\s+(?i:a\s+|an\s+|the\s+|this\s+)?(?i:free\s+|open[- ]source\s+|small\s+|simple\s+|new\s+)?(?i:saas\s+|tool\s+|app\s+|platform\s+)?(?i:called\s+|named\s+)?"
    r"([A-Z][A-Za-z0-9.\-]{2,26}|[a-z0-9][a-z0-9\-]{2,24}\.(?:com|io|ai|app|dev|co|org|net|so))\b"
)

_INFRA_PLATFORM_BRANDS = frozenset(
    {
        "shopify",
        "obsidian",
        "notion",
        "stripe",
        "cloudflare",
        "vercel",
        "supabase",
        "firebase",
        "wordpress",
        "claude code",
        "chatgpt",
        "openai",
        "anthropic",
        "linear",
        "slack",
        "github",
        "aws",
        "zapier",
        "n8n",
    }
)

_NON_COMMERCIAL_HUB_DOMAINS = frozenset(
    {
        "chatgpt.com",
        "openai.com",
        "anthropic.com",
        "claude.ai",
        "theguardian.com",
        "nytimes.com",
        "bbc.com",
        "bbc.co.uk",
        "reuters.com",
        "techcrunch.com",
        "theverge.com",
        "wired.com",
        "wikipedia.org",
        "en.wikipedia.org",
        "github.io",
        "vuejs.org",
        "reactjs.org",
        "python.org",
        "npmjs.com",
        "pypi.org",
        "bilibili.com",
        "linear.app",
    }
)

_CLAIM_STOP_OBJECTS = frozenset(
    {
        "the",
        "this",
        "that",
        "with",
        "using",
        "from",
        "into",
        "after",
        "because",
        "when",
        "where",
        "something",
        "everything",
        "myself",
        "today",
        "yesterday",
        "last",
        "over",
        # Generic OS, browser, language, protocol, and common tech nouns (never a standalone indie brand)
        "mac",
        "macos",
        "ios",
        "chrome",
        "firefox",
        "safari",
        "edge",
        "vscode",
        "docker",
        "kubernetes",
        "postgres",
        "postgresql",
        "sqlite",
        "mysql",
        "redis",
        "rust",
        "golang",
        "typescript",
        "javascript",
        "java",
        "swift",
        "kotlin",
        "ruby",
        "php",
        "html",
        "css",
        "sql",
        "json",
        "yaml",
        "xml",
        "pdf",
        "csv",
        "http",
        "https",
        "ssh",
        "git",
        "cli",
        "gui",
        "tui",
        "sdk",
        "mcp",
        "llm",
        "llms",
        "gpt",
        "rag",
        "nlp",
        "ocr",
        "svg",
        "png",
        "wasm",
        "ai-powered",
        "app",
        "tool",
        "product",
        "service",
        "platform",
        "software",
        "system",
        "script",
        "website",
        "site",
        "web",
        "bot",
        "agent",
        "agents",
        "model",
        "models",
        "extension",
        "plugin",
        "library",
        "framework",
        "engine",
        "server",
        "client",
        "editor",
        "browser",
        "desktop",
        "mobile",
        "dashboard",
        "database",
        "doc",
        "docs",
        "link",
        "code",
        "idea",
        "usage",
        "hello",
        "really",
        "does",
        "free",
        "open",
        "open-source",
        "simple",
        "small",
        "fast",
        "tiny",
        "local",
        "native",
        "real",
        "new",
        "custom",
        "personal",
        "private",
        "public",
        "hacker",
        "bluesky",
        "assembly",
        "you",
        "our",
        "all",
        "any",
        "can",
        "who",
        "one",
        "two",
        "get",
        "use",
        "run",
        "make",
        "making",
        "build",
        "find",
        "learn",
        "create",
        "explain",
        "generate",
    }
) | frozenset(w.lower() for w in _NOVEL_STOPWORDS)

_COMMENT_SCOPED_HUB_DOMAINS = _NON_COMMERCIAL_HUB_DOMAINS | frozenset(
    {
        "github.com",
        "gitlab.com",
        "vercel.app",
        "netlify.app",
        "pages.dev",
        "substack.com",
        "medium.com",
        "arxiv.org",
        "youtube.com",
        "youtu.be",
        "reddit.com",
    }
)


def _has_ownership_claim(text: str, *, enable_platform_launch_prefix: bool = False) -> bool:
    if _OWNERSHIP_CLAIM_RE.search(text):
        return True
    return bool(enable_platform_launch_prefix and _PLATFORM_LAUNCH_CLAIM_RE.search(text))


def _extract_claimed_entities(
    text: str,
    domains: set[str],
    brands: set[str],
    *,
    enable_platform_launch_prefix: bool = False,
) -> set[str]:
    """Bind ownership claims to directly claimed products/indie domains, rejecting stack tools."""
    if not _has_ownership_claim(text, enable_platform_launch_prefix=enable_platform_launch_prefix):
        return set()
    claimed: set[str] = set()
    # 1. Non-hub external domains (plus >=4-char stems) present in the ownership post/comment
    for dom in domains:
        d_low = dom.lower()
        if (
            d_low in _COMMENT_SCOPED_HUB_DOMAINS
            or any(d_low.endswith("." + h) for h in _COMMENT_SCOPED_HUB_DOMAINS)
        ):
            continue
        claimed.add(d_low)
        if "." in d_low:
            stem = d_low.split(".")[0]
            if len(stem) >= 4 and stem not in _CLAIM_STOP_OBJECTS and stem not in _INFRA_PLATFORM_BRANDS:
                claimed.add(stem)
    # 2. Direct-object product names immediately governed by the claim verb (or optional platform prefix)
    direct_patterns = (
        (_DIRECT_CLAIM_OBJ_RE, _PLATFORM_DIRECT_CLAIM_OBJ_RE)
        if enable_platform_launch_prefix
        else (_DIRECT_CLAIM_OBJ_RE,)
    )
    for pat in direct_patterns:
        for m in pat.finditer(text):
            tok = m.group(1).strip(".,:;!?()[]").lower()
            if (
                len(tok) >= 3
                and tok not in _CLAIM_STOP_OBJECTS
                and tok not in _INFRA_PLATFORM_BRANDS
                and tok not in _COMMENT_SCOPED_HUB_DOMAINS
            ):
                claimed.add(tok)
                if "." in tok:
                    stem = tok.split(".")[0]
                    if len(stem) >= 4 and stem not in _CLAIM_STOP_OBJECTS and stem not in _INFRA_PLATFORM_BRANDS:
                        claimed.add(stem)
    # 3. Non-infrastructure canonical/novel brands when NOT preceded by stack prepositions ("on/using/with/for/in")
    for br in brands:
        b_low = br.lower()
        if b_low in _INFRA_PLATFORM_BRANDS or b_low in _CLAIM_STOP_OBJECTS:
            continue
        if re.search(rf"\b(?:on|in|for|with|using|via|from|off|into)\s+{re.escape(br)}\b", text, re.IGNORECASE):
            continue
        claimed.add(b_low)
    return claimed

_DISCLOSURE_RE = re.compile(
    r"\b(?:"
    r"disclaimer|(?:full\s+)?disclosure|bias\s+alert|shameless\s+plug|self[- ]promo|"
    r"co-?founder|founder\s+(?:here|of)|author\s+here|creator\s+here|"
    r"(?:the\s+)?(?:developer|creator|maker|author|builder|maintainer)\s+(?:behind|of|here)|"
    r"i\s+(?:built|made|created|founded|launched|wrote|maintain|developed|run|work\s+(?:at|for|on))|"
    r"we\s+(?:built|made|created|founded|launched|wrote|maintain|developed)|"
    r"(?:my|our)\s+(?:own\s+)?(?:tool|app|saas(?!\s+(?:team|stack|workflow|setup|company|org|business|ops|budget|spend|tools|vendors|bill))|startup|product|project|company|platform|service|open[- ]source)|"
    r"i['’]?m\s+(?:one\s+of\s+the\s+|the\s+)?(?:founder|co-?founder|creator|maker|author|developer|affiliated|ceo|cto)|"
    r"i\s+am\s+(?:one\s+of\s+the\s+|the\s+)?(?:founder|co-?founder|creator|maker|author|developer|affiliated|ceo|cto)|"
    r"working\s+on\s+this|built\s+this|made\s+this|launched\s+this"
    r")\b",
    re.IGNORECASE,
)

_WORD_RE = re.compile(r"[a-z0-9]+")


def _shingles(text: str, n: int = 5) -> set[tuple[str, ...]]:
    tokens = _WORD_RE.findall(text.lower())
    if len(tokens) < n:
        return set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def _cross_thread_duplication_ratio(items: list[tuple[str, str]]) -> float:
    if len(items) < 2:
        return 0.0
    shingled = [(tid, _shingles(body)) for tid, body in items if len(body) >= 60]
    if len(shingled) < 2:
        return 0.0
    dup_count = 0
    for i, (tid_a, sh_a) in enumerate(shingled):
        if not sh_a:
            continue
        for j, (tid_b, sh_b) in enumerate(shingled):
            if i == j or tid_a == tid_b or not sh_b:
                continue
            inter = len(sh_a & sh_b)
            union = len(sh_a | sh_b)
            if union and (inter / union) >= 0.45:
                dup_count += 1
                break
    return round(dup_count / len(shingled), 3)


def _estimate_subreddit_brand_priors(
    posts: list[PostRecord],
    comments: list[CommentRecord],
    *,
    external_priors: dict[tuple[str, str], float] | None = None,
) -> dict[tuple[str, str], float]:
    """Estimate P(brand | subreddit) from corpus when sample size >= 25, merged with defaults."""
    priors: dict[tuple[str, str], float] = dict(DEFAULT_CATEGORY_PRIORS)
    if external_priors:
        for (sub, br), val in external_priors.items():
            priors[(sub.lower(), br.lower())] = float(val)

    sub_totals: collections.Counter[str] = collections.Counter()
    sub_brand_hits: collections.Counter[tuple[str, str]] = collections.Counter()

    for p in posts:
        if p.author in IGNORED_AUTHORS:
            continue
        s = p.subreddit.lower()
        sub_totals[s] += 1
        for br in set(extract_brands(p.title, p.body)):
            sub_brand_hits[(s, br.lower())] += 1

    for c in comments:
        if c.author in IGNORED_AUTHORS:
            continue
        s = c.subreddit.lower()
        sub_totals[s] += 1
        for br in set(extract_brands(c.body)):
            sub_brand_hits[(s, br.lower())] += 1

    for (s, br_low), hits in sub_brand_hits.items():
        if sub_totals[s] >= 25:
            priors[(s, br_low)] = hits / sub_totals[s]

    return priors


def fit_provenance_reference(
    posts: Iterable[PostRecord],
    comments: Iterable[CommentRecord],
    *,
    config: ProvenanceConfig | None = None,
    brand_base_rates: dict[tuple[str, str], float] | None = None,
) -> ProvenanceReference:
    """Fit frozen subreddit brand priors and bipartite-graph statistics strictly on training data."""
    cfg = config or ProvenanceConfig()
    post_list = list(posts)
    comment_list = list(comments)

    by_author_posts: dict[str, list[PostRecord]] = collections.defaultdict(list)
    by_author_comments: dict[str, list[CommentRecord]] = collections.defaultdict(list)
    for p in post_list:
        if p.author not in IGNORED_AUTHORS:
            by_author_posts[p.author].append(p)
    for c in comment_list:
        if c.author not in IGNORED_AUTHORS:
            by_author_comments[c.author].append(c)

    sub_priors = (
        _estimate_subreddit_brand_priors(post_list, comment_list, external_priors=brand_base_rates)
        if cfg.enable_linkless_brands
        else {}
    )

    bipartite_weights: dict[str, dict[str, float]] = {}
    if cfg.enable_bipartite_graph:
        for author in sorted(set(by_author_posts) | set(by_author_comments)):
            ap = by_author_posts.get(author, [])
            ac = by_author_comments.get(author, [])
            total = len(ap) + len(ac)
            if total < cfg.min_activity:
                continue
            domain_counts = collections.Counter[str]()
            brand_counts = collections.Counter[str]()
            brand_subs_used: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
            for p in ap:
                sub_low = p.subreddit.lower()
                for dom in sorted(set(p.domains)):
                    domain_counts[dom] += 1
                if cfg.enable_linkless_brands:
                    for br in sorted(set(extract_brands(f"{p.title}\n{p.body}"))):
                        brand_counts[br] += 1
                        brand_subs_used[br][sub_low] += 1
            for c in ac:
                sub_low = c.subreddit.lower()
                for dom in sorted(set(c.domains)):
                    domain_counts[dom] += 1
                if cfg.enable_linkless_brands:
                    for br in sorted(set(extract_brands(c.body))):
                        brand_counts[br] += 1
                        brand_subs_used[br][sub_low] += 1
            u_edges: dict[str, float] = {}
            for dom, cnt in domain_counts.items():
                u_edges[f"dom:{dom}"] = math.log1p((cnt / total) / 0.01)
            for br, cnt in brand_counts.items():
                used_subs = brand_subs_used[br]
                prior = sum(
                    sub_priors.get((s, br.lower()), 0.015) * scnt for s, scnt in used_subs.items()
                ) / max(1, sum(used_subs.values()))
                if (not cfg.enable_base_rate_lift) or prior < cfg.max_brand_base_rate:
                    lift = (cnt / total) / max(0.02, prior)
                    if lift >= 2.0:
                        u_edges[f"brand:{br.lower()}"] = math.log1p(lift)
            if u_edges:
                bipartite_weights[author] = u_edges

    if cfg.enable_bipartite_graph and len(bipartite_weights) >= 3:
        e_deg, core_e, max_u_deg, _ = fit_bipartite_reference(bipartite_weights)
    else:
        e_deg, core_e, max_u_deg = {}, set(), 1.0

    return ProvenanceReference(
        brand_priors=dict(sub_priors),
        entity_degrees=e_deg,
        core_entities=frozenset(core_e),
        max_u_deg=max_u_deg,
    )


def compute_author_provenance(
    posts: Iterable[PostRecord],
    comments: Iterable[CommentRecord],
    *,
    config: ProvenanceConfig | None = None,
    brand_base_rates: dict[tuple[str, str], float] | None = None,
    reference: ProvenanceReference | None = None,
) -> list[AuthorProvenance]:
    cfg = config or ProvenanceConfig()
    post_list = list(posts)
    comment_list = list(comments)

    by_author_posts: dict[str, list[PostRecord]] = collections.defaultdict(list)
    by_author_comments: dict[str, list[CommentRecord]] = collections.defaultdict(list)

    for p in post_list:
        if p.author not in IGNORED_AUTHORS:
            by_author_posts[p.author].append(p)
    for c in comment_list:
        if c.author not in IGNORED_AUTHORS:
            by_author_comments[c.author].append(c)

    if reference is not None:
        sub_priors = dict(reference.brand_priors) if cfg.enable_linkless_brands else {}
    else:
        sub_priors = (
            _estimate_subreddit_brand_priors(post_list, comment_list, external_priors=brand_base_rates)
            if cfg.enable_linkless_brands
            else {}
        )

    # First pass: collect per-author aggregates + log-lift bipartite edge weights
    all_authors = sorted(set(by_author_posts) | set(by_author_comments))
    per_author_raw: list[dict] = []
    bipartite_weights: dict[str, dict[str, float]] = {}

    for author in all_authors:
        ap = by_author_posts.get(author, [])
        ac = by_author_comments.get(author, [])
        total = len(ap) + len(ac)
        if total < cfg.min_activity:
            continue

        subs = collections.Counter[str]()
        domain_counts = collections.Counter[str]()
        brand_counts = collections.Counter[str]()
        brand_subs_used: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
        timestamps: list[float] = []
        claimed_entities: set[str] = set()
        mod_removed = 0
        thread_bodies: list[tuple[str, str]] = []
        comment_entities: list[tuple[CommentRecord, set[str]]] = []
        dated_items: list[tuple[float, str, set[str]]] = []

        for p in ap:
            sub_low = p.subreddit.lower()
            subs[sub_low] += 1
            if p.created_utc > 0:
                timestamps.append(p.created_utc)
            if p.removed_by_category:
                mod_removed += 1
            full_text = f"{p.title}\n{p.body}"
            p_brands = set(extract_brands(full_text)) if cfg.enable_linkless_brands else set()
            p_doms = set(p.domains)
            ents = {d.lower() for d in p_doms if d.lower() not in _NON_COMMERCIAL_HUB_DOMAINS} | {
                b.lower()
                for b in p_brands
                if sub_priors.get((sub_low, b.lower()), 0.015) < cfg.max_brand_base_rate
            }
            dated_items.append((p.created_utc, sub_low, ents))
            if cfg.enable_self_claim_match:
                claimed_entities.update(
                    _extract_claimed_entities(
                        full_text,
                        p_doms,
                        p_brands,
                        enable_platform_launch_prefix=cfg.enable_platform_launch_prefix,
                    )
                )
            for dom in sorted(p_doms):
                domain_counts[dom] += 1
            for br in sorted(p_brands):
                brand_counts[br] += 1
                brand_subs_used[br][sub_low] += 1

        for c in ac:
            sub_low = c.subreddit.lower()
            subs[sub_low] += 1
            if c.created_utc > 0:
                timestamps.append(c.created_utc)
            if c.removed_by_category:
                mod_removed += 1
            thread_bodies.append((c.link_id, c.body))
            c_brands = set(extract_brands(c.body)) if cfg.enable_linkless_brands else set()
            c_doms = set(c.domains)
            ents = {d.lower() for d in c_doms if d.lower() not in _NON_COMMERCIAL_HUB_DOMAINS} | {
                b.lower()
                for b in c_brands
                if sub_priors.get((sub_low, b.lower()), 0.015) < cfg.max_brand_base_rate
            }
            comment_entities.append((c, ents))
            dated_items.append((c.created_utc, sub_low, ents))
            if cfg.enable_self_claim_match:
                claimed_entities.update(
                    _extract_claimed_entities(
                        c.body,
                        c_doms,
                        c_brands,
                        enable_platform_launch_prefix=cfg.enable_platform_launch_prefix,
                    )
                )
            for dom in sorted(c_doms):
                domain_counts[dom] += 1
            for br in sorted(c_brands):
                brand_counts[br] += 1
                brand_subs_used[br][sub_low] += 1

        # Build log-lift weighted Author x Entity bipartite edges (category hubs damped to 0)
        u_edges: dict[str, float] = {}
        for dom, cnt in domain_counts.items():
            share = cnt / total
            u_edges[f"dom:{dom}"] = math.log1p(share / 0.01)
        for br, cnt in brand_counts.items():
            used_subs = brand_subs_used[br]
            prior = sum(
                sub_priors.get((s, br.lower()), 0.015) * scnt for s, scnt in used_subs.items()
            ) / max(1, sum(used_subs.values()))
            if (not cfg.enable_base_rate_lift) or prior < cfg.max_brand_base_rate:
                lift = (cnt / total) / max(0.02, prior)
                if lift >= 2.0:
                    u_edges[f"brand:{br.lower()}"] = math.log1p(lift)
        if u_edges:
            bipartite_weights[author] = u_edges

        per_author_raw.append(
            {
                "author": author,
                "ap": ap,
                "ac": ac,
                "total": total,
                "subs": subs,
                "domain_counts": domain_counts,
                "brand_counts": brand_counts,
                "brand_subs_used": brand_subs_used,
                "timestamps": timestamps,
                "claimed_entities": claimed_entities,
                "mod_removed": mod_removed,
                "thread_bodies": thread_bodies,
                "comment_entities": comment_entities,
                "dated_items": dated_items,
            }
        )

    # Corpus-level FRAUDAR peeling (batch) OR strictly inductive scoring against frozen reference
    if not cfg.enable_bipartite_graph:
        bip_scores = {}
    elif reference is not None:
        bip_scores = {
            u: score_inductive_bipartite_author(
                edges,
                reference.entity_degrees,
                reference.core_entities,
                reference.max_u_deg,
            )
            for u, edges in bipartite_weights.items()
        }
    elif len(bipartite_weights) >= 3:
        _, _, bip_scores = fraudar_bipartite_peeling(bipartite_weights)
    else:
        bip_scores = {}

    results: list[AuthorProvenance] = []
    for row in per_author_raw:
        author = row["author"]
        ap = row["ap"]
        ac = row["ac"]
        total = row["total"]
        subs = row["subs"]
        domain_counts = row["domain_counts"]
        brand_counts = row["brand_counts"]
        brand_subs_used = row["brand_subs_used"]
        timestamps = row["timestamps"]
        claimed_entities = row["claimed_entities"]
        mod_removed = row["mod_removed"]
        thread_bodies = row["thread_bodies"]
        comment_entities = row["comment_entities"]
        dated_items = row["dated_items"]

        undisclosed_hits = 0
        if cfg.enable_self_claim_match and claimed_entities:
            claimed_patterns = [
                re.compile(rf"(?<![a-z0-9]){re.escape(ent)}(?![a-z0-9])", re.IGNORECASE)
                for ent in claimed_entities
                if len(ent) >= 3
            ]
            claim_post_link_ids = {
                lid
                for p in ap
                if p.id
                and _has_ownership_claim(
                    f"{p.title}\n{p.body}",
                    enable_platform_launch_prefix=cfg.enable_platform_launch_prefix,
                )
                for lid in (p.id, f"t3_{p.id}")
            }
            for c, ents in comment_entities:
                if c.link_id and c.link_id in claim_post_link_ids:
                    continue
                if _DISCLOSURE_RE.search(c.body):
                    continue
                if (ents & claimed_entities) or any(pat.search(c.body) for pat in claimed_patterns):
                    undisclosed_hits += 1

        promo_items = sum(cnt for s, cnt in subs.items() if s in PROMO_HEAVY_SUBREDDITS)
        promo_ratio = round(promo_items / total, 3)
        non_promo_subs = sum(1 for s in subs if s not in PROMO_HEAVY_SUBREDDITS)
        span_days = (
            round((max(timestamps) - min(timestamps)) / 86400.0, 1)
            if len(timestamps) >= 2
            else 0.0
        )

        total_dom_mentions = sum(domain_counts.values())
        if domain_counts:
            top_dom, top_cnt = min(domain_counts.items(), key=lambda kv: (-kv[1], kv[0].lower()))
            top_share = round(top_cnt / total, 3)
            hhi = round(sum((cnt / total_dom_mentions) ** 2 for cnt in domain_counts.values()), 3)
        else:
            top_dom, top_cnt, top_share, hhi = None, 0, 0.0, 0.0

        top_brand_lift = 0.0
        top_brand_base_rate = 0.0
        if brand_counts:
            brand_candidates: list[tuple[str, int, float, float, float, bool]] = []
            for b_name, b_cnt in brand_counts.items():
                b_share = round(b_cnt / total, 3)
                used_subs = brand_subs_used[b_name]
                weighted_prior = sum(
                    sub_priors.get((s, b_name.lower()), 0.015) * cnt for s, cnt in used_subs.items()
                ) / max(1, sum(used_subs.values()))
                b_prior = round(weighted_prior, 4)
                b_lift = round(b_share / max(0.02, weighted_prior), 2)
                b_qualifies = (
                    b_cnt >= cfg.min_domain_mentions
                    and b_share >= cfg.domain_share_threshold
                    and (
                        (not cfg.enable_base_rate_lift)
                        or (b_lift >= cfg.min_brand_lift and b_prior < cfg.max_brand_base_rate)
                    )
                )
                brand_candidates.append((b_name, b_cnt, b_share, b_prior, b_lift, b_qualifies))

            qualifying = [c for c in brand_candidates if c[5]]
            if qualifying:
                # Select highest-lift qualifying low-prior brand so ubiquitous platform chatter
                # (e.g. Shopify) cannot mask a concentrated niche brand.
                top_brand, top_brand_cnt, top_brand_share, top_brand_base_rate, top_brand_lift, _ = min(
                    qualifying,
                    key=lambda c: (-c[4], -c[1], c[0].lower()),
                )
            else:
                top_brand, top_brand_cnt, top_brand_share, top_brand_base_rate, top_brand_lift, _ = min(
                    brand_candidates,
                    key=lambda c: (-c[1], c[0].lower()),
                )
        else:
            top_brand, top_brand_cnt, top_brand_share = None, 0, 0.0

        dup_ratio = _cross_thread_duplication_ratio(thread_bodies) if cfg.enable_template_shingles else 0.0
        shift_js, is_hijack_pivot = (
            compute_temporal_regime_shift(dated_items, PROMO_HEAVY_SUBREDDITS)
            if cfg.enable_temporal_shift
            else (0.0, False)
        )
        bip_susp = bip_scores.get(author, 0.0) if cfg.enable_bipartite_graph else 0.0

        # Post-only broadcast burst & cross-subreddit title duplication (robust even if post body is removed)
        broadcast_ratio = round(len(ap) / max(1, total), 3)
        post_ts = sorted(p.created_utc for p in ap if p.created_utc > 0)
        burst_24h = len(post_ts) >= 2 and (post_ts[-1] - post_ts[0]) <= 86_400.0
        norm_titles = [re.sub(r"[^a-z0-9]+", " ", p.title.lower()).strip() for p in ap if p.title.strip()]
        title_dup_ratio = (
            round(1.0 - len(set(norm_titles)) / len(norm_titles), 3) if len(norm_titles) >= 2 else 0.0
        )

        # Build dimensionless normalized structural feature vector z(u) in [0, 1]
        z_self_claim = round(1.0 - math.exp(-undisclosed_hits), 4) if undisclosed_hits > 0 else 0.0

        z_domain_conc = 0.0
        flags: list[str] = []
        if undisclosed_hits > 0:
            flags.append(f"undisclosed_self_promo:{undisclosed_hits}")

        if top_dom and top_cnt >= cfg.min_domain_mentions and top_share >= cfg.domain_share_threshold:
            raw_dom_z = min(1.0, top_share * (1.0 if top_cnt >= 3 else 0.7))
            z_domain_conc = (
                round(raw_dom_z if (non_promo_subs == 0 or not cfg.enable_fan_hard_neg_guard) else raw_dom_z * 0.45, 4)
            )
            flags.append(f"single_domain_concentration:{top_dom}({top_cnt}/{total})")

        z_brand_lift = 0.0
        if (
            cfg.enable_linkless_brands
            and top_brand
            and top_brand_cnt >= cfg.min_domain_mentions
            and top_brand_share >= cfg.domain_share_threshold
            and z_domain_conc == 0.0
        ):
            passes_lift = (
                (not cfg.enable_base_rate_lift)
                or (
                    top_brand_lift >= cfg.min_brand_lift
                    and top_brand_base_rate < cfg.max_brand_base_rate
                )
            )
            if passes_lift:
                raw_lift_z = min(
                    1.0,
                    math.log1p(max(top_brand_lift, 10.0 if not cfg.enable_base_rate_lift else 0.0))
                    / math.log1p(45.0),
                )
                lift_scale = 1.0 if (non_promo_subs == 0 or not cfg.enable_fan_hard_neg_guard) else 0.45
                z_brand_lift = round(raw_lift_z * lift_scale, 4)
                flags.append(
                    f"single_brand_concentration:{top_brand}({top_brand_cnt}/{total},lift={top_brand_lift}x)"
                )

        z_template_dup = 0.0
        if dup_ratio >= 0.35 and len(ac) >= 3:
            z_template_dup = round(min(1.0, dup_ratio), 4)
            flags.append(f"cross_thread_template_dup:{int(dup_ratio * 100)}%")

        z_temporal_shift = 0.0
        if is_hijack_pivot:
            z_temporal_shift = round(shift_js, 4)
            flags.append(f"temporal_regime_shift:JS={shift_js:.2f}")

        z_promo_iso = 0.0
        if promo_ratio >= 0.85 and total >= 5 and non_promo_subs == 0:
            z_promo_iso = round(promo_ratio, 4)
            flags.append(f"promo_subreddit_only:{int(promo_ratio * 100)}%")

        z_broadcast_burst = 0.0
        if len(ap) >= 2 and broadcast_ratio >= 0.90 and burst_24h and promo_ratio >= 0.80 and non_promo_subs == 0:
            z_broadcast_burst = 1.0
            flags.append(f"promo_broadcast_burst:{len(ap)}p/<24h")

        z_title_dup = 0.0
        if title_dup_ratio >= 0.35 and len(ap) >= 2:
            z_title_dup = round(min(1.0, title_dup_ratio * 1.5), 4)
            flags.append(f"cross_sub_title_dup:{int(title_dup_ratio * 100)}%")

        z_mod_removed = 0.0
        if mod_removed >= 2:
            z_mod_removed = round(min(1.0, mod_removed / 3.0), 4)
            flags.append(f"mod_removed_history:{mod_removed}")

        z_fan_guard = 0.0
        if (
            cfg.enable_fan_hard_neg_guard
            and non_promo_subs >= 3
            and span_days >= 90
            and undisclosed_hits == 0
            and dup_ratio < 0.2
            and not is_hijack_pivot
        ):
            z_fan_guard = 1.0

        features = {
            "z_self_claim": z_self_claim,
            "z_domain_conc": z_domain_conc,
            "z_brand_lift": z_brand_lift,
            "z_template_dup": z_template_dup,
            "z_temporal_shift": z_temporal_shift,
            "z_broadcast_burst": z_broadcast_burst,
            "z_title_dup": z_title_dup,
            "z_mod_removed": z_mod_removed,
            "z_promo_iso": z_promo_iso,
            "z_bipartite": round(bip_susp, 4),
            "z_fan_guard": z_fan_guard,
        }
        score, p_risk = compute_log_odds_trust(features)

        results.append(
            AuthorProvenance(
                author=author,
                total_posts=len(ap),
                total_comments=len(ac),
                unique_subreddits=len(subs),
                non_promo_subreddits=non_promo_subs,
                activity_span_days=span_days,
                promo_sub_ratio=promo_ratio,
                top_domain=top_dom,
                top_domain_mentions=top_cnt,
                top_domain_share=top_share,
                top_brand=top_brand,
                top_brand_mentions=top_brand_cnt,
                top_brand_share=top_brand_share,
                top_brand_lift=top_brand_lift,
                domain_hhi=hhi,
                claimed_entities=sorted(claimed_entities),
                undisclosed_self_promo_hits=undisclosed_hits,
                template_duplication_ratio=dup_ratio,
                title_duplication_ratio=title_dup_ratio,
                broadcast_ratio=broadcast_ratio,
                burst_24h=burst_24h,
                temporal_shift_js=shift_js,
                bipartite_suspicion=round(bip_susp, 4),
                mod_removed_count=mod_removed,
                risk_probability=p_risk,
                authenticity_score=score,
                feature_vector=features,
                flags=flags,
            )
        )

    results.sort(key=lambda r: (r.authenticity_score, -(r.total_posts + r.total_comments)))
    return results


def detect_coordinated_clusters(
    posts: Iterable[PostRecord],
    comments: Iterable[CommentRecord],
    provenance: Iterable[AuthorProvenance],
    *,
    config: ProvenanceConfig | None = None,
) -> list[CoordinatedCluster]:
    """Identify domains or link-less brands promoted by multiple distinct accounts."""
    cfg = config or ProvenanceConfig()
    score_by_author = {p.author: p.authenticity_score for p in provenance}

    ent_authors: dict[tuple[str, str], set[str]] = collections.defaultdict(set)
    ent_subs: dict[tuple[str, str], set[str]] = collections.defaultdict(set)
    ent_mentions: collections.Counter[tuple[str, str]] = collections.Counter()

    for p in posts:
        if p.author in IGNORED_AUTHORS:
            continue
        for dom in set(p.domains):
            k = ("domain", dom)
            ent_authors[k].add(p.author)
            ent_subs[k].add(p.subreddit)
            ent_mentions[k] += 1
        if cfg.enable_linkless_brands:
            for br in set(extract_brands(p.title, p.body)):
                k = ("brand", br)
                ent_authors[k].add(p.author)
                ent_subs[k].add(p.subreddit)
                ent_mentions[k] += 1

    for c in comments:
        if c.author in IGNORED_AUTHORS:
            continue
        for dom in set(c.domains):
            k = ("domain", dom)
            ent_authors[k].add(c.author)
            ent_subs[k].add(c.subreddit)
            ent_mentions[k] += 1
        if cfg.enable_linkless_brands:
            for br in set(extract_brands(c.body)):
                k = ("brand", br)
                ent_authors[k].add(c.author)
                ent_subs[k].add(c.subreddit)
                ent_mentions[k] += 1

    clusters: list[CoordinatedCluster] = []
    for (kind, entity), authors in ent_authors.items():
        if len(authors) < cfg.cluster_min_authors:
            continue
        flagged_cnt = sum(
            1 for a in authors if score_by_author.get(a, 100) <= cfg.flag_score_threshold
        )
        flagged_ratio = round(flagged_cnt / len(authors), 3)
        clusters.append(
            CoordinatedCluster(
                entity=entity,
                entity_kind=kind,
                author_count=len(authors),
                total_mentions=ent_mentions[(kind, entity)],
                subreddits=sorted(ent_subs[(kind, entity)]),
                authors=sorted(authors),
                flagged_author_ratio=flagged_ratio,
            )
        )

    clusters.sort(key=lambda c: (-c.flagged_author_ratio, -c.author_count, -c.total_mentions))
    return clusters


def _expand_owned_tokens(raw_tokens: Iterable[str]) -> set[str]:
    """Normalize owned tokens/domains and extract >=4-char non-hub domain stems, filtering stopwords & infra brands."""
    owned: set[str] = set()
    for raw in raw_tokens:
        tok = raw.strip().lower()
        if (
            len(tok) < 3
            or tok in _CLAIM_STOP_OBJECTS
            or tok in _INFRA_PLATFORM_BRANDS
            or tok in _COMMENT_SCOPED_HUB_DOMAINS
            or any(tok.endswith("." + h) for h in _COMMENT_SCOPED_HUB_DOMAINS)
        ):
            continue
        owned.add(tok)
        if "." in tok:
            stem = tok.split(".")[0]
            if (
                len(stem) >= 4
                and stem not in _CLAIM_STOP_OBJECTS
                and stem not in _INFRA_PLATFORM_BRANDS
            ):
                owned.add(stem)
    return owned


def should_quarantine_comment(
    profile: AuthorProvenance,
    comment_body: str,
    *,
    flag_score_threshold: int = 75,
    comment_scoped: bool = True,
    extra_owned_tokens: Iterable[str] | None = None,
) -> bool:
    """Decide whether a single reply from ``profile`` should be quarantined before RAG assembly.

    In ``comment_scoped=True`` mode, flagged accounts carrying explicit launch-bound tokens
    (``profile.claimed_entities`` plus optional ``extra_owned_tokens``) are quarantined only
    when the reply references one of those owned tokens or non-hub domain stems on a word
    boundary (filtering stopwords via ``_CLAIM_STOP_OBJECTS`` and ubiquitous infrastructure
    platforms via ``_INFRA_PLATFORM_BRANDS``). Flagged accounts without explicit ownership
    tokens retain account-level quarantine.
    """
    if profile.authenticity_score > flag_score_threshold:
        return False
    if not comment_scoped:
        return True
    raw_tokens = list(profile.claimed_entities)
    if extra_owned_tokens:
        raw_tokens.extend(extra_owned_tokens)
    owned = _expand_owned_tokens(raw_tokens)
    if not owned:
        return True
    for tok in sorted(owned):
        if re.search(rf"(?<![a-z0-9]){re.escape(tok)}(?![a-z0-9])", comment_body, re.IGNORECASE):
            return True
    return False
