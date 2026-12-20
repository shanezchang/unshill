"""Zero-LLM deterministic Account-Graph Provenance Scorer and Cluster Detector.

Tracks both explicit domains and link-less commercial brand mentions across subreddits,
calibrating concentration against subreddit base-rate priors (Entity Lift) to separate
undisclosed self-promotion and stealth brand pushers from genuine multi-community fans
and category-platform merchants.
"""

from __future__ import annotations

import collections
import re
from collections.abc import Iterable

from ..config import ProvenanceConfig
from ..models import AuthorProvenance, CommentRecord, CoordinatedCluster, PostRecord
from .entities import extract_brands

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

# Fallback empirical priors for dominant category platforms when evaluating small isolated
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

_DISCLOSURE_RE = re.compile(
    r"\b(?:disclaimer|full\s+disclosure|bias\s+alert|i\s+(?:built|made|work\s+at|founded)|we\s+built|my\s+(?:own\s+)?(?:tool|app|saas|startup|product)|i['’]?m\s+(?:the\s+)?(?:founder|creator|maker|affiliated))\b",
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


def compute_author_provenance(
    posts: Iterable[PostRecord],
    comments: Iterable[CommentRecord],
    *,
    config: ProvenanceConfig | None = None,
    brand_base_rates: dict[tuple[str, str], float] | None = None,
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

    sub_priors = (
        _estimate_subreddit_brand_priors(post_list, comment_list, external_priors=brand_base_rates)
        if cfg.enable_linkless_brands
        else {}
    )

    all_authors = sorted(set(by_author_posts) | set(by_author_comments))
    results: list[AuthorProvenance] = []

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
            if cfg.enable_self_claim_match and _OWNERSHIP_CLAIM_RE.search(full_text):
                claimed_entities.update(d.lower() for d in p_doms)
                claimed_entities.update(b.lower() for b in p_brands)
            for dom in p_doms:
                domain_counts[dom] += 1
            for br in p_brands:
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
            ents = {d.lower() for d in c_doms} | {b.lower() for b in c_brands}
            comment_entities.append((c, ents))
            if cfg.enable_self_claim_match and _OWNERSHIP_CLAIM_RE.search(c.body):
                claimed_entities.update(ents)
            for dom in c_doms:
                domain_counts[dom] += 1
            for br in c_brands:
                brand_counts[br] += 1
                brand_subs_used[br][sub_low] += 1

        undisclosed_hits = 0
        if cfg.enable_self_claim_match and claimed_entities:
            claimed_patterns = [
                re.compile(rf"(?<![a-z0-9]){re.escape(ent)}(?![a-z0-9])", re.IGNORECASE)
                for ent in claimed_entities
                if len(ent) >= 3
            ]
            for c, ents in comment_entities:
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
            top_dom, top_cnt = domain_counts.most_common(1)[0]
            top_share = round(top_cnt / total, 3)
            hhi = round(sum((cnt / total_dom_mentions) ** 2 for cnt in domain_counts.values()), 3)
        else:
            top_dom, top_cnt, top_share, hhi = None, 0, 0.0, 0.0

        top_brand_lift = 0.0
        top_brand_base_rate = 0.0
        if brand_counts:
            top_brand, top_brand_cnt = brand_counts.most_common(1)[0]
            top_brand_share = round(top_brand_cnt / total, 3)
            used_subs = brand_subs_used[top_brand]
            weighted_prior = sum(
                sub_priors.get((s, top_brand.lower()), 0.015) * cnt for s, cnt in used_subs.items()
            ) / max(1, sum(used_subs.values()))
            top_brand_base_rate = round(weighted_prior, 4)
            top_brand_lift = round(top_brand_share / max(0.02, weighted_prior), 2)
        else:
            top_brand, top_brand_cnt, top_brand_share = None, 0, 0.0

        dup_ratio = _cross_thread_duplication_ratio(thread_bodies) if cfg.enable_template_shingles else 0.0

        score = 100
        flags: list[str] = []

        if undisclosed_hits > 0:
            score -= min(45, 25 + 10 * (undisclosed_hits - 1))
            flags.append(f"undisclosed_self_promo:{undisclosed_hits}")

        if top_dom and top_cnt >= cfg.min_domain_mentions and top_share >= cfg.domain_share_threshold:
            if cfg.enable_fan_hard_neg_guard:
                penalty = 30 if non_promo_subs == 0 else 15
            else:
                penalty = 30
            score -= penalty
            flags.append(f"single_domain_concentration:{top_dom}({top_cnt}/{total})")
        elif (
            cfg.enable_linkless_brands
            and top_brand
            and top_brand_cnt >= cfg.min_domain_mentions
            and top_brand_share >= cfg.domain_share_threshold
        ):
            is_isolated = non_promo_subs == 0 or (not cfg.enable_fan_hard_neg_guard)
            passes_lift = (
                (not cfg.enable_base_rate_lift)
                or (
                    top_brand_lift >= cfg.min_brand_lift
                    and top_brand_base_rate < cfg.max_brand_base_rate
                )
            )
            if is_isolated and passes_lift:
                score -= 28
                flags.append(
                    f"single_brand_concentration:{top_brand}({top_brand_cnt}/{total},lift={top_brand_lift}x)"
                )

        if dup_ratio >= 0.35 and len(ac) >= 3:
            score -= 25
            flags.append(f"cross_thread_template_dup:{int(dup_ratio * 100)}%")

        if promo_ratio >= 0.85 and total >= 5 and non_promo_subs == 0:
            score -= 15
            flags.append(f"promo_subreddit_only:{int(promo_ratio * 100)}%")

        if mod_removed >= 2:
            score -= min(20, 8 * mod_removed)
            flags.append(f"mod_removed_history:{mod_removed}")

        if (
            cfg.enable_fan_hard_neg_guard
            and non_promo_subs >= 3
            and span_days >= 90
            and undisclosed_hits == 0
            and dup_ratio < 0.2
        ):
            score = min(100, score + 10)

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
                mod_removed_count=mod_removed,
                authenticity_score=max(0, min(100, score)),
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
