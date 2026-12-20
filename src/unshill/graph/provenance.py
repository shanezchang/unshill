"""Zero-LLM deterministic Account-Graph Provenance Scorer.

Produces transparent, objective behavioral risk features rather than opaque verdicts.
Specifically designed to distinguish undisclosed self-promotion and coordinated promo
accounts from genuine multi-community enthusiasts (hard negatives).
"""

from __future__ import annotations

import collections
import re
from collections.abc import Iterable

from ..models import AuthorProvenance, CommentRecord, PostRecord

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
    }
)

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


def _max_cross_thread_similarity(items: list[tuple[str, str]]) -> float:
    """Estimate fraction of comments that closely repeat copy from another thread."""
    if len(items) < 2:
        return 0.0
    shingled = [(tid, _shingles(body)) for tid, body in items if len(body) >= 60]
    if len(shingled) < 2:
        return 0.0
    dup_count = 0
    for i, (tid_a, sh_a) in enumerate(shingled):
        if not sh_a:
            continue
        matched = False
        for j, (tid_b, sh_b) in enumerate(shingled):
            if i == j or tid_a == tid_b or not sh_b:
                continue
            inter = len(sh_a & sh_b)
            union = len(sh_a | sh_b)
            if union and (inter / union) >= 0.45:
                matched = True
                break
        if matched:
            dup_count += 1
    return round(dup_count / len(shingled), 3)


def compute_author_provenance(
    posts: Iterable[PostRecord],
    comments: Iterable[CommentRecord],
    *,
    min_activity: int = 1,
) -> list[AuthorProvenance]:
    by_author_posts: dict[str, list[PostRecord]] = collections.defaultdict(list)
    by_author_comments: dict[str, list[CommentRecord]] = collections.defaultdict(list)

    for p in posts:
        if p.author not in IGNORED_AUTHORS:
            by_author_posts[p.author].append(p)
    for c in comments:
        if c.author not in IGNORED_AUTHORS:
            by_author_comments[c.author].append(c)

    all_authors = sorted(set(by_author_posts) | set(by_author_comments))
    results: list[AuthorProvenance] = []

    for author in all_authors:
        ap = by_author_posts.get(author, [])
        ac = by_author_comments.get(author, [])
        total = len(ap) + len(ac)
        if total < min_activity:
            continue

        subs = collections.Counter[str]()
        domain_counts = collections.Counter[str]()
        timestamps: list[float] = []
        claimed_domains: set[str] = set()
        mod_removed = 0
        thread_bodies: list[tuple[str, str]] = []

        # Pass 1: collect subreddit distribution, domains, timestamps, and explicit ownership claims
        for p in ap:
            subs[p.subreddit.lower()] += 1
            if p.created_utc > 0:
                timestamps.append(p.created_utc)
            if p.removed_by_category:
                mod_removed += 1
            full_text = f"{p.title}\n{p.body}"
            if _OWNERSHIP_CLAIM_RE.search(full_text):
                claimed_domains.update(p.domains)
            for dom in set(p.domains):
                domain_counts[dom] += 1

        for c in ac:
            subs[c.subreddit.lower()] += 1
            if c.created_utc > 0:
                timestamps.append(c.created_utc)
            if c.removed_by_category:
                mod_removed += 1
            thread_bodies.append((c.link_id, c.body))
            if _OWNERSHIP_CLAIM_RE.search(c.body):
                claimed_domains.update(c.domains)
            for dom in set(c.domains):
                domain_counts[dom] += 1

        # Pass 2: cross-match undisclosed self-promotion in third-party comments
        undisclosed_hits = 0
        if claimed_domains:
            for c in ac:
                c_doms = set(c.domains)
                if (c_doms & claimed_domains) and not _DISCLOSURE_RE.search(c.body):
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

        dup_ratio = _max_cross_thread_similarity(thread_bodies)

        # Transparent, additive penalty model (starts at 100 = organic baseline)
        score = 100
        flags: list[str] = []

        if undisclosed_hits > 0:
            score -= min(45, 25 + 10 * (undisclosed_hits - 1))
            flags.append(f"undisclosed_self_promo:{undisclosed_hits}")

        if top_dom and top_cnt >= 3 and top_share >= 0.35:
            # Soften penalty when account shows genuine breadth in non-promo communities (hard-negative guard)
            penalty = 30 if non_promo_subs == 0 else 15
            score -= penalty
            flags.append(f"single_domain_concentration:{top_dom}({top_cnt}/{total})")

        if dup_ratio >= 0.35 and len(ac) >= 3:
            score -= 25
            flags.append(f"cross_thread_template_dup:{int(dup_ratio * 100)}%")

        if promo_ratio >= 0.85 and total >= 5 and non_promo_subs == 0:
            score -= 15
            flags.append(f"promo_subreddit_only:{int(promo_ratio * 100)}%")

        if mod_removed >= 2:
            score -= min(20, 8 * mod_removed)
            flags.append(f"mod_removed_history:{mod_removed}")

        # Organic breadth bonus (protects genuine multi-community fans)
        if non_promo_subs >= 3 and span_days >= 90 and undisclosed_hits == 0 and dup_ratio < 0.2:
            score = min(100, score + 10)

        results.append(
            AuthorProvenance(
                author=author,
                total_posts=len(ap),
                total_comments=len(ac),
                unique_subreddits=len(subs),
                activity_span_days=span_days,
                promo_sub_ratio=promo_ratio,
                top_domain=top_dom,
                top_domain_mentions=top_cnt,
                top_domain_share=top_share,
                domain_hhi=hhi,
                claimed_domains=sorted(claimed_domains),
                undisclosed_self_promo_hits=undisclosed_hits,
                template_duplication_ratio=dup_ratio,
                mod_removed_count=mod_removed,
                authenticity_score=max(0, min(100, score)),
                flags=flags,
            )
        )

    results.sort(key=lambda r: (r.authenticity_score, -(r.total_posts + r.total_comments)))
    return results
