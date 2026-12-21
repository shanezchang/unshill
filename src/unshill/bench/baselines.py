"""Apples-to-apples competing baselines and modular Unshill ablations for UnshillBench."""

from __future__ import annotations

import collections
import re
from collections.abc import Callable

from ..analysis.provenance import PROMO_HEAVY_SUBREDDITS, compute_author_provenance
from ..config import ProvenanceConfig
from .schema import ProvenanceCase

ScoreFn = Callable[[ProvenanceCase], tuple[float, bool]]

_BUZZWORD_RE = re.compile(
    r"\b(?:game\s*changer|10x|completely\s+replaced|check\s+out|dm\s+me|saved\s+us\s+hours|life\s*saver|love\s+using|highly\s+recommend|switched\s+to|try\s+[a-z0-9]+)\b",
    re.IGNORECASE,
)

_DISCLOSURE_RE = re.compile(
    r"\b(?:disclaimer|full\s+disclosure|i\s+built|we\s+built|i['’]?m\s+the\s+founder)\b",
    re.IGNORECASE,
)


def _parse_priors(case: ProvenanceCase) -> dict[tuple[str, str], float]:
    out: dict[tuple[str, str], float] = {}
    for key, val in case.subreddit_priors.items():
        if ":" in key:
            sub, brand = key.split(":", 1)
            out[(sub.lower(), brand.lower())] = float(val)
    return out


def score_url_only_baseline(case: ProvenanceCase) -> tuple[float, bool]:
    """Baseline 1: Classic outbound URL / domain concentration detector (blind to link-less shills)."""
    items = [
        *[p for p in case.posts if p.author == case.target_author],
        *[c for c in case.comments if c.author == case.target_author],
    ]
    if not items:
        return 0.0, False
    dom_counts: collections.Counter[str] = collections.Counter()
    for it in items:
        for d in set(it.domains):
            dom_counts[d] += 1
    if not dom_counts:
        return 0.05, False
    _, top_cnt = dom_counts.most_common(1)[0]
    share = top_cnt / len(items)
    prob = min(1.0, share * (1.0 if top_cnt >= 2 else 0.45))
    return round(prob, 4), (top_cnt >= 2 and share >= 0.35)


def score_text_buzzword_baseline(case: ProvenanceCase) -> tuple[float, bool]:
    """Baseline 2: Text-only promotional phrasing heuristic across the author's comments."""
    comments = [c for c in case.comments if c.author == case.target_author]
    if not comments:
        return 0.0, False
    hits = sum(1 for c in comments if _BUZZWORD_RE.search(c.body))
    ratio = hits / len(comments)
    return round(ratio, 4), (hits >= 2 and ratio >= 0.4)


def score_promo_sub_only_baseline(case: ProvenanceCase) -> tuple[float, bool]:
    """Baseline 3: Subreddit-isolation heuristic flagging promo-community-only accounts."""
    items = [
        *[p for p in case.posts if p.author == case.target_author],
        *[c for c in case.comments if c.author == case.target_author],
    ]
    if not items:
        return 0.0, False
    promo = sum(1 for it in items if it.subreddit.lower() in PROMO_HEAVY_SUBREDDITS)
    ratio = promo / len(items)
    return round(ratio, 4), (ratio >= 0.85 and len(items) >= 3)


def score_single_post_baseline(case: ProvenanceCase) -> tuple[float, bool]:
    """Baseline 4: Single-comment isolated heuristic (no cross-thread author history)."""
    comments = [c for c in case.comments if c.author == case.target_author]
    if not comments:
        return 0.0, False
    target = comments[-1]
    score = 0.0
    if target.domains:
        score += 0.45
    if _BUZZWORD_RE.search(target.body):
        score += 0.40
    if _DISCLOSURE_RE.search(target.body):
        score -= 0.25
    prob = max(0.0, min(1.0, score))
    return round(prob, 4), prob >= 0.45


def make_unshill_scorer(config: ProvenanceConfig) -> ScoreFn:
    """Wrap the production Unshill provenance engine with a specific ablation config."""

    def _score(case: ProvenanceCase) -> tuple[float, bool]:
        priors = _parse_priors(case)
        profiles = compute_author_provenance(
            case.posts,
            case.comments,
            config=config,
            brand_base_rates=priors,
        )
        by_author = {p.author: p for p in profiles}
        prof = by_author.get(case.target_author)
        if prof is None:
            return 0.0, False
        risk_prob = round((100 - prof.authenticity_score) / 100.0, 4)
        flagged = prof.authenticity_score <= config.flag_score_threshold
        return risk_prob, flagged

    return _score


def get_baseline_scorers() -> list[tuple[str, ScoreFn]]:
    return [
        ("URL-Only Filter", score_url_only_baseline),
        ("Text Buzzword Filter", score_text_buzzword_baseline),
        ("Promo-Subreddit Only", score_promo_sub_only_baseline),
        ("Single-Comment Heuristic", score_single_post_baseline),
        ("Unshill (Full)", make_unshill_scorer(ProvenanceConfig())),
    ]


def get_ablation_scorers() -> list[tuple[str, ScoreFn]]:
    return [
        ("Unshill (Full)", make_unshill_scorer(ProvenanceConfig())),
        ("  w/o Link-less Brands", make_unshill_scorer(ProvenanceConfig(enable_linkless_brands=False))),
        ("  w/o Self-Claim Match", make_unshill_scorer(ProvenanceConfig(enable_self_claim_match=False))),
        ("  w/o Base-Rate Lift", make_unshill_scorer(ProvenanceConfig(enable_base_rate_lift=False))),
        ("  w/o Fan Hard-Neg Guard", make_unshill_scorer(ProvenanceConfig(enable_fan_hard_neg_guard=False))),
        ("  w/o Template Shingles", make_unshill_scorer(ProvenanceConfig(enable_template_shingles=False))),
        ("  w/o Temporal Shift (JS)", make_unshill_scorer(ProvenanceConfig(enable_temporal_shift=False))),
        ("  w/o Bipartite Graph", make_unshill_scorer(ProvenanceConfig(enable_bipartite_graph=False))),
    ]
