"""Deterministic single-thread / snippet diagnostic engine for the workbench and API."""

from __future__ import annotations

import re

from pydantic import BaseModel, Field

from ..config import ProvenanceConfig
from ..models import AuthorProvenance, CommentRecord, PostRecord, TreeSignal
from ..providers.base import extract_domains
from .entities import extract_brands, extract_churn_pairs
from .provenance import compute_author_provenance
from .signals import extract_tree_signals

_TRANSCRIPT_LINE_RE = re.compile(
    r"^\s*(?:u/)?([A-Za-z0-9_-]{3,24})\s*[:\-]\s+(.+)$"
)

_OWNERSHIP_RE = re.compile(
    r"\b(?:i\s+(?:built|created|made|launched|founded)|we\s+(?:built|launched|created)|my\s+(?:saas|tool|app|startup|product)|i['’]?m\s+the\s+(?:founder|creator|maker))\b",
    re.IGNORECASE,
)

_DISCLOSURE_RE = re.compile(
    r"\b(?:disclaimer|full\s+disclosure|bias\s+alert|i\s+(?:built|made|work\s+at|founded)|we\s+built|my\s+(?:own\s+)?(?:tool|app|saas|startup|product)|i['’]?m\s+(?:the\s+)?(?:founder|creator|maker|affiliated))\b",
    re.IGNORECASE,
)

_PROMO_PHRASE_RE = re.compile(
    r"\b(?:game\s*changer|completely\s+replaced|check\s+out|dm\s+me\s+for\s+access|happy\s+to\s+share\s+a\s+link|drop\s+a\s+comment|10x\s+(?:faster|cheaper|better)|saved\s+us\s+hours\s+every\s+week)\b",
    re.IGNORECASE,
)


class DiagnosticFinding(BaseModel):
    severity: str  # "high" | "medium" | "info"
    code: str
    detail: str


class DiagnosticResult(BaseModel):
    mode: str  # "snippet" | "permalink"
    target: str = ""
    verdict: str  # "Clean Signal" | "Mixed / Caution" | "High Stealth-Shill Risk"
    trust_score: int = Field(ge=0, le=100)
    items_analyzed: int = 0
    unique_authors: int = 0
    detected_brands: list[str] = Field(default_factory=list)
    detected_domains: list[str] = Field(default_factory=list)
    linkless_brands: list[str] = Field(default_factory=list)
    churn_pairs: list[list[str]] = Field(default_factory=list)
    findings: list[DiagnosticFinding] = Field(default_factory=list)
    signals: list[TreeSignal] = Field(default_factory=list)
    flagged_authors: list[AuthorProvenance] = Field(default_factory=list)


def _verdict_for_score(score: int) -> str:
    if score >= 80:
        return "Clean Signal"
    if score >= 55:
        return "Mixed / Caution"
    return "High Stealth-Shill Risk"


def diagnose_text(
    text: str,
    *,
    subreddit: str = "SaaS",
    target_brand: str = "",
) -> DiagnosticResult:
    """Run deterministic provenance, link-less brand, and signal diagnostics on pasted text.

    Supports either a single comment/post snippet or a multi-line transcript formatted as
    ``u/username: comment body`` across multiple turns.
    """
    raw = (text or "").strip()
    if not raw:
        return DiagnosticResult(
            mode="snippet",
            verdict="Clean Signal",
            trust_score=100,
            findings=[
                DiagnosticFinding(
                    severity="info",
                    code="empty_input",
                    detail="Paste a Reddit thread, comment, or multi-author transcript to audit.",
                )
            ],
        )

    comments: list[CommentRecord] = []
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    parsed_turns = 0
    for idx, line in enumerate(lines):
        m = _TRANSCRIPT_LINE_RE.match(line)
        if m:
            parsed_turns += 1
            author, body = m.group(1), m.group(2).strip()
            comments.append(
                CommentRecord(
                    id=f"diag_{idx}",
                    link_id=f"t3_diag_{idx // 2}",
                    parent_id="t3_diag_0",
                    subreddit=subreddit,
                    author=author,
                    body=body,
                    created_utc=1_790_000_000 + idx * 3600,
                    domains=extract_domains(body),
                )
            )

    if parsed_turns == 0:
        comments.append(
            CommentRecord(
                id="diag_0",
                link_id="t3_diag_0",
                parent_id="t3_diag_0",
                subreddit=subreddit,
                author="snippet_author",
                body=raw,
                created_utc=1_790_000_000,
                domains=extract_domains(raw),
            )
        )

    return diagnose_records(
        posts=[],
        comments=comments,
        mode="snippet",
        target=target_brand or f"r/{subreddit}",
        extra_context_posts=[],
        extra_context_comments=[],
    )


def diagnose_records(
    *,
    posts: list[PostRecord],
    comments: list[CommentRecord],
    mode: str = "permalink",
    target: str = "",
    extra_context_posts: list[PostRecord] | None = None,
    extra_context_comments: list[CommentRecord] | None = None,
) -> DiagnosticResult:
    """Audit a thread's posts/comments, optionally enriched with corpus author history."""
    cfg = ProvenanceConfig(min_activity=2, flag_score_threshold=75)
    thread_authors = {
        x.author for x in [*posts, *comments] if x.author not in {"[deleted]", "[removed]", "AutoModerator", ""}
    }

    # Merge matching historical items from the local DB so repeat shills are caught cross-thread.
    merged_posts = list(posts)
    merged_comments = list(comments)
    seen_p = {p.id for p in merged_posts}
    seen_c = {c.id for c in merged_comments}
    for hp in extra_context_posts or []:
        if hp.author in thread_authors and hp.id not in seen_p:
            merged_posts.append(hp)
            seen_p.add(hp.id)
    for hc in extra_context_comments or []:
        if hc.author in thread_authors and hc.id not in seen_c:
            merged_comments.append(hc)
            seen_c.add(hc.id)

    provenance = compute_author_provenance(merged_posts, merged_comments, config=cfg)
    score_map = {a.author: a.authenticity_score for a in provenance}
    flagged = [
        a for a in provenance if a.author in thread_authors and a.authenticity_score <= cfg.flag_score_threshold
    ]

    # Collect thread-local entities, churn pairs, and signals
    all_domains: list[str] = []
    all_brands: list[str] = []
    linkless_brands: list[str] = []
    churn_pairs: list[list[str]] = []
    seen_dom: set[str] = set()
    seen_br: set[str] = set()
    seen_ll: set[str] = set()
    seen_pair: set[tuple[str, str]] = set()
    promo_phrase_hits = 0
    ownership_without_disclosure = 0

    for item_text, item_domains in [
        *[(f"{p.title}\n{p.body}", p.domains) for p in posts],
        *[(c.body, c.domains) for c in comments],
    ]:
        for d in item_domains:
            if d not in seen_dom:
                seen_dom.add(d)
                all_domains.append(d)
        brands = extract_brands(item_text)
        for b in brands:
            if b not in seen_br:
                seen_br.add(b)
                all_brands.append(b)
            if not item_domains and b not in seen_ll:
                seen_ll.add(b)
                linkless_brands.append(b)
        for src, dst in extract_churn_pairs(item_text):
            if (src, dst) not in seen_pair:
                seen_pair.add((src, dst))
                churn_pairs.append([src, dst])
        if _PROMO_PHRASE_RE.search(item_text or ""):
            promo_phrase_hits += 1
        if _OWNERSHIP_RE.search(item_text or "") and not _DISCLOSURE_RE.search(item_text or ""):
            ownership_without_disclosure += 1

    signals = extract_tree_signals(comments, author_scores=score_map)
    dissent_hits = [s for s in signals if s.signal_type == "peer_dissent"]

    findings: list[DiagnosticFinding] = []
    trust_score = 96

    if flagged:
        worst = min(a.authenticity_score for a in flagged)
        penalty = min(48, 22 + 12 * (len(flagged) - 1) + max(0, (75 - worst) // 3))
        trust_score -= penalty
        findings.append(
            DiagnosticFinding(
                severity="high",
                code="flagged_provenance_authors",
                detail=(
                    f"{len(flagged)} participant(s) triggered cross-thread provenance flags "
                    f"(lowest authenticity score: {worst}/100)."
                ),
            )
        )

    if dissent_hits:
        trust_score -= min(28, 16 * len(dissent_hits))
        findings.append(
            DiagnosticFinding(
                severity="high",
                code="peer_dissent_callout",
                detail=f"{len(dissent_hits)} comment(s) explicitly called out shilling, self-promotion, or disguised ads.",
            )
        )

    if promo_phrase_hits > 0 and (all_brands or all_domains):
        trust_score -= min(22, 11 * promo_phrase_hits)
        findings.append(
            DiagnosticFinding(
                severity="medium",
                code="promotional_pitch_cadence",
                detail=f"Detected {promo_phrase_hits} high-pressure promotional pitch phrase(s) paired with brand/domain mentions.",
            )
        )

    if linkless_brands and not all_domains:
        findings.append(
            DiagnosticFinding(
                severity="info",
                code="linkless_brand_surface",
                detail=(
                    f"Zero clickable URLs present, yet {len(linkless_brands)} commercial brand(s) "
                    f"detected via link-less entity matching ({', '.join(linkless_brands[:6])})."
                ),
            )
        )

    if churn_pairs:
        findings.append(
            DiagnosticFinding(
                severity="info",
                code="competitor_churn_flow",
                detail=(
                    "Extracted explicit switching flow(s): "
                    + ", ".join(f"{a} -> {b}" for a, b in churn_pairs[:5])
                ),
            )
        )

    if ownership_without_disclosure > 0:
        trust_score -= 15
        findings.append(
            DiagnosticFinding(
                severity="high",
                code="undisclosed_ownership_claim",
                detail="Text indicates product ownership without explicit conflict-of-interest disclosure.",
            )
        )

    if not findings:
        findings.append(
            DiagnosticFinding(
                severity="info",
                code="no_risk_flags",
                detail="No undisclosed self-promotion, peer dissent, or concentrated promo patterns detected.",
            )
        )

    trust_score = max(0, min(100, trust_score))
    return DiagnosticResult(
        mode=mode,
        target=target,
        verdict=_verdict_for_score(trust_score),
        trust_score=trust_score,
        items_analyzed=len(posts) + len(comments),
        unique_authors=len(thread_authors),
        detected_brands=all_brands,
        detected_domains=all_domains,
        linkless_brands=linkless_brands,
        churn_pairs=churn_pairs,
        findings=findings,
        signals=signals[:20],
        flagged_authors=flagged[:12],
    )
