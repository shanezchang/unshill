"""Privacy-preserving English Markdown report renderer for cohort audits."""

from __future__ import annotations

from datetime import UTC, datetime

from ..models import CohortAuditSummary
from ..storage.sqlite import anonymize_domain, hash_author


def render_markdown_report(
    summary: CohortAuditSummary,
    *,
    title: str = "Unshill Commercial Cohort Audit",
    anonymize: bool = True,
    salt: str = "unshill-v0.1",
) -> str:
    now = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")

    def fmt_author(name: str) -> str:
        return hash_author(name, salt) if anonymize else name

    def fmt_domain(dom: str | None) -> str:
        if not dom:
            return "-"
        return anonymize_domain(dom, salt) if anonymize else dom

    lines = [
        f"# {title}",
        "",
        f"> Generated at `{now}` · Anonymized: `{anonymize}` · Zero-LLM Deterministic Provenance Pass",
        "",
        "## Overview",
        "",
        f"- **Indexed corpus**: `{summary.total_posts}` posts, `{summary.total_comments}` nested comments, `{summary.total_unique_authors}` unique authors across `{len(summary.subreddit_breakdown)}` subreddits.",
        f"- **Provenance audit (`min_activity >= 2`)**: `{summary.authors_audited}` multi-item authors evaluated; **`{summary.flagged_authors}` flagged (`{summary.flagged_rate_pct}%`)**.",
        f"- **Flagged signal breakdown**: `{summary.undisclosed_self_promo_authors}` undisclosed self-promotion, `{summary.single_domain_spam_authors}` single-domain concentration, `{summary.template_dup_authors}` cross-thread template duplication.",
        f"- **Comment-tree signals**: `{summary.tree_signal_counts.get('total', 0)}` total (`{summary.tree_signal_counts.get('churn_intent', 0)}` churn intent, `{summary.tree_signal_counts.get('wtp_signal', 0)}` WTP, `{summary.tree_signal_counts.get('peer_dissent', 0)}` peer dissent).",
        "",
        "## Subreddit Breakdown",
        "",
        "| Subreddit | Posts | Comments | Authors | Flagged | Domain Items | Churn | WTP | Dissent |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary.subreddit_breakdown:
        lines.append(
            f"| `r/{row.subreddit}` | {row.posts} | {row.comments} | {row.unique_authors} | "
            f"{row.flagged_authors} ({row.flagged_rate_pct}%) | {row.domain_bearing_items} | "
            f"{row.churn_signals} | {row.wtp_signals} | {row.peer_dissent_signals} |"
        )

    lines.extend(["", "## Top Flagged Account Profiles (Objective Risk Signals)", ""])
    if summary.top_flagged_authors:
        lines.append("| Author | Score | Posts/Comments | Subs | Top Domain | Flags |")
        lines.append("|---|---:|---:|---:|---|---|")
        for a in summary.top_flagged_authors[:12]:
            clean_flags = []
            for f in a.flags:
                if anonymize and f.startswith("single_domain_concentration:") and a.top_domain:
                    clean_flags.append(f.replace(a.top_domain, fmt_domain(a.top_domain)))
                else:
                    clean_flags.append(f)
            lines.append(
                f"| `{fmt_author(a.author)}` | `{a.authenticity_score}` | "
                f"{a.total_posts}/{a.total_comments} | {a.unique_subreddits} | "
                f"`{fmt_domain(a.top_domain)}` | {', '.join(clean_flags)} |"
            )
    else:
        lines.append("_No authors crossed the risk threshold in this sample window._")

    lines.extend(["", "## Multi-Account Domain Clusters", ""])
    if summary.coordinated_clusters:
        lines.append("| Domain | Distinct Authors | Mentions | Flagged Ratio | Subreddits |")
        lines.append("|---|---:|---:|---:|---|")
        for c in summary.coordinated_clusters[:10]:
            subs = ", ".join(f"r/{s}" for s in c.subreddits[:4])
            lines.append(
                f"| `{fmt_domain(c.domain)}` | {c.author_count} | {c.total_mentions} | "
                f"{int(c.flagged_author_ratio * 100)}% | {subs} |"
            )
    else:
        lines.append("_No multi-account commercial domain clusters detected in this window._")

    lines.extend(["", "## High-Trust Comment-Tree Signals (Sample)", ""])
    if summary.high_trust_signals:
        for s in summary.high_trust_signals[:10]:
            quote = s.evidence_quote.replace("|", "\\|")
            lines.append(
                f"- **[{s.signal_type}]** `r/{s.subreddit}` (`{fmt_author(s.author)}`, score=`{s.author_authenticity_score}`): \"{quote}\""
            )
    else:
        lines.append("_No high-trust tree signals extracted._")

    lines.append("")
    return "\n".join(lines)
