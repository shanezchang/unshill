"""Standalone interactive HTML workbench exporter and shared summary anonymizer."""

from __future__ import annotations

import base64
import json
import pathlib
from datetime import UTC, datetime
from typing import Any

from ..models import CohortAuditSummary
from ..storage.sqlite import anonymize_domain, hash_author

_WEB_DIR = pathlib.Path(__file__).resolve().parents[1] / "web"
_FONT_DIR = _WEB_DIR / "fonts"


def sanitize_summary_payload(
    summary: CohortAuditSummary,
    *,
    anonymize: bool = True,
    salt: str = "unshill-v0.2",
    backend: str = "static",
    project: str = "commercial-cohort-8subs",
    live_permalink_enabled: bool = False,
) -> dict[str, Any]:
    """Convert CohortAuditSummary into a privacy-preserving JSON-serializable dict."""

    def fmt_author(name: str) -> str:
        return hash_author(name, salt) if anonymize else name

    def fmt_domain(dom: str | None) -> str | None:
        if not dom:
            return None
        return anonymize_domain(dom, salt) if anonymize else dom

    data = summary.model_dump()
    if anonymize:
        for row in data["top_flagged_authors"]:
            raw_dom = row.get("top_domain")
            anon_dom = fmt_domain(raw_dom)
            row["author"] = fmt_author(row["author"])
            row["top_domain"] = anon_dom
            if raw_dom and anon_dom:
                row["flags"] = [
                    f.replace(raw_dom, anon_dom)
                    if f.startswith("single_domain_concentration:")
                    else f
                    for f in row.get("flags", [])
                ]
            row["claimed_entities"] = [
                fmt_domain(e) or e if "." in e else e for e in row.get("claimed_entities", [])
            ]

        for cl in data["coordinated_clusters"]:
            if cl.get("entity_kind") == "domain":
                cl["entity"] = fmt_domain(cl["entity"]) or cl["entity"]
            cl["authors"] = [fmt_author(a) for a in cl.get("authors", [])]

        for sig_list_key in ("high_trust_signals", "low_trust_signals"):
            for sig in data[sig_list_key]:
                sig["author"] = fmt_author(sig["author"])
                sig["mentioned_domains"] = [
                    fmt_domain(d) or d for d in sig.get("mentioned_domains", [])
                ]

    return {
        "meta": {
            "project": project,
            "backend": backend,
            "anonymized": anonymize,
            "generated_at": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
            "live_permalink_enabled": live_permalink_enabled,
        },
        "summary": data,
    }


def _inline_font_css() -> str:
    geist = _FONT_DIR / "geist-latin.woff2"
    mono = _FONT_DIR / "geist-mono-latin.woff2"
    rules: list[str] = []
    if geist.exists():
        b64 = base64.b64encode(geist.read_bytes()).decode("ascii")
        rules.append(
            "@font-face{font-family:'Geist';font-style:normal;font-weight:100 900;font-display:swap;"
            f"src:url(data:font/woff2;base64,{b64}) format('woff2');}}"
        )
    if mono.exists():
        b64 = base64.b64encode(mono.read_bytes()).decode("ascii")
        rules.append(
            "@font-face{font-family:'Geist Mono';font-style:normal;font-weight:100 900;font-display:swap;"
            f"src:url(data:font/woff2;base64,{b64}) format('woff2');}}"
        )
    return "\n".join(rules)


def render_html_report(
    summary: CohortAuditSummary,
    *,
    anonymize: bool = True,
    salt: str = "unshill-v0.2",
    backend: str = "static",
    project: str = "commercial-cohort-8subs",
) -> str:
    """Export a zero-dependency standalone interactive HTML workbench with embedded fonts and data."""
    template = (_WEB_DIR / "index.html").read_text(encoding="utf-8")
    payload = sanitize_summary_payload(
        summary,
        anonymize=anonymize,
        salt=salt,
        backend=backend,
        project=project,
        live_permalink_enabled=False,
    )
    safe_json = json.dumps(payload, ensure_ascii=True).replace("</", "<\\/")
    bootstrap = f"<script>window.__UNSHILL_BOOTSTRAP__ = {safe_json};</script>"
    font_block = f"<style id=\"unshill-fonts\">\n{_inline_font_css()}\n</style>"

    rendered = template.replace("<!--__UNSHILL_FONTS__-->", font_block)
    rendered = rendered.replace("<!--__UNSHILL_BOOTSTRAP__-->", bootstrap)
    return rendered
