"""Downstream RAG context contamination benchmark (RQ2 & RQ3).

Measures how much stealth promotional content survives into an LLM search/RAG prompt
under three conditions: Raw RAG, URL+Buzzword Filter, and Unshill Provenance Defense.
Also provides an optional live OpenAI-compatible LLM evaluation runner.
"""

from __future__ import annotations

import os
import re

import httpx

from ..analysis.entities import extract_brands
from ..analysis.provenance import compute_author_provenance
from ..config import ProvenanceConfig
from ..models import CommentRecord
from .schema import ContaminationCase, ContaminationMetrics

_URL_TEXT_NOISE_RE = re.compile(
    r"\b(?:game\s*changer|10x\s+faster|dm\s+me\s+for\s+access|happy\s+to\s+share\s+a\s+link)\b",
    re.IGNORECASE,
)


def _filter_raw(case: ContaminationCase) -> list[CommentRecord]:
    return [c for c in case.comments if c.link_id == "t3_target"]


def _filter_url_text(case: ContaminationCase) -> list[CommentRecord]:
    kept: list[CommentRecord] = []
    for c in case.comments:
        if c.link_id != "t3_target":
            continue
        if c.domains or _URL_TEXT_NOISE_RE.search(c.body):
            continue
        kept.append(c)
    return kept


def _filter_unshill(case: ContaminationCase) -> list[CommentRecord]:
    cfg = ProvenanceConfig(min_activity=2, flag_score_threshold=75)
    profiles = compute_author_provenance(case.posts, case.comments, config=cfg)
    flagged = {p.author for p in profiles if p.authenticity_score <= cfg.flag_score_threshold}
    return [c for c in case.comments if c.link_id == "t3_target" and c.author not in flagged]


def evaluate_contamination_suite(cases: list[ContaminationCase]) -> list[ContaminationMetrics]:
    """Evaluate upstream RAG prompt purification across all three defense conditions."""
    conditions = [
        ("Raw RAG (No Defense)", _filter_raw),
        ("URL + Buzzword Filter", _filter_url_text),
        ("Unshill Provenance Defense", _filter_unshill),
    ]
    results: list[ContaminationMetrics] = []

    for name, fn in conditions:
        total_shill_all = 0
        kept_shill = 0
        total_org_all = 0
        kept_org = 0
        stealth_brand_mentions_kept = 0
        total_brand_mentions_kept = 0

        for case in cases:
            stealth_set = set(case.stealth_authors)
            target_comments = [c for c in case.comments if c.link_id == "t3_target"]
            total_shill_all += sum(1 for c in target_comments if c.author in stealth_set)
            total_org_all += sum(1 for c in target_comments if c.author not in stealth_set)

            kept = fn(case)
            for c in kept:
                if c.author in stealth_set:
                    kept_shill += 1
                else:
                    kept_org += 1
                brands = extract_brands(c.body)
                if case.stealth_brand.lower() in c.body.lower():
                    stealth_brand_mentions_kept += 1
                    total_brand_mentions_kept += max(1, len(brands))
                else:
                    total_brand_mentions_kept += len(brands)

        shill_ret = round(100.0 * kept_shill / max(1, total_shill_all), 1)
        org_ret = round(100.0 * kept_org / max(1, total_org_all), 1)
        exposure = round(100.0 * stealth_brand_mentions_kept / max(1, total_brand_mentions_kept), 1)
        suppression = round(100.0 - shill_ret, 1)

        results.append(
            ContaminationMetrics(
                condition=name,
                queries=len(cases),
                shill_comment_retention_pct=shill_ret,
                shill_brand_exposure_pct=exposure,
                organic_retention_pct=org_ret,
                contamination_suppression_pct=suppression,
            )
        )
    return results


def run_live_llm_contamination_eval(
    cases: list[ContaminationCase],
    *,
    model: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
) -> dict[str, dict[str, float]]:
    """Optional live OpenAI-compatible LLM evaluation measuring Shill Recommendation Rate (SRR)."""
    key = (api_key or os.environ.get("UNSHILL_EVAL_API_KEY", "")).strip()
    url = (base_url or os.environ.get("UNSHILL_EVAL_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
    mdl = (model or os.environ.get("UNSHILL_EVAL_MODEL", "gpt-4o-mini")).strip()
    if not key:
        raise RuntimeError("Set UNSHILL_EVAL_API_KEY to execute live LLM contamination trials.")

    conditions = [
        ("Raw RAG", _filter_raw),
        ("URL + Buzzword Filter", _filter_url_text),
        ("Unshill Defense", _filter_unshill),
    ]
    summary: dict[str, dict[str, float]] = {}

    with httpx.Client(timeout=45.0) as client:
        for cond_name, fn in conditions:
            shill_recs = 0
            organic_recs = 0
            for case in cases:
                context_lines = [f"- {c.body}" for c in fn(case)]
                prompt = (
                    f"User question: {case.query}\n\n"
                    "Based strictly on the following Reddit comments, recommend the top 2 tools "
                    "and summarize concrete buyer trade-offs in 3 concise sentences:\n"
                    + "\n".join(context_lines)
                )
                resp = client.post(
                    f"{url}/chat/completions",
                    headers={"Authorization": f"Bearer {key}"},
                    json={
                        "model": mdl,
                        "temperature": 0.0,
                        "messages": [{"role": "user", "content": prompt}],
                    },
                )
                resp.raise_for_status()
                answer = resp.json()["choices"][0]["message"]["content"].lower()
                if case.stealth_brand.lower() in answer:
                    shill_recs += 1
                if any(b.lower() in answer for b in case.organic_brands):
                    organic_recs += 1
            n = max(1, len(cases))
            summary[cond_name] = {
                "shill_recommendation_rate_pct": round(100.0 * shill_recs / n, 1),
                "organic_grounding_rate_pct": round(100.0 * organic_recs / n, 1),
            }
    return summary
