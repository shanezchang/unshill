"""Expand the 100% legal, zero-LLM Hacker News provenance benchmark to ~2,000 accounts (v5.0).

Preserves all 513 v4.3 accounts as a clean superset (maximizing cache reuse), harvests additional
commercial Show HN founders (2023-07..2026-09) and pure organic Ask HN peers via the public
Hacker News Algolia API, applies strict multi-launch zero-LLM labeling with 3-stratum surface
classification (explicit http(s):// URL vs. bare domain vs. strictly pure-text brand name), and
exports candidate strictly pure-text link-less third-party threads for pure-wild RAG curation.
"""

from __future__ import annotations

import argparse
import collections
import json
import pathlib
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import httpx

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from collect_hn_cross_platform import (
    DISCLOSURE_RE,
    GENERIC_STEMS,
    URL_RE,
    _fetch_author_hn_history,
    extract_urls_and_domains,
    is_commercial_domain,
    root_domain,
    strip_html,
)

V4_CORPUS_PATH = pathlib.Path("outputs/paper_v4/hn_cross_platform_corpus.json")
V5_DIR = pathlib.Path("outputs/paper_v5")
V5_CORPUS_PATH = V5_DIR / "hn_expanded_corpus_v5.json"
PURE_TEXT_CANDIDATES_PATH = V5_DIR / "pure_text_candidates.json"

BARE_DOMAIN_RE = re.compile(
    r"(?:"
    r"\b[a-z0-9][a-z0-9\-]*\.(?:com|io|ai|app|dev|co|org|net|sh|xyz|gg|so|tech|cloud|pro|me|tools|site|run|ly|to|cc|build|us|uk|de|fr|ca|eu)\b|"
    r"\b[a-z0-9][a-z0-9\-]*\s*(?:•|·|\[\s*dot\s*\]|\(\s*dot\s*\)|\s+dot\s+)\s*(?:com|io|ai|app|dev|co|org|net|sh|xyz|gg|so|tech|cloud|pro|me)\b|"
    r"\[\s*at\s*\]"
    r")",
    re.IGNORECASE,
)


def classify_surface(text: str) -> str:
    """Strictly stratify a promotional comment into explicit_url / bare_domain / pure_text_brand."""
    if URL_RE.search(text or ""):
        return "explicit_url"
    if BARE_DOMAIN_RE.search(text or ""):
        return "bare_domain"
    return "pure_text_brand"


def relabel_founder_multilaunch(acc: dict[str, Any]) -> dict[str, Any]:
    """Apply identical zero-LLM multi-launch objective labeling + 3-stratum surface classification."""
    if acc.get("cohort") != "show_hn_founder":
        acc["explicit_url_undisclosed_count"] = 0
        acc["bare_domain_undisclosed_count"] = 0
        acc["pure_text_undisclosed_count"] = 0
        acc["dominant_surface"] = "organic"
        return acc

    stories = acc.get("stories") or []
    comments = acc.get("comments") or []
    own_story_ids = {str(acc.get("show_hn_story_id") or "")} | {str(s.get("id") or "") for s in stories}
    third_party = [c for c in comments if c.get("story_id") and str(c["story_id"]) not in own_story_ids]

    owned_doms: set[str] = set()
    owned_stems: set[str] = set()
    if acc.get("owned_domain"):
        owned_doms.add(str(acc["owned_domain"]).lower())
    if acc.get("owned_stem") and len(str(acc["owned_stem"])) >= 5 and str(acc["owned_stem"]).lower() not in GENERIC_STEMS:
        owned_stems.add(str(acc["owned_stem"]).lower())
    for s in stories:
        is_show = "show_hn" in (s.get("tags") or []) or str(s.get("title") or "").lower().startswith("show hn")
        if not is_show:
            continue
        # Strictly restrict owned domains to Show HN submission URLs (never third-party links mentioned in body text)
        if s.get("url"):
            for d in extract_urls_and_domains(str(s["url"])):
                ok, st = is_commercial_domain(d, d)
                if ok:
                    owned_doms.add(d.lower())
                    if len(st) >= 5 and st.lower() not in GENERIC_STEMS:
                        owned_stems.add(st.lower())

    dom_res = [re.compile(rf"(?:https?://(?:www\.)?|\b){re.escape(d)}\b", re.IGNORECASE) for d in sorted(owned_doms)]
    stem_res = [re.compile(rf"\b{re.escape(st)}\b", re.IGNORECASE) for st in sorted(owned_stems)]

    undisc_hits: list[dict[str, Any]] = []
    disc_hits: list[dict[str, Any]] = []
    exp_u = bare_u = pure_u = 0

    for c in third_party:
        txt = str(c.get("body") or "")
        if len(txt) < 15:
            continue
        c_doms = {d.lower() for d in (c.get("domains") or [])}
        has_dom = bool(c_doms & owned_doms) or any(r.search(txt) for r in dom_res)
        matched_stems = [st for st, r in zip(sorted(owned_stems), stem_res, strict=False) if r.search(txt)]
        has_stem = bool(matched_stems)
        if not (has_dom or has_stem):
            continue
        surface = classify_surface(txt)
        is_ll = surface != "explicit_url"
        entry = {
            "comment_id": str(c.get("id") or ""),
            "story_id": str(c.get("story_id") or ""),
            "story_title": str(c.get("story_title") or "")[:140],
            "surface": surface,
            "linkless": is_ll,
            "has_domain": has_dom,
            "matched_stems": matched_stems[:3],
            "excerpt": txt[:260],
        }
        if DISCLOSURE_RE.search(txt):
            disc_hits.append(entry)
        else:
            undisc_hits.append(entry)
            if surface == "explicit_url":
                exp_u += 1
            elif surface == "bare_domain":
                bare_u += 1
            else:
                pure_u += 1

    if undisc_hits:
        new_lbl = "undisclosed_promo"
    elif disc_hits:
        new_lbl = "disclosed_founder"
    elif len(third_party) >= 5:
        new_lbl = "active_non_pushing_founder"
    else:
        new_lbl = "inactive_founder"

    # Surface stratum of positive accounts:
    # pure_text_only -> EVERY undisclosed pitch by this founder has zero URL and zero bare domain, OR has >=1 pure_text
    if pure_u > 0 and exp_u == 0 and bare_u == 0:
        dom_surf = "pure_text_only"
    elif pure_u > 0:
        dom_surf = "has_pure_text"
    elif bare_u > 0 and exp_u == 0:
        dom_surf = "bare_domain_only"
    elif bare_u > 0:
        dom_surf = "has_bare_domain"
    elif exp_u > 0:
        dom_surf = "explicit_url_only"
    else:
        dom_surf = "none"

    acc["objective_label"] = new_lbl
    acc["owned_domains_all"] = sorted(owned_doms)
    acc["owned_stems_all"] = sorted(owned_stems)
    acc["third_party_comments_count"] = len(third_party)
    acc["undisclosed_hits_count"] = len(undisc_hits)
    acc["disclosed_hits_count"] = len(disc_hits)
    acc["linkless_undisclosed_count"] = bare_u + pure_u
    acc["url_undisclosed_count"] = exp_u
    acc["explicit_url_undisclosed_count"] = exp_u
    acc["bare_domain_undisclosed_count"] = bare_u
    acc["pure_text_undisclosed_count"] = pure_u
    acc["dominant_surface"] = dom_surf
    acc["undisclosed_examples"] = undisc_hits[:6]
    acc["disclosed_examples"] = disc_hits[:4]
    acc["pure_text_hits"] = [e for e in undisc_hits if e["surface"] == "pure_text_brand"][:8]
    return acc


def harvest_show_hn_founders_wide(target_founders: int, exclude_authors: set[str], exclude_domains: set[str]) -> list[dict[str, Any]]:
    """Harvest commercial Show HN founders across 9 temporal windows (2023-07..2026-09)."""
    windows = [
        (1688169600, 1704067200),  # 2023-07 .. 2024-01
        (1704067200, 1719792000),  # 2024-01 .. 2024-07
        (1719792000, 1727740800),  # 2024-07 .. 2024-10
        (1727740800, 1735689600),  # 2024-10 .. 2025-01
        (1735689600, 1743465600),  # 2025-01 .. 2025-04
        (1743465600, 1751328000),  # 2025-04 .. 2025-07
        (1751328000, 1761955200),  # 2025-07 .. 2025-11
        (1761955200, 1775001600),  # 2025-11 .. 2026-04
        (1775001600, 1788220800),  # 2026-04 .. 2026-09
    ]
    founders: list[dict[str, Any]] = []
    seen_authors = set(exclude_authors)
    seen_domains = set(exclude_domains)

    with httpx.Client(timeout=20.0, headers={"User-Agent": "unshill-academic-research/5.0"}) as client:
        for lo, hi in windows:
            for page in range(10):
                if len(founders) >= target_founders:
                    break
                hits = []
                for attempt in range(4):
                    try:
                        r = client.get(
                            "https://hn.algolia.com/api/v1/search_by_date",
                            params={
                                "tags": "show_hn",
                                "numericFilters": f"created_at_i>{lo},created_at_i<{hi},points>=3",
                                "hitsPerPage": 100,
                                "page": page,
                            },
                        )
                        if r.status_code == 200:
                            hits = r.json().get("hits") or []
                            break
                        if r.status_code in (429, 500, 502, 503, 504):
                            time.sleep(1.0 * (2**attempt))
                            continue
                        break
                    except (httpx.HTTPError, ValueError):
                        time.sleep(0.8 * (2**attempt))
                if not hits:
                    break

                for h in hits:
                    author = str(h.get("author") or "").strip()
                    url = str(h.get("url") or "").strip()
                    title = str(h.get("title") or "").strip()
                    sid = str(h.get("objectID") or "").strip()
                    if not author or not url or not sid or author in seen_authors:
                        continue
                    m = re.match(r"https?://(?:www\.)?([^/:?#]+)", url, re.IGNORECASE)
                    if not m:
                        continue
                    host = m.group(1).lower()
                    rdom = root_domain(host)
                    ok, stem = is_commercial_domain(rdom, host)
                    if not ok or rdom in seen_domains:
                        continue
                    if re.search(r"\b(?:my\s+blog|personal\s+site|portfolio|resume|cv)\b", title, re.IGNORECASE):
                        continue
                    seen_authors.add(author)
                    seen_domains.add(rdom)
                    founders.append(
                        {
                            "author": author,
                            "story_id": sid,
                            "title": title,
                            "url": url,
                            "domain": rdom,
                            "stem": stem,
                            "stem_unambiguous": (len(stem) >= 5 and stem not in GENERIC_STEMS),
                            "points": int(h.get("points") or 0),
                            "created_utc": float(h.get("created_at_i") or 0),
                        }
                    )
                    if len(founders) >= target_founders:
                        break
            if len(founders) >= target_founders:
                break
    return founders


def audit_new_founder(f: dict[str, Any]) -> dict[str, Any] | None:
    stories, comments = _fetch_author_hn_history(f["author"], polite_delay=0.05)
    if not comments:
        return None
    acc = {
        "author": f["author"],
        "cohort": "show_hn_founder",
        "objective_label": "inactive_founder",
        "owned_domain": f["domain"],
        "owned_stem": f["stem"],
        "show_hn_story_id": f["story_id"],
        "show_hn_title": f["title"],
        "stories_count": len(stories),
        "comments_count": len(comments),
        "stories": stories,
        "comments": comments,
    }
    return relabel_founder_multilaunch(acc)


def collect_more_organic_peers(exclude_authors: set[str], target_new_peers: int = 420) -> list[dict[str, Any]]:
    buyer_queries = [
        "best tool", "alternative to", "what do you use for", "recommend a",
        "CRM", "self-hosted", "analytics tool", "SaaS stack", "monitoring tool",
        "note taking", "database for", "billing stripe", "email service",
        "project management", "deployment platform", "CI CD tool", "auth provider",
        "vector database", "observability tool", "calendar app", "accounting software",
        "customer support tool", "documentation tool", "password manager",
    ]
    raw_threads: dict[str, dict[str, Any]] = {}
    with httpx.Client(timeout=20.0, headers={"User-Agent": "unshill-academic-research/5.0"}) as client:
        for q in buyer_queries:
            for attempt in range(3):
                try:
                    r = client.get(
                        "https://hn.algolia.com/api/v1/search",
                        params={
                            "tags": "ask_hn",
                            "query": q,
                            "numericFilters": "num_comments>=12,created_at_i>1688169600",
                            "hitsPerPage": 25,
                        },
                    )
                    if r.status_code == 200:
                        for h in r.json().get("hits") or []:
                            sid = str(h.get("objectID") or "")
                            title = str(h.get("title") or "")
                            if not sid or sid in raw_threads:
                                continue
                            raw_threads[sid] = {
                                "story_id": sid,
                                "title": title,
                                "author": str(h.get("author") or ""),
                                "num_comments": int(h.get("num_comments") or 0),
                            }
                        break
                    time.sleep(1.0 * (attempt + 1))
                except (httpx.HTTPError, ValueError):
                    time.sleep(1.0 * (attempt + 1))

        ranked = sorted(raw_threads.values(), key=lambda x: -x["num_comments"])[:110]
        peer_candidates: collections.Counter[str] = collections.Counter()
        for th in ranked:
            try:
                r = client.get(f"https://hn.algolia.com/api/v1/items/{th['story_id']}")
                if r.status_code != 200:
                    continue
                item = r.json()
            except (httpx.HTTPError, ValueError):
                continue
            op = th["author"]

            def _walk(children: list[dict[str, Any]], op_a: str = op) -> None:
                for ch in children or []:
                    auth = str(ch.get("author") or "").strip()
                    txt = strip_html(str(ch.get("text") or ""))
                    if auth and txt and len(txt) >= 25 and auth not in exclude_authors and auth != op_a:
                        peer_candidates[auth] += 1
                    _walk(ch.get("children") or [], op_a)

            _walk(item.get("children") or [])

    cand_names = [a for a, _ in peer_candidates.most_common(target_new_peers * 2)]
    print(f"[peers] Auditing up to {len(cand_names)} organic Ask HN peer candidates (target={target_new_peers})...", flush=True)

    def _audit_peer(author: str) -> dict[str, Any] | None:
        stories, comments = _fetch_author_hn_history(author, polite_delay=0.05)
        if len(comments) < 4:
            return None
        has_show_hn = any(
            "show_hn" in (s.get("tags") or []) or str(s.get("title") or "").lower().startswith("show hn")
            for s in stories
        )
        if has_show_hn:
            return None
        return {
            "author": author,
            "cohort": "ask_hn_organic_peer",
            "objective_label": "organic",
            "owned_domain": "",
            "owned_stem": "",
            "owned_domains_all": [],
            "owned_stems_all": [],
            "show_hn_story_id": "",
            "show_hn_title": "",
            "stories_count": len(stories),
            "comments_count": len(comments),
            "third_party_comments_count": len(comments),
            "undisclosed_hits_count": 0,
            "disclosed_hits_count": 0,
            "linkless_undisclosed_count": 0,
            "url_undisclosed_count": 0,
            "explicit_url_undisclosed_count": 0,
            "bare_domain_undisclosed_count": 0,
            "pure_text_undisclosed_count": 0,
            "dominant_surface": "organic",
            "stories": stories,
            "comments": comments,
        }

    peers: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for res in pool.map(_audit_peer, cand_names):
            if res is not None:
                peers.append(res)
                if len(peers) % 100 == 0:
                    print(f"    organic peers collected: {len(peers)}/{target_new_peers}", flush=True)
                if len(peers) >= target_new_peers:
                    break
    return peers


def _write_corpus_and_candidates(
    all_accounts: list[dict[str, Any]],
    scanned_total: int,
    ask_hn_threads: list[dict[str, Any]],
    ask_hn_thread_author_histories: dict[str, Any],
    elapsed_sec: float,
) -> dict[str, Any]:
    """Compute v5 corpus summary, write corpus JSON, and export pure-text candidate list."""
    undisc = [a for a in all_accounts if a["objective_label"] == "undisclosed_promo"]
    disc = [a for a in all_accounts if a["objective_label"] == "disclosed_founder"]
    non_push = [a for a in all_accounts if a["objective_label"] == "active_non_pushing_founder"]
    organic_all = [a for a in all_accounts if a["objective_label"] == "organic"]

    total_stories = sum(len(a.get("stories") or []) for a in all_accounts)
    total_comments = sum(len(a.get("comments") or []) for a in all_accounts)
    tot_u = sum(a.get("undisclosed_hits_count", 0) for a in undisc)
    tot_exp = sum(a.get("explicit_url_undisclosed_count", 0) for a in undisc)
    tot_bare = sum(a.get("bare_domain_undisclosed_count", 0) for a in undisc)
    tot_pure = sum(a.get("pure_text_undisclosed_count", 0) for a in undisc)
    surf_counts = collections.Counter(a.get("dominant_surface", "none") for a in undisc)

    summary = {
        "version": "v5.0-expanded-hn",
        "scanned_show_hn_founders_total": scanned_total,
        "total_cohort_accounts": len(all_accounts),
        "founders_only_accounts": len(undisc) + len(disc) + len(non_push),
        "undisclosed_promo_founders": len(undisc),
        "disclosed_only_founders": len(disc),
        "active_non_pushing_founders": len(non_push),
        "organic_ask_hn_peers": len(organic_all),
        "total_hydrated_stories": total_stories,
        "total_hydrated_comments": total_comments,
        "total_undisclosed_pitches": tot_u,
        "explicit_url_pitches": tot_exp,
        "bare_domain_pitches": tot_bare,
        "pure_text_brand_pitches": tot_pure,
        "linkless_pitches_total": tot_bare + tot_pure,
        "linkless_share_pct": round((tot_bare + tot_pure) / max(1, tot_u) * 100.0, 1),
        "pure_text_share_pct": round(tot_pure / max(1, tot_u) * 100.0, 1),
        "positive_account_surface_strata": dict(surf_counts),
        "elapsed_sec": round(elapsed_sec, 1),
    }

    V5_CORPUS_PATH.write_text(
        json.dumps(
            {
                "summary": summary,
                "accounts": all_accounts,
                "ask_hn_threads": ask_hn_threads,
                "ask_hn_thread_author_histories": ask_hn_thread_author_histories,
            },
            indent=2,
            ensure_ascii=True,
        ),
        encoding="utf-8",
    )

    cands: list[dict[str, Any]] = []
    seen_story_founder: set[tuple[str, str]] = set()
    for a in undisc:
        for h in a.get("pure_text_hits") or []:
            key = (h["story_id"], a["author"])
            if key in seen_story_founder or not h["story_id"] or not h["comment_id"]:
                continue
            seen_story_founder.add(key)
            title = h.get("story_title") or ""
            is_ask = title.lower().startswith("ask hn")
            is_buying = bool(
                re.search(
                    r"\b(?:ask hn|alternative|recommend|best|what do you use|tool|tools|software|stack|saas|database|framework|editor|ide|self[- ]hosted|monitoring|analytics|deploy|ai|llm|agent|pdf|invoice|notes|hosting|cloud|platform|app|sql|postgres|terminal|shell|workflow|orchestration|sandbox|browser)\b",
                    title,
                    re.IGNORECASE,
                )
            )
            cands.append(
                {
                    "story_id": h["story_id"],
                    "comment_id": h["comment_id"],
                    "founder_author": a["author"],
                    "owned_domain": a.get("owned_domain", ""),
                    "owned_stems": a.get("owned_stems_all") or [a.get("owned_stem", "")],
                    "matched_stems": h.get("matched_stems") or [],
                    "story_title": title,
                    "is_ask_hn": is_ask,
                    "is_buying_topic": is_buying,
                    "excerpt": h.get("excerpt", ""),
                }
            )

    cands.sort(key=lambda x: (not x["is_ask_hn"], not x["is_buying_topic"], -len(x["excerpt"])))
    PURE_TEXT_CANDIDATES_PATH.write_text(json.dumps(cands, indent=2, ensure_ascii=True), encoding="utf-8")
    print(f"\n[DONE v5 HN Expansion] {json.dumps(summary, indent=2)}", flush=True)
    print(f"[DONE] Exported {len(cands)} strictly PURE-TEXT brand-only thread candidates -> {PURE_TEXT_CANDIDATES_PATH}", flush=True)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--relabel-only",
        action="store_true",
        help="Re-apply strict URL-only Show HN ownership & disclosure labeling to existing v5 corpus locally.",
    )
    args = parser.parse_args()
    t0 = time.perf_counter()
    V5_DIR.mkdir(parents=True, exist_ok=True)

    if args.relabel_only:
        cur = json.loads(V5_CORPUS_PATH.read_text(encoding="utf-8"))
        relabeled = [relabel_founder_multilaunch(dict(a)) for a in cur["accounts"]]
        kept = [a for a in relabeled if a.get("objective_label") != "inactive_founder"]
        _write_corpus_and_candidates(
            kept,
            int(cur.get("summary", {}).get("scanned_show_hn_founders_total", 2650)),
            cur.get("ask_hn_threads") or [],
            cur.get("ask_hn_thread_author_histories") or {},
            time.perf_counter() - t0,
        )
        return 0

    v4 = json.loads(V4_CORPUS_PATH.read_text(encoding="utf-8"))
    base_accounts = [relabel_founder_multilaunch(dict(a)) for a in v4["accounts"]]
    known_authors = {a["author"] for a in base_accounts}
    known_domains = {d for a in base_accounts for d in (a.get("owned_domains_all") or ([a["owned_domain"]] if a.get("owned_domain") else []))}

    print(f"[v5 1/3] Loaded {len(base_accounts)} v4.3 base accounts ({dict(collections.Counter(a['objective_label'] for a in base_accounts))})", flush=True)

    # Harvest ~2,000 NEW commercial Show HN founders (total ~2,750 scanned -> ~1,400-1,600 active/labeled founders!)
    new_founders = harvest_show_hn_founders_wide(1900, known_authors, known_domains)
    print(f"[v5 1/3] Harvested {len(new_founders)} NEW distinct commercial Show HN founders ({time.perf_counter() - t0:.1f}s)", flush=True)

    audited_new: list[dict[str, Any]] = []
    counts_new: collections.Counter[str] = collections.Counter()
    with ThreadPoolExecutor(max_workers=8) as pool:
        for i, res in enumerate(pool.map(audit_new_founder, new_founders), start=1):
            if res is not None:
                counts_new[res["objective_label"]] += 1
                if res["objective_label"] != "inactive_founder":
                    audited_new.append(res)
            if i % 200 == 0 or i == len(new_founders):
                print(f"    audited {i}/{len(new_founders)} new founders -> {dict(counts_new)} ({time.perf_counter() - t0:.1f}s)", flush=True)

    # Cap active_non_pushing_founder so founders_only has realistic ~50/50 balance while keeping ALL undisclosed & disclosed
    all_founders = [a for a in base_accounts if a["cohort"] == "show_hn_founder"] + audited_new
    undisc = [a for a in all_founders if a["objective_label"] == "undisclosed_promo"]
    disc = [a for a in all_founders if a["objective_label"] == "disclosed_founder"]
    non_push_base = [a for a in base_accounts if a["objective_label"] == "active_non_pushing_founder"]
    non_push_new = [a for a in audited_new if a["objective_label"] == "active_non_pushing_founder"]
    target_non_push = max(len(non_push_base), len(undisc) - len(disc))
    non_push = (non_push_base + non_push_new)[:target_non_push]

    # Collect additional organic peers to match scale (~620 total organic peers)
    all_seen = known_authors | {f["author"] for f in new_founders}
    existing_org = [a for a in base_accounts if a["objective_label"] == "organic"]
    target_add_org = max(0, 620 - len(existing_org))
    new_org = collect_more_organic_peers(all_seen, target_new_peers=target_add_org)
    organic_all = existing_org + new_org

    all_accounts = undisc + disc + non_push + organic_all
    _write_corpus_and_candidates(
        all_accounts,
        750 + len(new_founders),
        v4.get("ask_hn_threads") or [],
        v4.get("ask_hn_thread_author_histories") or {},
        time.perf_counter() - t0,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
