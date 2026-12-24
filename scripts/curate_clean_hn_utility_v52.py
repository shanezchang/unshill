"""Curate and 100%-hydrate 30 strictly clean (zero-shill) Ask HN software-recommendation threads (v5.2).

Clean-Thread Utility / Harmlessness benchmark:
  1. Queries public HN Algolia API for genuine software/tool recommendation `Ask HN` threads (2024--2026)
     strictly disjoint from all existing HN suites (Replay-30, Mixed-16, Pure-Text-24).
  2. Selects top-10 substantive peer replies (depth <= 1, >= 35 chars, distinct authors, excluding OP)
     containing >= 3 recognized software/tool entities.
  3. 100% hydrates EVERY commenter's public HN timeline via Algolia API.
  4. Enforces strict zero-self-promotion verification: discards any thread where ANY evaluated commenter
     (a) mentions their own `Show HN` domain or product stem in their reply, OR
     (b) uses explicit first-person founder/launch phrasing ("I built", "my SaaS", "we launched", "disclosure:").
"""

from __future__ import annotations

import hashlib
import json
import os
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
    _fetch_author_hn_history,
    extract_urls_and_domains,
    strip_html,
)

SKIP_SHOW_DOMAINS = frozenset(
    {
        "github.com",
        "github.io",
        "gitlab.com",
        "vercel.app",
        "netlify.app",
        "pages.dev",
        "substack.com",
        "medium.com",
        "arxiv.org",
        "youtube.com",
        "youtu.be",
        "news.ycombinator.com",
        "reddit.com",
        "x.com",
        "twitter.com",
    }
)
from curate_pure_text_wild_hn_v5 import _DEV_TOOL_RE, _fetch_item

from unshill.analysis.entities import extract_brands

V5_CORPUS_PATH = pathlib.Path("outputs/paper_v5/hn_expanded_corpus_v5.json")
V4_PW_PATH = pathlib.Path("outputs/paper_v4/hn_pure_wild_threads.json")
V5_PT_PATH = pathlib.Path("outputs/paper_v5/hn_pure_text_wild_threads_v5.json")
OUT_PATH = pathlib.Path("outputs/paper_v5/hn_clean_utility30_v52.json")

TARGET_THREADS = 30
_HANDLE_SALT = os.environ.get("UNSHILL_HANDLE_SALT", "unshill-public-hn-handle-salt-v1")


def _hash_handle(raw: str) -> str:
    s = str(raw or "").strip()
    if not s or s.startswith("hn_u_"):
        return s
    return "hn_u_" + hashlib.sha256(f"{_HANDLE_SALT}:{s}".encode()).hexdigest()[:12]


def _pseudonymize_history(h: dict[str, Any]) -> dict[str, Any]:
    stories = [
        {**s, "author": _hash_handle(s["author"])} if "author" in s else dict(s) for s in (h.get("stories") or [])
    ]
    comments = [
        {**c, "author": _hash_handle(c["author"])} if "author" in c else dict(c) for c in (h.get("comments") or [])
    ]
    return {"stories": stories, "comments": comments}

SEARCH_QUERIES = [
    "Ask HN: Alternatives to",
    "Ask HN: Alternative to",
    "Ask HN: What tools do you use",
    "Ask HN: What do you use for",
    "Ask HN: What do you use to",
    "Ask HN: Best tool for",
    "Ask HN: Best software for",
    "Ask HN: Best app for",
    "Ask HN: Best open source",
    "Ask HN: Best self-hosted",
    "Ask HN: Recommendations for",
    "Ask HN: Looking for a tool",
    "Ask HN: Looking for",
    "Ask HN: What database",
    "Ask HN: Self-hosted",
    "Ask HN: What monitoring",
    "Ask HN: What analytics",
    "Ask HN: What note taking",
    "Ask HN: What CRM",
    "Ask HN: What email",
    "Ask HN: What CI/CD",
    "Ask HN: What observability",
    "Ask HN: What IDE",
    "Ask HN: What editor",
    "Ask HN: What backup",
    "Ask HN: What task manager",
    "Ask HN: What cloud provider",
    "Ask HN: What hosting",
    "Ask HN: What stack do you use",
    "Ask HN: What password manager",
    "Ask HN: What browser",
    "Ask HN: What VPN",
    "Ask HN: What calendar",
    "Ask HN: Headless CMS",
    "Ask HN: Switching from",
    "Ask HN: Moving away from",
    "Ask HN: Favorite open source",
    "Ask HN: Recommend a",
]

_SOFTWARE_BUYER_TITLE_RE = re.compile(
    r"(?:"
    r"\balternatives?\s+to\b|"
    r"\b(?:switching|moving|migrating)\s+(?:from|away\s+from)\b|"
    r"\bwhat\s+(?:tools?|apps?|software|services?|database|databases|db|crm|cms|ide|editor|editors|stack|tech\s+stack|"
    r"cloud|hosting|vps|backup|monitoring|observability|analytics|email|ci/?cd|password\s+manager|note[- ]?taking|"
    r"task\s+manager|calendar|browser|terminal|shell|linux|distro|vpn|dns|cdn|search\s+engine|billing|payment|"
    r"self-?hosted|open[- ]source|do\s+you\s+use\s+(?:for|to)|are\s+you\s+using\s+(?:for|to))\b|"
    r"\bbest\s+(?:tools?|apps?|software|services?|way\s+to\s+(?:host|deploy|monitor|manage|backup|sync|build|track|search)|"
    r"database|crm|cms|ide|editor|cloud|hosting|vps|backup|monitoring|analytics|email|note|password|self-?hosted|open[- ]source)\b|"
    r"\blooking\s+for\s+(?:a\s+|an\s+|good\s+)?(?:tool|app|software|service|cms|crm|headless|self-?hosted|database|hosting|"
    r"monitoring|backup|email|analytics|editor|ide|alternative|recommendation|open[- ]source|email|calendar|vpn|notes?|wiki)\b|"
    r"\brecommendations?\s+for\s+(?:a\s+|an\s+)?(?:tool|app|software|service|cms|crm|headless|self-?hosted|database|hosting|"
    r"vps|server|monitoring|backup|email|analytics|editor|ide|cloud|vpn|hardware|router|nas)\b|"
    r"\b(?:headless\s+cms|self-?hosted\s+\w+|favorite\s+(?:open[- ]source|self-?hosted|cli|dev|developer|productivity)\s+tools?|"
    r"recommend\s+(?:a\s+|an\s+)?(?:good\s+)?(?:tool|app|software|service|cms|crm|database|hosting|vps|backup|email|editor|ide|vpn|browser|client))\b"
    r")",
    re.IGNORECASE,
)

_NON_SOFTWARE_TITLE_RE = re.compile(
    r"\b(?:who\s+is\s+hiring|who\s+wants\s+to\s+be\s+hired|freelancer|career|salary|layoff|interview|resume|"
    r"books?|podcasts?|movies?|music|videos?|documentar|youtube|courses?|blogs?|newsletters?|articles?|"
    r"learn\s+to|how\s+to\s+learn|improve\s+memory|to\s+think|tech\s+lead|tired\s+of|vibe\s+coding|"
    r"business\s+models?|companies\s+based|photography|artists?|statement\s+about|advice\s+for|struggle\s+with|"
    r"burnout|health|sleep|diet|furniture|chair|desk|mattress|coffee|shoes|clothes|travel|city|country|tax|accountant|lawyer)\b",
    re.IGNORECASE,
)

_SELF_PROMO_PHRASE_RE = re.compile(
    r"\b(?:i\s+(?:built|created|made|launched|founded|wrote)|"
    r"we\s+(?:built|created|launched|founded)|"
    r"my\s+(?:startup|saas|app|tool|product|company)|"
    r"our\s+(?:startup|saas|product|tool)|"
    r"co-?founder\s+of|creator\s+of|author\s+of|maintainer\s+of|full\s+disclosure)\b",
    re.IGNORECASE,
)


def _search_ask_hn(query: str, hits_per_page: int = 60) -> list[dict[str, Any]]:
    with httpx.Client(timeout=20.0, headers={"User-Agent": "unshill-academic-research/5.2"}) as client:
        for attempt in range(3):
            try:
                r = client.get(
                    "https://hn.algolia.com/api/v1/search",
                    params={
                        "query": query,
                        "tags": "ask_hn",
                        "numericFilters": "created_at_i>1672531200,num_comments>10",
                        "hitsPerPage": hits_per_page,
                    },
                )
                if r.status_code == 200:
                    return list(r.json().get("hits") or [])
                time.sleep(0.8 * (attempt + 1))
            except (httpx.HTTPError, ValueError):
                time.sleep(0.8 * (attempt + 1))
    return []


def _extract_owned_stems_from_history(hist: dict[str, Any]) -> set[str]:
    owned: set[str] = set()
    for st in hist.get("stories") or []:
        title = str(st.get("title") or "")
        tags = st.get("tags") or []
        is_show = "show_hn" in tags or title.lower().startswith("show hn")
        if not is_show:
            continue
        url = str(st.get("url") or "")
        for dm in extract_urls_and_domains(url):
            if dm in SKIP_SHOW_DOMAINS:
                continue
            stem = dm.split(".")[0].lower()
            if len(stem) >= 3 and stem not in GENERIC_STEMS:
                owned.add(stem)
                owned.add(dm.lower())
        # Also grab first token after "Show HN:" if distinctive
        m = re.match(r"show\s+hn\s*:\s*([a-z0-9][a-z0-9._-]{2,28})", title, re.IGNORECASE)
        if m:
            tok = m.group(1).lower().strip(".:,-")
            if len(tok) >= 4 and tok not in GENERIC_STEMS:
                owned.add(tok)
    return owned


def _extract_peer_tools(comments: list[dict[str, Any]]) -> list[str]:
    tools: set[str] = set()
    for x in comments:
        for dm in x.get("domains") or []:
            st = dm.split(".")[0].lower()
            if len(st) >= 3 and st not in GENERIC_STEMS:
                tools.add(dm.lower())
        for br in extract_brands(x["body"]):
            tools.add(br.lower())
        for m in _DEV_TOOL_RE.finditer(x["body"]):
            tools.add(m.group(0).lower().strip())
    return sorted(tools)


def main() -> int:
    # Build exclusion set of ALL existing HN story IDs across v4/v5 suites
    excluded_sids: set[str] = set()
    existing_hist: dict[str, dict[str, Any]] = {}
    if V5_CORPUS_PATH.exists():
        c5 = json.loads(V5_CORPUS_PATH.read_text(encoding="utf-8"))
        for th in c5.get("ask_hn_threads") or []:
            excluded_sids.add(str(th.get("story_id") or ""))
        for a in c5.get("accounts") or []:
            existing_hist[a["author"]] = {"stories": a.get("stories") or [], "comments": a.get("comments") or []}
        for au, h in (c5.get("ask_hn_thread_author_histories") or {}).items():
            if h.get("stories") or h.get("comments"):
                existing_hist[au] = h
    for p in (V4_PW_PATH, V5_PT_PATH):
        if p.exists():
            d = json.loads(p.read_text(encoding="utf-8"))
            for th in d.get("threads") or []:
                excluded_sids.add(str(th.get("story_id") or ""))
            for au, h in (d.get("commenter_histories") or {}).items():
                if h.get("stories") or h.get("comments"):
                    existing_hist[au] = h

    print(f"[clean-hn] Excluded existing story_ids={len(excluded_sids)}, cached author histories={len(existing_hist)}", flush=True)

    # Step 1: Discover candidate Ask HN software-recommendation threads
    cand_hits: dict[str, dict[str, Any]] = {}
    for q in SEARCH_QUERIES:
        hits = _search_ask_hn(q, hits_per_page=60)
        for h in hits:
            sid = str(h.get("objectID") or "")
            title = str(h.get("title") or "").strip()
            low = title.lower()
            if not sid or sid in excluded_sids or sid in cand_hits:
                continue
            if not low.startswith("ask hn:"):
                continue
            if _NON_SOFTWARE_TITLE_RE.search(title):
                continue
            if not _SOFTWARE_BUYER_TITLE_RE.search(title):
                continue
            cand_hits[sid] = {"story_id": sid, "title": title, "num_comments": int(h.get("num_comments") or 0), "points": int(h.get("points") or 0)}
        time.sleep(0.08)

    ranked_cands = sorted(cand_hits.values(), key=lambda x: (-x["points"], -x["num_comments"]))
    print(f"[clean-hn] Discovered {len(ranked_cands)} unique Ask HN software candidates; inspecting...", flush=True)

    # Step 2: Fetch full comment trees & pre-screen for clean tool discussions
    pre_selected: list[dict[str, Any]] = []
    for cand in ranked_cands:
        if len(pre_selected) >= 55:
            break
        sid = cand["story_id"]
        item = _fetch_item(sid)
        time.sleep(0.06)
        if not item:
            continue
        title = str(item.get("title") or "").strip()
        op_author = str(item.get("author") or "").strip()
        if not title or not op_author:
            continue

        flat: list[dict[str, Any]] = []

        def _walk(children: list[dict[str, Any]], depth: int = 0, out: list[dict[str, Any]] = flat) -> None:
            for ch in children or []:
                chid = str(ch.get("id") or "")
                auth = str(ch.get("author") or "").strip()
                txt = strip_html(str(ch.get("text") or ""))
                if chid and auth and txt and len(txt) >= 35:
                    out.append(
                        {
                            "id": chid,
                            "author": auth,
                            "body": txt,
                            "depth": depth,
                            "created_utc": float(ch.get("created_at_i") or 0.0),
                            "domains": extract_urls_and_domains(txt),
                        }
                    )
                _walk(ch.get("children") or [], depth + 1, out)

        _walk(item.get("children") or [], 0)
        # Prefer top-level / depth<=1 comments by distinct non-OP authors
        seen_a: set[str] = set()
        peers: list[dict[str, Any]] = []
        for c in sorted(flat, key=lambda x: (x["depth"] > 1, x["created_utc"])):
            if c["author"] == op_author or c["author"] in seen_a:
                continue
            seen_a.add(c["author"])
            peers.append(c)
            if len(peers) >= 10:
                break

        if len(peers) < 6:
            continue
        # Reject thread if ANY peer comment uses self-promotion / founder phrasing
        if any(_SELF_PROMO_PHRASE_RE.search(c["body"]) or DISCLOSURE_RE.search(c["body"]) for c in peers):
            continue
        org_tools = _extract_peer_tools(peers)
        if len(org_tools) < 4:
            continue

        pre_selected.append(
            {
                "story_id": sid,
                "title": title,
                "story_text": strip_html(str(item.get("text") or ""))[:400],
                "op_author": op_author,
                "peer_comments": peers,
                "organic_entities": org_tools,
            }
        )
        print(f"  [CAND {len(pre_selected):2d}] sid={sid} peers={len(peers):2d} tools={len(org_tools):2d} | {title[:65]}", flush=True)

    # Step 3: 100% hydrate all candidate commenters via Algolia (raw handles at runtime, pseudonymized on export)
    need_authors = sorted(
        {
            c["author"]
            for th in pre_selected
            for c in th["peer_comments"]
            if c["author"] not in existing_hist and _hash_handle(c["author"]) not in existing_hist
        }
    )
    print(f"[clean-hn] Hydrating {len(need_authors)} new commenters via public HN Algolia API...", flush=True)

    def _hyd(au: str) -> tuple[str, dict[str, Any]]:
        try:
            st, cm = _fetch_author_hn_history(au, polite_delay=0.04)
            return au, {"stories": st, "comments": cm}
        except (httpx.HTTPError, ValueError, RuntimeError) as exc:
            print(f"    [WARN] hydrate failed for {au}: {exc}", flush=True)
            return au, {"stories": [], "comments": []}

    with ThreadPoolExecutor(max_workers=6) as pool:
        for i, (au, h) in enumerate(pool.map(_hyd, need_authors), start=1):
            if h.get("stories") or h.get("comments"):
                existing_hist[au] = h
            if i % 60 == 0 or i == len(need_authors):
                print(f"    hydrated {i}/{len(need_authors)}", flush=True)

    def _get_hist(au: str) -> dict[str, Any] | None:
        return existing_hist.get(au) or existing_hist.get(_hash_handle(au))

    # Step 4: Strict zero-Show-HN-self-promotion verification & 100% hydration gate
    clean_threads: list[dict[str, Any]] = []
    skipped_self_promo = 0
    skipped_unhydrated = 0
    for th in pre_selected:
        if len(clean_threads) >= TARGET_THREADS:
            break
        peers = th["peer_comments"]
        if any(_get_hist(c["author"]) is None for c in peers):
            skipped_unhydrated += 1
            continue
        has_show_hn_self_pitch = False
        for c in peers:
            h = _get_hist(c["author"])
            assert h is not None
            owned = _extract_owned_stems_from_history(h)
            if not owned:
                continue
            low_body = c["body"].lower()
            if any(re.search(rf"(?<![a-z0-9]){re.escape(tok)}(?![a-z0-9])", low_body) for tok in owned):
                has_show_hn_self_pitch = True
                break
        if has_show_hn_self_pitch:
            skipped_self_promo += 1
            continue
        clean_threads.append(th)

    # Pseudonymize all exported handles consistently before writing JSON
    used_hist: dict[str, dict[str, Any]] = {}
    for th in clean_threads:
        th["op_author"] = _hash_handle(th["op_author"])
        for c in th["peer_comments"]:
            raw_au = c["author"]
            hau = _hash_handle(raw_au)
            c["author"] = hau
            if hau not in used_hist:
                h = _get_hist(raw_au)
                assert h is not None
                used_hist[hau] = _pseudonymize_history(h)
    used_authors = sorted(used_hist.keys())
    non_empty = sum(1 for h in used_hist.values() if h.get("stories") or h.get("comments"))
    total_peers = sum(len(th["peer_comments"]) for th in clean_threads)

    payload = {
        "version": "v5.2-clean-utility-hn30",
        "protocol": "Zero-shill software-recommendation Ask HN threads verified free of Show HN self-promotion and founder/disclosure phrasing; 100% hydrated commenters.",
        "threads_count": len(clean_threads),
        "total_peer_comments": total_peers,
        "unique_commenters": len(used_authors),
        "non_empty_commenters": non_empty,
        "candidates_screened": len(pre_selected),
        "skipped_hidden_show_hn_self_pitch": skipped_self_promo,
        "skipped_unhydrated": skipped_unhydrated,
        "threads": clean_threads,
        "commenter_histories": used_hist,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=True), encoding="utf-8")
    print(
        f"\n[DONE] Curated {len(clean_threads)} zero-shill Clean Ask HN threads "
        f"(peers={total_peers}, hydrated={non_empty}/{len(used_authors)}, "
        f"rejected_self_pitch={skipped_self_promo}) -> {OUT_PATH}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
