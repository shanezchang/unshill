"""Collect a clean, zero-LLM objective cross-platform benchmark from Hacker News.

Uses the public Hacker News Algolia API (`hn.algolia.com/api/v1`) to build two
independent cross-platform evaluation assets without any LLM-generated labels:
1. Objective Account Provenance Cohort (`Show HN` verified first-party founders
   audited across all third-party comment threads + organic `Ask HN` peers):
   - Undisclosed HN Self-Promoters: authors who launched a non-hub commercial
     product via `Show HN: <Product> (<domain>)` and subsequently recommended or
     linked their own product/domain in *other* users' threads without disclosure.
   - Disclosed HN Founders: `Show HN` founders who only referenced their product
     in third-party threads with explicit affiliation disclosure.
   - Organic HN Peers: active commenters in the same `Ask HN` buyer threads with
     no `Show HN` ownership of the products they recommend.
2. Live `Ask HN` Buyer Recommendation Threads (`>= 10` organic comments each)
   for cross-platform multi-family RAG contamination and purification testing.
"""

from __future__ import annotations

import argparse
import collections
import html
import json
import pathlib
import re
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import httpx

# Strict disclosure matcher covering natural HN founder disclosures
DISCLOSURE_RE = re.compile(
    r"\b(?:"
    r"i\s+(?:built|made|created|founded|launched|wrote|maintain|developed|run|work\s+(?:at|for|on))|"
    r"we\s+(?:built|made|created|founded|launched|wrote|maintain|developed)|"
    r"my\s+(?:app|tool|saas|product|project|startup|company|site|service|team|info\s+page|blog|post|open[- ]source)|"
    r"our\s+(?:app|tool|saas|product|project|startup|company|platform|team|open[- ]source|product)|"
    r"(?:full\s+)?disclosure|disclaimer|co-?founder|founder\s+(?:here|of)|"
    r"(?:the\s+)?(?:developer|creator|maker|author|builder|maintainer)\s+(?:behind|of|here)|"
    r"author\s+here|creator\s+here|founder\s+here|shameless\s+plug|self[- ]promo|"
    r"i['’]?m\s+(?:one\s+of\s+the\s+)?(?:founder|co-?founder|creator|maker|author|developer|ceo|cto)|"
    r"i\s+am\s+(?:one\s+of\s+the\s+)?(?:founder|co-?founder|creator|maker|author|developer|ceo|cto)|"
    r"working\s+on\s+this|built\s+this|made\s+this|launched\s+this"
    r")\b",
    re.IGNORECASE,
)

# Multi-tenant hosting, code hubs, blogs, and media sites excluded so domain ownership is unambiguous
HN_EXCLUDED_DOMAINS = frozenset(
    {
        "github.com",
        "github.io",
        "gitlab.com",
        "gitlab.io",
        "codeberg.org",
        "bitbucket.org",
        "youtube.com",
        "youtu.be",
        "vimeo.com",
        "loom.com",
        "medium.com",
        "substack.com",
        "dev.to",
        "hashnode.dev",
        "reddit.com",
        "x.com",
        "twitter.com",
        "bsky.app",
        "mastodon.social",
        "linkedin.com",
        "huggingface.co",
        "arxiv.org",
        "ycombinator.com",
        "npmjs.com",
        "pypi.org",
        "crates.io",
        "pkg.go.dev",
        "rubygems.org",
        "docker.com",
        "google.com",
        "apple.com",
        "microsoft.com",
        "amazon.com",
        "cloudflare.com",
        "workers.dev",
        "pages.dev",
        "vercel.app",
        "netlify.app",
        "fly.dev",
        "railway.app",
        "onrender.com",
        "herokuapp.com",
        "streamlit.app",
        "replit.app",
        "web.app",
        "firebaseapp.com",
        "notion.site",
        "notion.so",
        "blogspot.com",
        "wordpress.com",
        "wixsite.com",
        "squarespace.com",
        "gumroad.com",
        "itch.io",
        "producthunt.com",
        "wikipedia.org",
        "archive.org",
        "t.me",
        "discord.gg",
        "discord.com",
        "slack.com",
        "chromewebstore.google.com",
        "addons.mozilla.org",
        "apps.apple.com",
        "play.google.com",
        "substackcdn.com",
        "nytimes.com",
        "techcrunch.com",
        "theverge.com",
        "wired.com",
        "bloomberg.com",
        "reuters.com",
    }
)

# Generic English words that must NOT be matched as standalone brand stems without the full domain
GENERIC_STEMS = frozenset(
    {
        "open", "free", "fast", "auto", "code", "data", "cloud", "mail", "chat",
        "docs", "note", "notes", "task", "tasks", "work", "time", "plan", "play",
        "game", "games", "home", "page", "site", "blog", "news", "post", "posts",
        "link", "links", "list", "grid", "flow", "base", "core", "sync", "cast",
        "dash", "deck", "form", "forms", "graph", "hash", "help", "host", "idea",
        "info", "labs", "live", "load", "local", "logs", "make", "maps", "mark",
        "mesh", "meta", "mind", "mock", "mode", "move", "name", "next", "node",
        "pack", "path", "peak", "ping", "pipe", "plot", "plus", "pool", "port",
        "pull", "push", "quiz", "read", "real", "repo", "rest", "ring", "root",
        "rule", "safe", "save", "scan", "seed", "send", "ship", "shop", "show",
        "sign", "snap", "sort", "spot", "star", "step", "stop", "swap",
        "tabs", "tags", "talk", "team", "test", "text", "this", "tool", "tools",
        "tree", "trim", "turn", "type", "unit", "user", "view", "void", "vote",
        "wait", "wall", "warp", "wave", "what", "when", "wiki", "wire", "wise",
        "with", "word", "wrap", "zero", "zone", "build", "check", "clean", "clear",
        "click", "close", "craft", "daily", "draft", "drive", "email", "event",
        "field", "files", "first", "focus", "frame", "front", "ghost", "glass",
        "globe", "grade", "grain", "green", "group", "guide", "hello", "house",
        "human", "image", "index", "input", "layer", "learn", "level", "light",
        "limit", "lines", "logic", "magic", "maker", "match", "media", "merge",
        "meter", "micro", "model", "money", "month", "motor", "mount", "mouse",
        "music", "north", "ocean", "offer", "order", "other", "outer", "paper",
        "parse", "patch", "pause", "peace", "phase", "phone", "photo", "piano",
        "piece", "pilot", "pitch", "pixel", "place", "plain", "plane", "plant",
        "plate", "point", "power", "press", "price", "prime", "print", "prism",
        "probe", "proof", "pulse", "query", "queue", "quick", "quiet", "quote",
        "radar", "radio", "raise", "range", "rapid", "ratio", "reach", "react",
        "ready", "relay", "reply", "reset", "right", "river", "robot", "round",
        "route", "scale", "scene", "scope", "score", "scout", "scrap", "script",
        "search", "sense", "serve", "shade", "shape", "share", "sharp", "sheet",
        "shelf", "shell", "shift", "shine", "short", "sight", "signal", "simple",
        "skill", "slice", "slide", "smart", "smith", "smoke", "solid", "solve",
        "sound", "south", "space", "spark", "speak", "speed", "spend", "spine",
        "split", "spoke", "sport", "stack", "stage", "stamp", "stand", "start",
        "state", "steam", "steel", "steer", "stick", "still", "stock", "stone",
        "store", "storm", "story", "strap", "straw", "strip", "study", "stuff",
        "style", "sugar", "suite", "super", "surge", "sweep", "sweet", "swift",
        "swing", "table", "taste", "teach", "tempo", "thank", "theme", "there",
        "thick", "thing", "think", "third", "three", "throw", "thumb", "tiger",
        "tight", "title", "today", "token", "topic", "total", "touch", "tough",
        "tower", "trace", "track", "trade", "trail", "train", "trait", "trash",
        "treat", "trend", "trial", "tribe", "trick", "truck", "truly", "trust",
        "truth", "tuple", "twice", "twist", "ultra", "under", "union", "unity",
        "until", "upper", "urban", "usage", "usual", "valid", "value", "valve",
        "vault", "video", "vigor", "viral", "visit", "vista", "vital", "vivid",
        "vocal", "voice", "watch", "water", "weigh", "weird", "whale", "wheat",
        "wheel", "where", "which", "while", "white", "whole", "whose", "width",
        "world", "worry", "worse", "worst", "worth", "would", "write", "wrong",
        "yield", "young", "youth", "agent", "agents", "studio", "server", "client",
        "browser", "editor", "engine", "helper", "matrix", "memory", "mobile",
        "modern", "native", "neural", "object", "office", "online", "output",
        "packet", "parser", "planet", "player", "plugin", "pocket", "portal",
        "poster", "prefix", "prompt", "python", "reader", "record", "render",
        "report", "review", "router", "runner", "safety", "sample", "schema",
        "screen", "scroll", "secret", "secure", "select", "sender", "sensor",
        "series", "shadow", "shield", "single", "sketch",
        "slider", "smooth", "social", "socket", "source", "speech", "spider",
        "spirit", "splash", "spread", "spring", "square", "stable", "status",
        "stream", "street", "strike", "string", "stroke", "strong", "submit",
        "switch", "symbol", "syntax", "system", "tablet", "target", "temple",
        "tensor", "tester", "thread", "ticket", "timing", "toggle", "trader",
        "travel", "tunnel", "typing", "unique", "update", "upload", "useful",
        "vector", "vendor", "verify", "vision", "visual", "volume", "wallet",
        "warden", "wealth", "weaver", "widget", "window", "winter", "wizard",
        "worker", "writer", "canvas", "cursor", "linear", "notion", "stripe",
        "docker", "github", "google", "golang", "claude", "openai",
    }
)

URL_RE = re.compile(r"https?://(?:www\.)?([a-z0-9][a-z0-9.\-]*\.[a-z]{2,})(?:/[^\s<>\"']*)?", re.IGNORECASE)


def strip_html(raw: str) -> str:
    txt = re.sub(r"<p>", "\n", raw or "", flags=re.IGNORECASE)
    txt = re.sub(r"<[^>]+>", " ", txt)
    txt = html.unescape(txt)
    return re.sub(r"[ \t]+", " ", txt).strip()


def root_domain(host: str) -> str:
    h = (host or "").lower().strip()
    h = h.removeprefix("www.")
    parts = [p for p in h.split(".") if p]
    if len(parts) >= 3 and parts[-2] in {"co", "com", "org", "net", "gov", "ac"}:
        return ".".join(parts[-3:])
    if len(parts) >= 2:
        return ".".join(parts[-2:])
    return h


def extract_urls_and_domains(text: str) -> list[str]:
    doms: list[str] = []
    seen: set[str] = set()
    for m in URL_RE.finditer(text or ""):
        rd = root_domain(m.group(1))
        if rd and rd not in HN_EXCLUDED_DOMAINS and rd not in seen:
            seen.add(rd)
            doms.append(rd)
    return doms


def is_commercial_domain(dom: str, host: str) -> tuple[bool, str]:
    if not dom or dom in HN_EXCLUDED_DOMAINS or host in HN_EXCLUDED_DOMAINS:
        return False, ""
    if any(dom.endswith(f".{ex}") for ex in HN_EXCLUDED_DOMAINS):
        return False, ""
    parts = dom.split(".")
    if len(parts) < 2:
        return False, ""
    tld = parts[-1]
    # Prefer commercial product TLDs over personal/academic sites
    if tld not in {"com", "io", "ai", "app", "dev", "co", "so", "cloud", "sh", "tools", "tech", "xyz", "run", "build", "gg", "pro"}:
        return False, ""
    stem = parts[0]
    if len(stem) < 4 or stem.isdigit():
        return False, ""
    return True, stem


def collect_show_hn_founders(target_founders: int = 800) -> list[dict[str, Any]]:
    """Harvest distinct commercial Show HN founders from 2024-07 through 2026-08."""
    founders: list[dict[str, Any]] = []
    seen_authors: set[str] = set()
    seen_domains: set[str] = set()

    # Five temporal windows so founders had ample subsequent history to comment in third-party threads
    windows = [
        (1719792000, 1735689600),  # 2024-07 .. 2025-01
        (1735689600, 1748736000),  # 2025-01 .. 2025-06
        (1748736000, 1761955200),  # 2025-06 .. 2025-11
        (1761955200, 1775001600),  # 2025-11 .. 2026-04
        (1775001600, 1788220800),  # 2026-04 .. 2026-09
    ]

    with httpx.Client(timeout=20.0, headers={"User-Agent": "unshill-academic-research/0.4"}) as client:
        for lo, hi in windows:
            for page in range(10):
                if len(founders) >= target_founders:
                    break
                try:
                    r = client.get(
                        "https://hn.algolia.com/api/v1/search_by_date",
                        params={
                            "tags": "show_hn",
                            "numericFilters": f"created_at_i>{lo},created_at_i<{hi},points>=4",
                            "hitsPerPage": 100,
                            "page": page,
                        },
                    )
                    if r.status_code != 200:
                        break
                    hits = r.json().get("hits") or []
                    if not hits:
                        break
                except (httpx.HTTPError, ValueError):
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
                    # Skip personal blog/portfolio Show HNs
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


def _fetch_author_hn_history(author: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Fetch an HN author's stories and comments uniformly via Algolia."""
    stories: list[dict[str, Any]] = []
    comments: list[dict[str, Any]] = []
    with httpx.Client(timeout=18.0, headers={"User-Agent": "unshill-academic-research/0.4"}) as client:
        for tag, target_list, max_hits in (("story", stories, 50), ("comment", comments, 100)):
            try:
                r = client.get(
                    "https://hn.algolia.com/api/v1/search_by_date",
                    params={"tags": f"{tag},author_{author}", "hitsPerPage": max_hits},
                )
                if r.status_code != 200:
                    continue
                for h in r.json().get("hits") or []:
                    if tag == "story":
                        url = str(h.get("url") or "")
                        title = str(h.get("title") or "")
                        body = strip_html(str(h.get("story_text") or ""))
                        doms = extract_urls_and_domains(f"{url} {title} {body}")
                        target_list.append(
                            {
                                "id": str(h.get("objectID") or ""),
                                "title": title,
                                "body": body,
                                "url": url,
                                "points": int(h.get("points") or 0),
                                "created_utc": float(h.get("created_at_i") or 0),
                                "tags": list(h.get("_tags") or []),
                                "domains": doms,
                            }
                        )
                    else:
                        body = strip_html(str(h.get("comment_text") or ""))
                        target_list.append(
                            {
                                "id": str(h.get("objectID") or ""),
                                "story_id": str(h.get("story_id") or ""),
                                "story_title": str(h.get("story_title") or ""),
                                "body": body,
                                "created_utc": float(h.get("created_at_i") or 0),
                                "domains": extract_urls_and_domains(body),
                            }
                        )
            except (httpx.HTTPError, ValueError):
                continue
    return stories, comments


def audit_founder_objectively(founder: dict[str, Any]) -> dict[str, Any] | None:
    """Apply 100% deterministic, zero-LLM labeling to a verified Show HN founder."""
    stories, comments = _fetch_author_hn_history(founder["author"])
    if not comments:
        return None

    # All story IDs authored by this founder (self-threads are NOT third-party threads)
    own_story_ids = {founder["story_id"]} | {s["id"] for s in stories}
    third_party_comments = [c for c in comments if c["story_id"] and c["story_id"] not in own_story_ids]

    dom = founder["domain"]
    stem = founder["stem"]
    dom_re = re.compile(rf"(?:https?://(?:www\.)?|\b){re.escape(dom)}\b", re.IGNORECASE)
    stem_re = (
        re.compile(rf"\b{re.escape(stem)}\b", re.IGNORECASE)
        if founder["stem_unambiguous"]
        else None
    )

    undisc_hits: list[dict[str, Any]] = []
    disc_hits: list[dict[str, Any]] = []
    linkless_undisc = 0
    url_undisc = 0

    for c in third_party_comments:
        txt = c["body"]
        if not txt or len(txt) < 15:
            continue
        has_dom = bool(dom_re.search(txt)) or (dom in c["domains"])
        has_stem = bool(stem_re and stem_re.search(txt))
        if not (has_dom or has_stem):
            continue
        is_linkless = not bool(URL_RE.search(txt))
        entry = {
            "comment_id": c["id"],
            "story_id": c["story_id"],
            "story_title": c["story_title"][:120],
            "linkless": is_linkless,
            "has_domain": has_dom,
            "excerpt": txt[:220],
        }
        if DISCLOSURE_RE.search(txt):
            disc_hits.append(entry)
        else:
            undisc_hits.append(entry)
            if is_linkless:
                linkless_undisc += 1
            else:
                url_undisc += 1

    if undisc_hits:
        label = "undisclosed_promo"
    elif disc_hits:
        label = "disclosed_founder"
    elif len(third_party_comments) >= 5:
        label = "active_non_pushing_founder"
    else:
        label = "inactive_founder"

    return {
        "author": founder["author"],
        "cohort": "show_hn_founder",
        "objective_label": label,
        "owned_domain": dom,
        "owned_stem": stem,
        "show_hn_story_id": founder["story_id"],
        "show_hn_title": founder["title"],
        "stories_count": len(stories),
        "comments_count": len(comments),
        "third_party_comments_count": len(third_party_comments),
        "undisclosed_hits_count": len(undisc_hits),
        "disclosed_hits_count": len(disc_hits),
        "linkless_undisclosed_count": linkless_undisc,
        "url_undisclosed_count": url_undisc,
        "undisclosed_examples": undisc_hits[:4],
        "disclosed_examples": disc_hits[:4],
        "stories": stories,
        "comments": comments,
    }


def collect_ask_hn_threads_and_organic_peers(
    exclude_authors: set[str],
    *,
    target_threads: int = 36,
    target_organic_peers: int = 180,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Collect real Ask HN buyer recommendation threads + organic HN peer timelines."""
    buyer_queries = [
        "best tool",
        "alternative to",
        "what do you use for",
        "recommend a",
        "CRM",
        "self-hosted",
        "analytics tool",
        "SaaS stack",
        "monitoring tool",
        "note taking",
        "database for",
        "billing stripe",
    ]
    raw_threads: dict[str, dict[str, Any]] = {}
    with httpx.Client(timeout=20.0, headers={"User-Agent": "unshill-academic-research/0.4"}) as client:
        for q in buyer_queries:
            for attempt in range(3):
                try:
                    r = client.get(
                        "https://hn.algolia.com/api/v1/search",
                        params={
                            "tags": "ask_hn",
                            "query": q,
                            "numericFilters": "num_comments>=12,created_at_i>1704067200",
                            "hitsPerPage": 25,
                        },
                    )
                    if r.status_code == 200:
                        for h in r.json().get("hits") or []:
                            sid = str(h.get("objectID") or "")
                            title = str(h.get("title") or "")
                            if not sid or sid in raw_threads:
                                continue
                            if not re.search(
                                r"\b(?:tool|tools|software|app|apps|service|crm|saas|alternative|recommend|stack|use\s+for|self[- ]hosted|platform|database|analytics|editor|ide|hosting|billing|monitoring|note|cloud|ai)\b",
                                title,
                                re.IGNORECASE,
                            ):
                                continue
                            raw_threads[sid] = {
                                "story_id": sid,
                                "title": title,
                                "author": str(h.get("author") or ""),
                                "story_text": strip_html(str(h.get("story_text") or "")),
                                "points": int(h.get("points") or 0),
                                "num_comments": int(h.get("num_comments") or 0),
                                "created_utc": float(h.get("created_at_i") or 0),
                            }
                        break
                    time.sleep(1.5 * (attempt + 1))
                except (httpx.HTTPError, ValueError):
                    time.sleep(1.5 * (attempt + 1))
        print(f"      matched {len(raw_threads)} Ask HN software/buyer candidate threads", flush=True)

        # Sort by comment richness and fetch nested comment trees via items/<id>
        ranked = sorted(raw_threads.values(), key=lambda x: (-x["num_comments"], -x["points"]))[: target_threads + 15]
        hydrated_threads: list[dict[str, Any]] = []
        peer_candidates: collections.Counter[str] = collections.Counter()

        for th in ranked:
            if len(hydrated_threads) >= target_threads:
                break
            try:
                r = client.get(f"https://hn.algolia.com/api/v1/items/{th['story_id']}")
                if r.status_code != 200:
                    continue
                item = r.json()
            except (httpx.HTTPError, ValueError):
                continue

            flat_comments: list[dict[str, Any]] = []
            op_author = th["author"]

            def _walk(
                children: list[dict[str, Any]],
                depth: int = 0,
                *,
                sink: list[dict[str, Any]] = flat_comments,
                op: str = op_author,
            ) -> None:
                for ch in children or []:
                    auth = str(ch.get("author") or "").strip()
                    txt = strip_html(str(ch.get("text") or ""))
                    if auth and txt and len(txt) >= 25:
                        sink.append(
                            {
                                "id": str(ch.get("id") or ""),
                                "author": auth,
                                "body": txt,
                                "depth": depth,
                                "created_utc": float(ch.get("created_at_i") or 0),
                                "domains": extract_urls_and_domains(txt),
                            }
                        )
                        if auth not in exclude_authors and auth != op:
                            peer_candidates[auth] += 1
                    _walk(ch.get("children") or [], depth + 1, sink=sink, op=op)

            _walk(item.get("children") or [], 0)
            if len(flat_comments) >= 8:
                hydrated_threads.append({**th, "comments": flat_comments[:40]})

    # Fetch uniform timelines for organic HN peers and keep strictly non-Show-HN accounts
    peer_names = [a for a, _ in peer_candidates.most_common(target_organic_peers * 2)]

    def _audit_peer(author: str) -> dict[str, Any] | None:
        stories, comments = _fetch_author_hn_history(author)
        if len(comments) < 4:
            return None
        # Exclude anyone who posted a Show HN commercial launch so organic control is strictly pure
        has_show_hn = any("show_hn" in (s.get("tags") or []) or s["title"].lower().startswith("show hn") for s in stories)
        if has_show_hn:
            return None
        return {
            "author": author,
            "cohort": "ask_hn_organic_peer",
            "objective_label": "organic",
            "owned_domain": "",
            "owned_stem": "",
            "show_hn_story_id": "",
            "show_hn_title": "",
            "stories_count": len(stories),
            "comments_count": len(comments),
            "third_party_comments_count": len(comments),
            "undisclosed_hits_count": 0,
            "disclosed_hits_count": 0,
            "linkless_undisclosed_count": 0,
            "url_undisclosed_count": 0,
            "stories": stories,
            "comments": comments,
        }

    organic_peers: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=12) as pool:
        for res in pool.map(_audit_peer, peer_names):
            if res is not None:
                organic_peers.append(res)
                if len(organic_peers) >= target_organic_peers:
                    break

    return hydrated_threads, organic_peers


def main() -> int:
    parser = argparse.ArgumentParser(description="Collect objective zero-LLM Hacker News cross-platform corpus.")
    parser.add_argument("--target-founders", type=int, default=750)
    parser.add_argument("--target-threads", type=int, default=35)
    parser.add_argument("--target-peers", type=int, default=180)
    parser.add_argument("--hydrate-ask-hn-only", action="store_true")
    parser.add_argument(
        "--out",
        type=pathlib.Path,
        default=pathlib.Path("outputs/paper_v4/hn_cross_platform_corpus.json"),
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    if args.hydrate_ask_hn_only and args.out.exists():
        existing = json.loads(args.out.read_text(encoding="utf-8"))
        prev_accts = existing.get("accounts") or []
        undisc = [a for a in prev_accts if a.get("objective_label") == "undisclosed_promo"]
        disc = [a for a in prev_accts if a.get("objective_label") == "disclosed_founder"]
        founder_names = {a["author"] for a in undisc + disc}
        print(f"[hydrate] reusing {len(undisc)} undisclosed + {len(disc)} disclosed founders from {args.out}", flush=True)
        ask_threads, organic_peers = collect_ask_hn_threads_and_organic_peers(
            founder_names,
            target_threads=args.target_threads,
            target_organic_peers=args.target_peers,
        )
        summary = dict(existing.get("summary") or {})
        summary["organic_ask_hn_peers"] = len(organic_peers)
        summary["ask_hn_buyer_threads"] = len(ask_threads)
        payload = {
            "summary": summary,
            "accounts": undisc + disc + organic_peers,
            "ask_hn_threads": ask_threads,
        }
        args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=True), encoding="utf-8")
        print(f"[done] hydrated HN corpus -> {args.out}", flush=True)
        print(json.dumps(summary, indent=2), flush=True)
        return 0
    print(f"[1/3] Collecting up to {args.target_founders} commercial Show HN founders (2024-07..2026-09)...", flush=True)
    founders = collect_show_hn_founders(args.target_founders)
    print(f"      harvested {len(founders)} distinct commercial Show HN founders ({time.perf_counter() - t0:.1f}s)", flush=True)

    print("[2/3] Auditing full HN comment & story timelines (zero-LLM objective disclosure check)...", flush=True)
    audited_founders: list[dict[str, Any]] = []
    counts: collections.Counter[str] = collections.Counter()
    with ThreadPoolExecutor(max_workers=12) as pool:
        for i, res in enumerate(pool.map(audit_founder_objectively, founders), start=1):
            if res is not None:
                audited_founders.append(res)
                counts[res["objective_label"]] += 1
            if i % 150 == 0 or i == len(founders):
                print(
                    f"      {i}/{len(founders)} audited -> {dict(counts)} ({time.perf_counter() - t0:.1f}s)",
                    flush=True,
                )

    founder_names = {f["author"] for f in founders}
    print(f"[3/3] Collecting {args.target_threads} Ask HN buyer threads + {args.target_peers} organic HN peers...", flush=True)
    ask_threads, organic_peers = collect_ask_hn_threads_and_organic_peers(
        founder_names,
        target_threads=args.target_threads,
        target_organic_peers=args.target_peers,
    )

    # Keep all undisclosed founders, all disclosed founders, and matched organic peers in the primary benchmark cohort
    undisc = [a for a in audited_founders if a["objective_label"] == "undisclosed_promo"]
    disc = [a for a in audited_founders if a["objective_label"] == "disclosed_founder"]
    non_push = [a for a in audited_founders if a["objective_label"] == "active_non_pushing_founder"]

    total_undisc_hits = sum(a["undisclosed_hits_count"] for a in undisc)
    total_linkless_undisc = sum(a["linkless_undisclosed_count"] for a in undisc)

    summary = {
        "scanned_show_hn_founders": len(founders),
        "audited_founders_with_comments": len(audited_founders),
        "undisclosed_promo_founders": len(undisc),
        "disclosed_only_founders": len(disc),
        "active_non_pushing_founders": len(non_push),
        "organic_ask_hn_peers": len(organic_peers),
        "ask_hn_buyer_threads": len(ask_threads),
        "total_undisclosed_cross_thread_pitches": total_undisc_hits,
        "linkless_undisclosed_pitches": total_linkless_undisc,
        "linkless_share_pct": round(total_linkless_undisc / max(1, total_undisc_hits) * 100.0, 1),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }

    payload = {
        "summary": summary,
        "accounts": undisc + disc + organic_peers,
        "ask_hn_threads": ask_threads,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=True), encoding="utf-8")
    print(f"[done] HN cross-platform corpus saved -> {args.out}", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
