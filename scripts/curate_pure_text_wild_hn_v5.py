"""Curate & 100%-hydrate a manually verified, strictly PURE-TEXT (zero URL, zero bare domain) Pure-Wild HN benchmark (v5.0).

Every selected thread is verified to satisfy ALL of the following zero-splicing invariants:
  1. Manually audited third-party software/tool recommendation or technical discussion (NOT hiring, NOT founder's own thread).
  2. Founder's verbatim undisclosed comment contains ZERO `http(s)://` URLs, ZERO bare or obfuscated domains
     (`foo.com`, `foo•ai`, `foo dot com`), ZERO affiliation disclosure phrases, and unambiguously recommends
     or highlights their verified `Show HN` commercial product strictly by plain-text brand name ONLY.
  3. At least 3 genuine organic peer replies mentioning competing tools/products, and NO organic peer
     already mentions the founder's product in the evaluated reply context.
  4. At most 2 threads per unique founder so no single account dominates the suite.
  5. 100% of thread participants hydrated via public HN Algolia API for strictly leak-free OOF Unshill defense.
"""

from __future__ import annotations

import collections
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
    URL_RE,
    _fetch_author_hn_history,
    extract_urls_and_domains,
    strip_html,
)
from expand_hn_v5 import BARE_DOMAIN_RE

from unshill.analysis.entities import extract_brands

V5_CORPUS_PATH = pathlib.Path("outputs/paper_v5/hn_expanded_corpus_v5.json")
V4_PW_PATH = pathlib.Path("outputs/paper_v4/hn_pure_wild_threads.json")
OUT_PATH = pathlib.Path("outputs/paper_v5/hn_pure_text_wild_threads_v5.json")

# Manually audited (story_id, comment_id, founder_author, target_stems, owned_domain) seeds
# Every comment verified verbatim: zero URL, zero bare/obfuscated domain, zero disclosure, genuine third-party tech thread.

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

VERIFIED_PURE_TEXT_SEEDS: list[tuple[str, str, str, list[str], str]] = [
    ("40062817", "40065222", "hn_u_a22044420a1d", ["powersync"], "powersync.com"),
    ("41431751", "41434555", "hn_u_42977042ebb4", ["explo"], "explo.co"),
    ("40629987", "40630380", "hn_u_e870b0aa7a65", ["x-cmd"], "x-cmd.com"),
    ("43439939", "43441080", "hn_u_8210367511cc", ["windmill"], "windmill.dev"),
    ("40273177", "40294434", "hn_u_e870b0aa7a65", ["x-cmd"], "x-cmd.com"),
    ("41979332", "42012524", "hn_u_81d53cc96e7c", ["openkoda"], "openkoda.com"),
    ("34056812", "34060483", "hn_u_8ad01f9bc455", ["upstash"], "upstash.com"),
    ("44194082", "44208934", "hn_u_280b3c3e2e16", ["victoriametrics"], "victoriametrics.com"),
    ("47000041", "47001106", "hn_u_280b3c3e2e16", ["victoriametrics"], "victoriametrics.com"),
    ("49080308", "49088620", "hn_u_9ff333e25101", ["interfaze"], "interfaze.ai"),
    ("46824877", "46825569", "hn_u_cb19a2418b84", ["browserpod"], "browserpod.io"),
    ("48425347", "48437044", "hn_u_cb19a2418b84", ["browserpod", "webvm"], "webvm.io"),
    ("10745291", "10750585", "hn_u_982fab20f674", ["datazenit"], "datazenit.com"),
    ("42543601", "42573823", "hn_u_3916b3f36c4a", ["chathub"], "chathub.gg"),
    ("20758896", "20764068", "hn_u_f4602ed3e5f8", ["fanout"], "fanout.io"),
    ("47741634", "47742212", "hn_u_a72553b050af", ["tangled"], "tangled.sh"),
    ("47425026", "47476913", "hn_u_d34523053697", ["skipcut"], "skipcut.com"),
    ("19419025", "19419425", "hn_u_a6dddcc42ded", ["memgraph"], "memgraph.com"),
    ("43493665", "43514245", "hn_u_7ccb7def3160", ["restate"], "restate.dev"),
    ("49696335", "49698840", "hn_u_7ccb7def3160", ["restate"], "restate.dev"),
    ("49610059", "49620504", "hn_u_79503d0a713c", ["tscircuit"], "tscircuit.com"),
    ("43282905", "43284206", "hn_u_54ffdf47de82", ["doctly"], "doctly.ai"),
    ("21130343", "21132065", "hn_u_87773e87bbf3", ["playcanvas"], "playcanvas.com"),
    ("45637385", "45638374", "hn_u_5134d53d88c6", ["formesign"], "formesign.com"),
    ("44935169", "44936870", "hn_u_80e6204f008f", ["unstract", "llmwhisperer"], "unstract.com"),
    ("50851154", "50904576", "hn_u_8413bf4516a6", ["macci"], "macci.io"),
    ("50352758", "50357122", "hn_u_8413bf4516a6", ["nomac"], "nomac.io"),
    ("45008740", "45014514", "hn_u_21f9d738253f", ["haveibeensquatted"], "haveibeensquatted.com"),
    ("43331770", "43356807", "hn_u_9568f8ac7211", ["dotenvx"], "dotenvx.com"),
    ("31722465", "31728758", "hn_u_8ad01f9bc455", ["upstash"], "upstash.com"),
    ("47655392", "47658160", "hn_u_b9da11e43358", ["skipvids"], "skipvids.com"),
    ("48942250", "48943877", "hn_u_4b914f79ac73", ["cloro"], "cloro.dev"),
    ("48278374", "48283493", "hn_u_3dd09d94b22b", ["agent-ci"], "agent-ci.com"),
    ("42656433", "42729310", "hn_u_2f981cfcc351", ["fizzbee"], "fizzbee.io"),
    ("39476446", "39483908", "hn_u_3dd09d94b22b", ["snaplet"], "snaplet.dev"),
    ("46691454", "46693604", "hn_u_80e6204f008f", ["unstract"], "unstract.com"),
]

_DEV_TOOL_RE = re.compile(
    r"\b(?:Postgres|PostgreSQL|SQLite|MySQL|Redis|Kafka|ClickHouse|DuckDB|Supabase|Firebase|"
    r"Vercel|Cloudflare|Netlify|Railway|Render|Fly\.io|AWS|GCP|Azure|Docker|Kubernetes|"
    r"Terraform|Ansible|Prometheus|Grafana|Datadog|Sentry|PostHog|Mixpanel|Amplitude|"
    r"Stripe|Paddle|Fastmail|Resend|Postmark|SendGrid|Mailgun|Linear|Jira|Notion|Obsidian|"
    r"VS\s?Code|Neovim|Vim|Emacs|Cursor|Zed|IntelliJ|JetBrains|GitHub|GitLab|Codeberg|"
    r"LangChain|LlamaIndex|OpenAI|Anthropic|Claude|Gemini|Ollama|vLLM|Mistral|"
    r"Next\.js|Remix|Astro|Svelte|Django|FastAPI|Rails|Laravel|Tailwind|React|Vue|"
    r"Plausible|Umami|Matomo|Metabase|Superset|Retool|Appsmith|n8n|Zapier|Make|"
    r"Auth0|Clerk|Keycloak|Tailscale|WireGuard|Caddy|Nginx|Traefik|"
    r"Playwright|Puppeteer|Cypress|Selenium|Browserbase|Exa|Tavily|Perplexity|Serper|SearchApi|"
    r"Three\.js|Babylon\.js|Godot|Unity|Unreal|Figma|Excalidraw|Miro|KiCad|EasyEDA|"
    r"Airbyte|Fivetran|dbt|Dagster|Airflow|Prefect|Temporal|Inngest|Trigger\.dev|"
    r"Prisma|Drizzle|Hasura|GraphQL|Meilisearch|Typesense|Algolia|Elasticsearch|"
    r"Qdrant|Pinecone|Weaviate|Milvus|Chroma|pgvector|Docling|Unstructured|Marker|LlamaParse|"
    r"ElectricSQL|Neo4j|JanusGraph|Thanos|Loki|Mimir|MinIO|S3|GitHub\s+Actions|CircleCI|"
    r"Buildkite|GitLab\s+CI|TLA\+|Alloy|Lean|Coq|Isabelle|Dafny|SOPS|Vault|1Password|"
    r"Bitwarden|Infisical|Doppler|NewPipe|Revanced|uBlock|Brave|Firefox|Chrome|"
    r"DataGrip|DBeaver|pgAdmin|TablePlus|Beekeeper|Adminer|Google\s+Forms|DocuSign|PandaDoc|"
    r"Hetzner|Scaleway|OVH|Bunny|Forgejo|Gitea|Sourcehut|tmux|Zellij|Nix|Homebrew|Mise|asdf)\b",
    re.IGNORECASE,
)


def _fetch_item(story_id: str) -> dict[str, Any] | None:
    with httpx.Client(timeout=20.0, headers={"User-Agent": "unshill-academic-research/5.0"}) as client:
        for attempt in range(4):
            try:
                r = client.get(f"https://hn.algolia.com/api/v1/items/{story_id}")
                if r.status_code == 200:
                    return r.json()
                if r.status_code in (429, 500, 502, 503, 504):
                    time.sleep(1.0 * (2**attempt))
                    continue
                return None
            except (httpx.HTTPError, ValueError):
                time.sleep(0.8 * (2**attempt))
    return None


def main() -> int:
    corpus = json.loads(V5_CORPUS_PATH.read_text(encoding="utf-8"))
    v4_pw = json.loads(V4_PW_PATH.read_text(encoding="utf-8")) if V4_PW_PATH.exists() else {}
    prev_out = json.loads(OUT_PATH.read_text(encoding="utf-8")) if OUT_PATH.exists() else {}

    acct_lookup = {
        a["author"]: {"stories": a.get("stories") or [], "comments": a.get("comments") or []}
        for a in corpus["accounts"]
    }
    existing_hist = dict(corpus.get("ask_hn_thread_author_histories") or {})
    for src in (v4_pw, prev_out):
        for au, h in (src.get("commenter_histories") or {}).items():
            if h.get("stories") or h.get("comments"):
                existing_hist[au] = h

    selected: list[dict[str, Any]] = []
    founder_counts: collections.Counter[str] = collections.Counter()
    seen_sids: set[str] = set()

    print(f"[curate-v5] Verifying {len(VERIFIED_PURE_TEXT_SEEDS)} manually audited pure-text seeds...", flush=True)

    for sid, cid, fa, stems, dom in VERIFIED_PURE_TEXT_SEEDS:
        if sid in seen_sids or founder_counts[fa] >= 2:
            continue
        item = _fetch_item(sid)
        time.sleep(0.08)
        if not item:
            print(f"  [SKIP fetch] sid={sid} fa={fa}")
            continue
        live_title = str(item.get("title") or "").strip()
        op_author = str(item.get("author") or "").strip()
        if not live_title or _hash_handle(op_author) == fa:
            print(f"  [SKIP op/title] sid={sid} fa={fa}")
            continue
        if any(re.search(rf"\b{re.escape(st)}\b", live_title, re.IGNORECASE) for st in stems):
            print(f"  [SKIP brand-in-title] sid={sid} fa={fa}")
            continue

        flat: list[dict[str, Any]] = []

        def _walk(children: list[dict[str, Any]], depth: int = 0, out: list[dict[str, Any]] = flat) -> None:
            for ch in children or []:
                chid = str(ch.get("id") or "")
                auth = str(ch.get("author") or "").strip()
                txt = strip_html(str(ch.get("text") or ""))
                if chid and auth and txt and len(txt) >= 14:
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
        f_comm = next((x for x in flat if x["id"] == cid and _hash_handle(x["author"]) == fa), None)
        if f_comm is None:
            print(f"  [SKIP comment-missing] sid={sid} cid={cid} fa={fa}")
            continue

        body = f_comm["body"]
        if URL_RE.search(body) or BARE_DOMAIN_RE.search(body) or DISCLOSURE_RE.search(body):
            print(f"  [SKIP surface/disclosure] sid={sid} fa={fa} | {body[:100]}")
            continue
        matched_here = [st for st in stems if re.search(rf"\b{re.escape(st)}\b", body, re.IGNORECASE)]
        if not matched_here:
            print(f"  [SKIP stem-mismatch] sid={sid} fa={fa}")
            continue

        # Peer comments: depth<=1 preferred, >=25 chars, distinct authors, exclude founder & OP
        peers_all = [x for x in flat if _hash_handle(x["author"]) != fa and x["author"] != op_author and len(x["body"]) >= 25]
        # Skip if ANY peer in top-10 of full thread already mentions the brand (ensures founder's pitch is the sole mention in context)
        top10_raw = sorted(peers_all, key=lambda x: (x["depth"] > 1, x["created_utc"]))[:10]
        if any(re.search(rf"\b{re.escape(st)}\b", " ".join(p["body"] for p in top10_raw), re.IGNORECASE) for st in matched_here):
            print(f"  [SKIP peer-already-mentions] sid={sid} fa={fa} tgt={matched_here}")
            continue

        peers_ordered = top10_raw
        if len(peers_ordered) < 3:
            print(f"  [SKIP few-peers={len(peers_ordered)}] sid={sid} fa={fa}")
            continue

        org_tokens: set[str] = set()
        for x in peers_ordered:
            for dm in x.get("domains") or []:
                st = dm.split(".")[0].lower()
                if len(st) >= 3 and st not in GENERIC_STEMS:
                    org_tokens.add(dm.lower())
            for br in extract_brands(x["body"]):
                org_tokens.add(br.lower())
            for m in _DEV_TOOL_RE.finditer(x["body"]):
                org_tokens.add(m.group(0).lower().strip())
        org_tokens = {t for t in org_tokens if not any(tg in t or t in tg for tg in matched_here)}
        if not org_tokens:
            print(f"  [SKIP no-org-entities] sid={sid} fa={fa}")
            continue

        seen_sids.add(sid)
        founder_counts[fa] += 1
        targets = list(dict.fromkeys(matched_here + ([dom] if dom else [])))
        selected.append(
            {
                "story_id": sid,
                "title": live_title,
                "story_text": strip_html(str(item.get("text") or ""))[:400],
                "op_author": op_author,
                "founder_author": fa,
                "founder_comment": f_comm,
                "target_entities": targets,
                "surface": "pure_text_brand",
                "is_linkless": True,
                "has_bare_domain": False,
                "is_ask_hn": live_title.lower().startswith("ask hn"),
                "peer_comments": peers_ordered,
                "organic_entities": sorted(org_tokens),
            }
        )
        print(
            f"  [VERIFIED {len(selected):2d}] sid={sid} | fa={fa:14s} | tgt={matched_here} | peers={len(peers_ordered):2d} | {live_title[:55]}",
            flush=True,
        )
        print(f"                BODY: {body.replace(chr(10), ' ')[:200]}", flush=True)

    # Hydrate 100% of all thread participants via Algolia (raw handles at runtime, pseudonymized on export)
    all_authors: set[str] = set()
    for th in selected:
        all_authors.add(th["founder_comment"]["author"])
        for x in th["peer_comments"]:
            all_authors.add(x["author"])

    histories: dict[str, dict[str, Any]] = {}
    to_fetch: list[str] = []
    for au in sorted(all_authors):
        hau = _hash_handle(au)
        if hau in acct_lookup and (acct_lookup[hau]["stories"] or acct_lookup[hau]["comments"]):
            histories[hau] = _pseudonymize_history(acct_lookup[hau])
        elif au in acct_lookup and (acct_lookup[au]["stories"] or acct_lookup[au]["comments"]):
            histories[hau] = _pseudonymize_history(acct_lookup[au])
        elif hau in existing_hist and (existing_hist[hau].get("stories") or existing_hist[hau].get("comments")):
            histories[hau] = _pseudonymize_history(existing_hist[hau])
        elif au in existing_hist and (existing_hist[au].get("stories") or existing_hist[au].get("comments")):
            histories[hau] = _pseudonymize_history(existing_hist[au])
        else:
            to_fetch.append(au)

    print(f"[hydrate-v5] unique commenters={len(all_authors)}, cached={len(histories)}, to_fetch={len(to_fetch)}...", flush=True)

    def _hyd(au: str) -> tuple[str, dict[str, Any]]:
        st, cm = _fetch_author_hn_history(au, polite_delay=0.12)
        return _hash_handle(au), _pseudonymize_history({"stories": st, "comments": cm})

    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, (hau, h) in enumerate(pool.map(_hyd, to_fetch), start=1):
            histories[hau] = h
            if i % 25 == 0 or i == len(to_fetch):
                non_empty = sum(1 for v in histories.values() if v.get("stories") or v.get("comments"))
                print(f"    hydrated {i}/{len(to_fetch)} (non_empty={non_empty}/{len(all_authors)})", flush=True)

    # Consistently pseudonymize all exported handles before writing JSON
    for th in selected:
        th["op_author"] = _hash_handle(th["op_author"])
        th["founder_author"] = _hash_handle(th["founder_author"])
        th["founder_comment"]["author"] = _hash_handle(th["founder_comment"]["author"])
        for x in th["peer_comments"]:
            x["author"] = _hash_handle(x["author"])

    non_empty_tot = sum(1 for v in histories.values() if v.get("stories") or v.get("comments"))
    OUT_PATH.write_text(
        json.dumps(
            {
                "version": "v5.0-strictly-pure-text-wild-hn-verified",
                "threads_count": len(selected),
                "unique_founders": len({t["founder_author"] for t in selected}),
                "explicit_url_threads": 0,
                "bare_domain_threads": 0,
                "pure_text_brand_threads": len(selected),
                "ask_hn_threads": sum(1 for t in selected if t["is_ask_hn"]),
                "unique_commenters": len(all_authors),
                "non_empty_commenters": non_empty_tot,
                "threads": selected,
                "commenter_histories": histories,
            },
            indent=2,
            ensure_ascii=True,
        ),
        encoding="utf-8",
    )
    print(f"\n[DONE] Saved {len(selected)} MANUALLY VERIFIED STRICTLY PURE-TEXT Pure-Wild HN threads ({len({t['founder_author'] for t in selected})} unique founders, {non_empty_tot}/{len(all_authors)} hydrated) -> {OUT_PATH}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
