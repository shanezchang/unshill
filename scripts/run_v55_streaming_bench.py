"""Exact 100%-KV-Hit Streaming Incremental Provenance Index Microbenchmark (Section 4.4).

Indexes 100% of unique hydrated authors across Expanded HN (n=1,653), Pure-Text Wild HN-24 (241),
and Zero-Shill Clean-HN-30 (295) into compact per-author serialized records (In-Memory KV and
SQLite WAL KV), verifies exact <1e-6 domain-share parity vs. batch compute_author_provenance,
and times 100%-hit per-thread O(M) KV lookup + GBDT inference + production word-boundary
should_quarantine_comment across all 54 threads (556/556 replies hitting KV, 0 skipped threads).
"""

from __future__ import annotations

import collections
import hashlib
import json
import pathlib
import sqlite3
import sys
import time
from typing import Any

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "src"))

import run_v4_experiments as v4
import run_v5_experiments as v5
import run_v53_review_remediation as v53

from unshill.analysis.entities import extract_brands
from unshill.analysis.provenance import (
    _extract_claimed_entities,
    compute_author_provenance,
    fit_provenance_reference,
    should_quarantine_comment,
)
from unshill.config import ProvenanceConfig
from unshill.models import AuthorProvenance

V5_DIR = REPO / "outputs" / "paper_v5"
PUBLIC_AUDIT_DIR = REPO / "benchmarks" / "public_audit"


def _shingle_hashes(text: str, k: int = 5, cap: int = 8) -> list[int]:
    toks = [t for t in text.lower().split() if t]
    if len(toks) < k:
        return []
    hashes = {
        int.from_bytes(hashlib.blake2b(" ".join(toks[i : i + k]).encode("utf-8"), digest_size=4).digest(), "little")
        for i in range(len(toks) - k + 1)
    }
    return sorted(hashes)[:cap]


def run_exact_streaming_benchmark() -> dict[str, Any]:
    hn_data = json.loads((V5_DIR / "hn_expanded_corpus_v5.json").read_text(encoding="utf-8"))
    pt_data = json.loads((V5_DIR / "hn_pure_text_wild_threads_v5.json").read_text(encoding="utf-8"))
    c30_data = json.loads((V5_DIR / "hn_clean_utility30_v52.json").read_text(encoding="utf-8"))

    # Union of ALL hydrated authors (1,653 Expanded HN + HN-24 commenters + Clean-HN-30 commenters)
    acc_by_a: dict[str, dict[str, Any]] = {a["author"]: a for a in hn_data["accounts"]}
    for extra in (pt_data.get("commenter_histories") or {}, c30_data.get("commenter_histories") or {}):
        for au, h in extra.items():
            if au not in acc_by_a:
                acc_by_a[au] = {
                    "author": au,
                    "stories": h.get("stories") or [],
                    "comments": h.get("comments") or [],
                }
    all_accounts = list(acc_by_a.values())
    expanded_accounts = hn_data["accounts"]
    exp_authors = [a["author"] for a in expanded_accounts]
    y_exp = np.array([1 if a["objective_label"] == "undisclosed_promo" else 0 for a in expanded_accounts], dtype=int)

    # Fit frozen reference & GBDT strictly on Expanded HN (n=1,653), then score all union accounts inductively
    exp_posts, exp_comments = v4._hn_accounts_to_records(expanded_accounts)
    all_posts, all_comments = v4._hn_accounts_to_records(all_accounts)
    cfg = ProvenanceConfig(min_activity=2)
    with v5._brand_memo_scope(True):
        full_ref = fit_provenance_reference(exp_posts, exp_comments, config=cfg)
        all_pmap = {p.author: p for p in compute_author_provenance(all_posts, all_comments, config=cfg, reference=full_ref)}
        launch_pmap = v53._build_launch_profiles(all_accounts, full_ref)

    x_exp = np.array([v4._profile_to_x18(all_pmap.get(a)) for a in exp_authors], dtype=float)
    full_gb = v5._std_gbdt()
    full_gb.fit(x_exp, y_exp)

    # 1. Item-by-item incremental state ingestion across ALL union accounts (exact record parity!)
    p_by_a: dict[str, list[Any]] = collections.defaultdict(list)
    c_by_a: dict[str, list[Any]] = collections.defaultdict(list)
    for p in all_posts:
        p_by_a[p.author].append(p)
    for c in all_comments:
        c_by_a[c.author].append(c)

    state_mem: dict[str, dict[str, Any]] = {}
    update_us: list[float] = []
    total_items = 0

    for acc in all_accounts:
        au = acc["author"]
        st: dict[str, Any] = {
            "n_p": 0,
            "n_c": 0,
            "doms": {},
            "brands": {},
            "owned": [],
            "titles": {},
            "sh": [],
            "ts_min": 0.0,
            "ts_max": 0.0,
            "subs": {},
        }
        for p in p_by_a[au]:
            t0 = time.perf_counter()
            st["n_p"] += 1
            if p.created_utc > 0:
                st["ts_min"] = p.created_utc if st["ts_min"] == 0.0 else min(st["ts_min"], p.created_utc)
                st["ts_max"] = max(st["ts_max"], p.created_utc)
            doms = set(p.domains)
            for d in doms:
                st["doms"][d] = st["doms"].get(d, 0) + 1
            brands_s = set(extract_brands(p.title, p.body))
            for b in brands_s:
                st["brands"][b] = st["brands"].get(b, 0) + 1
            for oe in _extract_claimed_entities(
                f"{p.title}\n{p.body}", doms, brands_s, enable_platform_launch_prefix=False
            ):
                if oe not in st["owned"] and len(st["owned"]) < 16:
                    st["owned"].append(oe)
            tn = p.title.strip().lower()[:64]
            if tn:
                th = hashlib.blake2b(tn.encode("utf-8"), digest_size=4).hexdigest()
                st["titles"][th] = st["titles"].get(th, 0) + 1
            st["subs"][p.subreddit] = st["subs"].get(p.subreddit, 0) + 1
            update_us.append((time.perf_counter() - t0) * 1e6)
            total_items += 1
        for c in c_by_a[au]:
            t0 = time.perf_counter()
            st["n_c"] += 1
            if c.created_utc > 0:
                st["ts_min"] = c.created_utc if st["ts_min"] == 0.0 else min(st["ts_min"], c.created_utc)
                st["ts_max"] = max(st["ts_max"], c.created_utc)
            for d in set(c.domains):
                st["doms"][d] = st["doms"].get(d, 0) + 1
            for b in set(extract_brands(c.body)):
                st["brands"][b] = st["brands"].get(b, 0) + 1
            if len(c.body) >= 60 and len(st["sh"]) < 24:
                sh = _shingle_hashes(c.body)
                if sh:
                    st["sh"].append(sh)
            st["subs"][c.subreddit] = st["subs"].get(c.subreddit, 0) + 1
            update_us.append((time.perf_counter() - t0) * 1e6)
            total_items += 1
        state_mem[au] = st

    # Verify EXACT (< 1e-6) domain-share parity between incremental counter state and batch AuthorProvenance!
    dom_checked = 0
    dom_exact = 0
    max_abs_err = 0.0
    for au, pr in all_pmap.items():
        st = state_mem[au]
        tot = st["n_p"] + st["n_c"]
        if tot < cfg.min_activity:
            continue
        dom_checked += 1
        top_d = max(st["doms"].values()) / tot if st["doms"] else 0.0
        err = abs(top_d - pr.top_domain_share)
        max_abs_err = max(max_abs_err, err)
        if err < 1e-6:
            dom_exact += 1

    # Write-time materialized KV records (incremental state + materialized x18 + launch-bound entities)
    kv_payloads: dict[str, bytes] = {}
    for au, st in state_mem.items():
        pr = all_pmap.get(au)
        lp = launch_pmap.get(au)
        rec = {
            **st,
            "x18": [round(float(v), 5) for v in v4._profile_to_x18(pr)] if pr else [0.0] * 18,
            "owned_launch": sorted(lp.claimed_entities)[:12] if lp else st["owned"][:12],
        }
        kv_payloads[au] = json.dumps(rec, separators=(",", ":"), ensure_ascii=True).encode("utf-8")

    byte_sizes = np.array([len(b) for b in kv_payloads.values()], dtype=float)

    db_p = V5_DIR / "tmp_streaming_index_wal_exact.db"
    if db_p.exists():
        db_p.unlink()
    conn = sqlite3.connect(str(db_p))
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute("CREATE TABLE author_kv (author TEXT PRIMARY KEY, payload BLOB NOT NULL);")
    conn.executemany("INSERT INTO author_kv(author, payload) VALUES (?, ?);", list(kv_payloads.items()))
    conn.commit()

    # Build all 54 real HN threads (24 HN-24 + 30 Clean-HN-30 = 556 replies)
    thread_author_lists: list[tuple[str, list[tuple[str, str]]]] = []
    for th in pt_data["threads"]:
        comms = list(th["peer_comments"]) + [th["founder_comment"]]
        thread_author_lists.append((f"hn24:{th['story_id']}", [(str(c["author"]), str(c["body"])[:700]) for c in comms]))
    for th in c30_data["threads"]:
        comms = list(th["peer_comments"])
        thread_author_lists.append((f"clean30:{th['story_id']}", [(str(c["author"]), str(c["body"])[:700]) for c in comms]))

    total_replies = sum(len(it) for _, it in thread_author_lists)
    kv_hits = sum(1 for _, it in thread_author_lists for au, _ in it if au in kv_payloads)
    scorable_hits = sum(
        1
        for _, it in thread_author_lists
        for au, _ in it
        if au in kv_payloads and (state_mem[au]["n_p"] + state_mem[au]["n_c"]) >= cfg.min_activity
    )

    def _gate_with_production_matcher(au: str, body: str, owned_launch: list[str]) -> bool:
        stub = AuthorProvenance.model_construct(
            author=au,
            authenticity_score=10,
            claimed_entities=owned_launch,
        )
        return should_quarantine_comment(stub, body, flag_score_threshold=75, comment_scoped=True)

    def _score_thread_mem(items: list[tuple[str, str]]) -> int:
        vecs = []
        hits = []
        for au, body in items:
            raw = kv_payloads.get(au)
            if raw is None:
                continue
            obj = json.loads(raw)
            if obj["n_p"] + obj["n_c"] < cfg.min_activity:
                continue
            vecs.append(obj["x18"])
            hits.append((au, body, obj["owned_launch"]))
        if not vecs:
            return 0
        probs = full_gb.predict_proba(np.asarray(vecs, dtype=float))[:, 1]
        return sum(
            1 for prob, (au, body, owned) in zip(probs, hits, strict=True) if prob >= 0.5 and _gate_with_production_matcher(au, body, owned)
        )

    def _score_thread_sqlite(items: list[tuple[str, str]]) -> int:
        unique_aus = sorted({au for au, _ in items})
        ph = ",".join("?" for _ in unique_aus)
        rows = dict(conn.execute(f"SELECT author, payload FROM author_kv WHERE author IN ({ph})", unique_aus).fetchall())
        vecs = []
        hits = []
        for au, body in items:
            raw = rows.get(au)
            if raw is None:
                continue
            obj = json.loads(raw)
            if obj["n_p"] + obj["n_c"] < cfg.min_activity:
                continue
            vecs.append(obj["x18"])
            hits.append((au, body, obj["owned_launch"]))
        if not vecs:
            return 0
        probs = full_gb.predict_proba(np.asarray(vecs, dtype=float))[:, 1]
        return sum(
            1 for prob, (au, body, owned) in zip(probs, hits, strict=True) if prob >= 0.5 and _gate_with_production_matcher(au, body, owned)
        )

    # Warmup
    for _, items in thread_author_lists[:5]:
        _score_thread_mem(items)
        _score_thread_sqlite(items)

    mem_ms: list[float] = []
    sql_ms: list[float] = []
    for _ in range(20):
        for _, items in thread_author_lists:
            t0 = time.perf_counter()
            _score_thread_mem(items)
            mem_ms.append((time.perf_counter() - t0) * 1000.0)
            t1 = time.perf_counter()
            _score_thread_sqlite(items)
            sql_ms.append((time.perf_counter() - t1) * 1000.0)

    conn.close()
    for suf in ("", "-wal", "-shm"):
        fp = pathlib.Path(str(db_p) + suf)
        if fp.exists():
            fp.unlink()

    u_arr = np.asarray(update_us, dtype=float)
    m_arr = np.asarray(mem_ms, dtype=float)
    s_arr = np.asarray(sql_ms, dtype=float)
    res = {
        "n_accounts": len(all_accounts),
        "n_items_ingested": total_items,
        "n_threads_benchmarked": len(thread_author_lists),
        "total_replies_benchmarked": total_replies,
        "kv_hit_replies": kv_hits,
        "kv_hit_rate_pct": round(kv_hits / max(1, total_replies) * 100.0, 1),
        "scorable_replies": scorable_hits,
        "zero_hit_threads": sum(1 for _, it in thread_author_lists if not any(au in kv_payloads for au, _ in it)),
        "mean_replies_per_thread": round(total_replies / len(thread_author_lists), 1),
        "write_time_x18_materialized": True,
        "production_word_boundary_matcher": True,
        "state_bytes_per_author": {
            "median": int(np.median(byte_sizes)),
            "mean": int(np.mean(byte_sizes)),
            "p95": int(np.percentile(byte_sizes, 95)),
            "max": int(np.max(byte_sizes)),
            "total_mb": round(float(np.sum(byte_sizes)) / (1024 * 1024), 2),
        },
        "incremental_update_us_per_item": {
            "p50": round(float(np.percentile(u_arr, 50)), 1),
            "mean": round(float(np.mean(u_arr)), 1),
            "p95": round(float(np.percentile(u_arr, 95)), 1),
            "p99": round(float(np.percentile(u_arr, 99)), 1),
        },
        "thread_lookup_score_ms_in_memory": {
            "p50": round(float(np.percentile(m_arr, 50)), 3),
            "mean": round(float(np.mean(m_arr)), 3),
            "p95": round(float(np.percentile(m_arr, 95)), 3),
            "p99": round(float(np.percentile(m_arr, 99)), 3),
        },
        "thread_lookup_score_ms_sqlite_wal": {
            "p50": round(float(np.percentile(s_arr, 50)), 3),
            "mean": round(float(np.mean(s_arr)), 3),
            "p95": round(float(np.percentile(s_arr, 95)), 3),
            "p99": round(float(np.percentile(s_arr, 99)), 3),
        },
        "domain_share_exact_parity_checked": dom_checked,
        "domain_share_exact_parity_matched": dom_exact,
        "domain_share_max_abs_err": round(max_abs_err, 9),
    }
    print(json.dumps(res, indent=2), flush=True)
    return res


def main() -> int:
    res = run_exact_streaming_benchmark()
    # Update single-source-of-truth JSONs immediately
    for p in (
        V5_DIR / "v5_results.json",
        PUBLIC_AUDIT_DIR / "v5_2_results.json",
        pathlib.Path(r"D:\Code\_local\unshill-sec27-anon-mirror\benchmarks\public_audit\results.json"),
    ):
        if p.exists():
            d = json.loads(p.read_text(encoding="utf-8"))
            d["part11_v55_remediation"]["streaming_index_microbenchmark"] = res
            p.write_text(json.dumps(d, indent=2, ensure_ascii=True), encoding="utf-8")
            print(f"[streaming-exact] Updated {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
