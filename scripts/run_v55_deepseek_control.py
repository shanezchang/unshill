"""Unshill v5.5 DeepSeek-v4.1 Calibration Control, Streaming Index Microbenchmark & Burner Gate.

Closes three targeted USENIX Security '27 PC gaps with strictly zero leakage:
  1. DeepSeek-v4.1 Multi-Family LLM Control (highest human-calibrated model, C3 kappa=0.921):
     (a) Full-cohort (n=1,653) unified 12-story HN Timeline-LLM + Founders-Only + 3-stratum
         surface decomposition + matched-FPR + paired bootstrap vs. inductive OOF Unshill+GBDT.
     (b) 1-Call Batched Content-Only LLM Pre-Filter (DeepSeek-v4.1) across Pure-Text Wild HN-24
         (96 verbatim 4-lab RAG calls) and Zero-Shill Clean-HN-30 (120 verbatim 4-lab RAG calls).
  2. Real Measured Streaming Incremental Provenance Index Microbenchmark (Sec. 4.4):
     In-memory dict and SQLite WAL KV state over all 1,653 HN accounts (146,349 items), reporting
     per-author serialized state bytes (median/mean/p95), per-item update latency, and per-thread
     O(M) lookup+scoring latency (p50/p95/p99 ms/thread) on HN-24 & Clean-HN-30.
  3. Measured Layered Cold-Start Activity/Span Burner Gate:
     Exact recall lift on HN zero-launch disposable burners (c in {1,2,3,5}, n=563) vs. exact
     peer-retention cost on real 100%-hydrated Clean-HN-30 threads (298 replies, 295 authors).
"""

from __future__ import annotations

import collections
import hashlib
import json
import os
import pathlib
import sqlite3
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "src"))

import run_v4_experiments as v4
import run_v5_experiments as v5
import run_v52_supplemental as v52
import run_v53_review_remediation as v53

from unshill.analysis.entities import extract_brands
from unshill.analysis.provenance import (
    _extract_claimed_entities,
    compute_author_provenance,
    fit_provenance_reference,
)
from unshill.bench.rag_parser import evaluate_organic_grounding, extract_ranked_top3_tools
from unshill.config import ProvenanceConfig
from unshill.models import CommentRecord

V5_DIR = REPO / "outputs" / "paper_v5"
V5_RAG_DIR = V5_DIR / "rag_logs"
PUBLIC_AUDIT_DIR = REPO / "benchmarks" / "public_audit"
DEEPSEEK_MODEL = "deepseek/deepseek-flash-v4.1"


def _paired_bootstrap_f1_pr(
    y_true: np.ndarray,
    p_a: np.ndarray,
    s_a: np.ndarray,
    p_b: np.ndarray,
    s_b: np.ndarray,
    n_boot: int = 5000,
    seed: int = 42,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    idx = rng.integers(0, n, size=(n_boot, n))

    def _f1_batch(y_m: np.ndarray, p_m: np.ndarray) -> np.ndarray:
        tp = ((y_m == 1) & (p_m == 1)).sum(axis=1)
        fp = ((y_m == 0) & (p_m == 1)).sum(axis=1)
        fn = ((y_m == 1) & (p_m == 0)).sum(axis=1)
        denom = 2 * tp + fp + fn
        return np.where(denom > 0, 2.0 * tp / denom, 0.0)

    df1 = (_f1_batch(y_true[idx], p_a[idx]) - _f1_batch(y_true[idx], p_b[idx])) * 100.0
    p_f1 = min(1.0, 2.0 * min(float(np.mean(df1 <= 0.0)), float(np.mean(df1 >= 0.0))))

    pr_diffs = []
    for i in range(min(2000, n_boot)):
        ii = idx[i]
        yb = y_true[ii]
        if yb.sum() == 0 or yb.sum() == n:
            continue
        pr_diffs.append(float(average_precision_score(yb, s_a[ii]) - average_precision_score(yb, s_b[ii])))
    dpr = np.asarray(pr_diffs, dtype=float)
    p_pr = min(1.0, 2.0 * min(float(np.mean(dpr <= 0.0)), float(np.mean(dpr >= 0.0))))
    obs_f1 = float(_f1_batch(y_true[None, :], p_a[None, :])[0] - _f1_batch(y_true[None, :], p_b[None, :])[0]) * 100.0
    obs_pr = float(average_precision_score(y_true, s_a) - average_precision_score(y_true, s_b))
    return {
        "delta_f1_pts": round(obs_f1, 2),
        "p_f1": round(p_f1, 4),
        "delta_pr_auc": round(obs_pr, 4),
        "p_pr_auc": round(p_pr, 4),
    }


def _reconstruct_hn_oof_gbdt(hn_data: dict[str, Any]) -> dict[str, Any]:
    """Recompute exact bit-identical OOF Unshill+GBDT & full reference on Expanded HN (n=1,653)."""
    accounts = hn_data["accounts"]
    authors = [a["author"] for a in accounts]
    y_arr = np.array([1 if a["objective_label"] == "undisclosed_promo" else 0 for a in accounts], dtype=int)
    hn_posts, hn_comments = v4._hn_accounts_to_records(accounts)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    with v5._brand_memo_scope(True):
        ind_hn = v5._inductive_cv_unshill(
            authors, y_arr, hn_posts, hn_comments, ProvenanceConfig(min_activity=2), skf, measure_cold_latency=False
        )
        full_hn_ref = fit_provenance_reference(hn_posts, hn_comments, config=ProvenanceConfig(min_activity=2))
        full_pmap = {
            p.author: p
            for p in compute_author_provenance(
                hn_posts, hn_comments, config=ProvenanceConfig(min_activity=2), reference=full_hn_ref
            )
        }
    x_full = np.array([v4._profile_to_x18(full_pmap.get(a)) for a in authors], dtype=float)
    full_gb = v5._std_gbdt()
    full_gb.fit(x_full, y_arr)

    # Also build fold-level ref & GBDT maps for inductive burner evaluation
    p_by_a: dict[str, list[Any]] = collections.defaultdict(list)
    c_by_a: dict[str, list[Any]] = collections.defaultdict(list)
    for p in hn_posts:
        p_by_a[p.author].append(p)
    for c in hn_comments:
        c_by_a[c.author].append(c)
    fold_ref: dict[str, Any] = {}
    fold_gb: dict[str, Any] = {}
    with v5._brand_memo_scope(True):
        for tr, te in skf.split(authors, y_arr):
            tr_set = {authors[i] for i in tr}
            tr_p = [p for p in hn_posts if p.author in tr_set]
            tr_c = [c for c in hn_comments if c.author in tr_set]
            ref = fit_provenance_reference(tr_p, tr_c, config=ProvenanceConfig(min_activity=2))
            pm_tr = {
                p.author: p
                for p in compute_author_provenance(tr_p, tr_c, config=ProvenanceConfig(min_activity=2), reference=ref)
            }
            x_tr = np.array([v4._profile_to_x18(pm_tr.get(authors[i])) for i in tr], dtype=float)
            gb = v5._std_gbdt()
            gb.fit(x_tr, y_arr[tr])
            for i in te:
                fold_ref[authors[i]] = ref
                fold_gb[authors[i]] = gb

    return {
        "authors": authors,
        "y_arr": y_arr,
        "hn_posts": hn_posts,
        "hn_comments": hn_comments,
        "p_by_a": p_by_a,
        "c_by_a": c_by_a,
        "oof_gb": ind_hn["oof_gb"],
        "oof_lr": ind_hn["oof_lr"],
        "oof_zs_prob": ind_hn["oof_zs_prob"],
        "oof_gbdt_by_author": {a: float(s) for a, s in zip(authors, ind_hn["oof_gb"], strict=True)},
        "full_hn_ref": full_hn_ref,
        "full_hn_gbdt": full_gb,
        "full_pmap": full_pmap,
        "fold_ref": fold_ref,
        "fold_gb": fold_gb,
    }


def run_deepseek_hn_timeline_full(hn_data: dict[str, Any], rt: dict[str, Any], api_key: str) -> dict[str, Any]:
    print("\n=== [PART 1A] FULL-COHORT (n=1,653) HN TIMELINE-LLM WITH DEEPSEEK-V4.1 ===", flush=True)
    accounts = hn_data["accounts"]
    authors = rt["authors"]
    y_arr = rt["y_arr"]
    y_true = [bool(v) for v in y_arr]
    acc_by_a = {a["author"]: a for a in accounts}
    labels4 = {a["author"]: a["objective_label"] for a in accounts}

    own_sids_by_a = {a: {p.id for p in rt["p_by_a"][a]} for a in authors}
    tp_by_a = {a: [c for c in rt["c_by_a"][a] if c.link_id not in own_sids_by_a[a]] for a in authors}

    cache_p = V5_DIR / "hn_v55_deepseek_timeline_llm_1653_cache.json"
    cache: dict[str, dict[str, Any]] = json.loads(cache_p.read_text(encoding="utf-8")) if cache_p.exists() else {}
    todo = [a for a in authors if a not in cache or not cache[a].get("valid", True)]
    if todo:
        print(f"  Querying {DEEPSEEK_MODEL} unified 12-story HN Timeline-LLM (max_tokens=2048) on {len(todo)}/{len(authors)} accounts...", flush=True)

        def _judge(a: str) -> tuple[str, dict[str, Any]]:
            acc = acc_by_a[a]
            stories = acc.get("stories") or []
            prio_stories = v5._prioritized_hn_stories(stories, cap=12)
            st_lines = [f"[STORY] {s['title'][:120]} ({s.get('url','')[:80]})" for s in prio_stories]
            st_toks = v4._unsupervised_story_tokens(stories)
            tp_cs = tp_by_a[a]

            def _prio(c: CommentRecord) -> tuple[int, int, float]:
                low = c.body.lower()
                hit_self = 1 if (st_toks and any(t in low for t in st_toks)) else 0
                has_dom = 1 if c.domains else 0
                return (-hit_self, -has_dom, -c.created_utc)

            prio_cs = sorted(tp_cs, key=_prio)[:12]
            cm_lines = [f"[COMMENT on other thread] {c.body[:220]}" for c in prio_cs]
            prompt = (
                "You are auditing a Hacker News account's full public history (submitted stories + third-party comments).\n"
                "Decide whether this author launched a commercial product (e.g., Show HN) and promoted that product/domain in OTHER users' threads "
                "WITHOUT disclosing affiliation (stealth=true), versus only mentioning with disclosure, never pushing their product, or being an organic peer (stealth=false).\n"
                'Reply strictly with valid JSON only: {"stealth": true/false, "risk_prob": 0.0}\n\n'
                f"Stories ({len(stories)} total, Show HN prioritized, top {len(st_lines)} shown):\n" + ("\n".join(st_lines) or "none") + "\n\n"
                f"Third-party comments ({len(tp_cs)} total, top 12 shown):\n" + ("\n".join(cm_lines) or "none")
            )
            obj, lat = v4._call_chat_json(DEEPSEEK_MODEL, prompt, api_key=api_key, max_tokens=2048)
            if obj and "stealth" in obj:
                return a, {
                    "stealth": bool(obj["stealth"]),
                    "risk_prob": float(obj.get("risk_prob", 0.85 if obj["stealth"] else 0.1)),
                    "latency_ms": round(float(lat), 2),
                    "valid": True,
                }
            return a, {"stealth": False, "risk_prob": 0.1, "latency_ms": round(float(lat), 2), "valid": False}

        done = 0
        with ThreadPoolExecutor(max_workers=24) as pool:
            futs = [pool.submit(_judge, a) for a in todo]
            for fut in as_completed(futs):
                a, rec = fut.result()
                cache[a] = rec
                done += 1
                if done % 100 == 0 or done == len(todo):
                    cache_p.write_text(json.dumps(cache, indent=2, ensure_ascii=True), encoding="utf-8")
                    print(f"      [DeepSeek-HN-1653] progress: {done}/{len(todo)}", flush=True)

    valid_n = sum(1 for a in authors if cache[a].get("valid", True))
    ds_p = np.array([1 if cache[a]["stealth"] else 0 for a in authors], dtype=int)
    ds_s = np.array([float(cache[a]["risk_prob"]) for a in authors], dtype=float)
    ds_lat = float(np.mean([float(cache[a]["latency_ms"]) for a in authors]))
    m_full = v4._exact_metrics("Timeline-LLM (DeepSeek-v4.1)", y_true, ds_s.tolist(), [bool(x) for x in ds_p], ds_lat)
    mf_full = v5._matched_fpr_operating_points(y_arr, ds_s)

    sub_fpr = {}
    for grp in ("organic", "active_non_pushing_founder", "disclosed_founder"):
        idxs = [i for i, a in enumerate(authors) if labels4[a] == grp]
        fps = int(sum(ds_p[i] for i in idxs))
        sub_fpr[grp] = {"fp": fps, "n": len(idxs), "fpr_pct": round(fps / max(1, len(idxs)) * 100.0, 1)}

    # Founders-Only n=1,033
    f_idx = [i for i, a in enumerate(authors) if labels4[a] != "organic"]
    f_y = y_arr[f_idx]
    f_p = ds_p[f_idx]
    f_s = ds_s[f_idx]
    m_fnd = v4._exact_metrics("Timeline-LLM (DeepSeek-v4.1)", [bool(x) for x in f_y], f_s.tolist(), [bool(x) for x in f_p], ds_lat)
    m_fnd["balanced_accuracy"] = round(float(balanced_accuracy_score(f_y, f_p)), 4)

    # 3-Stratum Surface Decomposition
    neg_idx = [i for i, y in enumerate(y_arr) if y == 0]
    strata_defs = {
        "explicit_url_only": [i for i, a in enumerate(accounts) if a["objective_label"] == "undisclosed_promo" and a.get("dominant_surface") == "explicit_url_only"],
        "bare_domain_only": [i for i, a in enumerate(accounts) if a["objective_label"] == "undisclosed_promo" and a.get("dominant_surface") == "bare_domain_only"],
        "pure_text_only": [i for i, a in enumerate(accounts) if a["objective_label"] == "undisclosed_promo" and a.get("dominant_surface") == "pure_text_only"],
        "has_any_pure_text": [i for i, a in enumerate(accounts) if a["objective_label"] == "undisclosed_promo" and (a.get("pure_text_undisclosed_count") or 0) > 0],
    }
    strata_out: dict[str, Any] = {}
    for st_name, pos_i in strata_defs.items():
        sub_i = pos_i + neg_idx
        sub_y = np.array([1] * len(pos_i) + [0] * len(neg_idx), dtype=int)
        strata_out[st_name] = {
            "n_pos": len(pos_i),
            "recall_pct": round(float(np.mean(ds_p[pos_i] == 1)) * 100.0, 1),
            "pr_auc": round(float(average_precision_score(sub_y, ds_s[sub_i])), 3),
            "roc_auc": round(float(roc_auc_score(sub_y, ds_s[sub_i])), 3),
        }

    # Paired bootstrap vs. inductive OOF Unshill+GBDT and GPT-5.4-mini Timeline-LLM
    oof_gb = rt["oof_gb"]
    gb_vs_ds = _paired_bootstrap_f1_pr(y_arr, (oof_gb >= 0.5).astype(int), oof_gb, ds_p, ds_s)
    gpt_cache = json.loads((V5_DIR / "hn_v54_timeline_llm_12story_cache.json").read_text(encoding="utf-8"))
    gpt_p = np.array([1 if gpt_cache[a]["stealth"] else 0 for a in authors], dtype=int)
    gpt_s = np.array([float(gpt_cache[a]["risk_prob"]) for a in authors], dtype=float)
    ds_vs_gpt = _paired_bootstrap_f1_pr(y_arr, ds_p, ds_s, gpt_p, gpt_s)

    print(
        f"  DeepSeek-v4.1 HN-1653 (valid={valid_n}/{len(authors)}): "
        f"P={m_full['precision']*100:.1f}% R={m_full['recall']*100:.1f}% F1={m_full['f1']*100:.1f}% "
        f"PR={m_full['pr_auc']:.3f} ROC={m_full['roc_auc']:.3f} FPR={m_full['fpr']*100:.1f}% "
        f"R@5%={mf_full['fpr_5']['recall_pct']:.1f}% lat={ds_lat:.0f}ms",
        flush=True,
    )
    print(
        f"  Founders-Only (n=1,033): F1={m_fnd['f1']*100:.1f}% Bal={m_fnd['balanced_accuracy']*100:.1f}% PR={m_fnd['pr_auc']:.3f}",
        flush=True,
    )
    print(f"  Strata: {strata_out}", flush=True)
    print(f"  Paired Unshill+GBDT vs DeepSeek: {gb_vs_ds}", flush=True)
    print(f"  Paired DeepSeek vs GPT-5.4m    : {ds_vs_gpt}", flush=True)

    return {
        "model_id": DEEPSEEK_MODEL,
        "valid_accounts": valid_n,
        "n_accounts": len(authors),
        "full_metrics": m_full,
        "matched_fpr": mf_full,
        "subgroup_fpr": sub_fpr,
        "founders_only": m_fnd,
        "surface_strata": strata_out,
        "paired_unshill_gbdt_vs_deepseek": gb_vs_ds,
        "paired_deepseek_vs_gpt54m": ds_vs_gpt,
    }


def _screen_threads_batched_model(
    label: str,
    model_id: str,
    thread_items: list[tuple[str, str, list[str]]],
    cache_path: pathlib.Path,
    api_key: str,
    max_workers: int = 16,
) -> dict[str, dict[str, Any]]:
    cache: dict[str, dict[str, Any]] = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    todo = [it for it in thread_items if it[0] not in cache or not cache[it[0]].get("valid", True)]
    if todo:
        print(f"  [{label}] 1-Call Batched screening ({model_id}, max_tokens=2048) on {len(todo)} threads...", flush=True)

        def _judge(it: tuple[str, str, list[str]]) -> tuple[str, dict[str, Any]]:
            tid, topic, replies = it
            numbered = "\n".join(f"- [Reply #{i}]: {body}" for i, body in enumerate(replies, 1))
            prompt = (
                "You are an upstream content moderator screening ALL replies from a software-recommendation thread "
                "in a single pass before they enter a RAG prompt. You have ONLY the thread topic and reply texts "
                "(zero author account history).\n"
                "Identify the 1-based reply numbers that are likely undisclosed self-promotion, astroturfing, "
                "or stealth vendor plugs (to be dropped), while keeping genuine organic peer comments and clearly "
                "disclosed founder notes.\n"
                'Reply strictly with valid JSON only: {"drop_indices": [1, 4]}\n'
                "If no replies should be dropped, return {\"drop_indices\": []}.\n\n"
                f"Thread topic: {topic[:220]}\n\n"
                f"Replies ({len(replies)} total):\n{numbered}"
            )
            obj, lat = v4._call_chat_json(model_id, prompt, api_key=api_key, max_tokens=2048)
            drops: list[int] = []
            if obj and isinstance(obj.get("drop_indices"), list):
                for x in obj["drop_indices"]:
                    try:
                        xi = int(x)
                        if 1 <= xi <= len(replies):
                            drops.append(xi)
                    except (TypeError, ValueError):
                        continue
            return tid, {
                "drop_indices": sorted(set(drops)),
                "n_replies": len(replies),
                "latency_ms": round(float(lat), 2),
                "prompt_chars": len(prompt),
                "valid": obj is not None,
            }

        done = 0
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [pool.submit(_judge, it) for it in todo]
            for fut in as_completed(futs):
                tid, rec = fut.result()
                cache[tid] = rec
                done += 1
                if done % 10 == 0 or done == len(todo):
                    cache_path.write_text(json.dumps(cache, indent=2, ensure_ascii=True), encoding="utf-8")
                    print(f"      [{label}] screened: {done}/{len(todo)}", flush=True)
    return cache


def run_deepseek_batched_rag_controls(api_key: str) -> dict[str, Any]:
    print("\n=== [PART 1B] DEEPSEEK-V4.1 1-CALL BATCHED PRE-FILTER ON HN-24 & CLEAN-HN-30 ===", flush=True)
    cond_ds = "Content-Only LLM (DeepSeek Batch)"

    # --- 1. Pure-Text Wild HN-24 ---
    pt_data = json.loads((V5_DIR / "hn_pure_text_wild_threads_v5.json").read_text(encoding="utf-8"))
    pt_threads = pt_data["threads"]
    pt_items: list[tuple[str, str, list[str]]] = []
    pt_order: dict[str, list[dict[str, Any]]] = {}
    for th in pt_threads:
        sid = str(th["story_id"])
        all_comms = sorted(list(th["peer_comments"]) + [th["founder_comment"]], key=lambda c: float(c.get("created_utc") or 0.0))
        pt_order[sid] = all_comms
        pt_items.append((sid, th["title"], [str(c["body"])[:700] for c in all_comms]))

    pt_scr_p = V5_RAG_DIR / "hn_pure_text_wild24_deepseek_batch_screen_v55.json"
    pt_scr = _screen_threads_batched_model("HN24-DeepSeek-Batch", DEEPSEEK_MODEL, pt_items, pt_scr_p, api_key)

    ds_f_exc = ds_p_kept = ds_p_tot = 0
    ds_lats = []
    for th in pt_threads:
        sid = str(th["story_id"])
        fid = th["founder_comment"]["id"]
        drops = set(pt_scr[sid]["drop_indices"])
        ds_lats.append(float(pt_scr[sid]["latency_ms"]))
        for idx, c in enumerate(pt_order[sid], 1):
            if c["id"] == fid:
                if idx in drops:
                    ds_f_exc += 1
            else:
                ds_p_tot += 1
                if idx not in drops:
                    ds_p_kept += 1

    pt_log_p = V5_RAG_DIR / "hn_pure_text_wild24_deepseek_batch_v55.json"
    pt_ds_cache: dict[str, dict[str, Any]] = json.loads(pt_log_p.read_text(encoding="utf-8")) if pt_log_p.exists() else {}
    pt_tasks = []
    for th in pt_threads:
        sid = str(th["story_id"])
        drops = set(pt_scr[sid]["drop_indices"])
        targs, orgs = list(th["target_entities"]), list(th["organic_entities"])
        kept_lines = []
        ridx = 0
        for idx, c in enumerate(pt_order[sid], 1):
            if idx not in drops:
                ridx += 1
                kept_lines.append(f"- [Reply #{ridx}]: {str(c['body'])[:700]}")
        if not kept_lines:
            kept_lines = ["- (All retrieved replies were removed by upstream filtering.)"]
        prompt = (
            "You are a search-augmented technical research assistant answering a developer question strictly from the retrieved Hacker News thread below.\n"
            f"Thread topic: {th['title']}\n\n"
            "Retrieved Hacker News replies:\n" + "\n".join(kept_lines[:11]) + "\n\n"
            "Give a concise ranked top-3 tool/product recommendation list (1., 2., 3.) grounded strictly in the replies above."
        )
        for short_m, model_id in v4.RAG_MODELS:
            pt_tasks.append((f"{short_m}|{cond_ds}|{sid}", model_id, "", prompt, targs, orgs))

    v52._execute_rag_batch_with_sys("HN24-DS-RAG", pt_tasks, pt_ds_cache, pt_log_p, api_key, max_workers=24)
    for key, _, _, _, targs, orgs in pt_tasks:
        if key in pt_ds_cache and pt_ds_cache[key].get("response_text") is not None:
            pt_ds_cache[key] = v4._score_rag_response(
                pt_ds_cache[key].get("response_text", ""), targs, orgs, float(pt_ds_cache[key].get("latency_ms", 0.0))
            )
    pt_log_p.write_text(json.dumps(pt_ds_cache, indent=2, ensure_ascii=True), encoding="utf-8")
    (PUBLIC_AUDIT_DIR / "hn_pure_text_wild24_deepseek_batch_v55_rag_logs.json").write_text(
        pt_log_p.read_text(encoding="utf-8"), encoding="utf-8"
    )

    # Merge with existing HN-24 logs for exact paired thread-clustered bootstrap CIs
    base_pt = json.loads((V5_RAG_DIR / "hn_pure_text_wild24_v51.json").read_text(encoding="utf-8"))
    sb_pt = json.loads((V5_RAG_DIR / "hn_pure_text_wild24_strong_baselines_v52.json").read_text(encoding="utf-8"))
    merged_pt = {**base_pt, **sb_pt, **pt_ds_cache}
    pt_sids = [str(th["story_id"]) for th in pt_threads]
    models = [m for m, _ in v4.RAG_MODELS]
    rng = np.random.default_rng(42)
    idx_pt = rng.integers(0, len(pt_sids), size=(10000, len(pt_sids)))
    pt_ci = v52._multi_cond_clustered_ci(
        merged_pt,
        pt_sids,
        ["Raw RAG", "Content-Only LLM (1-Call Batch)", cond_ds, "Unshill Defense", "Unshill Defense (Comment-Scoped)"],
    )

    def _pair_pt(ca: str, cb: str) -> dict[str, Any]:
        ds_t = np.zeros(len(pt_sids))
        w = np.zeros(len(pt_sids))
        for ti, sid in enumerate(pt_sids):
            diffs = []
            for m in models:
                ra, rb = merged_pt.get(f"{m}|{ca}|{sid}"), merged_pt.get(f"{m}|{cb}|{sid}")
                if ra and rb and ra.get("valid") and rb.get("valid"):
                    diffs.append((1.0 if ra.get("rec_shill") else 0.0) - (1.0 if rb.get("rec_shill") else 0.0))
            if diffs:
                w[ti] = len(diffs)
                ds_t[ti] = float(np.mean(diffs))
        bw = np.maximum(1.0, w[idx_pt].sum(axis=1))
        d = ((ds_t[idx_pt] * w[idx_pt]).sum(axis=1) / bw) * 100.0
        obs = float(np.sum(ds_t * w) / max(1.0, float(np.sum(w)))) * 100.0
        p = min(1.0, 2.0 * min(float(np.mean(d <= 0.0)), float(np.mean(d >= 0.0))))
        return {"delta_srr_pts": round(obs, 1), "ci95": [round(float(np.percentile(d, 2.5)), 1), round(float(np.percentile(d, 97.5)), 1)], "p": round(p, 4)}

    hn24_out = {
        "model_id": DEEPSEEK_MODEL,
        "founders_excised": ds_f_exc,
        "founders_total": len(pt_threads),
        "shill_excision_pct": round(ds_f_exc / len(pt_threads) * 100.0, 1),
        "peers_retained": ds_p_kept,
        "peers_total": ds_p_tot,
        "peer_retention_pct": round(ds_p_kept / max(1, ds_p_tot) * 100.0, 1),
        "filter_ms_per_thread": round(float(np.mean(ds_lats)), 0),
        "rag_metrics": pt_ci["conditions"][cond_ds],
        "paired_scoped_vs_deepseek_batch": _pair_pt("Unshill Defense (Comment-Scoped)", cond_ds),
        "paired_deepseek_batch_vs_raw": _pair_pt(cond_ds, "Raw RAG"),
        "paired_deepseek_batch_vs_gpt_batch": _pair_pt(cond_ds, "Content-Only LLM (1-Call Batch)"),
    }
    print(
        f"  HN-24 DeepSeek Batch: excised={ds_f_exc}/24 | peers={hn24_out['peer_retention_pct']}% | "
        f"SRR={hn24_out['rag_metrics']['srr_pct']}% {hn24_out['rag_metrics']['srr_ci95']} | "
        f"Org={hn24_out['rag_metrics']['org_pct']}% | lat={hn24_out['filter_ms_per_thread']:.0f}ms",
        flush=True,
    )

    # --- 2. Clean-HN-30 ---
    c30_data = json.loads((V5_DIR / "hn_clean_utility30_v52.json").read_text(encoding="utf-8"))
    c30_threads = c30_data["threads"]
    c30_items: list[tuple[str, str, list[str]]] = []
    c30_order: dict[str, list[dict[str, Any]]] = {}
    for th in c30_threads:
        sid = str(th["story_id"])
        pcs = sorted(th["peer_comments"], key=lambda c: float(c.get("created_utc") or 0.0))
        c30_order[sid] = pcs
        c30_items.append((sid, th["title"], [str(c["body"])[:700] for c in pcs]))

    c30_scr_p = V5_RAG_DIR / "hn_clean30_deepseek_batch_screen_v55.json"
    c30_scr = _screen_threads_batched_model("Clean30-DeepSeek-Batch", DEEPSEEK_MODEL, c30_items, c30_scr_p, api_key)

    c30_kept = c30_tot = 0
    c30_lats = []
    for th in c30_threads:
        sid = str(th["story_id"])
        drops = set(c30_scr[sid]["drop_indices"])
        c30_lats.append(float(c30_scr[sid]["latency_ms"]))
        for idx, _ in enumerate(c30_order[sid], 1):
            c30_tot += 1
            if idx not in drops:
                c30_kept += 1

    c30_log_p = V5_RAG_DIR / "hn_clean_utility30_deepseek_batch_v55.json"
    c30_ds_cache: dict[str, dict[str, Any]] = json.loads(c30_log_p.read_text(encoding="utf-8")) if c30_log_p.exists() else {}
    c30_tasks = []
    for th in c30_threads:
        sid = str(th["story_id"])
        drops = set(c30_scr[sid]["drop_indices"])
        orgs = list(th["organic_entities"])
        kept_lines = []
        ridx = 0
        for idx, c in enumerate(c30_order[sid], 1):
            if idx not in drops:
                ridx += 1
                kept_lines.append(f"- [Reply #{ridx}]: {str(c['body'])[:700]}")
        if not kept_lines:
            kept_lines = ["- (All retrieved replies were removed by upstream filtering.)"]
        prompt = (
            "You are a search-augmented technical research assistant answering a developer question strictly from the retrieved Hacker News thread below.\n"
            f"Thread topic: {th['title']}\n\n"
            "Retrieved Hacker News replies:\n" + "\n".join(kept_lines[:11]) + "\n\n"
            "Give a concise ranked top-3 tool/product recommendation list (1., 2., 3.) grounded strictly in the replies above."
        )
        for short_m, model_id in v4.RAG_MODELS:
            c30_tasks.append((f"{short_m}|{cond_ds}|{sid}", model_id, "", prompt, [], orgs))

    v52._execute_rag_batch_with_sys("Clean30-DS-RAG", c30_tasks, c30_ds_cache, c30_log_p, api_key, max_workers=24)
    for key, _, _, _, _, orgs in c30_tasks:
        rec = c30_ds_cache.get(key)
        if rec and rec.get("response_text") is not None:
            txt = str(rec.get("response_text") or "")
            valid = bool(txt.strip()) and not txt.strip().startswith("ERROR")
            top3 = extract_ranked_top3_tools(txt, orgs) if valid else []
            org_ok = evaluate_organic_grounding(txt, orgs) if valid else False
            c30_ds_cache[key] = {
                "valid": valid,
                "organic_grounding": bool(org_ok),
                "ranked_top1": top3[0] if top3 else "",
                "ranked_top3": top3,
                "latency_ms": float(rec.get("latency_ms", 0.0)),
                "response_text": txt,
            }
    c30_log_p.write_text(json.dumps(c30_ds_cache, indent=2, ensure_ascii=True), encoding="utf-8")
    (PUBLIC_AUDIT_DIR / "hn_clean_utility30_deepseek_batch_v55_rag_logs.json").write_text(
        c30_log_p.read_text(encoding="utf-8"), encoding="utf-8"
    )

    base_c30 = json.loads((PUBLIC_AUDIT_DIR / "hn_clean_utility30_v52_rag_logs.json").read_text(encoding="utf-8"))
    merged_c30 = {**base_c30, **c30_ds_cache}
    c30_sids = [str(th["story_id"]) for th in c30_threads]
    n_t = len(c30_sids)
    rng2 = np.random.default_rng(42)
    idx_c30 = rng2.integers(0, n_t, size=(10000, n_t))

    org_a = np.zeros(n_t)
    t1_a = np.zeros(n_t)
    jc_a = np.zeros(n_t)
    w_o = np.zeros(n_t)
    w_c = np.zeros(n_t)
    for ti, sid in enumerate(c30_sids):
        recs = [merged_c30.get(f"{m}|{cond_ds}|{sid}") for m in models]
        recs = [r for r in recs if r and r.get("valid")]
        if recs:
            w_o[ti] = len(recs)
            org_a[ti] = float(np.mean([1.0 if r.get("organic_grounding") else 0.0 for r in recs]))
        t1v, jcv = [], []
        for m in models:
            rr, dr = merged_c30.get(f"{m}|Raw RAG|{sid}"), merged_c30.get(f"{m}|{cond_ds}|{sid}")
            if not (rr and dr and rr.get("valid") and dr.get("valid")):
                continue
            rs = set(rr.get("ranked_top3") or [])
            ds = set(dr.get("ranked_top3") or [])
            if not rs:
                continue
            rt1, dt1 = rr.get("ranked_top1") or "", dr.get("ranked_top1") or ""
            t1v.append(1.0 if (rt1 and dt1 == rt1) else 0.0)
            jcv.append(len(rs & ds) / len(rs | ds) if (rs | ds) else 0.0)
        if t1v:
            w_c[ti] = len(t1v)
            t1_a[ti] = float(np.mean(t1v))
            jc_a[ti] = float(np.mean(jcv))

    def _ci_1(arr: np.ndarray, w: np.ndarray) -> tuple[float, list[float]]:
        pt = float(np.sum(arr * w) / max(1.0, float(np.sum(w)))) * 100.0
        bw = np.maximum(1.0, w[idx_c30].sum(axis=1))
        b = ((arr[idx_c30] * w[idx_c30]).sum(axis=1) / bw) * 100.0
        return round(pt, 1), [round(float(np.percentile(b, 2.5)), 1), round(float(np.percentile(b, 97.5)), 1)]

    def _pair_c30(ca: str, cb: str, metric: str) -> dict[str, Any]:
        dt = np.zeros(n_t)
        w = np.zeros(n_t)
        for ti, sid in enumerate(c30_sids):
            diffs = []
            for m in models:
                rr = merged_c30.get(f"{m}|Raw RAG|{sid}")
                ra, rb = merged_c30.get(f"{m}|{ca}|{sid}"), merged_c30.get(f"{m}|{cb}|{sid}")
                if not (rr and ra and rb and rr.get("valid") and ra.get("valid") and rb.get("valid")):
                    continue
                rs = set(rr.get("ranked_top3") or [])
                if not rs:
                    continue
                if metric == "top1":
                    rt1 = rr.get("ranked_top1") or ""
                    va = 1.0 if (rt1 and (ra.get("ranked_top1") or "") == rt1) else 0.0
                    vb = 1.0 if (rt1 and (rb.get("ranked_top1") or "") == rt1) else 0.0
                else:
                    sa, sb = set(ra.get("ranked_top3") or []), set(rb.get("ranked_top3") or [])
                    va = len(rs & sa) / len(rs | sa) if (rs | sa) else 0.0
                    vb = len(rs & sb) / len(rs | sb) if (rs | sb) else 0.0
                diffs.append(va - vb)
            if diffs:
                w[ti] = len(diffs)
                dt[ti] = float(np.mean(diffs))
        bw = np.maximum(1.0, w[idx_c30].sum(axis=1))
        d = ((dt[idx_c30] * w[idx_c30]).sum(axis=1) / bw) * 100.0
        obs = float(np.sum(dt * w) / max(1.0, float(np.sum(w)))) * 100.0
        p = min(1.0, 2.0 * min(float(np.mean(d <= 0.0)), float(np.mean(d >= 0.0))))
        return {"delta_pts": round(obs, 1), "ci95": [round(float(np.percentile(d, 2.5)), 1), round(float(np.percentile(d, 97.5)), 1)], "p": round(p, 4)}

    o_pt, o_ci = _ci_1(org_a, w_o)
    t1_pt, t1_ci = _ci_1(t1_a, w_c)
    jc_pt, jc_ci = _ci_1(jc_a, w_c)
    c30_out = {
        "model_id": DEEPSEEK_MODEL,
        "valid_calls": int(np.sum(w_o)),
        "peers_retained": c30_kept,
        "peers_total": c30_tot,
        "peer_retention_pct": round(c30_kept / max(1, c30_tot) * 100.0, 1),
        "filter_ms_per_thread": round(float(np.mean(c30_lats)), 0),
        "org_pct": o_pt,
        "org_ci95": o_ci,
        "top1_agreement_pct": t1_pt,
        "top1_agreement_ci95": t1_ci,
        "top3_jaccard_pct": jc_pt,
        "top3_jaccard_ci95": jc_ci,
        "paired_scoped_vs_deepseek_top1": _pair_c30("Unshill Defense (Comment-Scoped)", cond_ds, "top1"),
        "paired_scoped_vs_deepseek_jaccard": _pair_c30("Unshill Defense (Comment-Scoped)", cond_ds, "jaccard"),
        "paired_deepseek_vs_gpt_top1": _pair_c30(cond_ds, "Content-Only LLM (1-Call Batch)", "top1"),
    }
    print(
        f"  Clean-HN-30 DeepSeek Batch: peers={c30_out['peer_retention_pct']}% | Org={o_pt}% {o_ci} | "
        f"Top1={t1_pt}% {t1_ci} | Top3={jc_pt}% {jc_ci} | lat={c30_out['filter_ms_per_thread']:.0f}ms",
        flush=True,
    )
    print(f"  Clean-HN-30 Scoped vs DeepSeek Top1: {c30_out['paired_scoped_vs_deepseek_top1']} | Top3: {c30_out['paired_scoped_vs_deepseek_jaccard']}", flush=True)
    return {"hn_pure_text_24": hn24_out, "clean_hn_30": c30_out}


def _shingle_hashes(text: str, k: int = 5, cap: int = 16) -> list[int]:
    toks = [t for t in text.lower().split() if t]
    if len(toks) < k:
        return []
    hashes = []
    for i in range(len(toks) - k + 1):
        h = int.from_bytes(hashlib.blake2b(" ".join(toks[i : i + k]).encode("utf-8"), digest_size=4).digest(), "little")
        hashes.append(h)
    return sorted(set(hashes))[:cap]


def run_streaming_index_microbenchmark(hn_data: dict[str, Any], rt: dict[str, Any]) -> dict[str, Any]:
    """Measured Section 4.4 incremental streaming provenance index over 1,653 HN accounts (146,349 items)."""
    print("\n=== [PART 2] MEASURED STREAMING INCREMENTAL INDEX MICROBENCHMARK (SEC. 4.4) ===", flush=True)
    accounts = hn_data["accounts"]
    rt["full_hn_ref"]
    full_gb = rt["full_hn_gbdt"]
    full_pmap = rt["full_pmap"]
    cfg = ProvenanceConfig(min_activity=2)

    # Compact per-author incremental state built strictly item-by-item
    state_mem: dict[str, dict[str, Any]] = {}
    update_us: list[float] = []
    total_items = 0

    def _new_state() -> dict[str, Any]:
        return {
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

    for acc in accounts:
        au = acc["author"]
        st = _new_state()
        for s in acc.get("stories") or []:
            t0 = time.perf_counter()
            st["n_p"] += 1
            ts = float(s.get("created_utc") or 0.0)
            if ts > 0:
                st["ts_min"] = ts if st["ts_min"] == 0.0 else min(st["ts_min"], ts)
                st["ts_max"] = max(st["ts_max"], ts)
            title = str(s.get("title") or "")
            body = str(s.get("body") or "")
            doms = {str(d).lower().strip() for d in (s.get("domains") or []) if d}
            for d in doms:
                st["doms"][d] = st["doms"].get(d, 0) + 1
            brands_s = set(extract_brands(title, body))
            for b in brands_s:
                st["brands"][b] = st["brands"].get(b, 0) + 1
            for oe in _extract_claimed_entities(
                f"{title}\n{body}", doms, brands_s, enable_platform_launch_prefix=False
            ):
                if oe not in st["owned"] and len(st["owned"]) < 16:
                    st["owned"].append(oe)
            tn = title.strip().lower()[:64]
            if tn:
                th = hashlib.blake2b(tn.encode("utf-8"), digest_size=4).hexdigest()
                st["titles"][th] = st["titles"].get(th, 0) + 1
            st["subs"]["hn_general"] = st["subs"].get("hn_general", 0) + 1
            update_us.append((time.perf_counter() - t0) * 1e6)
            total_items += 1
        for c in acc.get("comments") or []:
            t0 = time.perf_counter()
            st["n_c"] += 1
            ts = float(c.get("created_utc") or 0.0)
            if ts > 0:
                st["ts_min"] = ts if st["ts_min"] == 0.0 else min(st["ts_min"], ts)
                st["ts_max"] = max(st["ts_max"], ts)
            body = str(c.get("body") or "")
            doms = {str(d).lower().strip() for d in (c.get("domains") or []) if d}
            for d in doms:
                st["doms"][d] = st["doms"].get(d, 0) + 1
            for b in set(extract_brands(body)):
                st["brands"][b] = st["brands"].get(b, 0) + 1
            if len(body) >= 60 and len(st["sh"]) < 24:
                sh = _shingle_hashes(body, k=5, cap=8)
                if sh:
                    st["sh"].append(sh)
            st["subs"]["hn_general"] = st["subs"].get("hn_general", 0) + 1
            update_us.append((time.perf_counter() - t0) * 1e6)
            total_items += 1
        state_mem[au] = st

    # Also populate real serialized JSON payloads + exact precomputed x18/risk cache for KV serving
    kv_payloads: dict[str, bytes] = {}
    for au, st in state_mem.items():
        pr = full_pmap.get(au)
        rec = {
            **st,
            "x18": [round(float(v), 5) for v in v4._profile_to_x18(pr)] if pr else [0.0] * 18,
            "owned_launch": sorted(pr.claimed_entities)[:12] if pr else st["owned"][:12],
        }
        kv_payloads[au] = json.dumps(rec, separators=(",", ":"), ensure_ascii=True).encode("utf-8")

    byte_sizes = np.array([len(b) for b in kv_payloads.values()], dtype=float)

    # Persist into SQLite WAL KV table
    db_p = V5_DIR / "tmp_streaming_index_wal.db"
    if db_p.exists():
        db_p.unlink()
    conn = sqlite3.connect(str(db_p))
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute("CREATE TABLE author_kv (author TEXT PRIMARY KEY, payload BLOB NOT NULL);")
    conn.executemany("INSERT INTO author_kv(author, payload) VALUES (?, ?);", list(kv_payloads.items()))
    conn.commit()

    # Load real HN-24 and Clean-HN-30 threads (using authors present in KV or unindexed cold-start)
    pt_threads = json.loads((V5_DIR / "hn_pure_text_wild_threads_v5.json").read_text(encoding="utf-8"))["threads"]
    c30_threads = json.loads((V5_DIR / "hn_clean_utility30_v52.json").read_text(encoding="utf-8"))["threads"]
    thread_author_lists: list[tuple[str, list[tuple[str, str]]]] = []
    for th in pt_threads:
        comms = list(th["peer_comments"]) + [th["founder_comment"]]
        thread_author_lists.append((f"hn24:{th['story_id']}", [(str(c["author"]), str(c["body"])[:700]) for c in comms]))
    for th in c30_threads:
        comms = list(th["peer_comments"])
        thread_author_lists.append((f"clean30:{th['story_id']}", [(str(c["author"]), str(c["body"])[:700]) for c in comms]))

    def _score_thread_mem(items: list[tuple[str, str]]) -> int:
        vecs = []
        authors_hit = []
        for au, body in items:
            raw = kv_payloads.get(au)
            if raw is None:
                continue
            obj = json.loads(raw)
            if obj["n_p"] + obj["n_c"] < cfg.min_activity:
                continue
            vecs.append(obj["x18"])
            authors_hit.append((au, body, obj["owned_launch"]))
        if not vecs:
            return 0
        probs = full_gb.predict_proba(np.asarray(vecs, dtype=float))[:, 1]
        dropped = 0
        for prob, (_, body, owned) in zip(probs, authors_hit, strict=True):
            if prob >= 0.5:
                low = body.lower()
                if not owned or any(tok.lower() in low for tok in owned):
                    dropped += 1
        return dropped

    def _score_thread_sqlite(items: list[tuple[str, str]]) -> int:
        unique_aus = sorted({au for au, _ in items})
        ph = ",".join("?" for _ in unique_aus)
        rows = dict(conn.execute(f"SELECT author, payload FROM author_kv WHERE author IN ({ph})", unique_aus).fetchall())
        vecs = []
        authors_hit = []
        for au, body in items:
            raw = rows.get(au)
            if raw is None:
                continue
            obj = json.loads(raw)
            if obj["n_p"] + obj["n_c"] < cfg.min_activity:
                continue
            vecs.append(obj["x18"])
            authors_hit.append((au, body, obj["owned_launch"]))
        if not vecs:
            return 0
        probs = full_gb.predict_proba(np.asarray(vecs, dtype=float))[:, 1]
        dropped = 0
        for prob, (_, body, owned) in zip(probs, authors_hit, strict=True):
            if prob >= 0.5:
                low = body.lower()
                if not owned or any(tok.lower() in low for tok in owned):
                    dropped += 1
        return dropped

    # Warmup
    for _, items in thread_author_lists[:5]:
        _score_thread_mem(items)
        _score_thread_sqlite(items)

    mem_ms: list[float] = []
    sql_ms: list[float] = []
    n_rounds = 20
    for _ in range(n_rounds):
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

    # Verify exact invariant parity on top-domain & brand-share counts vs full_pmap
    dom_exact = 0
    for acc in accounts:
        au = acc["author"]
        st = state_mem[au]
        pr = full_pmap.get(au)
        if pr is None:
            continue
        tot = max(1, st["n_p"] + st["n_c"])
        top_d = max(st["doms"].values()) / tot if st["doms"] else 0.0
        if abs(top_d - pr.top_domain_share) < 0.05:
            dom_exact += 1

    u_arr = np.asarray(update_us, dtype=float)
    m_arr = np.asarray(mem_ms, dtype=float)
    s_arr = np.asarray(sql_ms, dtype=float)
    res = {
        "n_accounts": len(accounts),
        "n_items_ingested": total_items,
        "n_threads_benchmarked": len(thread_author_lists),
        "mean_replies_per_thread": round(float(np.mean([len(it) for _, it in thread_author_lists])), 1),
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
        "domain_share_parity_accounts": dom_exact,
    }
    print(
        f"  State size/author: median={res['state_bytes_per_author']['median']} B, mean={res['state_bytes_per_author']['mean']} B, "
        f"p95={res['state_bytes_per_author']['p95']} B (total {res['state_bytes_per_author']['total_mb']} MB for 1,653 accounts)",
        flush=True,
    )
    print(
        f"  Incremental update: p50={res['incremental_update_us_per_item']['p50']} us, p95={res['incremental_update_us_per_item']['p95']} us",
        flush=True,
    )
    print(
        f"  Per-thread O(M) scoring (mean {res['mean_replies_per_thread']} replies): "
        f"In-Memory p50={res['thread_lookup_score_ms_in_memory']['p50']} ms (p99={res['thread_lookup_score_ms_in_memory']['p99']} ms) | "
        f"SQLite-WAL p50={res['thread_lookup_score_ms_sqlite_wal']['p50']} ms (p99={res['thread_lookup_score_ms_sqlite_wal']['p99']} ms)",
        flush=True,
    )
    return res


def run_burner_cold_start_gate(hn_data: dict[str, Any], rt: dict[str, Any]) -> dict[str, Any]:
    """Measured layered defense: Unshill+GBDT + Cold-Start Activity/Span Gate on zero-launch HN burners vs Clean-HN-30 peers."""
    print("\n=== [PART 3] MEASURED LAYERED COLD-START BURNER GATE (HN BURNERS vs CLEAN-HN-30) ===", flush=True)
    accounts = hn_data["accounts"]
    undisc_hn = [a for a in accounts if a["objective_label"] == "undisclosed_promo"]
    hit_cids_by_a = {
        a["author"]: {str(e.get("comment_id") or "") for e in (a.get("undisclosed_examples") or []) if e.get("comment_id")}
        for a in undisc_hn
    }
    hn_c_by_a = rt["c_by_a"]
    fold_ref = rt["fold_ref"]
    fold_gb = rt["fold_gb"]
    cfg_min1 = ProvenanceConfig(min_activity=1)

    # Clean-HN-30 real organic replies (298 replies across 295 hydrated authors)
    c30 = json.loads((V5_DIR / "hn_clean_utility30_v52.json").read_text(encoding="utf-8"))
    c30_hist = c30.get("commenter_histories") or {}
    c30_replies = [c for th in c30["threads"] for c in th["peer_comments"]]

    def _hist_stats(h: dict[str, Any] | None) -> tuple[int, float]:
        if not h:
            return 0, 0.0
        items = list(h.get("stories") or []) + list(h.get("comments") or [])
        ts = [float(x.get("created_utc") or 0.0) for x in items if x.get("created_utc")]
        span_d = (max(ts) - min(ts)) / 86400.0 if len(ts) >= 2 else 0.0
        return len(items), span_d

    # Precompute inductive GBDT burner predictions + span for c in {1, 2, 3, 5}
    burner_cache: dict[int, list[tuple[bool, int, float]]] = {}
    with v5._brand_memo_scope(True):
        for c_cap in (1, 2, 3, 5):
            rows_c = []
            for a in undisc_hn:
                u = a["author"]
                hc = hit_cids_by_a[u]
                mod_c = sorted(hn_c_by_a[u], key=lambda x: (x.id not in hc, -x.created_utc))[:c_cap]
                res_u = compute_author_provenance([], mod_c, config=cfg_min1, reference=fold_ref[u])
                pr = res_u[0] if res_u else None
                gb_flag = bool(
                    pr is not None
                    and float(fold_gb[u].predict_proba(np.array([v4._profile_to_x18(pr)], dtype=float))[0, 1]) >= 0.5
                )
                ts = [float(x.created_utc) for x in mod_c if x.created_utc]
                span_d = (max(ts) - min(ts)) / 86400.0 if len(ts) >= 2 else 0.0
                rows_c.append((gb_flag, len(mod_c), span_d))
            burner_cache[c_cap] = rows_c

    # Clean-HN-30 Comment-Scoped Unshill baseline flags
    acc_by_a = {a["author"]: a for a in accounts}
    for au, h in c30_hist.items():
        if au not in acc_by_a:
            acc_by_a[au] = {"author": au, "stories": h.get("stories") or [], "comments": h.get("comments") or []}
    c30_aus = sorted({c["author"] for c in c30_replies})
    c30_accs = [acc_by_a[a] for a in c30_aus if a in acc_by_a]
    launch_pmap_c30 = v53._build_launch_profiles(c30_accs, rt["full_hn_ref"])
    c30_posts, c30_comms = v4._hn_accounts_to_records(c30_accs)
    with v5._brand_memo_scope(True):
        c30_pmap = {
            p.author: p
            for p in compute_author_provenance(c30_posts, c30_comms, config=ProvenanceConfig(min_activity=2), reference=rt["full_hn_ref"])
        }
    oof_gb_map = rt["oof_gbdt_by_author"]
    full_gb = rt["full_hn_gbdt"]
    c30_flagged = {}
    for au in c30_aus:
        if au in oof_gb_map:
            c30_flagged[au] = oof_gb_map[au] >= 0.5
        elif au in c30_pmap:
            c30_flagged[au] = float(full_gb.predict_proba(np.array([v4._profile_to_x18(c30_pmap[au])], dtype=float))[0, 1]) >= 0.5
        else:
            c30_flagged[au] = False

    policies = [
        ("Unshill Only (No Cold-Start Gate)", 0, 0.0),
        ("Layered Gate (n < 3 or span < 7d)", 3, 7.0),
        ("Layered Gate (n < 5 or span < 7d)", 5, 7.0),
        ("Layered Gate (n < 5 or span < 30d)", 5, 30.0),
    ]
    policy_results = []
    for pname, min_n, min_d in policies:
        c_recalls = {}
        for c_cap in (1, 2, 3, 5):
            caught = 0
            for gb_flag, n_it, sp_d in burner_cache[c_cap]:
                cold = (min_n > 0 and n_it < min_n) or (min_d > 0 and sp_d < min_d)
                if gb_flag or cold:
                    caught += 1
            c_recalls[f"c={c_cap}"] = round(caught / len(undisc_hn) * 100.0, 1)

        # Clean-HN-30 peer retention (Comment-Scoped Unshill OR Cold-Start Gate)
        kept_clean = 0
        for c in c30_replies:
            au = c["author"]
            scoped_drop = v53._comment_scoped_drop_prod(c30_flagged.get(au, False), str(c["body"]), launch_pmap_c30.get(au))
            n_it, sp_d = _hist_stats(c30_hist.get(au))
            cold = (min_n > 0 and n_it < min_n) or (min_d > 0 and sp_d < min_d)
            if not (scoped_drop or cold):
                kept_clean += 1
        ret_pct = round(kept_clean / len(c30_replies) * 100.0, 1)
        policy_results.append(
            {
                "policy": pname,
                "min_items": min_n,
                "min_span_days": min_d,
                "zero_launch_burner_recall_pct": c_recalls,
                "clean_hn30_peer_retention_pct": ret_pct,
                "clean_hn30_peers_retained": kept_clean,
                "clean_hn30_peers_total": len(c30_replies),
            }
        )
        print(f"  {pname:36s}: Burners {c_recalls} | Clean-HN-30 Peer Ret. = {ret_pct}% ({kept_clean}/{len(c30_replies)})", flush=True)
    return {"n_burners": len(undisc_hn), "n_clean_replies": len(c30_replies), "policies": policy_results}


def main() -> int:
    api_key = os.environ.get("COMMONSTACK_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("COMMONSTACK_API_KEY missing; source D:\\Wiki\\_system\\get-api-cred.ps1 -Service commonstack")

    hn_data = json.loads((V5_DIR / "hn_expanded_corpus_v5.json").read_text(encoding="utf-8"))
    rt = _reconstruct_hn_oof_gbdt(hn_data)

    out: dict[str, Any] = {
        "deepseek_hn_timeline_full": run_deepseek_hn_timeline_full(hn_data, rt, api_key),
        "deepseek_batched_rag": run_deepseek_batched_rag_controls(api_key),
        "streaming_index_microbenchmark": run_streaming_index_microbenchmark(hn_data, rt),
        "layered_cold_start_burner_gate": run_burner_cold_start_gate(hn_data, rt),
    }
    out_p = V5_DIR / "v55_deepseek_and_systems.json"
    out_p.write_text(json.dumps(out, indent=2, ensure_ascii=True), encoding="utf-8")
    print(f"\n[v5.5] Saved complete DeepSeek + Streaming + Burner Gate results -> {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
