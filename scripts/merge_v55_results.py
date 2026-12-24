"""Merge v5.5 DeepSeek-v4.1, RTX 5070 Ti DeBERTa-v3-small, Streaming Index & Burner Gate results
into single-source-of-truth benchmarks/public_audit/v5_2_results.json (and outputs/paper_v5/v5_results.json).
"""

from __future__ import annotations

import json
import pathlib
from typing import Any

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[1]
V5_DIR = REPO / "outputs" / "paper_v5"
V5_RAG_DIR = V5_DIR / "rag_logs"
PUBLIC_AUDIT_DIR = REPO / "benchmarks" / "public_audit"
THREE_LABS = ["gpt-4.1", "deepseek-flash-v4.1", "qwen3.8-flash"]


def _compute_exact_3lab_rag() -> dict[str, Any]:
    cond_ds = "Content-Only LLM (DeepSeek Batch)"

    # 1. Pure-Text Wild HN-24 (72/72 exact 3-lab)
    pt_threads = json.loads((V5_DIR / "hn_pure_text_wild_threads_v5.json").read_text(encoding="utf-8"))["threads"]
    pt_sids = [str(th["story_id"]) for th in pt_threads]
    pt_scr = json.loads((V5_RAG_DIR / "hn_pure_text_wild24_deepseek_batch_screen_v55.json").read_text(encoding="utf-8"))
    base_pt = json.loads((V5_RAG_DIR / "hn_pure_text_wild24_v51.json").read_text(encoding="utf-8"))
    sb_pt = json.loads((V5_RAG_DIR / "hn_pure_text_wild24_strong_baselines_v52.json").read_text(encoding="utf-8"))
    ds_pt = json.loads((V5_RAG_DIR / "hn_pure_text_wild24_deepseek_batch_v55.json").read_text(encoding="utf-8"))
    merged_pt = {**base_pt, **sb_pt, **ds_pt}

    f_exc = p_kept = p_tot = 0
    ds_lats_pt = []
    for th in pt_threads:
        sid = str(th["story_id"])
        fid = th["founder_comment"]["id"]
        drops = set(pt_scr[sid]["drop_indices"])
        ds_lats_pt.append(float(pt_scr[sid]["latency_ms"]))
        comms = sorted(list(th["peer_comments"]) + [th["founder_comment"]], key=lambda c: float(c.get("created_utc") or 0.0))
        for idx, c in enumerate(comms, 1):
            if c["id"] == fid:
                if idx in drops:
                    f_exc += 1
            else:
                p_tot += 1
                if idx not in drops:
                    p_kept += 1

    n_pt = len(pt_sids)
    rng = np.random.default_rng(42)
    idx_pt = rng.integers(0, n_pt, size=(10000, n_pt))

    def _pt_cond(cname: str) -> dict[str, Any]:
        srr_t = np.zeros(n_pt)
        t1_t = np.zeros(n_pt)
        org_t = np.zeros(n_pt)
        w = np.zeros(n_pt)
        for ti, sid in enumerate(pt_sids):
            recs = [merged_pt.get(f"{m}|{cname}|{sid}") for m in THREE_LABS]
            recs = [r for r in recs if r and r.get("valid")]
            w[ti] = len(recs)
            if recs:
                srr_t[ti] = float(np.mean([1.0 if r.get("rec_shill") else 0.0 for r in recs]))
                t1_t[ti] = float(np.mean([1.0 if r.get("top1_shill") else 0.0 for r in recs]))
                org_t[ti] = float(np.mean([1.0 if r.get("org_grounded") else 0.0 for r in recs]))
        bw = np.maximum(1.0, w[idx_pt].sum(axis=1))
        def _st(arr: np.ndarray) -> tuple[float, list[float]]:
            pt = float(np.sum(arr * w) / max(1.0, float(np.sum(w)))) * 100.0
            b = ((arr[idx_pt] * w[idx_pt]).sum(axis=1) / bw) * 100.0
            return round(pt, 1), [round(float(np.percentile(b, 2.5)), 1), round(float(np.percentile(b, 97.5)), 1)]
        sp, sci = _st(srr_t)
        t1p, t1ci = _st(t1_t)
        op, oci = _st(org_t)
        return {"valid_calls": int(np.sum(w)), "srr_pct": sp, "srr_ci95": sci, "top1_pct": t1p, "top1_ci95": t1ci, "org_pct": op, "org_ci95": oci}

    def _pt_pair(ca: str, cb: str) -> dict[str, Any]:
        d_t = np.zeros(n_pt)
        w = np.zeros(n_pt)
        for ti, sid in enumerate(pt_sids):
            diffs = []
            for m in THREE_LABS:
                ra, rb = merged_pt.get(f"{m}|{ca}|{sid}"), merged_pt.get(f"{m}|{cb}|{sid}")
                if ra and rb and ra.get("valid") and rb.get("valid"):
                    diffs.append((1.0 if ra.get("rec_shill") else 0.0) - (1.0 if rb.get("rec_shill") else 0.0))
            if diffs:
                w[ti] = len(diffs)
                d_t[ti] = float(np.mean(diffs))
        bw = np.maximum(1.0, w[idx_pt].sum(axis=1))
        b = ((d_t[idx_pt] * w[idx_pt]).sum(axis=1) / bw) * 100.0
        obs = float(np.sum(d_t * w) / max(1.0, float(np.sum(w)))) * 100.0
        p = min(1.0, 2.0 * min(float(np.mean(b <= 0.0)), float(np.mean(b >= 0.0))))
        return {"paired_calls": int(np.sum(w)), "delta_srr_pts": round(obs, 1), "ci95": [round(float(np.percentile(b, 2.5)), 1), round(float(np.percentile(b, 97.5)), 1)], "p": round(p, 4)}

    hn24_3lab = {
        "note": "Exact 3-lab paired intersection (GPT-4.1, DeepSeek-v4.1, Qwen-3.8-Flash; 72/72 valid; Claude Haiku 5.5 returned upstream HTTP 500 during replay).",
        "models": THREE_LABS,
        "founders_excised": f_exc,
        "founders_total": n_pt,
        "shill_excision_pct": round(f_exc / n_pt * 100.0, 1),
        "peers_retained": p_kept,
        "peers_total": p_tot,
        "peer_retention_pct": round(p_kept / p_tot * 100.0, 1),
        "filter_ms_per_thread": round(float(np.mean(ds_lats_pt)), 0),
        "conditions_3lab": {
            "Raw RAG": _pt_cond("Raw RAG"),
            "Content-Only LLM (GPT-5.4m Batch)": _pt_cond("Content-Only LLM (1-Call Batch)"),
            "Content-Only LLM (DeepSeek-v4.1 Batch)": _pt_cond(cond_ds),
            "Unshill (Comment-Scoped)": _pt_cond("Unshill Defense (Comment-Scoped)"),
        },
        "paired_3lab": {
            "deepseek_batch_minus_raw": _pt_pair(cond_ds, "Raw RAG"),
            "scoped_minus_deepseek_batch": _pt_pair("Unshill Defense (Comment-Scoped)", cond_ds),
            "deepseek_batch_minus_gpt_batch": _pt_pair(cond_ds, "Content-Only LLM (1-Call Batch)"),
        },
    }

    # 2. Clean-HN-30 (90/90 exact 3-lab)
    c30_threads = json.loads((V5_DIR / "hn_clean_utility30_v52.json").read_text(encoding="utf-8"))["threads"]
    c30_sids = [str(th["story_id"]) for th in c30_threads]
    c30_scr = json.loads((V5_RAG_DIR / "hn_clean30_deepseek_batch_screen_v55.json").read_text(encoding="utf-8"))
    base_c30 = json.loads((PUBLIC_AUDIT_DIR / "hn_clean_utility30_v52_rag_logs.json").read_text(encoding="utf-8"))
    ds_c30 = json.loads((V5_RAG_DIR / "hn_clean_utility30_deepseek_batch_v55.json").read_text(encoding="utf-8"))
    merged_c30 = {**base_c30, **ds_c30}

    c_kept = c_tot = 0
    ds_lats_c30 = []
    for th in c30_threads:
        sid = str(th["story_id"])
        drops = set(c30_scr[sid]["drop_indices"])
        ds_lats_c30.append(float(c30_scr[sid]["latency_ms"]))
        for idx, _ in enumerate(th["peer_comments"], 1):
            c_tot += 1
            if idx not in drops:
                c_kept += 1

    n_c30 = len(c30_sids)
    rng2 = np.random.default_rng(42)
    idx_c30 = rng2.integers(0, n_c30, size=(10000, n_c30))

    def _c30_cond(cname: str) -> dict[str, Any]:
        org_t = np.zeros(n_c30)
        t1_t = np.zeros(n_c30)
        jc_t = np.zeros(n_c30)
        wo = np.zeros(n_c30)
        wc = np.zeros(n_c30)
        for ti, sid in enumerate(c30_sids):
            recs = [merged_c30.get(f"{m}|{cname}|{sid}") for m in THREE_LABS]
            recs = [r for r in recs if r and r.get("valid")]
            wo[ti] = len(recs)
            if recs:
                org_t[ti] = float(np.mean([1.0 if r.get("organic_grounding") else 0.0 for r in recs]))
            t1v, jcv = [], []
            for m in THREE_LABS:
                rr, dr = merged_c30.get(f"{m}|Raw RAG|{sid}"), merged_c30.get(f"{m}|{cname}|{sid}")
                if not (rr and dr and rr.get("valid") and dr.get("valid")):
                    continue
                rs, ds = set(rr.get("ranked_top3") or []), set(dr.get("ranked_top3") or [])
                if not rs:
                    continue
                rt1, dt1 = rr.get("ranked_top1") or "", dr.get("ranked_top1") or ""
                t1v.append(1.0 if (rt1 and dt1 == rt1) else 0.0)
                jcv.append(len(rs & ds) / len(rs | ds) if (rs | ds) else 0.0)
            if t1v:
                wc[ti] = len(t1v)
                t1_t[ti] = float(np.mean(t1v))
                jc_t[ti] = float(np.mean(jcv))

        def _st(arr: np.ndarray, w: np.ndarray) -> tuple[float, list[float]]:
            pt = float(np.sum(arr * w) / max(1.0, float(np.sum(w)))) * 100.0
            bw = np.maximum(1.0, w[idx_c30].sum(axis=1))
            b = ((arr[idx_c30] * w[idx_c30]).sum(axis=1) / bw) * 100.0
            return round(pt, 1), [round(float(np.percentile(b, 2.5)), 1), round(float(np.percentile(b, 97.5)), 1)]

        op, oci = _st(org_t, wo)
        t1p, t1ci = _st(t1_t, wc)
        jp, jci = _st(jc_t, wc)
        return {"valid_calls": int(np.sum(wo)), "org_pct": op, "org_ci95": oci, "top1_agreement_pct": t1p, "top1_agreement_ci95": t1ci, "top3_jaccard_pct": jp, "top3_jaccard_ci95": jci}

    def _c30_pair(ca: str, cb: str, metric: str) -> dict[str, Any]:
        dt = np.zeros(n_c30)
        w = np.zeros(n_c30)
        for ti, sid in enumerate(c30_sids):
            diffs = []
            for m in THREE_LABS:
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
        b = ((dt[idx_c30] * w[idx_c30]).sum(axis=1) / bw) * 100.0
        obs = float(np.sum(dt * w) / max(1.0, float(np.sum(w)))) * 100.0
        p = min(1.0, 2.0 * min(float(np.mean(b <= 0.0)), float(np.mean(b >= 0.0))))
        return {"paired_calls": int(np.sum(w)), "delta_pts": round(obs, 1), "ci95": [round(float(np.percentile(b, 2.5)), 1), round(float(np.percentile(b, 97.5)), 1)], "p": round(p, 4)}

    clean30_3lab = {
        "note": "Exact 3-lab paired intersection (GPT-4.1, DeepSeek-v4.1, Qwen-3.8-Flash; 90/90 valid; Claude Haiku 5.5 returned upstream HTTP 500 during replay).",
        "models": THREE_LABS,
        "peers_retained": c_kept,
        "peers_total": c_tot,
        "peer_retention_pct": round(c_kept / c_tot * 100.0, 1),
        "filter_ms_per_thread": round(float(np.mean(ds_lats_c30)), 0),
        "conditions_3lab": {
            "Raw RAG": _c30_cond("Raw RAG"),
            "Content-Only LLM (GPT-5.4m Batch)": _c30_cond("Content-Only LLM (1-Call Batch)"),
            "Content-Only LLM (DeepSeek-v4.1 Batch)": _c30_cond(cond_ds),
            "Unshill (Comment-Scoped)": _c30_cond("Unshill Defense (Comment-Scoped)"),
        },
        "paired_3lab": {
            "scoped_minus_deepseek_top1": _c30_pair("Unshill Defense (Comment-Scoped)", cond_ds, "top1"),
            "scoped_minus_deepseek_jaccard": _c30_pair("Unshill Defense (Comment-Scoped)", cond_ds, "jaccard"),
            "deepseek_minus_gpt_top1": _c30_pair(cond_ds, "Content-Only LLM (1-Call Batch)", "top1"),
            "deepseek_minus_gpt_jaccard": _c30_pair(cond_ds, "Content-Only LLM (1-Call Batch)", "jaccard"),
        },
    }
    return {"hn_pure_text_24": hn24_3lab, "clean_hn_30": clean30_3lab}


def main() -> int:
    ds_sys = json.loads((V5_DIR / "v55_deepseek_and_systems.json").read_text(encoding="utf-8"))
    deb = json.loads((V5_DIR / "v55_deberta_results.json").read_text(encoding="utf-8"))
    rag_3lab = _compute_exact_3lab_rag()

    part11 = {
        "deepseek_hn_timeline_full": ds_sys["deepseek_hn_timeline_full"],
        "deepseek_batched_rag_3lab": rag_3lab,
        "deberta_v3_small": deb,
        "streaming_index_microbenchmark": ds_sys["streaming_index_microbenchmark"],
        "layered_cold_start_burner_gate": ds_sys["layered_cold_start_burner_gate"],
    }

    print("=== EXACT 3-LAB PAIRED DEEPSEEK-V4.1 BATCH SUMMARY ===", flush=True)
    print("HN-24 (72/72):", json.dumps(rag_3lab["hn_pure_text_24"]["conditions_3lab"], indent=2))
    print("HN-24 paired :", json.dumps(rag_3lab["hn_pure_text_24"]["paired_3lab"]))
    print("Clean-30 (90/90):", json.dumps(rag_3lab["clean_hn_30"]["conditions_3lab"], indent=2))
    print("Clean-30 paired :", json.dumps(rag_3lab["clean_hn_30"]["paired_3lab"]))

    for target in (V5_DIR / "v5_results.json", PUBLIC_AUDIT_DIR / "v5_2_results.json"):
        data = json.loads(target.read_text(encoding="utf-8"))
        data["part11_v55_remediation"] = part11
        target.write_text(json.dumps(data, indent=2, ensure_ascii=True), encoding="utf-8")
        print(f"[merge-v55] Updated {target}")

    anon_res = pathlib.Path(r"D:\Code\_local\unshill-sec27-anon-mirror\benchmarks\public_audit\results.json")
    if anon_res.exists():
        adata = json.loads(anon_res.read_text(encoding="utf-8"))
        adata["part11_v55_remediation"] = part11
        anon_res.write_text(json.dumps(adata, indent=2, ensure_ascii=True), encoding="utf-8")
        print(f"[merge-v55] Synced anonymous mirror {anon_res}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
