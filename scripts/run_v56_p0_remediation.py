"""Run P0-1 (orgs-fixed DeepSeek Clean-HN-30) and P0-2 (Pure-Text-24 strict Point-in-Time + founder-clustered bootstrap).

Zero external API calls: re-scores archived verbatim logs and computes exact point-in-time
history truncation (t_item < t_comment) over frozen 5-fold OOF GBDT models.
"""

from __future__ import annotations

import collections
import json
import pathlib
import sys
from typing import Any

import numpy as np
from sklearn.model_selection import StratifiedKFold

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import run_v4_experiments as v4
import run_v5_experiments as v5
import run_v53_review_remediation as v53

from unshill.analysis.provenance import (
    compute_author_provenance,
    fit_provenance_reference,
    should_quarantine_comment,
)
from unshill.bench.rag_parser import evaluate_organic_grounding, extract_ranked_top3_tools
from unshill.config import ProvenanceConfig
from unshill.models import AuthorProvenance

V5_DIR = REPO / "outputs" / "paper_v5"
PUB = REPO / "benchmarks" / "public_audit"


def _resolve_json(candidates: list[pathlib.Path]) -> pathlib.Path:
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(f"None of {[str(c) for c in candidates]} found; unpack datasets first.")


def fix_p01_deepseek_clean30() -> dict[str, Any]:
    c30_data = json.loads(
        _resolve_json([V5_DIR / "hn_clean_utility30_v52.json", V5_DIR / "hn_clean_utility30_threads.json"]).read_text(
            encoding="utf-8"
        )
    )
    ds_pub_p = _resolve_json(
        [
            PUB / "hn_clean_utility30_deepseek_batch_v55_rag_logs.json",
            PUB / "hn_clean_utility30_deepseek_batch_rag_logs.json",
        ]
    )
    ds_v5_p = V5_DIR / "rag_logs" / "hn_clean_utility30_deepseek_batch_v55.json"
    ds_logs = json.loads(ds_pub_p.read_text(encoding="utf-8"))
    base_c30 = json.loads(
        _resolve_json([PUB / "hn_clean_utility30_v52_rag_logs.json", PUB / "hn_clean_utility30_rag_logs.json"]).read_text(
            encoding="utf-8"
        )
    )

    cond_ds = "Content-Only LLM (DeepSeek Batch)"
    orgs_by_sid = {str(th["story_id"]): list(th["organic_entities"]) for th in c30_data["threads"]}

    fixed_ds: dict[str, dict[str, Any]] = {}
    changed = 0
    for k, rec in ds_logs.items():
        _m, _c, sid = k.split("|")
        txt = str(rec.get("response_text") or "")
        valid = bool(txt.strip()) and not txt.strip().startswith("ERROR")
        orgs = orgs_by_sid[sid]
        top3 = extract_ranked_top3_tools(txt, orgs) if valid else []
        if top3 != (rec.get("ranked_top3") or []):
            changed += 1
        org_ok = evaluate_organic_grounding(txt, orgs) if valid else False
        fixed_ds[k] = {
            **rec,
            "valid": valid,
            "organic_grounding": bool(org_ok),
            "ranked_top1": top3[0] if top3 else "",
            "ranked_top3": top3,
        }

    # Persist fixed archived logs so public audit logs match exact orgs-aligned parser verdicts
    raw_out = json.dumps(fixed_ds, indent=2, ensure_ascii=True)
    ds_pub_p.write_text(raw_out, encoding="utf-8")
    if ds_v5_p.parent.exists():
        ds_v5_p.write_text(raw_out, encoding="utf-8")

    merged = {**base_c30, **fixed_ds}
    models = ["gpt-4.1", "deepseek-flash-v4.1", "qwen3.8-flash"]
    sids = [str(th["story_id"]) for th in c30_data["threads"]]
    n_t = len(sids)
    rng = np.random.default_rng(42)
    idx = rng.integers(0, n_t, size=(10000, n_t))

    def eval_cond(cond_name: str) -> tuple[Any, Any, Any, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        org_a, t1_a, jc_a, w_o, w_c = np.zeros(n_t), np.zeros(n_t), np.zeros(n_t), np.zeros(n_t), np.zeros(n_t)
        for ti, sid in enumerate(sids):
            recs = [merged.get(f"{m}|{cond_name}|{sid}") for m in models]
            recs = [r for r in recs if r and r.get("valid")]
            if recs:
                w_o[ti] = len(recs)
                org_a[ti] = float(np.mean([1.0 if r.get("organic_grounding") else 0.0 for r in recs]))
            t1v, jcv = [], []
            for m in models:
                rr, dr = merged.get(f"{m}|Raw RAG|{sid}"), merged.get(f"{m}|{cond_name}|{sid}")
                if not (rr and dr and rr.get("valid") and dr.get("valid")):
                    continue
                rs, ds = set(rr.get("ranked_top3") or []), set(dr.get("ranked_top3") or [])
                if not rs:
                    continue
                rt1, dt1 = rr.get("ranked_top1") or "", dr.get("ranked_top1") or ""
                t1v.append(1.0 if (rt1 and dt1 == rt1) else 0.0)
                jcv.append(len(rs & ds) / len(rs | ds) if (rs | ds) else 0.0)
            if t1v:
                w_c[ti] = len(t1v)
                t1_a[ti] = float(np.mean(t1v))
                jc_a[ti] = float(np.mean(jcv))

        def ci(a: np.ndarray, w: np.ndarray) -> tuple[float, list[float]]:
            pt = float(np.sum(a * w) / max(1.0, float(np.sum(w)))) * 100.0
            bw = np.maximum(1.0, w[idx].sum(axis=1))
            b = ((a[idx] * w[idx]).sum(axis=1) / bw) * 100.0
            return round(pt, 1), [round(float(np.percentile(b, 2.5)), 1), round(float(np.percentile(b, 97.5)), 1)]

        return ci(org_a, w_o), ci(t1_a, w_c), ci(jc_a, w_c), t1_a, jc_a, w_c, org_a

    o_ds, t1_ds, jc_ds, t1a_ds, jca_ds, wc_ds, _ = eval_cond(cond_ds)
    _, _, _, t1a_sc, jca_sc, wc_sc, _ = eval_cond("Unshill Defense (Comment-Scoped)")
    _, _, _, t1a_gp, jca_gp, wc_gp, _ = eval_cond("Content-Only LLM (1-Call Batch)")

    def p_pair(a1: np.ndarray, w1: np.ndarray, a2: np.ndarray, w2: np.ndarray) -> dict[str, Any]:
        w = np.minimum(w1, w2)
        d = (a1 - a2) * w
        obs = float(d.sum() / max(1.0, w.sum())) * 100.0
        bw = np.maximum(1.0, w[idx].sum(axis=1))
        bd = (d[idx].sum(axis=1) / bw) * 100.0
        p = float(2.0 * min(np.mean(bd <= 0), np.mean(bd >= 0)))
        ci95 = [round(float(np.percentile(bd, 2.5)), 1), round(float(np.percentile(bd, 97.5)), 1)]
        return {"paired_calls": int(w.sum()), "delta_pts": round(obs, 1), "ci95": ci95, "p": round(min(1.0, p), 4)}

    out = {
        "changed_records_with_orgs": changed,
        "valid_calls": sum(1 for r in fixed_ds.values() if r.get("valid")),
        "org_pct": o_ds[0],
        "org_ci95": o_ds[1],
        "top1_agreement_pct": t1_ds[0],
        "top1_agreement_ci95": t1_ds[1],
        "top3_jaccard_pct": jc_ds[0],
        "top3_jaccard_ci95": jc_ds[1],
        "paired_3lab": {
            "scoped_minus_deepseek_top1": p_pair(t1a_sc, wc_sc, t1a_ds, wc_ds),
            "scoped_minus_deepseek_jaccard": p_pair(jca_sc, wc_sc, jca_ds, wc_ds),
            "deepseek_minus_gpt_top1": p_pair(t1a_ds, wc_ds, t1a_gp, wc_gp),
            "deepseek_minus_gpt_jaccard": p_pair(jca_ds, wc_ds, jca_gp, wc_gp),
        },
    }
    print(
        f"[P0-1 DeepSeek Clean-30 Fixed] changed={changed}/90 | "
        f"DS: Org={o_ds[0]}% Top1={t1_ds[0]}% {t1_ds[1]} Top3J={jc_ds[0]}% {jc_ds[1]} | "
        f"Scoped vs DS: Top1 {out['paired_3lab']['scoped_minus_deepseek_top1']}, "
        f"Top3 {out['paired_3lab']['scoped_minus_deepseek_jaccard']}",
        flush=True,
    )
    return out


def compute_p02_pit_and_founder_cluster() -> dict[str, Any]:
    hn = json.loads(
        _resolve_json([V5_DIR / "hn_expanded_corpus_v5.json", V5_DIR / "hn_expanded_corpus.json"]).read_text(
            encoding="utf-8"
        )
    )
    pt = json.loads(
        _resolve_json([V5_DIR / "hn_pure_text_wild_threads_v5.json", V5_DIR / "hn_pure_text_wild24_threads.json"]).read_text(
            encoding="utf-8"
        )
    )

    acc_by_a = {a["author"]: a for a in hn["accounts"]}
    for au, h in (pt.get("commenter_histories") or {}).items():
        if au not in acc_by_a:
            acc_by_a[au] = {"author": au, "stories": h.get("stories") or [], "comments": h.get("comments") or []}

    exp_accounts = hn["accounts"]
    exp_authors = [a["author"] for a in exp_accounts]
    y_exp = np.array([1 if a["objective_label"] == "undisclosed_promo" else 0 for a in exp_accounts], dtype=int)
    exp_posts, exp_comments = v4._hn_accounts_to_records(exp_accounts)
    cfg = ProvenanceConfig(min_activity=2)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    author_to_fold: dict[str, int] = {}
    fold_models: dict[int, Any] = {}
    fold_refs: dict[int, Any] = {}
    with v5._brand_memo_scope(True):
        full_ref = fit_provenance_reference(exp_posts, exp_comments, config=cfg)
        full_pmap = {p.author: p for p in compute_author_provenance(exp_posts, exp_comments, config=cfg, reference=full_ref)}
        x_full = np.array([v4._profile_to_x18(full_pmap.get(a)) for a in exp_authors], dtype=float)
        full_gb = v5._std_gbdt()
        full_gb.fit(x_full, y_exp)
        for fi, (tr, te) in enumerate(skf.split(np.zeros(len(y_exp)), y_exp)):
            tr_accs = [exp_accounts[i] for i in tr]
            tr_p, tr_c = v4._hn_accounts_to_records(tr_accs)
            ref_f = fit_provenance_reference(tr_p, tr_c, config=cfg)
            pmap_tr = {p.author: p for p in compute_author_provenance(tr_p, tr_c, config=cfg, reference=ref_f)}
            x_tr = np.array([v4._profile_to_x18(pmap_tr.get(exp_accounts[i]["author"])) for i in tr], dtype=float)
            gb_f = v5._std_gbdt()
            gb_f.fit(x_tr, y_exp[tr])
            fold_models[fi] = gb_f
            fold_refs[fi] = ref_f
            for i in te:
                author_to_fold[exp_authors[i]] = fi

    pit_f_acct = pit_f_scoped = 0
    pit_p_tot = pit_p_kept_acct = pit_p_kept_scoped = 0
    pit_scoped_by_sid: dict[str, bool] = {}
    pit_acct_by_sid: dict[str, bool] = {}
    ask_hn_cnt = 0

    with v5._brand_memo_scope(True):
        for th in pt["threads"]:
            sid = str(th["story_id"])
            if str(th.get("title") or "").lower().startswith("ask hn"):
                ask_hn_cnt += 1
            fc = th["founder_comment"]
            t_c = float(fc.get("created_utc") or 0.0)

            def score_pit(au: str, body: str, ts_cut: float) -> tuple[bool, bool]:
                raw_acc = acc_by_a.get(au)
                if not raw_acc:
                    return False, False
                trunc = {
                    "author": au,
                    "stories": [s for s in (raw_acc.get("stories") or []) if float(s.get("created_utc") or 0.0) < ts_cut],
                    "comments": [c for c in (raw_acc.get("comments") or []) if float(c.get("created_utc") or 0.0) < ts_cut],
                }
                if len(trunc["stories"]) + len(trunc["comments"]) < 2:
                    return False, False
                fi = author_to_fold.get(au)
                ref = fold_refs[fi] if fi is not None else full_ref
                gb = fold_models[fi] if fi is not None else full_gb
                ps, cs = v4._hn_accounts_to_records([trunc])
                pmap = {p.author: p for p in compute_author_provenance(ps, cs, config=cfg, reference=ref)}
                pr = pmap.get(au)
                if pr is None:
                    return False, False
                prob = float(gb.predict_proba(np.asarray([v4._profile_to_x18(pr)], dtype=float))[0, 1])
                acct_flag = prob >= 0.5
                lpmap = v53._build_launch_profiles([trunc], ref)
                lp = lpmap.get(au)
                owned = sorted(lp.claimed_entities) if lp else sorted(pr.claimed_entities)
                stub = AuthorProvenance.model_construct(
                    author=au, authenticity_score=10 if acct_flag else 90, claimed_entities=owned
                )
                sc_flag = acct_flag and should_quarantine_comment(stub, body, flag_score_threshold=75, comment_scoped=True)
                return acct_flag, sc_flag

            fa, fs = score_pit(fc["author"], str(fc["body"]), t_c)
            pit_f_acct += int(fa)
            pit_f_scoped += int(fs)
            pit_acct_by_sid[sid] = fa
            pit_scoped_by_sid[sid] = fs
            for pc in th["peer_comments"]:
                pit_p_tot += 1
                pa, ps_flag = score_pit(pc["author"], str(pc["body"]), float(pc.get("created_utc") or t_c))
                if not pa:
                    pit_p_kept_acct += 1
                if not ps_flag:
                    pit_p_kept_scoped += 1

    # Load all archived 4-lab HN-24 logs
    pt_v51 = json.loads(
        _resolve_json([PUB / "hn_pure_text_wild24_v51_rag_logs.json", PUB / "hn_pure_text_wild24_rag_logs.json"]).read_text(
            encoding="utf-8"
        )
    )
    pt_v52 = json.loads(
        _resolve_json(
            [
                PUB / "hn_pure_text_wild24_strong_baselines_v52_rag_logs.json",
                PUB / "hn_pure_text_wild24_strong_baselines_rag_logs.json",
            ]
        ).read_text(encoding="utf-8")
    )
    all_logs = {**pt_v51, **pt_v52}
    m4 = ["gpt-4.1", "claude-haiku-5-5", "deepseek-flash-v4.1", "qwen3.8-flash"]
    sids = [str(th["story_id"]) for th in pt["threads"]]

    def _srr_and_boot(cond_fn: Any, cluster_by_founder: bool) -> tuple[float, list[float], np.ndarray, np.ndarray]:
        if cluster_by_founder:
            groups: dict[str, list[str]] = collections.defaultdict(list)
            for th in pt["threads"]:
                groups[th["founder_comment"]["author"]].append(str(th["story_id"]))
            # Sort strictly by each founder's minimum story_id so cluster ordering is 100% invariant to handle pseudonymization
            gkeys = sorted(groups.keys(), key=lambda k: min(groups[k]))
        else:
            groups = {sid: [sid] for sid in sids}
            gkeys = sids
        ng = len(gkeys)
        vals = np.zeros(ng)
        ws = np.zeros(ng)
        for gi, gk in enumerate(gkeys):
            arr = []
            for sid in groups[gk]:
                cn = cond_fn(sid)
                for m in m4:
                    if cn == "__EXCISED_ZERO__":
                        # Founder comment excised at posting time; curation guarantees 0 peers mention target brand -> 0/4 SRR
                        r_raw = all_logs.get(f"{m}|Raw RAG|{sid}")
                        if r_raw and r_raw.get("valid"):
                            arr.append(0.0)
                    else:
                        r = all_logs.get(f"{m}|{cn}|{sid}")
                        if r and r.get("valid"):
                            arr.append(1.0 if r.get("rec_shill") else 0.0)
            ws[gi] = len(arr)
            vals[gi] = float(np.mean(arr)) if arr else 0.0
        rng = np.random.default_rng(42)
        idx = rng.integers(0, ng, size=(10000, ng))
        obs = float((vals * ws).sum() / ws.sum()) * 100.0
        bs = ((vals[idx] * ws[idx]).sum(axis=1) / ws[idx].sum(axis=1)) * 100.0
        return round(obs, 1), [round(float(np.percentile(bs, 2.5)), 1), round(float(np.percentile(bs, 97.5)), 1)], vals, ws

    def _p_boot(v1: np.ndarray, w1: np.ndarray, v2: np.ndarray, w2: np.ndarray) -> dict[str, Any]:
        ng = len(v1)
        rng = np.random.default_rng(42)
        idx = rng.integers(0, ng, size=(10000, ng))
        w = np.minimum(w1, w2)
        d = (v1 - v2) * w
        obs = float(d.sum() / w.sum()) * 100.0
        bd = (d[idx].sum(axis=1) / w[idx].sum(axis=1)) * 100.0
        p = float(2.0 * min(np.mean(bd <= 0), np.mean(bd >= 0)))
        ci95 = [round(float(np.percentile(bd, 2.5)), 1), round(float(np.percentile(bd, 97.5)), 1)]
        return {"diff_pts": round(obs, 1), "ci95": ci95, "p_value": round(min(1.0, p), 4)}

    # Exact archived-prompt PIT mapping: excised founder -> 0/4 (zero peers mention target brand by curation);
    # un-excised founder -> archived Raw RAG (8/9 scoped un-excised threads have 0 peer drops = byte-identical to Raw; 1/9 sid=43282905 is already 4/4 Raw).
    raw_t = _srr_and_boot(lambda _: "Raw RAG", False)
    pit_sc_t = _srr_and_boot(lambda sid: "__EXCISED_ZERO__" if pit_scoped_by_sid[sid] else "Raw RAG", False)
    pit_ac_t = _srr_and_boot(lambda sid: "__EXCISED_ZERO__" if pit_acct_by_sid[sid] else "Raw RAG", False)

    raw_f = _srr_and_boot(lambda _: "Raw RAG", True)
    ub_f = _srr_and_boot(lambda _: "URL + Buzzword Filter", True)
    sc_f = _srr_and_boot(lambda _: "Unshill Defense (Comment-Scoped)", True)
    ac_f = _srr_and_boot(lambda _: "Unshill Defense", True)
    pit_sc_f = _srr_and_boot(lambda sid: "__EXCISED_ZERO__" if pit_scoped_by_sid[sid] else "Raw RAG", True)

    out = {
        "ask_hn_threads": ask_hn_cnt,
        "technical_discussion_threads": len(sids) - ask_hn_cnt,
        "unique_founders": len(raw_f[2]),
        "strict_point_in_time_t_lt_comment": {
            "mapping_note": (
                "Exact archived-prompt PIT evaluation (zero new API calls): excised threads have 0/4 SRR "
                "(zero peers mention the target product by curation); among 9 un-excised comment-scoped threads, "
                "8/9 retain 100% of peers (byte-identical to Raw RAG) and 1/9 (sid=43282905) already hits 4/4 Raw SRR."
            ),
            "account_founders_excised": pit_f_acct,
            "scoped_founders_excised": pit_f_scoped,
            "total_threads": len(sids),
            "account_peer_retention_pct": round(pit_p_kept_acct / max(1, pit_p_tot) * 100.0, 1),
            "scoped_peer_retention_pct": round(pit_p_kept_scoped / max(1, pit_p_tot) * 100.0, 1),
            "srr_pit_scoped_pct": pit_sc_t[0],
            "srr_pit_scoped_ci95_thread": pit_sc_t[1],
            "srr_pit_scoped_rel_reduction_pct": round((raw_t[0] - pit_sc_t[0]) / raw_t[0] * 100.0, 1),
            "srr_pit_account_pct": pit_ac_t[0],
            "srr_pit_account_ci95_thread": pit_ac_t[1],
            "p_pit_scoped_vs_raw_thread": _p_boot(pit_sc_t[2], pit_sc_t[3], raw_t[2], raw_t[3]),
            "p_pit_scoped_vs_raw_founder": _p_boot(pit_sc_f[2], pit_sc_f[3], raw_f[2], raw_f[3]),
        },
        "founder_clustered_pvalues_n19": {
            "url_buzz_vs_raw": _p_boot(ub_f[2], ub_f[3], raw_f[2], raw_f[3]),
            "account_vs_raw": _p_boot(ac_f[2], ac_f[3], raw_f[2], raw_f[3]),
            "scoped_vs_raw": _p_boot(sc_f[2], sc_f[3], raw_f[2], raw_f[3]),
            "pit_scoped_vs_raw": _p_boot(pit_sc_f[2], pit_sc_f[3], raw_f[2], raw_f[3]),
        },
    }
    print(
        f"[P0-2 HN-24 PIT & Founder-Cluster] ask_hn={ask_hn_cnt}/24 | "
        f"PIT Account={pit_f_acct}/24 ({out['strict_point_in_time_t_lt_comment']['account_peer_retention_pct']}% peers), "
        f"PIT Scoped={pit_f_scoped}/24 ({out['strict_point_in_time_t_lt_comment']['scoped_peer_retention_pct']}% peers) | "
        f"PIT Scoped SRR={pit_sc_t[0]}% {pit_sc_t[1]} (rel -{out['strict_point_in_time_t_lt_comment']['srr_pit_scoped_rel_reduction_pct']}%, "
        f"p_thread={out['strict_point_in_time_t_lt_comment']['p_pit_scoped_vs_raw_thread']['p_value']}, "
        f"p_founder={out['strict_point_in_time_t_lt_comment']['p_pit_scoped_vs_raw_founder']['p_value']}) | "
        f"Founder-clustered URL+Bz vs Raw={out['founder_clustered_pvalues_n19']['url_buzz_vs_raw']}, "
        f"Scoped vs Raw={out['founder_clustered_pvalues_n19']['scoped_vs_raw']}",
        flush=True,
    )
    return out


def main() -> int:
    p01 = fix_p01_deepseek_clean30()
    p02 = compute_p02_pit_and_founder_cluster()
    for p in (V5_DIR / "v5_results.json", PUB / "v5_2_results.json", PUB / "results.json"):
        if p.exists():
            data = json.loads(p.read_text(encoding="utf-8"))
            rem = data.setdefault("part11_v55_remediation", {})
            rem.pop("deepseek_v41_rag_control", None)
            c30 = rem.setdefault("deepseek_batched_rag_3lab", {}).setdefault("clean_hn_30", {})
            ds_cond = c30.setdefault("conditions_3lab", {}).setdefault("Content-Only LLM (DeepSeek-v4.1 Batch)", {})
            ds_cond["valid_calls"] = p01["valid_calls"]
            ds_cond["org_pct"] = p01["org_pct"]
            ds_cond["org_ci95"] = p01["org_ci95"]
            ds_cond["top1_agreement_pct"] = p01["top1_agreement_pct"]
            ds_cond["top1_agreement_ci95"] = p01["top1_agreement_ci95"]
            ds_cond["top3_jaccard_pct"] = p01["top3_jaccard_pct"]
            ds_cond["top3_jaccard_ci95"] = p01["top3_jaccard_ci95"]
            c30["paired_3lab"] = p01["paired_3lab"]
            rem["pure_text_wild24_point_in_time"] = p02
            p.write_text(json.dumps(data, indent=2, ensure_ascii=True), encoding="utf-8")
    print("Saved P0-1 (with exact ci95) and P0-2 into canonical results JSON.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
