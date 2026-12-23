"""Standalone offline reproduction of the public zero-LLM Hacker News benchmark.

Reproduces offline with zero Reddit credentials, zero PostgreSQL database, and zero LLM API keys:
  1. Expanded HN Full (n=1,653) & Founders-Only (n=1,033) strictly inductive 5-fold CV (Table 5).
  2. Deterministic rescoring of all public verbatim Hacker News RAG transcripts (Ask HN Replay-30,
     Wild HN Mixed-16, Wild HN Pure-Text-24 + strong/comment-scoped baselines, and Clean-HN-30)
     using ``unshill.bench.rag_parser`` with thread-clustered 95% bootstrap CIs (Tables 4, 6, A.7, A.8).
  3. Optional ``--ablations`` flag reproducing all 7 identical-graph inductive HN GBDT CV ablations
     across Full (n=1,653) and Founders-Only (n=1,033) (Table 3).

Usage:
    uv run python benchmarks/public_audit/hn_datasets/unpack_hn_datasets.py
    uv run --extra research python scripts/reproduce_public_hn_offline.py [--ablations]
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "src"))

import run_v4_experiments as v4
import run_v5_experiments as v5

from unshill.bench.rag_parser import evaluate_organic_grounding, extract_ranked_top3_tools
from unshill.config import ProvenanceConfig


def _r1(val: float) -> str:
    return str(Decimal(f"{val:.6f}").quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def _r3(val: float) -> str:
    return str(Decimal(f"{val:.6f}").quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))


def _eval_cohort(
    title: str,
    authors: list[str],
    y: np.ndarray,
    posts: list[Any],
    comments: list[Any],
) -> np.ndarray:
    p_by_a: dict[str, list[Any]] = {a: [] for a in authors}
    c_by_a: dict[str, list[Any]] = {a: [] for a in authors}
    for p in posts:
        if p.author in p_by_a:
            p_by_a[p.author].append(p)
    for c in comments:
        if c.author in c_by_a:
            c_by_a[c.author].append(c)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cfg = ProvenanceConfig(min_activity=2, flag_score_threshold=75)
    res = v5._inductive_cv_unshill(authors, y, posts, comments, cfg, skf, measure_cold_latency=False)

    own_sids = {a: {p.id for p in p_by_a[a]} for a in authors}
    tp_text = [
        "\n".join([c.body[:400] for c in c_by_a[a] if c.link_id not in own_sids[a]][:15])
        for a in authors
    ]
    oof_tfidf = np.zeros(len(authors))
    for tr_idx, te_idx in skf.split(np.zeros(len(authors)), y):
        tf = make_pipeline(
            TfidfVectorizer(max_features=2000, ngram_range=(1, 2), sublinear_tf=True),
            LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000),
        )
        tf.fit([tp_text[i] for i in tr_idx], y[tr_idx])
        oof_tfidf[te_idx] = tf.predict_proba([tp_text[i] for i in te_idx])[:, 1]

    print(f"\n{title:34s} {'F1%':>6s} {'PR':>7s} {'Bal%':>6s} {'FPR%':>6s} {'R@5%':>6s}")
    print("-" * 70)
    for name, sc, preds in (
        ("Unshill (Zero-Shot Transfer)", res["oof_zs_prob"], res["oof_zs_pred"]),
        ("TF-IDF + LogReg (CV)", oof_tfidf, (oof_tfidf >= 0.50).astype(int)),
        ("Unshill + LogReg (CV)", res["oof_lr"], (res["oof_lr"] >= 0.50).astype(int)),
        ("Unshill + GBDT (CV)", res["oof_gb"], (res["oof_gb"] >= 0.50).astype(int)),
    ):
        m = v4._exact_metrics(name, [bool(v) for v in y], sc.tolist(), [bool(p) for p in preds], 0.0)
        mf = v5._matched_fpr_operating_points(y, sc)
        print(
            f"{name:34s} {_r1(m['f1'] * 100):>6s} {_r3(m['pr_auc']):>7s} "
            f"{_r1(m['balanced_acc'] * 100):>6s} {_r1(m['fpr'] * 100):>6s} {_r1(mf['fpr_5']['recall_pct']):>6s}"
        )
    return res["oof_gb"]


def _verify_public_rag_logs(audit_dir: pathlib.Path) -> None:
    print("\n=== OFFLINE PUBLIC HN RAG LOG VERIFICATION (unshill.bench.rag_parser) ===")
    log_specs = [
        ("Ask HN Replay-30", ["ask_hn_controlled_replay_rag_logs.json", "ask_hn_controlled_replay_v43_rag_logs.json"]),
        ("Wild HN Mixed-16", ["hn_mixed_wild16_rag_logs.json", "hn_mixed_pure_wild16_v51_rag_logs.json"]),
        ("Wild HN Pure-Text-24", ["hn_pure_text_wild24_rag_logs.json", "hn_pure_text_wild24_v51_rag_logs.json"]),
    ]
    for label, candidates in log_specs:
        lp = next((audit_dir / c for c in candidates if (audit_dir / c).exists()), None)
        if lp is None:
            print(f"  [skip] {label}: log not found")
            continue
        cache = json.loads(lp.read_text(encoding="utf-8"))
        iids = sorted({k.split("|")[2] for k in cache})
        ci = v5._thread_clustered_rag_ci(cache, iids)
        rc = ci["conditions"]["Raw RAG"]
        uc = ci["conditions"]["URL + Buzzword Filter"]
        dc = ci["conditions"]["Unshill Defense"]
        print(
            f"  {label:22s} (n={ci['n_threads']:2d}): Raw={rc['srr_pct']:4.1f}% -> "
            f"URL+Bz={uc['srr_pct']:4.1f}% -> Unshill={dc['srr_pct']:4.1f}% "
            f"(-{ci['exact_rel_srr_drop_vs_raw_pct']:.1f}%, p={ci['paired_deltas']['unshill_minus_raw']['p_srr']:.4f})"
        )

    # Strong baselines + Comment-Scoped on HN-24
    sb_lp = next(
        (
            audit_dir / c
            for c in ("hn_pure_text_wild24_strong_baselines_rag_logs.json", "hn_pure_text_wild24_strong_baselines_v52_rag_logs.json")
            if (audit_dir / c).exists()
        ),
        None,
    )
    if sb_lp is not None:
        sb = json.loads(sb_lp.read_text(encoding="utf-8"))
        for cond in (
            "Allowlisted URL + Buzzword Filter",
            "Defensive System Prompt",
            "Content-Only LLM Filter",
            "Content-Only LLM (1-Call Batch)",
            "Unshill Defense (Comment-Scoped)",
        ):
            recs = [v for k, v in sb.items() if k.split("|")[1] == cond and v.get("valid")]
            if recs:
                srr = 100.0 * sum(1 for r in recs if r.get("rec_shill")) / len(recs)
                org = 100.0 * sum(1 for r in recs if r.get("org_grounded")) / len(recs)
                print(f"  HN-24 {cond:34s}: valid={len(recs):3d} | SRR={srr:4.1f}% | Org={org:4.1f}%")

    # Clean-HN-30 parser re-verification (passing thread organic_entities for exact canonical matching)
    cl_lp = next(
        (
            audit_dir / c
            for c in ("hn_clean_utility30_rag_logs.json", "hn_clean_utility30_v52_rag_logs.json")
            if (audit_dir / c).exists()
        ),
        None,
    )
    cl_threads_p = next(
        (
            p
            for p in (
                REPO / "outputs" / "paper_v5" / "hn_clean_utility30_threads.json",
                REPO / "outputs" / "paper_v5" / "hn_clean_utility30_v52.json",
            )
            if p.exists()
        ),
        None,
    )
    orgs_by_sid: dict[str, list[str]] = {}
    if cl_threads_p is not None:
        cl_th_data = json.loads(cl_threads_p.read_text(encoding="utf-8"))
        orgs_by_sid = {
            str(th["story_id"]): list(th.get("organic_entities") or [])
            for th in (cl_th_data.get("threads") or [])
        }
    if cl_lp is not None:
        cl = json.loads(cl_lp.read_text(encoding="utf-8"))
        for cond in (
            "Raw RAG",
            "URL + Buzzword Filter",
            "Allowlisted URL + Buzzword Filter",
            "Content-Only LLM Filter",
            "Content-Only LLM (1-Call Batch)",
            "Unshill Defense",
            "Unshill Defense (Comment-Scoped)",
        ):
            recs = [(k, v) for k, v in cl.items() if k.split("|")[1] == cond and v.get("valid")]
            if recs:
                # Re-verify parser output consistency on verbatim responses
                re_ok = 0
                for k, r in recs:
                    sid = k.split("|")[2]
                    top3 = extract_ranked_top3_tools(
                        str(r.get("response_text", "")),
                        known_entities=orgs_by_sid.get(sid) or None,
                    )
                    if top3 == list(r.get("ranked_top3") or []):
                        re_ok += 1
                org = 100.0 * sum(1 for _, r in recs if r.get("organic_grounding")) / len(recs)
                print(f"  Clean-HN-30 {cond:34s}: valid={len(recs):3d} | Org={org:4.1f}% | parser_match={re_ok}/{len(recs)}")
    _ = evaluate_organic_grounding


def main() -> int:
    ap = argparse.ArgumentParser(description="Offline reproduction of public Hacker News benchmarks and RAG logs.")
    ap.add_argument("--ablations", action="store_true", help="Also reproduce all 7 Table 3 inductive HN GBDT CV ablations.")
    args = ap.parse_args()

    corpus_path = next(
        (
            p
            for p in (
                REPO / "outputs" / "paper_v5" / "hn_expanded_corpus_v5.json",
                REPO / "outputs" / "paper_v5" / "hn_expanded_corpus.json",
            )
            if p.exists()
        ),
        None,
    )
    if corpus_path is None:
        print("Missing unpacked HN corpus. Run benchmarks/public_audit/hn_datasets/unpack_hn_datasets.py first.")
        return 1

    data = json.loads(corpus_path.read_text(encoding="utf-8"))
    accounts = data["accounts"]
    authors = [a["author"] for a in accounts]
    y_full = np.asarray([1 if a["objective_label"] == "undisclosed_promo" else 0 for a in accounts], dtype=int)
    posts, comments = v4._hn_accounts_to_records(accounts)

    print(f"Loaded {len(accounts):,} public HN accounts ({len(posts):,} stories + {len(comments):,} comments)")
    t0 = time.perf_counter()
    oof_full = _eval_cohort("Model (Full HN n=1,653)", authors, y_full, posts, comments)

    # Standalone Founders-Only (n=1,033) strictly inside its own 1,033-author graph
    fnd_accs = [a for a in accounts if a["objective_label"] != "organic"]
    fnd_authors = [a["author"] for a in fnd_accs]
    y_fnd = np.asarray([1 if a["objective_label"] == "undisclosed_promo" else 0 for a in fnd_accs], dtype=int)
    fnd_posts, fnd_comments = v4._hn_accounts_to_records(fnd_accs)
    oof_fnd = _eval_cohort("Model (Founders-Only n=1,033)", fnd_authors, y_fnd, fnd_posts, fnd_comments)

    if args.ablations:
        print("\n=== TABLE 3: IDENTICAL-GRAPH INDUCTIVE HN GBDT CV ABLATIONS ===")
        v5._supervised_gbdt_ablation_inductive("HN-Full", authors, [bool(v) for v in y_full], posts, comments, oof_full)
        v5._supervised_gbdt_ablation_inductive("HN-Founders", fnd_authors, [bool(v) for v in y_fnd], fnd_posts, fnd_comments, oof_fnd)

    _verify_public_rag_logs(REPO / "benchmarks" / "public_audit")
    print(f"\n[DONE] Offline public HN reproduction completed in {time.perf_counter() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
