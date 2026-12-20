"""Run Unshill v1.1 submission-grade experiments:

1. Updated 521-account blinded wild benchmark (adds 5-fold Dense Neural MLP baseline).
2. 200-account Cross-Family Frontier LLM Adjudication Jury (two distinct frontier labs,
   transparent inter-judge Cohen's kappa, proxy ground-truth purity, non-circular evaluation
   directly on Consensus Jury labels, and 60-account blinded human calibration export).
3. 50-real-thread end-to-end 4-family frontier LLM RAG contamination trials directly over
   verbatim PostgreSQL 17 Reddit threads (600 live LLM calls).
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib

from unshill.bench.wild_eval import (
    compute_longitudinal_stats,
    evaluate_cross_family_llm_jury,
    evaluate_real_reddit_rag_contamination,
    evaluate_wild_benchmark,
)
from unshill.storage import open_store, resolve_database_target


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Unshill v1.1 submission-grade experiments.")
    parser.add_argument("--db", type=str, default=None)
    parser.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("outputs/paper_v1"))
    parser.add_argument("--cal-dir", type=pathlib.Path, default=pathlib.Path("data/unshillbench"))
    parser.add_argument("--jury-cases", type=int, default=200)
    parser.add_argument("--real-rag-threads", type=int, default=50)
    parser.add_argument("--judge-a", type=str, default="openai/gpt-5.4-mini-2026-03-17")
    parser.add_argument("--judge-b", type=str, default="anthropic/claude-haiku-5-5")
    parser.add_argument("--skip-jury", action="store_true")
    parser.add_argument("--skip-real-rag", action="store_true")
    args = parser.parse_args()

    api_key = (os.environ.get("UNSHILL_EVAL_API_KEY") or "").strip()
    base_url = (os.environ.get("UNSHILL_EVAL_BASE_URL") or "https://api.openai.com/v1").strip()
    if not api_key and (not args.skip_jury or not args.skip_real_rag):
        raise SystemExit("UNSHILL_EVAL_API_KEY is required for live frontier LLM experiments.")

    target = resolve_database_target(args.db or os.environ.get("UNSHILL_DATABASE_URL"))
    with open_store(target) as store:
        posts = store.list_posts()
        comments = store.list_comments()
        print(f"[load] backend={store.backend_name} posts={len(posts)} comments={len(comments)}", flush=True)

    longitudinal = compute_longitudinal_stats(posts, comments)
    wild_res = evaluate_wild_benchmark(posts, comments)
    print(f"[wild] dataset={wild_res.get('dataset')}", flush=True)
    for m in wild_res.get("models", []):
        print(
            f"  - {m['model']:32s} P={m['precision']*100:5.1f}% R={m['recall']*100:5.1f}% "
            f"F1={m['f1']*100:5.1f}% PR-AUC={m['pr_auc']:.3f} FPR={m['fpr']*100:4.1f}% lat={m['latency_ms_per_case']:.2f}ms",
            flush=True,
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    jury_res: dict = {}
    if not args.skip_jury:
        jury_res = evaluate_cross_family_llm_jury(
            wild_res,
            judge_a_model=args.judge_a,
            judge_b_model=args.judge_b,
            api_key=api_key,
            base_url=base_url,
            max_cases=args.jury_cases,
            calibration_export_dir=str(args.cal_dir),
        )
        (args.out_dir / "cross_family_jury_v1_1.json").write_text(
            json.dumps(jury_res, indent=2, ensure_ascii=True), encoding="utf-8"
        )
        print(
            f"[jury] n={jury_res['evaluated_accounts']} agree={jury_res['inter_judge_agreement_pct']}% "
            f"kappa={jury_res['inter_judge_cohen_kappa']} consensus={jury_res['consensus_accounts']} "
            f"proxy_agree={jury_res['proxy_vs_consensus_agreement_pct']}% proxy_kappa={jury_res['proxy_vs_consensus_kappa']}",
            flush=True,
        )
        for m in jury_res.get("models_on_consensus_jury", []):
            print(
                f"  [on-jury] {m['model']:30s} P={m['precision']*100:5.1f}% R={m['recall']*100:5.1f}% "
                f"F1={m['f1']*100:5.1f}% PR-AUC={m['pr_auc']:.3f} FPR={m['fpr']*100:4.1f}%",
                flush=True,
            )

    real_rag_res: dict = {}
    if not args.skip_real_rag:
        rag_models = [
            "openai/gpt-4.1",
            "anthropic/claude-haiku-5-5",
            "deepseek/deepseek-flash-v4.1",
            "qwen/qwen3.8-flash",
        ]
        real_rag_res = evaluate_real_reddit_rag_contamination(
            posts,
            comments,
            models=rag_models,
            api_key=api_key,
            base_url=base_url,
            max_threads=args.real_rag_threads,
        )
        (args.out_dir / "real_reddit_rag_50_v1_1.json").write_text(
            json.dumps(real_rag_res, indent=2, ensure_ascii=True), encoding="utf-8"
        )

    # Merge with existing v1.0 llm_judge & 12-query controlled GEO results
    v1_path = args.out_dir / "paper_experiments_v1.json"
    prev = json.loads(v1_path.read_text(encoding="utf-8")) if v1_path.exists() else {}
    wild_clean = {k: v for k, v in wild_res.items() if not k.startswith("sample_")}
    merged = {
        "longitudinal": longitudinal,
        "wild_benchmark": wild_clean,
        "llm_judge": prev.get("llm_judge", []),
        "multi_llm_contamination_geo12": prev.get("multi_llm_contamination", []),
        "cross_family_llm_jury": jury_res,
        "real_reddit_rag_50": real_rag_res,
    }
    (args.out_dir / "paper_experiments_v1_1.json").write_text(
        json.dumps(merged, indent=2, ensure_ascii=True), encoding="utf-8"
    )
    print(f"[done] saved merged v1.1 results -> {args.out_dir / 'paper_experiments_v1_1.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
