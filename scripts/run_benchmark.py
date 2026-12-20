"""Reproducible experiment runner for UnshillBench baselines, ablations, and paper tables."""

from __future__ import annotations

import argparse
import pathlib

from unshill.bench import (
    render_benchmark_latex,
    render_benchmark_markdown,
    run_benchmark_suite,
    write_seed_benchmark_files,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run UnshillBench reproducible experiments.")
    parser.add_argument(
        "--bench-dir",
        type=pathlib.Path,
        default=pathlib.Path("benchmarks"),
        help="Directory containing UnshillBench JSONL files.",
    )
    parser.add_argument(
        "--out-dir",
        type=pathlib.Path,
        default=pathlib.Path("outputs/bench"),
        help="Directory for JSON, Markdown, and LaTeX paper tables.",
    )
    parser.add_argument(
        "--rebuild-seed",
        action="store_true",
        help="Regenerate deterministic UnshillBench-Seed v0.1 JSONL files before evaluating.",
    )
    args = parser.parse_args()

    if args.rebuild_seed or not (args.bench_dir / "provenance_seed_v0.1.jsonl").exists():
        write_seed_benchmark_files(args.bench_dir)

    res = run_benchmark_suite(args.bench_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "unshillbench_results.json").write_text(
        res.model_dump_json(indent=2), encoding="utf-8"
    )
    md = render_benchmark_markdown(res)
    (args.out_dir / "unshillbench_results.md").write_text(md, encoding="utf-8")
    (args.out_dir / "unshillbench_tables.tex").write_text(
        render_benchmark_latex(res), encoding="utf-8"
    )
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
