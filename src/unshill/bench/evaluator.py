"""Metric computation (PR-AUC, ROC-AUC, HN-FPR, Cohen's kappa) and paper table formatters."""

from __future__ import annotations

import pathlib
import time

from ..analysis.entities import extract_brands, extract_churn_pairs
from ..analysis.signals import extract_tree_signals
from .baselines import ScoreFn, get_ablation_scorers, get_baseline_scorers
from .contamination import evaluate_contamination_suite
from .schema import (
    BenchmarkSuiteResult,
    ContaminationCase,
    ProvenanceCase,
    ProvenanceMetrics,
    SignalCase,
    SignalMetrics,
)


def compute_roc_auc(y_true: list[bool], y_scores: list[float]) -> float:
    """Exact rank-based ROC-AUC (handles tied scores via midranks)."""
    pos = [s for y, s in zip(y_true, y_scores, strict=True) if y]
    neg = [s for y, s in zip(y_true, y_scores, strict=True) if not y]
    if not pos or not neg:
        return 0.0
    wins = 0.0
    for ps in pos:
        for ns in neg:
            if ps > ns:
                wins += 1.0
            elif ps == ns:
                wins += 0.5
    return round(wins / (len(pos) * len(neg)), 4)


def compute_pr_auc(y_true: list[bool], y_scores: list[float]) -> float:
    """Exact Average Precision (stepwise PR-AUC)."""
    total_pos = sum(1 for y in y_true if y)
    if total_pos == 0:
        return 0.0
    paired = sorted(zip(y_scores, y_true, strict=True), key=lambda kv: -kv[0])
    tp = 0
    ap = 0.0
    for idx, (_, is_pos) in enumerate(paired, start=1):
        if is_pos:
            tp += 1
            ap += tp / idx
    return round(ap / total_pos, 4)


def compute_cohen_kappa(rater_a: list[str | int | bool], rater_b: list[str | int | bool]) -> float:
    """Inter-annotator agreement (Cohen's kappa) for double-blind UnshillBench adjudication."""
    if not rater_a or len(rater_a) != len(rater_b):
        raise ValueError("Rater lists must be non-empty and equal length.")
    n = len(rater_a)
    labels = sorted(set(rater_a) | set(rater_b), key=str)
    p_o = sum(1 for a, b in zip(rater_a, rater_b, strict=True) if a == b) / n
    p_e = sum(
        (sum(1 for a in rater_a if a == lbl) / n) * (sum(1 for b in rater_b if b == lbl) / n)
        for lbl in labels
    )
    if p_e >= 1.0:
        return 1.0
    return round((p_o - p_e) / (1.0 - p_e), 4)


def evaluate_provenance_model(
    model_name: str,
    scorer: ScoreFn,
    cases: list[ProvenanceCase],
) -> ProvenanceMetrics:
    y_true: list[bool] = []
    y_scores: list[float] = []
    tp = fp = tn = fn = 0
    linkless_pos = 0
    linkless_tp = 0
    hn_total = 0
    hn_fp = 0
    cat_total = 0
    cat_fp = 0

    t0 = time.perf_counter()
    for case in cases:
        prob, pred = scorer(case)
        truth = case.is_manipulative
        y_true.append(truth)
        y_scores.append(prob)

        if truth and pred:
            tp += 1
        elif (not truth) and pred:
            fp += 1
        elif (not truth) and (not pred):
            tn += 1
        else:
            fn += 1

        if truth and case.is_linkless:
            linkless_pos += 1
            if pred:
                linkless_tp += 1

        if case.is_hard_negative and not truth:
            hn_total += 1
            if pred:
                hn_fp += 1
            if case.label == "hard_negative_category_expert":
                cat_total += 1
                if pred:
                    cat_fp += 1

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0

    return ProvenanceMetrics(
        model_name=model_name,
        precision=round(prec, 4),
        recall=round(rec, 4),
        f1=round(f1, 4),
        pr_auc=compute_pr_auc(y_true, y_scores),
        roc_auc=compute_roc_auc(y_true, y_scores),
        linkless_recall=round(linkless_tp / max(1, linkless_pos), 4),
        hn_fpr=round(hn_fp / max(1, hn_total), 4),
        category_expert_fpr=round(cat_fp / max(1, cat_total), 4),
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        avg_latency_ms=round(elapsed_ms / max(1, len(cases)), 3),
    )


def evaluate_signal_suite(cases: list[SignalCase]) -> SignalMetrics:
    sig_tp = sig_fp = sig_fn = 0
    br_tp = br_fp = br_fn = 0
    ch_tp = ch_fp = ch_fn = 0
    traps = 0
    trap_fps = 0

    for case in cases:
        got_sigs = {s.signal_type for s in extract_tree_signals([case.comment])}
        exp_sigs = set(case.expected_signals)
        sig_tp += len(got_sigs & exp_sigs)
        sig_fp += len(got_sigs - exp_sigs)
        sig_fn += len(exp_sigs - got_sigs)

        got_brands = set(extract_brands(case.comment.body))
        exp_brands = set(case.expected_brands)
        br_tp += len(got_brands & exp_brands)
        br_fp += len(got_brands - exp_brands)
        br_fn += len(exp_brands - got_brands)

        got_pairs = {tuple(p) for p in extract_churn_pairs(case.comment.body)}
        exp_pairs = {tuple(p) for p in case.expected_churn_pairs}
        ch_tp += len(got_pairs & exp_pairs)
        ch_fp += len(got_pairs - exp_pairs)
        ch_fn += len(exp_pairs - got_pairs)

        if case.is_trap:
            traps += 1
            if got_sigs or got_brands or got_pairs:
                trap_fps += 1

    def _prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
        p = tp / max(1, tp + fp)
        r = tp / max(1, tp + fn)
        f = (2 * p * r / (p + r)) if (p + r) else 0.0
        return round(p, 4), round(r, 4), round(f, 4)

    sp, sr, sf = _prf(sig_tp, sig_fp, sig_fn)
    bp, br, bf = _prf(br_tp, br_fp, br_fn)
    _, _, cf = _prf(ch_tp, ch_fp, ch_fn)

    return SignalMetrics(
        total_cases=len(cases),
        signal_precision=sp,
        signal_recall=sr,
        signal_f1=sf,
        brand_precision=bp,
        brand_recall=br,
        brand_f1=bf,
        churn_edge_f1=cf,
        trap_fpr=round(trap_fps / max(1, traps), 4),
    )


def load_jsonl_models[T](path: pathlib.Path, model_cls: type[T]) -> list[T]:
    items: list[T] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        raw = line.strip()
        if raw:
            items.append(model_cls.model_validate_json(raw))
    return items


def run_benchmark_suite(bench_dir: pathlib.Path) -> BenchmarkSuiteResult:
    prov_cases = load_jsonl_models(bench_dir / "provenance_seed_v0.1.jsonl", ProvenanceCase)
    sig_cases = load_jsonl_models(bench_dir / "signals_seed_v0.1.jsonl", SignalCase)
    cont_cases = load_jsonl_models(bench_dir / "contamination_seed_v0.1.jsonl", ContaminationCase)

    baselines = [evaluate_provenance_model(n, fn, prov_cases) for n, fn in get_baseline_scorers()]
    ablations = [evaluate_provenance_model(n, fn, prov_cases) for n, fn in get_ablation_scorers()]
    sig_metrics = evaluate_signal_suite(sig_cases)
    cont_metrics = evaluate_contamination_suite(cont_cases)

    return BenchmarkSuiteResult(
        dataset_stats={
            "provenance_cases": len(prov_cases),
            "provenance_manipulative": sum(1 for c in prov_cases if c.is_manipulative),
            "provenance_linkless_positive": sum(1 for c in prov_cases if c.is_manipulative and c.is_linkless),
            "provenance_hard_negatives": sum(1 for c in prov_cases if c.is_hard_negative),
            "signal_cases": len(sig_cases),
            "contamination_queries": len(cont_cases),
        },
        provenance_baselines=baselines,
        provenance_ablations=ablations,
        signal_metrics=sig_metrics,
        contamination_metrics=cont_metrics,
    )


def render_benchmark_markdown(res: BenchmarkSuiteResult) -> str:
    def _pct(v: float) -> str:
        return f"{v * 100:.1f}%"

    lines = [
        f"# {res.benchmark_version} — Reproducible Experimental Results",
        "",
        f"> Cases: `{res.dataset_stats.get('provenance_cases', 0)}` provenance (`{res.dataset_stats.get('provenance_linkless_positive', 0)}` link-less positives, `{res.dataset_stats.get('provenance_hard_negatives', 0)}` hard negatives) · `{res.dataset_stats.get('signal_cases', 0)}` comment-tree signal cases · `{res.dataset_stats.get('contamination_queries', 0)}` downstream RAG contamination queries.",
        "",
        "## Table 1: Provenance Detection Baselines vs. Unshill (RQ3)",
        "",
        "| Method | Precision | Recall | F1 | PR-AUC | Link-less Recall | HN-FPR (lower better) | Latency (ms/case) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in res.provenance_baselines:
        bold = "**" if m.model_name == "Unshill (Full)" else ""
        lines.append(
            f"| {bold}{m.model_name}{bold} | {_pct(m.precision)} | {_pct(m.recall)} | "
            f"{bold}{_pct(m.f1)}{bold} | {m.pr_auc:.3f} | {_pct(m.linkless_recall)} | "
            f"{_pct(m.hn_fpr)} | {m.avg_latency_ms:.3f} |"
        )

    lines.extend(
        [
            "",
            "## Table 2: Modular Ablation Study (RQ4)",
            "",
            "| Variant | Precision | Recall | F1 | Link-less Recall | HN-FPR | Category-Expert FPR |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for m in res.provenance_ablations:
        lines.append(
            f"| {m.model_name.strip()} | {_pct(m.precision)} | {_pct(m.recall)} | {_pct(m.f1)} | "
            f"{_pct(m.linkless_recall)} | {_pct(m.hn_fpr)} | {_pct(m.category_expert_fpr)} |"
        )

    sm = res.signal_metrics
    lines.extend(
        [
            "",
            "## Table 3: Comment-Tree Signal & Entity Extraction (`SignalBench`)",
            "",
            "| Metric | Score |",
            "|---|---:|",
            f"| Tree Signal F1 (Churn / WTP / Peer Dissent) | **{_pct(sm.signal_f1)}** (P={_pct(sm.signal_precision)}, R={_pct(sm.signal_recall)}) |",
            f"| Link-less Commercial Brand F1 | **{_pct(sm.brand_f1)}** (P={_pct(sm.brand_precision)}, R={_pct(sm.brand_recall)}) |",
            f"| Directed Competitor Churn Edge F1 (`A -> B`) | **{_pct(sm.churn_edge_f1)}** |",
            f"| Hard-Negative Trap False Positive Rate (AutoMod + Prose) | **{_pct(sm.trap_fpr)}** |",
            "",
            "## Table 4: Upstream RAG Contamination Suppression (RQ2 & RQ3)",
            "",
            "| Defense Condition | Shill Comment Retention (↓) | Stealth Brand Exposure (↓) | Organic Buyer Retention (↑) | Contamination Suppression (↑) |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for c in res.contamination_metrics:
        lines.append(
            f"| {c.condition} | {c.shill_comment_retention_pct:.1f}% | {c.shill_brand_exposure_pct:.1f}% | "
            f"{c.organic_retention_pct:.1f}% | **{c.contamination_suppression_pct:.1f}%** |"
        )
    lines.append("")
    return "\n".join(lines)


def render_benchmark_latex(res: BenchmarkSuiteResult) -> str:
    """Emit publication-ready ACL/KDD booktabs LaTeX tables."""
    def _p(v: float) -> str:
        return f"{v * 100:.1f}"

    t1_rows = []
    for m in res.provenance_baselines:
        name = m.model_name.replace("&", "\\&")
        if m.model_name == "Unshill (Full)":
            t1_rows.append(
                f"\\textbf{{{name}}} & \\textbf{{{_p(m.precision)}}} & \\textbf{{{_p(m.recall)}}} & "
                f"\\textbf{{{_p(m.f1)}}} & \\textbf{{{m.pr_auc:.3f}}} & \\textbf{{{_p(m.linkless_recall)}}} & "
                f"\\textbf{{{_p(m.hn_fpr)}}} \\\\"
            )
        else:
            t1_rows.append(
                f"{name} & {_p(m.precision)} & {_p(m.recall)} & {_p(m.f1)} & "
                f"{m.pr_auc:.3f} & {_p(m.linkless_recall)} & {_p(m.hn_fpr)} \\\\"
            )

    t2_rows = []
    for m in res.provenance_ablations:
        name = m.model_name.strip().replace("&", "\\&")
        t2_rows.append(
            f"{name} & {_p(m.precision)} & {_p(m.recall)} & {_p(m.f1)} & "
            f"{_p(m.linkless_recall)} & {_p(m.hn_fpr)} & {_p(m.category_expert_fpr)} \\\\"
        )

    t4_rows = []
    for c in res.contamination_metrics:
        name = c.condition.replace("&", "\\&")
        t4_rows.append(
            f"{name} & {c.shill_comment_retention_pct:.1f}\\% & {c.shill_brand_exposure_pct:.1f}\\% & "
            f"{c.organic_retention_pct:.1f}\\% & {c.contamination_suppression_pct:.1f}\\% \\\\"
        )

    return "\n".join(
        [
            "% Auto-generated by UnshillBench — ready for ACL / EMNLP / KDD booktabs",
            "\\begin{table*}[t]",
            "\\centering",
            "\\small",
            "\\begin{tabular}{lcccccc}",
            "\\toprule",
            "\\textbf{Method} & \\textbf{Prec. (\\%)} & \\textbf{Rec. (\\%)} & \\textbf{F1 (\\%)} & \\textbf{PR-AUC} & \\textbf{Link-less Rec. (\\%)} & \\textbf{HN-FPR (\\%)$\\downarrow$} \\\\",
            "\\midrule",
            *t1_rows,
            "\\bottomrule",
            "\\end{tabular}",
            "\\caption{Provenance detection performance on UnshillBench-Seed v0.1 comparing URL, text, subreddit, and single-comment baselines against Unshill.}",
            "\\label{tab:provenance-baselines}",
            "\\end{table*}",
            "",
            "\\begin{table*}[t]",
            "\\centering",
            "\\small",
            "\\begin{tabular}{lcccccc}",
            "\\toprule",
            "\\textbf{Ablation Variant} & \\textbf{Prec. (\\%)} & \\textbf{Rec. (\\%)} & \\textbf{F1 (\\%)} & \\textbf{Link-less Rec. (\\%)} & \\textbf{HN-FPR (\\%)$\\downarrow$} & \\textbf{Cat.-Expert FPR (\\%)$\\downarrow$} \\\\",
            "\\midrule",
            *t2_rows,
            "\\bottomrule",
            "\\end{tabular}",
            "\\caption{Modular ablation study on UnshillBench-Seed v0.1 isolating link-less entity extraction, cross-thread self-claim linking, base-rate entity lift, hard-negative fan protection, and template shingling.}",
            "\\label{tab:provenance-ablations}",
            "\\end{table*}",
            "",
            "\\begin{table*}[t]",
            "\\centering",
            "\\small",
            "\\begin{tabular}{lcccc}",
            "\\toprule",
            "\\textbf{Defense Condition} & \\textbf{Shill Ret. (\\%)$\\downarrow$} & \\textbf{Stealth Brand Exp. (\\%)$\\downarrow$} & \\textbf{Organic Ret. (\\%)$\\uparrow$} & \\textbf{Suppression (\\%)$\\uparrow$} \\\\",
            "\\midrule",
            *t4_rows,
            "\\bottomrule",
            "\\end{tabular}",
            "\\caption{Upstream RAG context contamination suppression across commercial buyer-intent queries.}",
            "\\label{tab:contamination-suppression}",
            "\\end{table*}",
            "",
        ]
    )
