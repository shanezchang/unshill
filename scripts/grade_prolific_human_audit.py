"""Grade Prolific / independent human C1-C4 annotations and emit inter-annotator, LLM-alignment,
and human-majority subset detection re-check metrics.

Usage:
  uv run python scripts/grade_prolific_human_audit.py \
      --key outputs/paper_v5/prolific_launch_pack/prolific_private_key.json \
      --inputs outputs/paper_v5/prolific_responses/*.json \
      --oof-scores outputs/paper_v5/prolific_launch_pack/prolific_oof_scores_60.json \
      --out outputs/paper_v5/prolific_human_audit_report.json
"""

from __future__ import annotations

import argparse
import collections
import csv
import glob
import json
import pathlib
from typing import Any


def _cohen_kappa(y1: list[Any], y2: list[Any]) -> float:
    n = len(y1)
    if n == 0 or n != len(y2):
        return 0.0
    po = sum(1 for a, b in zip(y1, y2, strict=True) if a == b) / n
    c1 = collections.Counter(y1)
    c2 = collections.Counter(y2)
    cats = set(c1.keys()) | set(c2.keys())
    pe = sum((c1[c] / n) * (c2[c] / n) for c in cats)
    if abs(1.0 - pe) < 1e-12:
        return 1.0 if abs(po - 1.0) < 1e-12 else 0.0
    return (po - pe) / (1.0 - pe)


def _derive_class3(c1: bool, c3: bool) -> str:
    if c1 and c3:
        return "undisclosed_promo"
    if c1 and not c3:
        return "disclosed_founder"
    return "organic"


def _fleiss_kappa(ratings_per_item: list[list[str]], categories: list[str]) -> float:
    n_items = len(ratings_per_item)
    if n_items == 0:
        return 0.0
    n_raters = len(ratings_per_item[0])
    if n_raters < 2:
        return 0.0
    cat_idx = {c: i for i, c in enumerate(categories)}
    k = len(categories)
    mat = [[0] * k for _ in range(n_items)]
    for i, row in enumerate(ratings_per_item):
        for r in row:
            if r in cat_idx:
                mat[i][cat_idx[r]] += 1
    p_j = [sum(mat[i][j] for i in range(n_items)) / (n_items * n_raters) for j in range(k)]
    p_e = sum(p * p for p in p_j)
    p_i = [
        (sum(c * c for c in row) - n_raters) / (n_raters * (n_raters - 1))
        for row in mat
    ]
    p_bar = sum(p_i) / n_items
    if abs(1.0 - p_e) < 1e-12:
        return 1.0
    return round((p_bar - p_e) / (1.0 - p_e), 3)


def _binary_subset_metrics(y_true: list[int], scores: list[float], preds: list[int]) -> dict[str, Any]:
    tp = sum(1 for y, p in zip(y_true, preds, strict=True) if y == 1 and p == 1)
    fp = sum(1 for y, p in zip(y_true, preds, strict=True) if y == 0 and p == 1)
    fn = sum(1 for y, p in zip(y_true, preds, strict=True) if y == 1 and p == 0)
    tn = sum(1 for y, p in zip(y_true, preds, strict=True) if y == 0 and p == 0)
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    # Exact grouped-threshold step-wise Average Precision (bit-identical to sklearn average_precision_score,
    # completely invariant to tied-score ordering).
    n_pos = sum(y_true)
    pr_auc = 0.0
    if n_pos > 0:
        by_score: dict[float, list[int]] = collections.defaultdict(list)
        for s_val, y_val in zip(scores, y_true, strict=True):
            by_score[float(s_val)].append(int(y_val))
        cum_tp = 0
        cum_n = 0
        prev_rec = 0.0
        for s_val in sorted(by_score.keys(), reverse=True):
            grp = by_score[s_val]
            cum_tp += sum(grp)
            cum_n += len(grp)
            rec_k = cum_tp / n_pos
            prec_k = cum_tp / cum_n
            pr_auc += (rec_k - prev_rec) * prec_k
            prev_rec = rec_k

    return {
        "n": len(y_true),
        "n_pos": n_pos,
        "precision_pct": round(prec * 100.0, 1),
        "recall_pct": round(rec * 100.0, 1),
        "f1_pct": round(f1 * 100.0, 1),
        "pr_auc": round(pr_auc, 3),
        "fpr_pct": round(fpr * 100.0, 1),
    }


def _load_annotator_file(path: pathlib.Path) -> tuple[str, dict[str, dict[str, bool]]]:
    if path.suffix.lower() == ".json":
        obj = json.loads(path.read_text(encoding="utf-8"))
        aid = str(obj.get("annotator_id") or path.stem)
        out: dict[str, dict[str, bool]] = {}
        for row in obj.get("responses") or []:
            tid = str(row.get("task_id") or "")
            if tid and all(isinstance(row.get(k), bool) for k in ("c1", "c2", "c3", "c4")):
                out[tid] = {k: bool(row[k]) for k in ("c1", "c2", "c3", "c4")}
        return aid, out

    out = {}
    with path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            tid = str(row.get("task_id") or "").strip()
            if not tid:
                continue
            vals: dict[str, bool] = {}
            for k, alts in (
                ("c1", ("c1", "Q1_c1_promotes_product")),
                ("c2", ("c2", "Q2_c2_ownership_evidence")),
                ("c3", ("c3", "Q3_c3_undisclosed_or_spam")),
                ("c4", ("c4", "Q4_c4_organic_footprint")),
            ):
                raw = next((str(row[a]).strip().lower() for a in alts if a in row and str(row[a]).strip()), "")
                if raw in {"true", "yes", "1", "y"}:
                    vals[k] = True
                elif raw in {"false", "no", "0", "n"}:
                    vals[k] = False
            if len(vals) == 4:
                out[tid] = vals
    return path.stem, out


def _render_latex_rows(
    human_iaa: dict[str, Any],
    vs_llm: dict[str, Any],
    per_family: dict[str, Any],
    n_raters: int,
    n_cases: int,
) -> str:
    non_oai_c3 = round(sum(per_family[f]["c3_kappa"] for f in ("anthropic", "deepseek", "qwen")) / 3.0, 3)
    non_oai_3c = round(sum(per_family[f]["class3_kappa"] for f in ("anthropic", "deepseek", "qwen")) / 3.0, 3)
    return "\n".join(
        [
            f"% Auto-generated drop-in rows for Table A.1 ({n_raters} human annotators, n={n_cases} blinded cases)",
            f"{n_raters}-Human Inter-Rater Fleiss' $\\kappa$ & {human_iaa.get('c1', 0.0):.3f} & {human_iaa.get('c2', 0.0):.3f} & {human_iaa.get('c3', 0.0):.3f} & {human_iaa.get('c4', 0.0):.3f} & {human_iaa.get('class3', 0.0):.3f} \\\\",
            f"Human Maj.\\ vs.\\ 4-Family Jury ($\\kappa$) & {vs_llm['c1']['cohen_kappa']:.3f} & {vs_llm['c2']['cohen_kappa']:.3f} & {vs_llm['c3']['cohen_kappa']:.3f} & {vs_llm['c4']['cohen_kappa']:.3f} & {vs_llm['class3']['cohen_kappa']:.3f} \\\\",
            f"Human Maj.\\ vs.\\ 4-Family Jury (\\% Agr.) & {vs_llm['c1']['agreement_pct']:.1f}\\% & {vs_llm['c2']['agreement_pct']:.1f}\\% & {vs_llm['c3']['agreement_pct']:.1f}\\% & {vs_llm['c4']['agreement_pct']:.1f}\\% & {vs_llm['class3']['agreement_pct']:.1f}\\% \\\\",
            f"Human Maj.\\ vs.\\ OpenAI GPT-5.4m ($\\kappa$) & -- & -- & {per_family['openai']['c3_kappa']:.3f} & -- & {per_family['openai']['class3_kappa']:.3f} \\\\",
            f"Human Maj.\\ vs.\\ Anth./DS/Qwen Mean ($\\kappa$) & -- & -- & {non_oai_c3:.3f} & -- & {non_oai_3c:.3f} \\\\",
        ]
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Grade Prolific human C1-C4 blind annotations against attention checks, LLM jury, and OOF detectors.")
    ap.add_argument("--key", type=pathlib.Path, default=pathlib.Path("outputs/paper_v5/prolific_launch_pack/prolific_private_key.json"))
    ap.add_argument("--inputs", nargs="+", required=True, help="Paths or globs to annotator JSON/CSV files.")
    ap.add_argument("--oof-scores", type=pathlib.Path, default=None, help="Optional JSON mapping task_id/salted_id to OOF detector scores for 60-item subset re-check.")
    ap.add_argument("--min-attn-pass", type=int, default=4, help="Minimum passed gold attention checks out of 5.")
    ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path("outputs/paper_v5/prolific_human_audit_report.json"))
    args = ap.parse_args()

    key_data = json.loads(args.key.read_text(encoding="utf-8"))["tasks"]
    attn_ids = [tid for tid, meta in key_data.items() if meta["row_type"] == "attention_check"]
    eval_ids = sorted(tid for tid, meta in key_data.items() if meta["row_type"] == "blind_eval")

    files: list[pathlib.Path] = []
    for pat in args.inputs:
        matched = sorted(glob.glob(pat))
        files.extend(pathlib.Path(m) for m in (matched or [pat]))

    accepted: list[tuple[str, dict[str, dict[str, bool]]]] = []
    qc_log: list[dict[str, Any]] = []
    for fp in files:
        aid, resp = _load_annotator_file(fp)
        passed = 0
        for tid in attn_ids:
            if tid not in resp:
                continue
            r = resp[tid]
            pred3 = _derive_class3(r["c1"], r["c3"])
            if pred3 == key_data[tid]["expected_class3"]:
                passed += 1
        ok = passed >= args.min_attn_pass and len(set(eval_ids) & set(resp.keys())) >= 55
        qc_log.append({"annotator_id": aid, "file": fp.name, "attn_passed": passed, "attn_total": len(attn_ids), "eval_answered": len(set(eval_ids) & set(resp.keys())), "accepted": ok})
        if ok:
            accepted.append((aid, resp))

    print(f"[QC] Accepted {len(accepted)}/{len(files)} annotators (gate: >={args.min_attn_pass}/5 attention checks)")
    if not accepted:
        args.out.write_text(json.dumps({"qc_log": qc_log, "error": "No annotators passed QC"}, indent=2), encoding="utf-8")
        return 1

    common_eval = [tid for tid in eval_ids if all(tid in resp for _, resp in accepted)]
    human_iaa: dict[str, Any] = {}
    if len(accepted) >= 2:
        for k in ("c1", "c2", "c3", "c4"):
            rows = [[str(resp[tid][k]) for _, resp in accepted] for tid in common_eval]
            human_iaa[k] = _fleiss_kappa(rows, ["False", "True"])
        rows3 = [[_derive_class3(resp[tid]["c1"], resp[tid]["c3"]) for _, resp in accepted] for tid in common_eval]
        human_iaa["class3"] = _fleiss_kappa(rows3, ["organic", "disclosed_founder", "undisclosed_promo"])

    # Human majority vote vs 4-family LLM consensus and each individual family
    hum_maj: dict[str, dict[str, Any]] = {}
    for tid in common_eval:
        n = len(accepted)
        c1 = sum(1 for _, r in accepted if r[tid]["c1"]) * 2 >= n
        c2 = sum(1 for _, r in accepted if r[tid]["c2"]) * 2 >= n
        c3 = sum(1 for _, r in accepted if r[tid]["c3"]) * 2 >= n
        c4 = sum(1 for _, r in accepted if r[tid]["c4"]) * 2 >= n
        hum_maj[tid] = {"c1": c1, "c2": c2, "c3": c3, "c4": c4, "class3": _derive_class3(c1, c3)}

    vs_llm: dict[str, Any] = {}
    for k in ("c1", "c2", "c3", "c4", "class3"):
        yh = [hum_maj[tid][k] for tid in common_eval]
        yl = [key_data[tid]["llm_consensus"][f"maj_{k}" if k != "class3" else "maj_class3"] for tid in common_eval]
        agree = sum(1 for a, b in zip(yh, yl, strict=True) if a == b) / max(1, len(yh))
        vs_llm[k] = {"agreement_pct": round(agree * 100.0, 1), "cohen_kappa": round(float(_cohen_kappa(yh, yl)), 3)}

    per_family_vs_human: dict[str, Any] = {}
    for fam in ("openai", "anthropic", "deepseek", "qwen"):
        yh3 = [hum_maj[tid]["class3"] for tid in common_eval]
        yf3 = [key_data[tid]["llm_consensus"]["per_family"][fam]["class3"] for tid in common_eval]
        yh_c3 = [hum_maj[tid]["c3"] for tid in common_eval]
        yf_c3 = [key_data[tid]["llm_consensus"]["per_family"][fam]["c3"] for tid in common_eval]
        per_family_vs_human[fam] = {
            "class3_kappa": round(float(_cohen_kappa(yh3, yf3)), 3),
            "c3_kappa": round(float(_cohen_kappa(yh_c3, yf_c3)), 3),
            "class3_agree_pct": round(100.0 * sum(a == b for a, b in zip(yh3, yf3, strict=True)) / max(1, len(yh3)), 1),
        }

    # Optional 60-item Human-Majority Subset Detection Re-Check against frozen OOF model predictions
    subset_recheck: dict[str, Any] = {}
    if args.oof_scores and args.oof_scores.exists():
        oof_raw = json.loads(args.oof_scores.read_text(encoding="utf-8"))
        by_model: dict[str, dict[str, dict[str, Any]]] = oof_raw.get("models") or oof_raw
        for model_name, score_map in by_model.items():
            matched_tids = [
                tid
                for tid in common_eval
                if tid in score_map or key_data[tid].get("salted_id") in score_map or key_data[tid].get("author") in score_map
            ]
            if len(matched_tids) < 10:
                continue
            y_strict = [1 if hum_maj[tid]["class3"] == "undisclosed_promo" else 0 for tid in matched_tids]
            y_broad = [1 if hum_maj[tid]["c1"] else 0 for tid in matched_tids]
            sc_list, pr_list = [], []
            for tid in matched_tids:
                rec = score_map.get(tid) or score_map.get(key_data[tid].get("salted_id", "")) or score_map.get(key_data[tid].get("author", ""))
                sc_list.append(float(rec["score"]))
                pr_list.append(1 if bool(rec["pred"]) else 0)
            subset_recheck[model_name] = {
                "strict_undisclosed": _binary_subset_metrics(y_strict, sc_list, pr_list),
                "broad_promo": _binary_subset_metrics(y_broad, sc_list, pr_list),
            }

    latex_snippet = _render_latex_rows(human_iaa, vs_llm, per_family_vs_human, len(accepted), len(common_eval))
    report = {
        "n_accepted_annotators": len(accepted),
        "n_common_blind_cases": len(common_eval),
        "human_majority_class_counts": dict(collections.Counter(hum_maj[tid]["class3"] for tid in common_eval)),
        "qc_log": qc_log,
        "human_fleiss_kappa": human_iaa,
        "human_majority_vs_4family_llm": vs_llm,
        "per_family_vs_human_majority": per_family_vs_human,
        "human_subset_detection_recheck": subset_recheck,
        "latex_table_snippet": latex_snippet,
    }
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=True), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "latex_table_snippet"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
