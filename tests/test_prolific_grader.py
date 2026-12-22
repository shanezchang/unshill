"""Unit tests for the Prolific human-audit attention-check QC gate and kappa grader."""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys


def test_prolific_grader_filters_failed_attention_and_computes_kappas(tmp_path: pathlib.Path) -> None:
    key_tasks: dict[str, dict] = {}
    for i in range(1, 6):
        tid = f"A{i:02d}"
        key_tasks[tid] = {
            "row_type": "attention_check",
            "key_id": f"ATTN_{i:02d}",
            "expected_c1": i <= 2,
            "expected_c2": False,
            "expected_c3": i <= 2,
            "expected_c4": i > 2,
            "expected_class3": "undisclosed_promo" if i <= 2 else "organic",
        }
    for i in range(1, 61):
        tid = f"T{i:02d}"
        is_und = i <= 20
        is_dis = 20 < i <= 40
        c1 = is_und or is_dis
        c2 = is_dis
        c3 = is_und
        c4 = not c1
        cls3 = "undisclosed_promo" if is_und else ("disclosed_founder" if is_dis else "organic")
        fam_rec = {"c1": c1, "c2": c2, "c3": c3, "c4": c4, "class3": cls3}
        key_tasks[tid] = {
            "row_type": "blind_eval",
            "salted_id": f"salt_{i:02d}",
            "llm_consensus": {
                "maj_c1": c1,
                "maj_c2": c2,
                "maj_c3": c3,
                "maj_c4": c4,
                "maj_class3": cls3,
                "per_family": {f: fam_rec for f in ("openai", "anthropic", "deepseek", "qwen")},
            },
        }

    key_p = tmp_path / "key.json"
    key_p.write_text(json.dumps({"tasks": key_tasks}), encoding="utf-8")

    # Good annotator 1 & 2 pass 5/5 attention checks; bad annotator 3 fails all 5
    def _make_resp(aid: str, pass_attn: bool, flip_one: bool = False) -> pathlib.Path:
        rows = []
        for tid, meta in key_tasks.items():
            if meta["row_type"] == "attention_check":
                ok = pass_attn
                c1 = meta["expected_c1"] if ok else (not meta["expected_c1"])
                c3 = meta["expected_c3"] if ok else (not meta["expected_c3"])
                rows.append({"task_id": tid, "c1": c1, "c2": False, "c3": c3, "c4": not c1})
            else:
                lc = meta["llm_consensus"]
                c3 = (not lc["maj_c3"]) if (flip_one and tid == "T01") else lc["maj_c3"]
                rows.append({"task_id": tid, "c1": lc["maj_c1"], "c2": lc["maj_c2"], "c3": c3, "c4": lc["maj_c4"]})
        p = tmp_path / f"{aid}.json"
        p.write_text(json.dumps({"annotator_id": aid, "responses": rows}), encoding="utf-8")
        return p

    f1 = _make_resp("rater_1", True)
    f2 = _make_resp("rater_2", True, flip_one=True)
    f3 = _make_resp("spam_rater", False)
    oof_p = tmp_path / "oof_scores.json"
    oof_p.write_text(
        json.dumps(
            {
                "models": {
                    "Unshill + GBDT (CV)": {
                        f"T{i:02d}": {"score": 0.9 if i <= 20 else 0.1, "pred": i <= 20}
                        for i in range(1, 61)
                    },
                    "TF-IDF + LogReg (CV)": {
                        f"T{i:02d}": {"score": 0.8 if i <= 10 else 0.2, "pred": i <= 10}
                        for i in range(1, 61)
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    out_p = tmp_path / "report.json"

    script = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "grade_prolific_human_audit.py"
    res = subprocess.run(
        [
            sys.executable,
            str(script),
            "--key",
            str(key_p),
            "--inputs",
            str(f1),
            str(f2),
            str(f3),
            "--oof-scores",
            str(oof_p),
            "--out",
            str(out_p),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"grader failed: {res.stderr}"
    assert "[QC] Accepted 2/3 annotators" in res.stdout
    rep = json.loads(out_p.read_text(encoding="utf-8"))
    assert rep["n_accepted_annotators"] == 2
    assert rep["n_common_blind_cases"] == 60
    assert rep["human_fleiss_kappa"]["c1"] == 1.0
    assert rep["human_fleiss_kappa"]["class3"] > 0.95
    assert rep["human_majority_vs_4family_llm"]["class3"]["cohen_kappa"] == 1.0
    assert rep["human_subset_detection_recheck"]["Unshill + GBDT (CV)"]["strict_undisclosed"]["f1_pct"] == 100.0
    assert rep["human_subset_detection_recheck"]["TF-IDF + LogReg (CV)"]["strict_undisclosed"]["recall_pct"] == 50.0
    assert "Inter-Rater Fleiss" in rep["latex_table_snippet"]


def test_prolific_grader_tied_score_pr_auc_invariant_to_order() -> None:
    import importlib.util

    script = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "grade_prolific_human_audit.py"
    spec = importlib.util.spec_from_file_location("grade_prolific_human_audit", script)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    m1 = mod._binary_subset_metrics([1, 1, 0, 0], [0.5, 0.5, 0.5, 0.5], [1, 1, 1, 1])
    m2 = mod._binary_subset_metrics([0, 0, 1, 1], [0.5, 0.5, 0.5, 0.5], [1, 1, 1, 1])
    assert m1["pr_auc"] == 0.5
    assert m2["pr_auc"] == 0.5
