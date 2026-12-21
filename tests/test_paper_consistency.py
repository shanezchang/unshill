"""Automated anti-drift consistency tests locking paper tables, prose, and public audit JSON."""

from __future__ import annotations

import json
import pathlib
import re
from decimal import ROUND_HALF_UP, Decimal

ROOT = pathlib.Path(__file__).resolve().parents[1]
AUDIT_PATH = ROOT / "benchmarks" / "public_audit" / "v5_0_results.json"
TABLES_PATH = ROOT / "paper" / "tables" / "results.tex"
APP_TABLES_PATH = ROOT / "paper" / "tables" / "appendix_v5.tex"
PAPER_SECTIONS = ROOT / "paper" / "sections"


def _r1(val: float) -> str:
    return str(Decimal(f"{val:.6f}").quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def _p(val: float) -> str:
    return _r1(val * 100.0)


def test_v5_public_audit_artifact_exists_and_clean() -> None:
    assert AUDIT_PATH.exists(), f"Missing public audit file: {AUDIT_PATH}"
    data = json.loads(AUDIT_PATH.read_text(encoding="utf-8"))
    assert data.get("version") == "v5.0-main-conference"
    # Verify thread-clustered CIs exist for all 6 RAG suites and bracket point estimates
    cis = data["part6_thread_clustered_rag_cis"]
    expected_suites = {
        "controlled_geo12",
        "reddit_real50",
        "reddit_pure_wild12",
        "ask_hn_replay30",
        "hn_mixed_pure_wild16",
        "hn_pure_text_wild_v5",
    }
    assert expected_suites.issubset(set(cis.keys()))
    for sk in expected_suites:
        for cond, cobj in cis[sk]["conditions"].items():
            lo, hi = cobj["srr_ci95"]
            val = cobj["srr_pct"]
            assert lo <= val + 0.1 and val <= hi + 0.1, f"CI mismatch in {sk}/{cond}: {val} not in [{lo}, {hi}]"
    # Verify exact raw-count drop on Reddit Wild-12 (16/48 -> 4/48 = 75.0%, never 75.1% double-rounded!)
    assert cis["reddit_pure_wild12"]["exact_rel_srr_drop_vs_raw_pct"] == 75.0


def test_paper_tables_and_prose_match_v5_audit_zero_drift() -> None:
    data = json.loads(AUDIT_PATH.read_text(encoding="utf-8"))
    tab_tex = TABLES_PATH.read_text(encoding="utf-8")
    app_tex = APP_TABLES_PATH.read_text(encoding="utf-8")
    exp_tex = (PAPER_SECTIONS / "06_experiments.tex").read_text(encoding="utf-8")
    appendix_prose = (PAPER_SECTIONS / "08_appendix.tex").read_text(encoding="utf-8")

    # 1. Exact Reddit Wild relative drop (75.0%, zero double-rounding drift)
    assert "75.1\\%" not in exp_tex, "Stale double-rounded 75.1% found in 06_experiments.tex (exact is 75.0%)"
    assert "75.0\\%" in exp_tex and "75.0\\%" in tab_tex

    # 2. Expanded HN exact cohort size and zero-shot FPR alignment (ROUND_HALF_UP, zero banker's-rounding drift)
    p3 = data["part3_hn_cross_platform_v5"]
    hn_n = p3["n_accounts"]
    hn_n_tex = f"{hn_n:,}".replace(",", "{,}")
    assert f"{hn_n:,}" in tab_tex or hn_n_tex in tab_tex, f"Expanded HN n={hn_n} missing from Table 5"
    assert f"{hn_n:,}" in exp_tex or hn_n_tex in exp_tex, f"Expanded HN n={hn_n} missing from 06_experiments.tex"

    hn_models = {m["model"]: m for m in p3["models"]}
    zs_fpr_str = _p(hn_models["Unshill (Zero-Shot Transfer)"]["fpr"])
    gb_f1_str = _p(hn_models["Unshill + GBDT (CV)"]["f1"])
    gb_pr_str = f"{hn_models['Unshill + GBDT (CV)']['pr_auc']:.3f}"
    assert zs_fpr_str in tab_tex and f"{zs_fpr_str}\\%" in exp_tex, (
        f"HN Zero-Shot FPR {zs_fpr_str}% drifted between Table 5 and 06_experiments.tex"
    )
    assert gb_f1_str in tab_tex and f"{gb_f1_str}\\%" in exp_tex
    assert gb_pr_str in tab_tex and gb_pr_str in exp_tex

    # 3. Appendix C GBDT hyperparameters locked verbatim
    for token in ("max\\_iter=80", "max\\_depth=3", "learning\\_rate=0.06", "min\\_samples\\_leaf=8"):
        assert token in appendix_prose, f"Missing GBDT hyperparameter {token} in 08_appendix.tex"

    # 4. Appendix v5 tables exist and carry all four required sections
    for label in (
        "\\label{tab:app-zs-ablation}",
        "\\label{tab:app-surface-strata}",
        "\\label{tab:app-matched-fpr}",
        "\\label{tab:app-advanced-adversary}",
    ):
        assert label in app_tex, f"Missing appendix table {label}"

    # 5. Strictly pure-text wild HN count aligned across Table 4, Appendix, and prose
    pt_n = data["part4c_hn_strictly_pure_text_wild_rag"]["threads_count"]
    assert f"({pt_n})" in tab_tex, f"Pure-Text Wild HN thread count ({pt_n}) missing from Table 4"
    assert str(pt_n) in exp_tex, f"Pure-Text Wild HN thread count {pt_n} missing from 06_experiments.tex"


def test_public_audit_has_zero_reddit_pii_or_raw_text() -> None:
    raw_text = AUDIT_PATH.read_text(encoding="utf-8")
    # Public audit must never contain raw Reddit post/comment bodies or unhashed Reddit u/ handles
    assert not re.search(r'"body"\s*:', raw_text), "Raw body field found in public audit JSON"
    assert not re.search(r"\bu/[A-Za-z0-9_-]{3,}\b", raw_text), "Raw Reddit u/ handle found in public audit JSON"
