"""Automated anti-drift consistency tests locking paper tables, prose, and public audit JSON."""

from __future__ import annotations

import json
import pathlib
import re
from decimal import ROUND_HALF_UP, Decimal

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
AUDIT_DIR = ROOT / "benchmarks" / "public_audit"
AUDIT_PATH = (
    AUDIT_DIR / "v5_2_results.json"
    if (AUDIT_DIR / "v5_2_results.json").exists()
    else AUDIT_DIR / "results.json"
)
TABLES_PATH = ROOT / "paper" / "tables" / "results.tex"
APP_TABLES_PATH = ROOT / "paper" / "tables" / "appendix_v5.tex"
PAPER_SECTIONS = ROOT / "paper" / "sections"


def _r1(val: float) -> str:
    return str(Decimal(f"{val:.6f}").quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def _r3(val: float) -> str:
    return str(Decimal(f"{val:.6f}").quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))


def _p(val: float) -> str:
    return _r1(val * 100.0)


def test_v5_public_audit_artifact_exists_and_clean() -> None:
    assert AUDIT_PATH.exists(), f"Missing public audit file: {AUDIT_PATH}"
    data = json.loads(AUDIT_PATH.read_text(encoding="utf-8"))
    assert data.get("version") == "v5.2-forensic-inductive-complete"

    # Verify thread-clustered CIs exist for all RAG suites and bracket point estimates
    cis = data["part6_thread_clustered_rag_cis"]
    expected_suites = {
        "controlled_geo12",
        "reddit_real50",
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

    # Verify identical-graph dead invariants on HN Full & Founders-Only yield EXACT 0.0 delta (p=1.0)
    p3 = data["part3_hn_cross_platform_v5"]
    for track_key in ("gbdt_ablations_full", "gbdt_ablations_founders"):
        by_var = {r["variant"]: r for r in p3[track_key]}
        for dead in ("w/o Temporal Shift (JS)", "w/o Community / Fan Guard"):
            assert by_var[dead]["delta_f1_pts"] == 0.0, f"{track_key} {dead} delta_f1 != 0.0"
            assert by_var[dead]["delta_prauc"] == 0.0, f"{track_key} {dead} delta_prauc != 0.0"
            assert by_var[dead]["p_f1"] == 1.0, f"{track_key} {dead} p_f1 != 1.0"

    # Verify platform-native Show HN prefix upper-bound ablation exists separately from platform-agnostic primary Table 5
    assert "platform_native_show_hn_prefix_ablation" in p3
    assert p3["platform_native_show_hn_prefix_ablation"]["gbdt"]["f1"] > 0.80

    # Verify zero drift between part4c net_yield and part9 filter_yield on HN-24
    ny_gb = data["part4c_hn_strictly_pure_text_wild_rag"]["net_yield"]["unshill_gbdt_oof"]
    fy_gb = data["part9_strong_rag_baselines"]["hn_pure_text_wild24"]["filter_yield"]["Unshill Defense"]
    assert fy_gb["shill_excision_pct"] == ny_gb["excision_pct"], "part9 HN-24 shill_excision_pct drifted from part4c"
    assert fy_gb["peer_retention_pct"] == ny_gb["peer_retention_pct"], "part9 HN-24 peer_retention_pct drifted from part4c"

    # Verify inductive error anatomy & adaptive curve k=0 match Table 2 Track A-Strict GBDT exactly
    p1 = data["part1_unified_track_a"]
    s_gb = next(m for m in p1["strict_regime"]["models"] if m["model"] == "Unshill + GBDT (CV)")
    ea = p1["error_anatomy"]
    assert ea["total_fn"] == s_gb["fn"], f"error_anatomy total_fn {ea['total_fn']} != Table 2 fn {s_gb['fn']}"
    assert ea["total_fp"] == s_gb["fp"], f"error_anatomy total_fp {ea['total_fp']} != Table 2 fp {s_gb['fp']}"
    k0_gb = p1["adaptive_adversary_curve"]["strategies"]["aged_prepend_pivot"][0]["gbdt_recall_pct"]
    assert k0_gb == round(s_gb["recall"] * 100.0, 1), f"adaptive k=0 {k0_gb} != Table 2 recall {s_gb['recall']*100:.1f}"

    # Verify public verbatim HN RAG logs exist under either main-repo or clean anonymous-mirror names
    assert (
        (AUDIT_DIR / "hn_pure_text_wild24_strong_baselines_v52_rag_logs.json").exists()
        or (AUDIT_DIR / "hn_pure_text_wild24_strong_baselines_rag_logs.json").exists()
    )
    assert (
        (AUDIT_DIR / "hn_clean_utility30_v52_rag_logs.json").exists()
        or (AUDIT_DIR / "hn_clean_utility30_rag_logs.json").exists()
    )


def test_paper_tables_and_prose_match_v5_audit_zero_drift() -> None:
    if not TABLES_PATH.exists():
        pytest.skip("Manuscript LaTeX source omitted from anonymous code artifact")
    data = json.loads(AUDIT_PATH.read_text(encoding="utf-8"))
    tab_tex = TABLES_PATH.read_text(encoding="utf-8")
    app_tex = APP_TABLES_PATH.read_text(encoding="utf-8")
    abs_tex = (PAPER_SECTIONS / "00_abstract.tex").read_text(encoding="utf-8")
    exp_tex = (PAPER_SECTIONS / "06_experiments.tex").read_text(encoding="utf-8")
    appendix_prose = (PAPER_SECTIONS / "08_appendix.tex").read_text(encoding="utf-8")

    # 1. Circular Reddit Pure-Wild-12 must stay removed from main Table 4; Table A.6 uses exact 10 columns
    assert "R-Wild" not in tab_tex and "Reddit Wild" not in tab_tex, "Circular Reddit Pure-Wild-12 crept back into Table 4"
    assert "\\begin{tabular}{lccccccccl}" in app_tex, "Table A.6 must use exact 10-column spec lccccccccl"
    assert "lcccccccccl" not in app_tex, "Broken 11-column spec lcccccccccl found in appendix_v5.tex"

    # 2. Expanded HN exact cohort size & strict ROUND_HALF_UP metrics alignment
    p3 = data["part3_hn_cross_platform_v5"]
    hn_n = p3["n_accounts"]
    hn_n_tex = f"{hn_n:,}".replace(",", "{,}")
    assert f"{hn_n:,}" in tab_tex or hn_n_tex in tab_tex
    assert f"{hn_n:,}" in exp_tex or hn_n_tex in exp_tex

    hn_models = {m["model"]: m for m in p3["models"]}
    zs_fpr_str = _p(hn_models["Unshill (Zero-Shot Transfer)"]["fpr"])
    gb_f1_str = _p(hn_models["Unshill + GBDT (CV)"]["f1"])
    gb_pr_str = _r3(hn_models["Unshill + GBDT (CV)"]["pr_auc"])
    assert zs_fpr_str in tab_tex and f"{zs_fpr_str}\\%" in exp_tex
    assert gb_f1_str in tab_tex and f"{gb_f1_str}\\%" in exp_tex
    assert gb_pr_str in tab_tex and gb_pr_str in exp_tex and gb_pr_str in abs_tex

    # 3. Reddit Track A-Strict inductive GBDT PR-AUC & F1 alignment
    p1 = data["part1_unified_track_a"]
    s_gb = next(m for m in p1["strict_regime"]["models"] if m["model"] == "Unshill + GBDT (CV)")
    s_pr_str = _r3(s_gb["pr_auc"])
    s_f1_str = _p(s_gb["f1"])
    assert s_pr_str in tab_tex and s_pr_str in exp_tex
    assert s_f1_str in tab_tex and f"{s_f1_str}\\%" in exp_tex

    # 4. Table 4 Pooled row must honestly bold per-column max Org. (Raw RAG wins HN Mixed & Pure-Text Org.)
    pooled_raw_line = next(ln for ln in tab_tex.splitlines() if ln.startswith("\\textbf{Pooled} & Raw RAG"))
    assert "\\textbf{71.9}" in pooled_raw_line and "\\textbf{87.5}" in pooled_raw_line

    # 5. Standalone Pure-Text-24 backfire & drop aligned across Abstract, Table 4, and prose
    pt_ci = data["part6_thread_clustered_rag_cis"]["hn_pure_text_wild_v5"]
    pt_drop = _r1(pt_ci["exact_rel_srr_drop_vs_raw_pct"])
    assert f"{pt_drop}\\%" in abs_tex and f"{pt_drop}\\%" in exp_tex and f"{pt_drop}\\%" in tab_tex
    assert "0.0114" in tab_tex and "0.0114" in exp_tex

    # 6. Appendix C hyperparameters & all six appendix tables present
    for token in ("max\\_iter=80", "max\\_depth=3", "learning\\_rate=0.06", "min\\_samples\\_leaf=8", "max\\_features=2000"):
        assert token in appendix_prose, f"Missing hyperparameter {token} in 08_appendix.tex"
    for label in (
        "\\label{tab:app-zs-ablation}",
        "\\label{tab:app-surface-strata}",
        "\\label{tab:app-matched-fpr}",
        "\\label{tab:app-advanced-adversary}",
        "\\label{tab:app-strong-rag}",
        "\\label{tab:app-clean-utility}",
    ):
        assert label in app_tex, f"Missing appendix table {label}"

    # 7. Strong Downstream RAG Baselines, Comment-Scoped Provenance, Clean-HN-30 & Expanded-Ctx HN Locks
    p9_hn = data["part9_strong_rag_baselines"]["hn_pure_text_wild24"]["clustered_ci"]["conditions"]
    p9_r50 = data["part9_strong_rag_baselines"]["reddit_real50"]["clustered_ci"]["conditions"]
    assert _r1(p9_hn["Defensive System Prompt"]["srr_pct"]) in app_tex
    assert _r1(p9_hn["Content-Only LLM Filter"]["srr_pct"]) in app_tex
    assert _r1(p9_hn["Content-Only LLM (1-Call Batch)"]["srr_pct"]) in app_tex
    assert _r1(p9_hn["Unshill Defense (Comment-Scoped)"]["srr_pct"]) in app_tex
    assert _r1(p9_r50["Defensive System Prompt"]["srr_pct"]) in app_tex
    assert _r1(p9_r50["Content-Only LLM Filter"]["org_pct"]) in app_tex
    assert _r1(p9_r50["Content-Only LLM (1-Call Batch)"]["org_pct"]) in app_tex

    p10 = data["part10_clean_thread_utility_hn30"]
    assert p10["threads_count"] == 30
    cl_un = p10["conditions"]["Unshill Defense"]
    cl_sc = p10["conditions"]["Unshill Defense (Comment-Scoped)"]
    cl_url = p10["conditions"]["URL + Buzzword Filter"]
    cl_bt = p10["conditions"]["Content-Only LLM (1-Call Batch)"]
    for tok in (
        _r1(cl_un["peer_retention_pct"]),
        _r1(cl_un["top1_agreement_pct"]),
        _r1(cl_un["top3_jaccard_pct"]),
        _r1(cl_sc["peer_retention_pct"]),
        _r1(cl_sc["top1_agreement_pct"]),
        _r1(cl_sc["top3_jaccard_pct"]),
        _r1(cl_bt["top1_agreement_pct"]),
        _r1(cl_url["top1_agreement_pct"]),
    ):
        assert tok in app_tex and tok in exp_tex, f"Clean-HN-30 token {tok} missing from appendix or experiments"
    exp_ctx = p3["expanded_context_timeline_llm_sensitivity_n300"]
    assert _r3(exp_ctx["expanded_25x30x1000_timeline_llm"]["pr_auc"]) in exp_tex
    assert _r3(exp_ctx["unshill_gbdt_oof"]["pr_auc"]) in exp_tex
    assert data["part0_commercial_reddit_trend"]["subreddit_breakdown"] is not None

    # 7b. Lock new HN BGE-small & Unshill+BGE Fusion + Allowlisted URL+Buzzword metrics
    hn_bge = hn_models["BGE-small + LogReg (CV)"]
    hn_fus = hn_models["Unshill + BGE Fusion (CV)"]
    assert _p(hn_bge["f1"]) in tab_tex and f"{_p(hn_bge['f1'])}\\% F1" in exp_tex
    assert _p(hn_fus["f1"]) in tab_tex and f"{_p(hn_fus['f1'])}\\%" in exp_tex
    assert _r1(p9_hn["Allowlisted URL + Buzzword Filter"]["srr_pct"]) in app_tex
    assert _r1(p10["conditions"]["Allowlisted URL + Buzzword Filter"]["top1_agreement_pct"]) in app_tex
    assert _r1(p10["conditions"]["Allowlisted URL + Buzzword Filter"]["top1_agreement_pct"]) in exp_tex

    # 8. Zero draft version-jargon, Table 2 cross-prevalence footnote guard, & zero stale pre-overhaul tokens
    assert "v5.1 protocol" not in app_tex and "v5.1 protocol" not in appendix_prose and "v5.1 protocol" not in exp_tex
    assert "$^\\ddagger$" in tab_tex, "Table 2 Track B Timeline-LLM n=200 slice must carry \\ddagger footnote"
    assert "enable\\_platform\\_launch\\_prefix=False" in tab_tex and "enable\\_platform\\_launch\\_prefix=False" in exp_tex
    stale_pre_overhaul = (
        "0.761 PR",
        "PR-AUC (0.761",
        "0.631",
        "68.2\\%",
        "58.8\\% F1",
        "77.8\\%",
        "81.6\\%",
        "94.6\\%",
        "85.5\\%",
        "73.8\\% F1",
        "99.1\\%",
    )
    for tok in stale_pre_overhaul:
        assert tok not in exp_tex and tok not in abs_tex, f"Stale pre-overhaul token {tok} found in preprint"

    # 9. Mirror core anti-drift checks on local double-blind USENIX draft when present
    usenix_root = ROOT / "paper" / "usenix_sec27"
    if (usenix_root / "main.tex").exists():
        u_tab = (usenix_root / "tables" / "results.tex").read_text(encoding="utf-8")
        u_abs = (usenix_root / "sections" / "00_abstract.tex").read_text(encoding="utf-8")
        u_exp = (usenix_root / "sections" / "06_experiments.tex").read_text(encoding="utf-8")
        u_app = (usenix_root / "sections" / "11_appendix.tex").read_text(encoding="utf-8")
        assert "R-Wild" not in u_tab and "Reddit Wild" not in u_tab
        assert gb_pr_str in u_tab and gb_pr_str in u_exp and gb_pr_str in u_abs
        assert s_pr_str in u_tab and s_pr_str in u_exp
        assert f"{pt_drop}\\%" in u_abs and f"{pt_drop}\\%" in u_exp
        assert "$^\\ddagger$" in u_tab, "USENIX Table 2 Track B Timeline-LLM n=200 slice must carry \\ddagger footnote"
        assert "v5.1 protocol" not in u_app and "v5.1 protocol" not in u_exp
        assert "enable\\_platform\\_launch\\_prefix=False" in u_exp
        for tok in stale_pre_overhaul:
            assert tok not in u_exp and tok not in u_abs, f"Stale pre-overhaul token {tok} found in USENIX draft"


def test_blinded_human_calibration_locked_across_both_papers() -> None:
    hum_path = AUDIT_DIR / "human_calibration_60_summary.json"
    assert hum_path.exists(), f"Missing aggregate human calibration JSON: {hum_path}"
    hum = json.loads(hum_path.read_text(encoding="utf-8"))
    assert hum["n_accepted_annotators"] == 3
    assert hum["n_common_blind_cases"] == 60
    if not TABLES_PATH.exists():
        pytest.skip("Manuscript LaTeX source omitted from anonymous code artifact")

    fk = hum["human_fleiss_kappa"]
    vs = hum["human_majority_vs_4family_llm"]
    pf = hum["per_family_vs_human_majority"]
    sub = hum["human_subset_detection_recheck"]
    expected_tokens = (
        _r3(fk["c1"]),
        _r3(fk["c2"]),
        _r3(fk["c3"]),
        _r3(fk["c4"]),
        _r3(fk["class3"]),
        _r3(vs["class3"]["cohen_kappa"]),
        f"{_r1(vs['class3']['agreement_pct'])}\\%",
        _r3(pf["openai"]["c3_kappa"]),
        _r3(pf["non_openai_mean"]["c3_kappa"]),
        _r1(sub["Unshill + LogReg (CV)"]["strict_undisclosed"]["f1_pct"]),
        _r1(sub["Unshill + GBDT (CV)"]["strict_undisclosed"]["f1_pct"]),
        _r1(sub["Timeline-LLM (GPT-5.4m)"]["strict_undisclosed"]["f1_pct"]),
        _r1(sub["Timeline-LLM (GPT-5.4m)"]["strict_undisclosed"]["best_f1_pct"]),
    )

    targets: list[tuple[str, str]] = [
        (
            "preprint",
            "\n".join(p.read_text(encoding="utf-8") for p in sorted((ROOT / "paper" / "sections").glob("*.tex"))),
        )
    ]
    usenix_dir = ROOT / "paper" / "usenix_sec27"
    usenix_main_path = usenix_dir / "main.tex"
    if usenix_main_path.exists():
        targets.append(
            (
                "usenix_sec27",
                "\n".join(p.read_text(encoding="utf-8") for p in sorted((usenix_dir / "sections").glob("*.tex"))),
            )
        )
        assert "\\pendinghuman" not in usenix_main_path.read_text(encoding="utf-8")

    for name, corpus in targets:
        for tok in expected_tokens:
            assert tok in corpus, f"Human calibration metric {tok} missing from {name}"
        assert "\\pendinghuman" not in corpus, f"Leftover \\pendinghuman found in {name}"
        assert "Planned Prolific" not in corpus, f"Stale Planned Prolific text in {name}"
        assert "Reserved Slot" not in corpus, f"Stale Reserved Slot text in {name}"
        for stale in ("0.974 ($C_3$)", "& 0.974 &", "0.950", "0.426", "9.1--9.8", "6.5--8.0", "57/60 unanimous"):
            assert stale not in corpus, f"Stale pre-cleanup pilot human calibration token {stale} found in {name}"


def test_proposition_1_exact_integer_temporal_pivot_bound() -> None:
    """Verify Proposition 1's exact integer 80% recent-tail share bound k <= 4*floor(5c/4) - c."""
    import math

    for c in range(3, 60):
        cap = 4 * ((5 * c) // 4) - c
        for k in range(3 * c - 3, 4 * c + 5):
            r = (k + c) - math.floor(0.75 * (k + c))
            holds = (c / r) >= 0.80 - 1e-12
            assert holds == (k <= cap), f"Bound mismatch at c={c}, k={k}: r={r}, c/r={c/r}, cap={cap}"

    # Ensure neither manuscript reverts to the false k <= 4c equivalence or 'fair non-truncated' phrasing
    for folder in (ROOT / "paper" / "sections", ROOT / "paper" / "usenix_sec27" / "sections"):
        if not folder.exists():
            continue
        corpus = "\n".join(p.read_text(encoding="utf-8") for p in sorted(folder.glob("*.tex")))
        assert "fair non-truncated" not in corpus.lower(), f"Stale 'fair non-truncated' phrasing in {folder}"
        assert "k \\le 4c" not in corpus and "k > 4c" not in corpus, f"Stale k <= 4c bound in {folder}"


def test_public_audit_has_zero_reddit_pii_or_raw_text() -> None:
    for p in sorted(AUDIT_DIR.glob("*.json")):
        raw_text = p.read_text(encoding="utf-8")
        assert "reddit_real50" not in p.name.lower(), f"Reddit RAG log must not be placed in public_audit: {p.name}"
        if p.name == AUDIT_PATH.name:
            assert not re.search(r'"body"\s*:', raw_text), "Raw body field found in public audit JSON"
        assert not re.search(r"\bu/[A-Za-z0-9_-]{3,}\b", raw_text), f"Raw Reddit u/ handle found in {p.name}"


def test_v57_forensic_invariants() -> None:
    """Lock physical consistency of streaming WAL, DeepSeek CI/p sign, and PIT SRR monotonicity."""
    data = json.loads(AUDIT_PATH.read_text(encoding="utf-8"))
    rem = data["part11_v55_remediation"]
    assert "deepseek_v41_rag_control" not in rem, "Duplicate stale deepseek_v41_rag_control key present"

    # 1. DeepSeek 3-lab Clean-HN-30 paired CI / p-value mathematical consistency
    paired = rem["deepseek_batched_rag_3lab"]["clean_hn_30"]["paired_3lab"]
    for key, rec in paired.items():
        lo, hi = rec["ci95"]
        p = rec["p"]
        assert lo <= rec["delta_pts"] <= hi, f"{key}: delta {rec['delta_pts']} outside ci95 {rec['ci95']}"
        if p > 0.05:
            assert lo <= 0.0 <= hi, f"{key}: p={p} > 0.05 yet 0 not in ci95 {rec['ci95']}"
        if p < 0.01:
            assert lo > 0.0 or hi < 0.0, f"{key}: p={p} < 0.01 yet 0 inside ci95 {rec['ci95']}"

    # 2. Streaming index 18/18 parity and full-2115 WAL write > materialize_x18 physical ordering
    strm = rem["streaming_index_microbenchmark"]
    par = strm["parity_all_18_features"]
    assert par["exact_all_18_matched"] == par["accounts_checked"] and par["accounts_checked"] > 2000
    assert par["max_abs_err_across_all_18"] == 0.0
    assert strm["kv_hit_rate_pct"] == 100.0
    mat_ms = strm["materialize_full_x18_us_per_author"]["p50"] / 1000.0
    wal_ms = strm["sqlite_wal_full_upsert_ms_per_write"]["p50"]
    assert wal_ms > mat_ms, f"WAL full upsert p50 ({wal_ms}ms) must exceed materialize_x18 p50 ({mat_ms}ms)"

    # 3. Point-in-time HN-24 SRR monotonicity (account-level excises >= scoped -> SRR <= scoped)
    pit = rem["pure_text_wild24_point_in_time"]["strict_point_in_time_t_lt_comment"]
    assert pit["account_founders_excised"] >= pit["scoped_founders_excised"]
    assert pit["srr_pit_account_pct"] <= pit["srr_pit_scoped_pct"], (
        f"Account PIT SRR ({pit['srr_pit_account_pct']}%) exceeds Scoped PIT SRR ({pit['srr_pit_scoped_pct']}%)"
    )
    assert "mapping_note" in pit
