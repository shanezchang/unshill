# Blinded 60-Item Human Audit Protocol (C1-C4)

This protocol validates the 4-family Criteria-Grounded Verification rubric on Reddit Track A using independent human annotators (via either our standalone volunteer portal or Prolific; legacy `prolific_*` script filenames are preserved for compatibility), without redistributing raw Reddit text in the public repository.

> **Completed Paper Calibration**: The paper's completed calibration study ran on the clean zero-`dup_titles` standalone volunteer portal with **3 unpaid independent non-author adult volunteers** (`3/3` passed `5/5` gold attention checks; `91.7%` majority agreement with the 4-family jury, Cohen's $\kappa=0.875$, Fleiss' $\kappa=0.933$). Zero-PII aggregate metrics and bootstrap 95% CIs are archived in `benchmarks/public_audit/human_calibration_60_summary.json`.

## 1. Generating the Local Blinded Launch Pack

Run from the repository root (with local PostgreSQL 17 running):

```bash
uv run python scripts/build_prolific_pack.py
```

This writes three local gitignored files under `outputs/paper_v5/prolific_launch_pack/`:
- `prolific_tasks_65_blinded.csv` — 60 stratified blinded timelines (20 Undisclosed Astroturf, 20 Disclosed Founder, 20 Organic) with 5 unambiguous gold attention checks interspersed at positions #7, #19, #33, #47, and #59 (all Reddit handles scrubbed; zero Unshill-derived feature hints such as promo-subreddit tags, brand-lexicon counts, or duplicate-title counts are shown so human labels remain strictly independent).
- `prolific_annotator_webapp.html` — standalone single-file HTML annotation app accepting Prolific query parameters (`?PROLIFIC_PID={{%PROLIFIC_PID%}}&STUDY_ID={{%STUDY_ID%}}&SESSION_ID={{%SESSION_ID%}}`), collecting atomic Yes/No responses for `C1`–`C4` with local auto-save, JSON export, and completion code `UNSHILL_V5_DONE`.
- `prolific_private_key.json` — private local scoring key mapping `T01`–`T65` to salted IDs, all four LLM verifier families, and gold attention check answers.

## 2. Recommended Prolific Study Configuration

- **Participants**: `3` independent raters (balanced majority vote + Fleiss' kappa across 3 human raters).
- **Estimated completion time**: `45 minutes` (~40 seconds per short scrubbed dossier).
- **Recommended pay**: `$12.00/hr` (`$9.00` base reward per annotator + Prolific 33% platform fee -> `~$36`–`$48` total budget; optionally add `$2` bonus for 5/5 attention checks).
- **Prescreening filters**:
  - First Language: `English`
  - Approval Rate: `98% - 100%`
  - Minimum Prior Submissions: `100`
  - Device Compatibility: `Desktop only`
- **Quality Control Gate**: Require `>= 4/5` correct gold attention checks (explicitly disclosed in the Prolific study description per Prolific's attention check policy).

## 3. Grading Human Responses & Generating Paper Metrics

Save downloaded annotator JSON/CSV exports into `outputs/paper_v5/prolific_responses/` and run:

```bash
uv run python scripts/grade_prolific_human_audit.py \
  --key outputs/paper_v5/prolific_launch_pack/prolific_private_key.json \
  --inputs outputs/paper_v5/prolific_responses/volunteer_audit/*.json \
  --oof-scores outputs/paper_v5/prolific_launch_pack/prolific_oof_scores_60.json \
  --out outputs/paper_v5/prolific_human_audit_report.json
```

The script automatically enforces the `>= 4/5` attention check gate and computes:
1. Human-vs-Human Fleiss' kappa across `C1`, `C2`, `C3`, `C4`, and derived 3-class labels.
2. Human Majority vs. 4-Family LLM Consensus Cohen's kappa and exact agreement.
3. Per-family (OpenAI / Anthropic / DeepSeek / Qwen) alignment against human majority to independently test OpenAI's `C3` disclosure leniency.
