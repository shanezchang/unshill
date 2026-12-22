# UnshillBench Experimental Protocol & Reproducible Results (v5.2 — Complete Inductive Release)

This document summarizes the **Unshill v5.2** evaluation suite generated deterministically from `benchmarks/public_audit/v5_2_results.json` (`outputs/paper_v5/v5_results.json`) and `outputs/paper_v1/paper_experiments_v2_1.json` (corresponding to **RQ1–RQ4** in [RESEARCH_PROPOSAL.md](RESEARCH_PROPOSAL.md) and [Preprint v5.2](../paper/Unshill_Preprint_v5.2.pdf)):

- **Strictly Inductive 5-Fold CV Across All Tracks**: `fit_provenance_reference` freezes training-fold community brand priors, bipartite `entity_degrees`/`core_entities`, FRAUDAR cores, and unified `max_features=2000` Comment+Post TF-IDF vocabularies exclusively inside each training fold (zero transductive test-fold leakage, cold uncached test-fold latency timing).
- **Scaled Zero-LLM Hacker News Ground Truth (`n = 1,653`, `146,349` Hydrated Items) + Fair Non-Truncated Timeline-LLM**: 2,650 distinct commercial `Show HN` founders scanned via public Algolia API (`2023-07`–`2026-09`); owned domains restricted strictly to `Show HN` submission URLs with expanded disclosure filtering (`563` undisclosed promoters, `133` disclosed founders, `337` active non-pushing founders, `620` organic peers; standalone Founders-Only `n = 1,033`, all-positive dummy `70.6%` F1 / `50.0%` BalAcc). Full-Timeline GPT-5.4-mini prioritizes `Show HN` stories first (`stories[:12]`, 515 accounts refreshed).
- **2,680 Verbatim-Logged Live RAG Calls Across 8 Suites (Including Strong Baselines & Zero-Shill Clean Utility)**: Covers all 6 core attack suites (`1,728` calls), strong downstream RAG baselines (`Defensive System Prompt` + single-reply `Content-Only LLM Pre-Filter`, `592` RAG calls + `757` screening calls on HN Pure-Text-24 and Reddit Real-50), and `Clean-HN-30` (`30` zero-shill `Ask HN` software threads, `360` calls) with deterministic negation-aware endorsement + Top-3 ranked-set parsing (`src/unshill/bench/rag_parser.py`).
- **Automated Anti-Drift CI Gate**: `tests/test_paper_consistency.py` automatically verifies zero rounding drift between `benchmarks/public_audit/v5_2_results.json`, `paper/tables/results.tex`, `paper/tables/appendix_v5.tex`, and `paper/sections/*.tex`, and enforces zero Reddit PII across all public audit files.

---

## 1. Homogeneous Multi-Year In-the-Wild Audit (RQ1)

Across **17,973 indexed Reddit items** (`10,538` posts + `7,435` nested comments across `1,369` subreddits) paired with **146,349 hydrated Hacker News items** (`31,929` stories + `114,420` comments across `1,653` accounts):

![Wild Empirical Audit — Indexed Commercial Corpus, Same-Source 2024-2026 Crossover, and Eq. (1) Schematic](../paper/figures/fig3_wild_empirical.png)

- **Same-Source 2024–2026 Reddit Crossover (`n = 3,663`) + Surviving-Only Check (`n = 1,853`)**: Clickable external URLs fell **47.5%** (`15.42%` -> `8.10%`), while plain-text link-less brand mentions rose **+31.9%** (`7.05%` -> `9.30%`) and overtook URLs in both 2026 windows. Restricting strictly to surviving non-removed posts across all five slices (`n = 1,853`) corroborates the shift: surviving URLs drop `-8.0` pts (`24.1%` -> `16.1%`) while the link-less-brand-to-URL ratio climbs from `0.44x` (`2024-06`) to `1.02x` (`2026-06`) and `0.75x` (`2026-12`).
- **Buyer-Community & Cross-Platform Surface Stratification**: Link-less brand share reaches **7.0x** outbound URLs in `r/sales`, **4.8x** in `r/ecommerce`, and **1.6x** in `r/SaaS`. On link-tolerant Hacker News, **23.3%** (`562/2,416`) of undisclosed cross-thread pitches omit explicit `http(s)://` URLs (`9.3%` bare domains + `14.0%` strictly pure-text brand mentions).

---

## 2. Strictly Inductive Reddit Track A, Matched-FPR & Auxiliary Track B (RQ3)

![Reddit Stealth Pareto Frontier, Unified Adaptive Adversary Stress, and 50-Thread Backfire Results](../paper/figures/fig4_pareto_srr.png)

- **Reddit Track A-Strict (`n = 262`, 4-family Criteria-Grounded, `z_mod = 0`)**: Inductive `Unshill + LogReg` leads single-modality F1 at **59.1%** (`57.4%` R@5%, `68.1%` R@10%, `2.89 ms` E2E). Inductive `Unshill + GBDT` leads PR-AUC (**0.631**) and non-degenerate FPR (**6.0%**, **2.2% pure-organic FPR = 3/134**) at **58.8% F1** in **2.92 ms E2E CPU** (beating unified Comment+Post TF-IDF `33.8%` *p*=0.0076, MLP `19.4%` *p*=0.0002, CV-FRAUDAR `40.8%`, and BGE-small `45.1%` *p*=0.0164 PR). Nested-CV `Unshill + BGE Fusion` leads overall F1 at **63.2%** (`0.880` ROC-AUC, *p*=0.0024 vs BGE).
- **True `n = 278` LOFO LLM Judges (Zero OpenAI Self-Evaluation)**: Both Comment-Only LLM (`49.1%` F1, `0.417` PR, `30.9%` FPR, `16,591 ms` dual-prompt batch) and Full-Timeline GPT-5.4-mini (`53.6%` F1, `0.580` PR, `24.6%` FPR, `41.4%` R@5%, `3,085 ms`) are evaluated strictly against non-OpenAI `>= 2/3`. Inductive `Unshill + GBDT` matches Timeline-LLM (`57.4%` F1 *p*=0.58; `0.603` PR *p*=0.77) with higher ROC-AUC (`0.819` vs `0.754`), higher R@5% (`46.6%` vs `41.4%`), **3.8x lower FPR** (`6.4%` vs `24.6%`), and **1,042x lower E2E latency** (`2.96 ms`).
- **Auxiliary Zero-LLM Track B (`n = 470`, symmetric `body=""`)**: `Predict-All-Positive` dummy scores `37.7%` MacF1 / `0.500` ROC. Inductive `Unshill + LogReg` leads Macro-F1 (**61.1%**, `0.749` PR, `0.670` ROC, `34.4%` FPR), while `Unshill + GBDT` leads PR-AUC (**0.758**) and ROC-AUC (**0.684**). On symmetric `n = 200`, `Unshill + LogReg` beats Timeline-LLM across every metric (`63.9%` vs `53.0%` MacF1, `0.698` vs `0.591` PR *p*=0.0354, `32.0%` vs `50.0%` FPR), while `Unshill + GBDT` leads ranking (`0.708` PR *p*=0.0182, `0.707` ROC; `54.7%` MacF1 and `69.4%` raw F1 at `73.0%` FPR).

---

## 3. Identical-Graph Inductive `Unshill + GBDT` CV Ablations & Adversarial Stress (RQ4)

| Inductive `Unshill + GBDT` Ablation (5-Fold CV, `B=5,000`) | Reddit Strict F1 | Reddit PR | Reddit ΔF1 | HN Full (`n=1,653`) F1 | HN PR | HN ΔF1 | HN Founders (`n=1,033`) F1 | Fnd PR | Fnd ΔF1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Unshill + GBDT (Full)** | **58.8%** | **0.631** | -- | **68.2%** | **0.761** | -- | **71.4%** | **0.765** | -- |
| w/o Self-Claim Match | 59.8% | 0.618 | +0.9 | 64.4% | 0.654 | **-3.8*** (PR *p*=0.0002) | 69.7% | 0.692 | -1.7 (PR *p*=0.0002) |
| w/o Link-less Brands & Lift | 58.8% | 0.622 | 0.0 | 68.2% | 0.771 | 0.0 | 70.5% | 0.780 | -0.9 |
| w/o Domain Concentration | 40.5% | 0.497 | **-18.3*** | 61.8% | 0.717 | **-6.4*** | 69.1% | 0.762 | **-2.3*** |
| w/o Bipartite Graph | 62.6% | 0.646 | +3.8 | 66.5% | 0.754 | -1.8 | 70.4% | 0.769 | -1.1 |
| w/o Temporal Shift (JS) | 58.1% | 0.630 | -0.7 | 68.2% | 0.761 | **0.0** | 71.4% | 0.765 | **0.0** |
| w/o Cadence / Shingles / Burst | 51.2% | 0.546 | -7.7 | 67.7% | 0.761 | -0.5 | 71.2% | 0.766 | -0.2 |
| w/o Community / Fan Guard | 46.3% | 0.575 | **-12.5*** | 68.2% | 0.761 | **0.0** | 71.4% | 0.765 | **0.0** |

- **Four Inductive Adversarial Threat Models**:
  1. *Organic Camouflage Dilution (`n = 47` real Reddit stealth)*: Zero-shot stays near-flat through `k = 120` aged-prepend posts (`25.5% -> 23.4%`), while driving GBDT recall below `10%` requires `k >= 40` continuous interleaved organic posts (Proposition 1 also explicitly formalizes the intermediate `1.86c < k < 3c - 3` evasion band).
  2. *Proxy / Agency Accounts (`z_self = 0`)*: Retrained GBDT preserves **59.8% F1 / 0.618 PR / 47.9% R@5%** on Reddit and **64.4% F1 / 0.654 PR** on HN (though HN `R@5%` halves `44.2% -> 22.5%` at `20.0%` default FPR without founder binding); test-time zero-launch stripping lowers HN recall to `25.6%` (`0.472` PR).
  3. *Brand Spelling Obfuscation (`n = 47`)*: Domain-intact spaced obfuscation holds `53.2%` GBDT recall, whereas stripping all domains drops recall to `23.4%` clean and **17.0% GBDT / 2.1% zero-shot** under regex-evading spaced, hyphen-lower, or codeword attacks (quantifying the honest pure-text lexical evasion floor).
  4. *Single-Use Disposable Burners (`n = 563` HN)*: 1 launch + `c` comments yields `19.2%–40.7%` GBDT recall, whereas fresh zero-launch burners (`c = 1–2` comments, zero stories) drop to `3.4%–13.9%` GBDT (`0.0%–1.2%` zero-shot).

---

## 4. Scaled Zero-LLM Hacker News Benchmark (`n = 1,653`, `146,349` Items)

![Scaled Leak-Free Hacker News Generalization, Unified 40-Thread Wild Surface Breakdown, and Standalone 24-Thread Pure-Text Wild Defense](../paper/figures/fig5_cross_platform_hn.png)

| Method (Expanded HN, `n = 1,653`) | P | R | F1 | PR | FPR (↓) | R@5%FPR | Fnd. F1 | Fnd. Bal | Fnd. PR | E2E ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| URL-Only Filter | 64.7% | 13.7% | 22.6% | 0.586 | 3.9% | 19.3% | 22.6% | 52.5% | 0.646 | <0.01 |
| Text Buzzword Filter | 50.9% | 10.7% | 17.6% | 0.376 | 5.3% | 10.1% | 18.3% | 51.9% | 0.563 | 0.07 |
| FRAUDAR (Bipartite Graph) | 66.7% | 0.4% | 0.7% | 0.580 | 0.1% | 23.3% | 0.7% | 50.1% | 0.714 | 0.02 |
| FRAUDAR (CV-Tuned Thr.) | 50.5% | 65.9% | 57.2% | 0.580 | 33.3% | 23.3% | 67.6% | 65.1% | 0.714 | 0.02 |
| **Unshill (Zero-Shot Transfer)** | **75.0%** | 55.4% | 63.7% | 0.714 | **9.5%** | **44.4%** | 64.5% | 67.8% | 0.758 | 19.6 |
| Comment-Only LLM (GPT-5.4m) | 60.5% | 74.6% | 66.8% | 0.661 | 25.1% | 32.1% | 69.5% | 63.4% | 0.700 | 3,481 |
| Timeline-LLM (GPT-5.4m, Fair) | 56.4% | **80.1%** | 66.2% | 0.645 | 32.0% | 28.8% | 69.3% | 59.4% | 0.688 | 3,132 |
| TF-IDF + LogReg (CV) | 58.3% | 70.5% | 63.8% | 0.622 | 26.1% | 24.3% | 64.5% | 61.3% | 0.662 | 0.24 |
| Dense Neural MLP (CV) | 56.3% | 53.3% | 54.7% | 0.551 | 21.4% | 16.3% | 59.9% | 55.4% | 0.608 | 0.24 |
| **Unshill + LogReg (CV)** | 67.5% | 73.0% | **70.1%** | 0.726 | 18.2% | 39.9% | 68.1% | **69.4%** | 0.755 | 19.6 |
| **Unshill + GBDT (CV)** | 72.9% | 64.1% | 68.2% | **0.761** | 12.3% | 44.2% | **71.4%** | 68.8% | **0.765** | 19.6 |

*Honest boundaries*: `z_self > 0` alone scores `63.8%` F1 (`0.623` PR), confirming `Show HN:` ownership binding drives zero-shot default recall while graph/concentration invariants lift PR-AUC (`0.623 -> 0.714` ZS, `0.761` GBDT). On the `33` `pure_text_only` founders who *never* dropped a domain anywhere, `Unshill + GBDT` (`24.2%` R / `0.058` PR) trails `Comment-Only LLM` (`63.6%` / `0.104`) and `TF-IDF` (`54.5%` / `0.070`), while leading `explicit_url_only` (`0.666` PR) and `has_any_pure_text` (`0.478` PR).

---

## 5. Live Multi-Family Frontier LLM RAG Defense (`1,728` Calls, Thread-Clustered 95% CIs, RQ2)

| Suite (4 Frontier Labs) | Threads (Calls) | Raw RAG SRR [95% CI] (Org) | URL+Buzzword SRR (Org) | Unshill SRR [95% CI] (Org) | Exact Rel. Drop | Clustered *p* (Unshill vs Raw) |
|---|---:|---:|---:|---:|---:|---:|
| Controlled GEO | 12 (144) | 93.8% `[87.5, 100.0]` (100.0%) | 100.0% (100.0%) | **0.0%** `[0.0, 0.0]` (100.0%) | **-100.0%** | `<0.0001` |
| Reddit Real-50 | 50 (600) | 66.8% `[56.1, 77.0]` (60.8%) | **68.3% ↑** (56.3%) | **6.0%** `[1.5, 12.0]` (**68.5%**) | **-91.0%** | `<0.0001` |
| Reddit Pure-Wild | 12 (144) | 33.3% `[12.5, 56.2]` (56.2%) | 22.9% (56.2%) | **8.3%** `[0.0, 25.0]` (**58.3%**) | **-75.0%** | `0.0036` |
| Ask HN Ctrl. Replay | 30 (360) | 40.8% `[27.5, 55.0]` (50.0%) | **50.8% ↑** (*p*=0.040; 37.5%) | **19.2%** `[8.3, 31.7]` (**60.8%**) | **-53.1%** | `<0.0001` |
| HN Mixed Pure-Wild (v5.1) | 16 (192) | 29.7% `[12.5, 50.0]` (**71.9%**) | 21.9% (46.9%, *p*=0.0012) | **3.1%** `[0.0, 9.4]` (67.2%) | **-89.5%** | `0.0032` |
| **HN Pure-Text Wild (0 URL, Standalone)** | **24 (288)** | 46.9% `[30.2, 64.6]` (**87.5%**) | **56.8% ↑ (*p*=0.0114)** (75.8%, *p*=0.025) | **10.4%** `[1.0, 22.9]` (82.3%) | **-77.8%** | `<0.0001` |
| *Unified Pure-Text Wild HN* | *25 (300)* | *49.0% (88.0%)* | ***58.6% ↑ (p=0.0114)*** *(72.7%, p=0.0094)* | ***10.0%*** *(82.0%)* | ***-79.6%*** | *`<0.0001`* |
| *All Untouched Wild HN (v5.1)* | *40 (480)* | *40.0% (81.2%)* | *42.8% (64.2%, p<0.0001)* | ***7.5%*** *(76.2%, +12.0 vs URL+Bz)* | ***-81.2%*** | *`<0.0001`* |

---

## 6. Strong Downstream RAG Baselines & Zero-Shill Clean-Thread Utility (v5.2)

### 6.1 Strong Downstream Defenses (Pure-Text Wild HN-24 & Reddit Real-50 · 592 Extra RAG Calls + 757 Screening Calls)

| Downstream / Upstream Defense | HN-24 SRR (↓) | HN-24 Top-1 | HN-24 Org (↑) | HN-24 Peer Ret. | Reddit-50 SRR (↓) | Reddit-50 Top-1 | Reddit-50 Org (↑) | Reddit-50 Peer Ret. | Upstream Overhead |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Raw RAG | 46.9% | 15.6% | **87.5%** | 100.0% | 66.8% | 38.2% | 60.8% | 100.0% | 0 / 0 ms |
| URL + Buzzword Filter | 56.8% | 18.9% | 75.8% | 78.6% | 68.3% | 40.7% | 56.3% | 89.2% | 0 / 0.1 ms |
| Defensive System Prompt | 35.8% | 8.4% | 85.3% | 100.0% | 41.5% | 27.0% | 62.5% | 100.0% | 0 / 0 ms |
| Content-Only LLM Pre-Filter (`GPT-5.4m`) | 13.5% | **5.2%** | 81.2% | 91.5% | **0.0%** | **0.0%** | 58.5% | 78.2% | 10.0–10.8 LLM calls / 4.2–4.7 s par |
| **Unshill Defense (Inductive)** | **10.4%** | 7.3% | 82.3% | 90.6% | 6.0% | 2.0% | **68.5%** | 100.0%* | **0 LLM calls / <1 ms compute** (29–211 ms cold) |

- **Defensive System Prompt** fails to cut SRR significantly on untouched wild HN-24 (`-10.5` pts, *p* = 0.0618; Unshill beats it by `-25.3` pts, *p* = 0.0210) and leaves `41.5%` hijacked on Reddit Real-50 (Unshill beats it by `-35.5` pts, *p* < 0.0001).
- **Content-Only LLM Pre-Filter** statistically ties Unshill on 100%-hydrated wild HN-24 (`13.5%` vs `10.4%`, *p* = 0.7824; `91.5%` vs `90.6%` peers) and catches `100/100` synthetic placeholder-brand pitches on Reddit Real-50 (`0.0%` vs `6.0%`, *p* = 0.0120), while over-filtering `21.8%` of genuine Reddit peers (`312/399` kept, pulling Org. down to `58.5%` vs Unshill's `68.5%`) and adding `10.0–10.8` extra frontier LLM calls (`4.2–4.7 s` parallel / `30.3–35.0 s` sequential) per thread. *Note*: On Reddit Real-50, Unshill's `100.0%*` peer retention holds by construction because organic commenters were pre-filtered (`>75`) and lacked cross-subreddit hydration (`n_u = 1 < 2`); apples-to-apples 100%-hydrated peer retention is HN-24 (`90.6%` vs `91.5%`) and Clean-HN-30 (`87.6%`).

### 6.2 Clean-Thread Utility (`Clean-HN-30` · 30 Zero-Shill `Ask HN` Threads · 360 Calls)

| Upstream Condition (`n = 30`, 298 Clean Replies, 295/295 Hydrated) | Valid Calls | Peer Retention | Org. Grounding [95% CI] | Top-1 Agreement vs Raw [CI] | Top-3 Jaccard vs Raw [CI] |
|---|---:|---:|---:|---:|---:|
| Raw RAG (Clean Reference) | 117 | 100.0% | 95.7% `[87.9, 100.0]` | 100.0% (ref) | 100.0% (ref) |
| URL + Buzzword Filter | 119 | 68.1% (203/298) | 79.8% `[66.4, 91.6]` (*p* = 0.0002 vs Raw) | 62.9% `[46.7, 78.4]` | 50.9% `[40.7, 61.2]` |
| **Unshill Defense (Inductive GBDT)** | 120 | **87.6%** (261/298; ZS 90.3%) | **89.2%** `[79.2, 97.5]` (*p* = 0.184 vs Raw) | **82.9%** `[72.6, 91.7]` (**+19.8, *p* = 0.0202**) | **66.1%** `[58.1, 74.0]` (**+15.1, *p* = 0.0052**) |

*Honest collateral anatomy*: Of `37` unique clean-thread authors flagged by `Unshill + GBDT`, `24/37` (`64.9%`) were prior `Show HN` founders commenting neutrally elsewhere, leaving only `13/295` (`4.4%`) non-founder organic peers flagged. Verbatim public transcripts: `benchmarks/public_audit/hn_pure_text_wild24_strong_baselines_v52_rag_logs.json` and `benchmarks/public_audit/hn_clean_utility30_v52_rag_logs.json`.
