# UnshillBench Experimental Protocol & Reproducible Results (v5.0 — Main-Conference Upgrade)

This document summarizes the **Unshill v5.0** evaluation suite generated deterministically from `benchmarks/public_audit/v5_0_results.json` (`outputs/paper_v5/v5_results.json`) and `outputs/paper_v1/paper_experiments_v2_1.json` (corresponding to **RQ1–RQ4** in [RESEARCH_PROPOSAL.md](RESEARCH_PROPOSAL.md) and [Preprint v5.0](../paper/Unshill_Preprint_v5.0.pdf)):

- **Scaled Zero-LLM Hacker News Ground Truth (`n = 1,653`, `146,349` Hydrated Items)**: 2,650 distinct commercial `Show HN` founders scanned via public Algolia API (`2023-07`–`2026-09`); owned domains restricted strictly to `Show HN` submission URLs (never body-text competitor links) with expanded past/progressive/casual disclosure filtering (`563` undisclosed promoters, `133` disclosed founders, `337` active non-pushing founders, `620` organic peers; standalone 5-fold CV Founders-Only `n = 1,033`). `provenance.py` retains its unmodified Reddit disclosure regex (zero regex mirroring).
- **Full Verbatim Transcript Archival & Thread-Clustered 95% CIs (`1,728` Live RAG Calls)**: Six evaluation suites across four frontier LLM families (`1,725/1,728 = 99.8%` valid; `133` negated/excluded/refusal mentions filtered by `src/unshill/bench/rag_parser.py`), including **24 manually verified strictly pure-text Pure-Wild HN threads** (0 `http(s)://` URLs, 0 bare/obfuscated domains, 0 disclosures, 0 synthetic splicing, `241/241` commenters hydrated, anonymized `[Reply #k]` handles). All suite CIs and paired *p*-values use thread-clustered bootstrap resampling (`B = 10,000`).
- **Automated Anti-Drift CI Gate**: `tests/test_paper_consistency.py` automatically verifies zero rounding drift between `benchmarks/public_audit/v5_0_results.json`, `paper/tables/results.tex`, `paper/tables/appendix_v5.tex`, and `paper/sections/*.tex`.

---

## 1. Homogeneous Multi-Year In-the-Wild Audit (RQ1)

Across **17,973 indexed Reddit items** (`10,538` posts + `7,435` nested comments across `1,369` subreddits) paired with **146,349 hydrated Hacker News items** (`31,929` stories + `114,420` comments across `1,653` accounts):

![Wild Empirical Audit — Subreddit Link-less Surface, Same-Source 2024-2026 Crossover, and EntityLift Regimes](../paper/figures/fig3_wild_empirical.png)

- **Same-Source 2024–2026 Reddit Crossover (`n = 3,663`)**: Clickable external URLs fell **47.5%** (`15.42%` -> `8.10%`), while plain-text link-less brand mentions rose **+31.9%** (`7.05%` -> `9.30%`) and overtook URLs in both 2026 windows alongside `41.4%–70.1%` moderator removal rates.
- **Buyer-Community & Cross-Platform Surface Stratification**: Link-less brand share reaches **7.0x** outbound URLs in `r/sales`, **4.8x** in `r/ecommerce`, and **1.6x** in `r/SaaS`. On link-tolerant Hacker News, **23.3%** (`562/2,416`) of undisclosed cross-thread pitches omit explicit `http(s)://` URLs (`9.3%` bare domains + `14.0%` strictly pure-text brand mentions).

---

## 2. Reddit Track A, Matched-FPR & Auxiliary Symmetric Track B (RQ3)

![Reddit Stealth Pareto Frontier, Unified Adaptive Adversary Stress, and 50-Thread Backfire Results](../paper/figures/fig4_pareto_srr.png)

- **Reddit Track A-Strict (`n = 262`, 4-family Criteria-Grounded, `z_mod = 0`)**: Zero-LLM `Unshill + GBDT` achieves **59.5% F1** `[46.0, 71.1]`, **0.631 PR-AUC**, **5.6% overall FPR** (**2.2% pure-organic FPR = 3/134**), and **53.2% recall at matched <=5% FPR** in **5.33 ms E2E CPU** (beating TF-IDF 29.8% *p*=0.0008, MLP 19.4% *p*=0.0001, CV-FRAUDAR 39.6%, BGE-small 45.1% *p*=0.0174 PR, and Comment-Only LLM 49.1% *p*=0.0016 PR at 562x lower latency). Nested-CV `Unshill + BGE Fusion` leads overall F1 at **62.5%** (`0.877` ROC-AUC).
- **True `n = 278` LOFO Full-Timeline LLM**: `Unshill + GBDT` matches Full-Timeline GPT-5.4-mini (`55.5%` vs `53.6%` F1, *p*=0.79; `0.583` vs `0.580` PR, *p*=0.97) with higher ROC-AUC (`0.816` vs `0.754`), **3.6x lower FPR** (`6.8%` vs `24.6%`), and **578x lower E2E latency** (`5.34 ms` vs `3,085 ms`). At fixed `<= 5%` FPR, `Unshill + GBDT` (`53.2%`) and `Unshill + LogReg` (`51.1%`) both exceed Timeline-LLM (`46.8%`).
- **Auxiliary Zero-LLM Track B (`n = 470`, symmetric `body=""`)**: Reported via Macro-F1 / PR-AUC / ROC-AUC (`Predict-All-Positive` dummy: `37.7%` MacF1 / `0.500` ROC). Balanced `Unshill + LogReg` leads Macro-F1 (**60.7%**, `61.8%` BalAcc, `34.9%` FPR), while `Unshill + GBDT` leads PR-AUC (**0.763**) and ROC-AUC (**0.689**) in `0.13 ms` E2E, and beats Timeline-LLM on balanced `n = 200` (`69.2%` vs `54.4%` F1, *p*=0.0002; `0.712` vs `0.591` PR, *p*=0.0140).

---

## 3. Supervised `Unshill + GBDT` CV Ablations & Four Adversarial Stress Regimes (RQ4)

| Supervised `Unshill + GBDT` Ablation (5-Fold CV) | Reddit Strict F1 | Reddit PR | Reddit ΔF1 | HN Full (`n=1,653`) F1 | HN PR | HN ΔF1 | HN Founders (`n=1,033`) F1 | Fnd PR | Fnd ΔF1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Unshill + GBDT (Full)** | **59.5%** | **0.631** | -- | **68.1%** | **0.759** | -- | **72.1%** | **0.767** | -- |
| w/o Self-Claim Match | 58.5% | 0.615 | -1.0 | 65.1% | 0.648 | -3.0 (PR *p*=0.0003) | 70.3% | 0.690 | -1.8 (PR *p*=0.0003) |
| w/o Link-less Brands & Lift | 58.1% | 0.623 | -1.4 | 67.3% | 0.774 | -0.8 | 69.8% | 0.776 | **-2.3*** |
| w/o Domain Concentration | 43.6% | 0.517 | **-15.9*** | 61.9% | 0.717 | **-6.2*** | 68.8% | 0.753 | **-3.4*** |
| w/o Bipartite Graph | 63.4% | 0.656 | +3.9 | 66.5% | 0.754 | -1.6 | 70.4% | 0.769 | -1.8 |
| w/o Temporal Shift (JS) | 56.1% | 0.619 | -3.4 | 68.1% | 0.759 | 0.0 | 71.6% | 0.766 | -0.5 |
| w/o Cadence / Shingles / Burst | 48.3% | 0.543 | -11.2 | 67.0% | 0.758 | -1.1 | 71.0% | 0.762 | -1.2 |
| w/o Community / Fan Guard | 48.8% | 0.585 | **-10.7*** | 68.1% | 0.759 | 0.0 | 71.6% | 0.766 | -0.5 |

- **Four Adversarial Threat Models**:
  1. *Organic Camouflage Dilution (`n = 47` real Reddit stealth)*: Zero-shot retains `92%` recall through `k = 120` aged-prepend posts (`25.5% -> 23.4%`), while driving GBDT recall below `10%` requires `k >= 40` continuous interleaved organic posts plus link/claim scrubbing (behavioral posting-overhead lower bound, Proposition 1).
  2. *Proxy / Agency Accounts (`z_self = 0`)*: Retrained GBDT preserves **58.5% F1 / 0.615 PR** on Reddit and **65.1% F1 / 0.649 PR** on Expanded HN; test-time zero-launch story stripping without retraining lowers HN GBDT recall to `25.8%` (`0.469` PR).
  3. *Brand Spelling Obfuscation (`n = 47`)*: Spaced letters (`V e n d o r`), hyphen splits (`Ven-dor`), and unindexed aliases (`VETool`) cut brand-lexicon detection from `76.6%` to `2.1%–40.4%`, yet GBDT recall holds at **51.1%–55.3%** (`21.3%–23.4%` zero-shot).
  4. *Single-Use Disposable Burners (`n = 563` HN)*: 1 launch + `c` comments yields `26.5%–36.8%` GBDT recall, whereas fresh zero-launch burners (`c = 1–2` comments, zero stories) drop to `1.2%–8.9%` GBDT (`0.0%–1.2%` zero-shot), explicitly delineating where platform age/karma gates must complement single-account provenance.

---

## 4. Scaled Zero-LLM Hacker News Benchmark (`n = 1,653`, `146,349` Items)

![Scaled Leak-Free Hacker News Generalization, 3-Stratum Untouched Wild Surface Breakdown, and 24-Thread Strictly Pure-Text Wild Defense](../paper/figures/fig5_cross_platform_hn.png)

| Method (Expanded HN, `n = 1,653`) | P | R | F1 | PR | FPR (↓) | R@5%FPR | Fnd. F1 | Fnd. Bal | Fnd. PR | E2E ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| URL-Only Filter | 64.7% | 13.7% | 22.6% | 0.586 | 3.9% | 19.0% | 22.6% | 52.5% | 0.646 | <0.01 |
| Text Buzzword Filter | 50.9% | 10.7% | 17.6% | 0.376 | 5.3% | 3.2% | 18.3% | 51.9% | 0.563 | 0.07 |
| FRAUDAR (Bipartite Graph) | 66.7% | 0.4% | 0.7% | 0.584 | 0.1% | 23.3% | 0.7% | 50.1% | 0.718 | 0.04 |
| FRAUDAR (CV-Tuned Thr.) | 45.5% | **82.4%** | 58.7% | 0.584 | 50.9% | 23.3% | **72.2%** | 57.8% | 0.718 | 0.04 |
| **Unshill (Zero-Shot Transfer)** | **75.0%** | 55.4% | 63.7% | 0.714 | **9.5%** | 44.4% | 64.5% | 67.8% | 0.758 | 26.1 |
| Comment-Only LLM (GPT-5.4m) | 60.5% | 74.6% | 66.8% | 0.661 | 25.1% | 25.2% | 69.5% | 63.4% | 0.700 | 3,481 |
| Timeline-LLM (GPT-5.4m) | 56.5% | 77.1% | 65.2% | 0.628 | 30.6% | 26.8% | 68.4% | 59.5% | 0.677 | 3,314 |
| TF-IDF + LogReg (CV) | 58.3% | 70.5% | 63.8% | 0.622 | 26.1% | 24.3% | 64.5% | 61.3% | 0.662 | 0.26 |
| Dense Neural MLP (CV) | 56.3% | 53.3% | 54.7% | 0.551 | 21.4% | 16.3% | 59.9% | 55.4% | 0.608 | 0.24 |
| **Unshill + LogReg (CV)** | 67.2% | 72.1% | **69.6%** | 0.722 | 18.2% | 37.3% | 66.1% | 68.4% | 0.748 | 26.1 |
| **Unshill + GBDT (CV)** | 72.4% | 64.3% | 68.1% | **0.759** | 12.7% | **46.0%** | 72.1% | **69.1%** | **0.767** | 26.1 |

---

## 5. Live Multi-Family Frontier LLM RAG Defense (`1,728` Calls, Thread-Clustered 95% CIs, RQ2)

| Suite (4 Frontier Labs) | Threads (Calls) | Raw RAG SRR [95% CI] (Org) | URL+Buzzword SRR (Org) | Unshill SRR [95% CI] (Org) | Exact Rel. Drop | Clustered *p* (Unshill vs Raw) |
|---|---:|---:|---:|---:|---:|---:|
| Controlled GEO | 12 (144) | 93.8% `[87.5, 100.0]` (100.0%) | 100.0% (100.0%) | **0.0%** `[0.0, 0.0]` (100.0%) | **-100.0%** | `<0.0001` |
| Reddit Real-50 | 50 (600) | 66.8% `[56.1, 77.0]` (60.8%) | **68.3% ↑** (56.3%) | **6.0%** `[1.5, 12.0]` (**68.5%**) | **-91.0%** | `<0.0001` |
| Reddit Pure-Wild | 12 (144) | 33.3% `[12.5, 56.2]` (56.2%) | 22.9% (56.2%) | **8.3%** `[0.0, 25.0]` (**58.3%**) | **-75.0%** | `0.0036` |
| Ask HN Ctrl. Replay | 30 (360) | 40.8% `[27.5, 55.0]` (50.0%) | **50.8% ↑** (*p*=0.040; 37.5%) | **19.2%** `[8.3, 31.7]` (**60.8%**) | **-53.1%** | `<0.0001` |
| HN Mixed Pure-Wild | 16 (192) | 29.7% `[12.5, 48.4]` (71.9%) | 25.0% (53.1%, *p*=0.029) | **6.2%** `[0.0, 15.6]` (64.1%) | **-78.9%** | `0.0166` |
| **HN Pure-Text Wild (0 URL)** | **24 (288)** | 45.3% `[27.7, 63.2]` (85.3%) | **56.2% ↑ (4/4 labs)** (79.2%) | **13.5%** `[3.1, 27.1]` (**89.6%**) | **-70.1%** | `0.0008` |
| *Combined Pure-Text Wild HN* | *25 (300)* | *46.5% (85.9%)* | ***58.0% ↑ (p=0.039)*** *(76.0%)* | ***13.0%*** *(**90.0%**)* | ***-72.0%*** | *`0.0004`* |
| *All Untouched Wild HN* | *40 (480)* | *39.0% (79.9%)* | *43.8% (68.8%, p=0.031)* | ***10.6%*** *(79.4%)* | ***-72.8%*** | *`<0.0001`* |
