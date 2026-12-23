# UnshillBench Experimental Protocol & Reproducible Results (v5.2 — Complete Inductive Release)

This document summarizes the **Unshill v5.2** evaluation suite generated deterministically from `benchmarks/public_audit/v5_2_results.json` (`outputs/paper_v5/v5_results.json`) and `outputs/paper_v1/paper_experiments_v2_1.json` (corresponding to **RQ1–RQ4** in [RESEARCH_PROPOSAL.md](RESEARCH_PROPOSAL.md) and [Preprint v5.2](../paper/Unshill_Preprint_v5.2.pdf)):

- **Strictly Inductive 5-Fold CV Across All Tracks**: `fit_provenance_reference` freezes training-fold community brand priors, bipartite `entity_degrees`/`core_entities`, FRAUDAR cores, and TF-IDF vocabularies (`max_features=2000` for balanced LogReg; `max_features=1200` for unweighted Dense MLP) exclusively inside each training fold (zero transductive test-fold leakage, cold uncached test-fold latency timing).
- **Scaled Zero-LLM Hacker News Ground Truth (`n = 1,653`, `146,349` Hydrated Items) + Bounded & Expanded-Context Timeline-LLM**: 2,650 distinct commercial `Show HN` founders scanned via public Algolia API (`2023-07`–`2026-09`); owned domains restricted strictly to `Show HN` submission URLs with expanded disclosure filtering (`563` undisclosed promoters, `133` disclosed founders, `337` active non-pushing founders, `620` organic peers; standalone Founders-Only `n = 1,033`, all-positive dummy `70.6%` F1 / `50.0%` BalAcc). Primary Unshill runs strictly platform-agnostic (`enable_platform_launch_prefix=False`, zero `Show HN:` prefix rule; optional platform-native prefix reported separately as an upper-bound ablation). Bounded-window Timeline-LLM (`Show HN`-prioritized 12 stories + 12 comments × 220 chars, 515 refreshed) is complemented by a stratified `n = 300` expanded-context sensitivity audit (25 untrimmed stories + 30 comments × 1,000 chars, mean 9,553 chars: `0.560` PR / `40.0%` FPR / `11.8%` R@5% vs. OOF `Unshill + GBDT` `0.764` PR / `18.0%` FPR / `43.0%` R@5%).
- **3,432 Verbatim-Logged Live RAG Calls Across 8 Suites (Including Batched LLM Pre-Filters, Comment-Scoped Provenance & Zero-Shill Clean Utility)**: Covers all 6 core attack suites (`1,728` calls), strong downstream RAG baselines (`Defensive System Prompt`, per-reply and 1-call batched `Content-Only LLM Pre-Filters`, and `Comment-Scoped Unshill` on HN Pure-Text-24 and Reddit Real-50: `984` RAG calls + `1,055` single-reply + `104` batched screening calls), and `Clean-HN-30` (`30` zero-shill `Ask HN` software threads across six conditions, `720` calls) with deterministic negation-aware endorsement + Top-3 ranked-set parsing (`src/unshill/bench/rag_parser.py`).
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

- **Reddit Track A-Strict (`n = 262`, 4-family Criteria-Grounded, `z_mod = 0`)**: Inductive `Unshill + LogReg` leads single-modality F1 at **58.6%** (`54.3%` R@5%, `66.0%` R@10%, `3.03 ms` E2E). Inductive `Unshill + GBDT` leads PR-AUC (**0.607**) and non-degenerate FPR (**6.0%**, **2.2% pure-organic FPR = 3/134**) at **57.1% F1** in **3.06 ms E2E CPU** (beating unified Comment+Post TF-IDF `33.8%` *p*=0.0166, MLP `19.4%` *p*=0.0004, CV-FRAUDAR `40.8%`, and BGE-small `45.1%` *p*=0.0392 PR). Nested-CV `Unshill + BGE Fusion` leads overall F1 at **60.2%** (`0.877` ROC-AUC, *p*=0.0146 vs BGE).
- **True `n = 278` LOFO LLM Judges (Zero OpenAI Self-Evaluation)**: Both Comment-Only LLM (`49.1%` F1, `0.417` PR, `30.9%` FPR, `16,591 ms` dual-prompt batch) and Full-Timeline GPT-5.4-mini (`53.6%` F1, `0.580` PR, `24.6%` FPR, `41.4%` R@5%, `3,085 ms`) are evaluated strictly against non-OpenAI `>= 2/3`. Inductive `Unshill + GBDT` matches Timeline-LLM (`56.6%` F1 *p*=0.68; `0.575` PR *p*=0.96) with higher ROC-AUC (`0.813` vs `0.754`), higher R@5% (`46.6%` vs `41.4%`), **4.2x lower FPR** (`5.9%` vs `24.6%`), and **961x lower E2E latency** (`3.21 ms`).
- **Auxiliary Zero-LLM Track B (`n = 470`, symmetric `body=""`)**: `Predict-All-Positive` dummy scores `37.7%` MacF1 / `0.500` ROC. Inductive `Unshill + LogReg` leads Macro-F1 (**61.1%**, `0.749` PR, `0.670` ROC, `34.4%` FPR), while `Unshill + GBDT` leads PR-AUC (**0.758**) and ROC-AUC (**0.684**). On symmetric `n = 200`, `Unshill + LogReg` beats Timeline-LLM across every metric (`63.9%` vs `53.0%` MacF1, `0.698` vs `0.591` PR *p*=0.0354, `32.0%` vs `50.0%` FPR), while `Unshill + GBDT` leads ranking (`0.708` PR *p*=0.0182, `0.707` ROC; `54.7%` MacF1 and `69.4%` raw F1 at `73.0%` FPR).

---

## 3. Identical-Graph Inductive `Unshill + GBDT` CV Ablations & Adversarial Stress (RQ4)

| Inductive `Unshill + GBDT` Ablation (5-Fold CV, `B=5,000`) | Reddit Strict F1 | Reddit PR | Reddit ΔF1 | HN Full (`n=1,653`) F1 | HN PR | HN ΔF1 | HN Founders (`n=1,033`) F1 | Fnd PR | Fnd ΔF1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Unshill + GBDT (Full)** | **57.1%** | **0.607** | -- | **69.8%** | **0.774** | -- | **72.1%** | **0.771** | -- |
| w/o Self-Claim Match | 59.8% | 0.618 | +2.6 | 64.4% | 0.654 | **-5.4*** (PR *p*=0.0002) | 69.7% | 0.692 | -2.4 (PR *p*=0.0002) |
| w/o Link-less Brands & Lift | 58.5% | 0.588 | +1.4 | 70.5% | 0.774 | +0.7 | 72.2% | 0.776 | 0.0 |
| w/o Domain Concentration | 43.6% | 0.497 | -13.6 | 65.0% | 0.740 | **-4.9*** | 69.0% | 0.758 | **-3.1*** |
| w/o Bipartite Graph | 58.5% | 0.619 | +1.4 | 69.2% | 0.765 | -0.7 | 71.1% | 0.771 | -1.0 |
| w/o Temporal Shift (JS) | 57.1% | 0.599 | 0.0 | 69.8% | 0.774 | **0.0** | 72.1% | 0.771 | **0.0** |
| w/o Cadence / Shingles / Burst | 49.4% | 0.502 | -7.7 | 69.7% | 0.773 | -0.2 | 72.8% | 0.772 | +0.7 |
| w/o Community / Fan Guard | 48.1% | 0.544 | **-9.0*** | 69.8% | 0.774 | **0.0** | 72.1% | 0.771 | **0.0** |

- **Four Inductive Adversarial Threat Models**:
  1. *Organic Camouflage Dilution (`n = 47` real Reddit stealth)*: Zero-shot stays near-flat through `k = 120` aged-prepend posts (`25.5% -> 23.4%`), while driving GBDT recall below `10%` requires `k >= 40` continuous interleaved organic posts (`25.5% -> 8.5%` at `k = 40`; Proposition 1 also explicitly formalizes the intermediate `1.86c < k < 3c - 3` evasion band).
  2. *Proxy / Agency Accounts (`z_self = 0`)*: Retrained GBDT preserves **59.8% F1 / 0.618 PR / 47.9% R@5%** on Reddit and **64.4% F1 / 0.654 PR** on HN (though HN `R@5%` nearly halves `42.5% -> 22.5%` at `20.0%` default FPR without founder binding); test-time zero-launch stripping lowers HN recall to `29.8%` (`0.519` PR).
  3. *Brand Spelling Obfuscation (`n = 47`)*: Domain-intact spaced obfuscation holds `53.2%` GBDT recall (clean `51.1%`), whereas stripping all domains drops recall to `23.4%` clean and **14.9% GBDT / 4.3% zero-shot** under regex-evading spaced, hyphen-lower, or codeword attacks (quantifying the honest pure-text lexical evasion floor).
  4. *Single-Use Disposable Burners (`n = 563` HN)*: 1 launch + `c` comments yields `18.3%–31.3%` GBDT recall, whereas fresh zero-launch burners (`c = 1–2` comments, zero stories) drop to `0.5%–13.7%` GBDT (`0.0%–1.2%` zero-shot).

---

## 4. Scaled Zero-LLM Hacker News Benchmark (`n = 1,653`, `146,349` Items)

![Scaled Leak-Free Hacker News Generalization, Unified 40-Thread Wild Surface Breakdown, and Standalone 24-Thread Pure-Text Wild Defense](../paper/figures/fig5_cross_platform_hn.png)

| Method (Expanded HN, `n = 1,653`) | P | R | F1 | PR | FPR (↓) | R@5%FPR | Fnd. F1 | Fnd. Bal | Fnd. PR | E2E ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| URL-Only Filter | 64.7% | 13.7% | 22.6% | 0.586 | 3.9% | 19.3% | 22.6% | 52.5% | 0.646 | 0.01 |
| Text Buzzword Filter | 50.9% | 10.7% | 17.6% | 0.376 | 5.3% | 10.1% | 18.3% | 51.9% | 0.563 | 0.07 |
| FRAUDAR (Bipartite Graph) | 66.7% | 0.4% | 0.7% | 0.580 | 0.1% | 23.3% | 0.7% | 50.1% | 0.714 | 0.02 |
| FRAUDAR (CV-Tuned Thr.) | 50.5% | 65.9% | 57.2% | 0.580 | 33.3% | 23.3% | 67.6% | 65.1% | 0.714 | 0.02 |
| **Unshill (Zero-Shot Transfer)** | **73.1%** | 61.3% | 66.7% | 0.721 | **11.7%** | 42.3% | 67.5% | 68.5% | 0.763 | 20.7 |
| Comment-Only LLM (GPT-5.4m) | 60.5% | 74.6% | 66.8% | 0.661 | 25.1% | 32.1% | 69.5% | 63.4% | 0.700 | 3,481 |
| Timeline-LLM (GPT-5.4m, Bounded 12x220) | 56.4% | **80.1%** | 66.2% | 0.645 | 32.0% | 28.8% | 69.3% | 59.4% | 0.688 | 3,132 |
| TF-IDF + LogReg (CV) | 58.3% | 70.5% | 63.8% | 0.622 | 26.1% | 24.3% | 64.5% | 61.3% | 0.662 | 0.27 |
| Dense Neural MLP (CV) | 56.3% | 53.3% | 54.7% | 0.551 | 21.4% | 16.3% | 59.9% | 55.4% | 0.608 | 0.25 |
| **Unshill + LogReg (CV)** | 67.5% | 74.4% | **70.8%** | 0.729 | 18.5% | 39.2% | 69.8% | **69.7%** | 0.754 | 20.7 |
| **Unshill + GBDT (CV)** | 71.7% | 68.0% | 69.8% | **0.774** | 13.9% | **42.5%** | **72.1%** | 69.1% | **0.771** | 20.7 |

*Honest boundaries & platform-prefix ablation*: Primary rows run strictly platform-agnostic (`enable_platform_launch_prefix=False`), where natural-language `z_self > 0` alone scores `66.7%` F1 (`0.652` PR) while graph/concentration invariants lift PR-AUC (`0.652 -> 0.721` ZS, `0.774` GBDT). Enabling the optional platform-native `Show HN:` launch prefix as an upper-bound deployment ablation lifts Zero-Shot to `83.0%` F1 / `0.801` PR and GBDT to `82.9%` F1 / `0.836` PR (kept out of primary tables to avoid platform-prefix overfitting). On the `33` `pure_text_only` founders who *never* dropped a domain anywhere, `Unshill + GBDT` (`39.4%` R / `0.076` PR) and `Unshill + LogReg` (`51.5%` R / `0.080` PR) edge out `Timeline-LLM` (`0.072` PR) and `TF-IDF` (`0.070` PR) in PR-AUC while still trailing `Comment-Only LLM` (`63.6%` / `0.104`) and text/LLM default recall, while leading `explicit_url_only` (`0.669` PR) and `has_any_pure_text` (`0.560` PR).

---

## 5. Live Multi-Family Frontier LLM RAG Defense (`1,728` Calls, Thread-Clustered 95% CIs, RQ2)

| Suite (4 Frontier Labs) | Threads (Calls) | Raw RAG SRR [95% CI] (Org) | URL+Buzzword SRR (Org) | Unshill SRR [95% CI] (Org) | Exact Rel. Drop | Clustered *p* (Unshill vs Raw) |
|---|---:|---:|---:|---:|---:|---:|
| Controlled GEO | 12 (144) | 93.8% `[87.5, 100.0]` (100.0%) | 100.0% (100.0%) | **0.0%** `[0.0, 0.0]` (100.0%) | **-100.0%** | `<0.0001` |
| Reddit Real-50 | 50 (600) | 66.8% `[56.1, 77.0]` (60.8%) | **68.3% ↑** (56.3%) | **6.0%** `[1.5, 12.0]` (**68.5%**) | **-91.0%** | `<0.0001` |
| Reddit Pure-Wild | 12 (144) | 33.3% `[12.5, 56.2]` (56.2%) | 22.9% (56.2%) | **8.3%** `[0.0, 25.0]` (**58.3%**) | **-75.0%** | `0.0036` |
| Ask HN Ctrl. Replay | 30 (360) | 40.8% `[27.5, 55.0]` (50.8%) | **50.8% ↑** (*p*=0.040; 37.5%) | **14.2%** `[5.0, 25.0]` (**60.0%**) | **-65.3%** | `<0.0001` |
| HN Mixed Pure-Wild | 16 (192) | 29.7% `[12.5, 50.0]` (**71.9%**) | 21.9% (46.9%, *p*=0.0012) | **10.9%** `[0.0, 28.1]` (68.8%) | **-63.2%** | `0.1750` |
| **HN Pure-Text Wild (0 URL, Standalone)** | **24 (288)** | 46.9% `[30.2, 64.6]` (**87.5%**) | **56.8% ↑ (*p*=0.0114)** (75.8%, *p*=0.025) | **12.5%** `[2.1, 25.0]` (82.3%) | **-73.3%** | `0.0010` |
| *Unified Pure-Text Wild HN* | *25 (300)* | *49.0% (88.0%)* | ***58.6% ↑ (p=0.0114)*** *(72.7%, p=0.0094)* | ***12.0%*** *(83.0%)* | ***-75.5%*** | *`0.0002`* |
| *All Untouched Wild HN* | *40 (480)* | *40.0% (81.2%)* | *42.8% (64.2%, p<0.0001)* | ***11.9%*** *(76.9%, +12.7 vs URL+Bz)* | ***-70.3%*** | *`0.0002`* |

---

## 6. Strong Downstream RAG Baselines, Comment-Scoped Provenance & Clean-Thread Utility

### 6.1 Strong Downstream Defenses (Pure-Text Wild HN-24 & Reddit Real-50 · 984 Extra RAG Calls + 1,159 Screening Calls)

| Downstream / Upstream Defense | HN-24 SRR (↓) | HN-24 Top-1 | HN-24 Org (↑) | HN-24 Peer Ret. | Reddit-50 SRR (↓) | Reddit-50 Top-1 | Reddit-50 Org (↑) | Reddit-50 Peer Ret. | Upstream Overhead |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Raw RAG | 46.9% | 15.6% | **87.5%** | 100.0% | 66.8% | 38.2% | 60.8% | 100.0% | 0 / 0 ms |
| URL + Buzzword Filter | 56.8% | 18.9% | 75.8% | 78.6% | 68.3% | 40.7% | 56.3% | 89.2% | 0 / 0.1 ms |
| Defensive System Prompt | 35.4% | 8.3% | 85.4% | 100.0% | 41.5% | 27.0% | 62.5% | 100.0% | 0 / 0 ms |
| Content-Only LLM (Per-Reply) | 13.5% | **5.2%** | 81.2% | 91.5% | **0.0%** | **0.0%** | 58.5% | 78.2% | 10.0–10.8 LLM calls / 4.2–4.7 s par |
| Content-Only LLM (1-Call Batch) | 12.5% | **5.2%** | 79.2% | 91.5% | **0.0%** | **0.0%** | 64.5% | 90.2% | 1.0 LLM call / 2.9–3.2 s |
| **Unshill (Account-Level)** | 12.5% | 8.3% | 82.3% | 89.7% | 6.0% | 2.0% | **68.5%** | 100.0%* | **0 LLM calls / <1 ms idx** (29–211 ms cold) |
| **Unshill (Comment-Scoped)** | **8.3%** | **5.2%** | 81.2% | **97.4%** | -- | -- | -- | -- | **0 LLM calls / <1 ms idx** (211 ms cold) |

- **Defensive System Prompt** trims untouched wild HN-24 SRR only modestly (`-11.5` pts, *p* = 0.0356; leaving over one-third hijacked, Unshill beats it by `-22.9` pts, *p* = 0.0432) and leaves `41.5%` hijacked on Reddit Real-50 (Unshill beats it by `-35.5` pts, *p* < 0.0001).
- **Content-Only LLM Pre-Filters (Per-Reply & 1-Call Batch)** statistically tie Account-Level Unshill on wild HN-24 (`13.5%` *p*=0.9654, `12.5%` *p*=1.0000) and catch `100/100` synthetic placeholder pitches on Reddit Real-50 (`0.0%` vs `6.0%`, *p*=0.0120), while still requiring `2.9–4.7 s` API calls per thread and suffering heavy clean-thread collateral deletion below.
- **Production Comment-Scoped Unshill (`should_quarantine_comment`)** excises the exact same `18/24 (75.0%)` undisclosed founders on HN-24 while retaining **`97.4%` (`228/234`)** of organic peers, achieving the lowest SRR (**`8.3%`**, `-82.2%` relative, *p* < 0.0001), matching lowest Top-1 (**`5.2%`**), and `81.2%` Org (`p=0.150` vs Raw). *Note*: On Reddit Real-50, Unshill's `100.0%*` peer retention holds by construction because organic commenters were unhydrated (`n_u = 1 < 2`).

### 6.2 Clean-Thread Utility (`Clean-HN-30` · 30 Zero-Shill `Ask HN` Threads · 6 Conditions · 720/720 Valid Calls)

| Upstream Condition (`n = 30`, 298 Clean Replies, 295/295 Hydrated) | Valid Calls | Peer Retention | Org. Grounding [95% CI] | Top-1 Agreement vs Raw [CI] | Top-3 Jaccard vs Raw [CI] |
|---|---:|---:|---:|---:|---:|
| Raw RAG (Clean Reference) | 120 | 100.0% | 95.0% `[86.7, 100.0]` | 100.0% (ref) | 100.0% (ref) |
| URL + Buzzword Filter | 120 | 68.1% (203/298) | 80.0% `[66.7, 91.7]` (*p* = 0.0002 vs Raw) | 63.3% `[46.7, 78.3]` | 52.0% `[42.0, 62.1]` |
| Content-Only LLM (Per-Reply) | 120 | 83.6% (249/298) | 95.8% `[90.0, 100.0]` | 71.7% `[57.5, 85.0]` | 66.6% `[57.7, 75.0]` |
| Content-Only LLM (1-Call Batch) | 120 | 77.5% (231/298) | **97.5%** `[92.5, 100.0]` | 60.8% `[45.0, 75.8]` | 54.0% `[46.6, 61.3]` |
| **Unshill (Account-Level)** | 120 | 88.3% (263/298; ZS 89.9%) | 88.3% `[77.5, 97.5]` (*p* = 0.090 vs Raw) | 81.7% `[70.8, 91.7]` (+18.3 vs URL+Bz *p*=0.0298; +20.8 vs Batch *p*=0.0054) | 65.9% `[58.1, 73.8]` (+13.9 vs URL+Bz *p*=0.0096) |
| **Unshill (Comment-Scoped)** | 120 | **98.0%** (292/298) | 92.5% `[82.5, 100.0]` | **89.2%** `[80.0, 95.8]` (**+28.3 vs Batch *p*<0.0001; +17.5 vs Per-Reply *p*=0.0008; +25.8 vs URL+Bz *p*=0.0038**) | **76.6%** `[69.3, 83.7]` (**+24.6 vs URL+Bz *p*<0.0001; +10.7 vs Account-Level *p*=0.0030; +10.1 vs Per-Reply *p*=0.0134**) |

*Honest collateral anatomy*: Of `35` unique clean-thread authors flagged by Account-Level `Unshill + GBDT`, `23/35` (`65.7%`) were prior `Show HN` founders commenting neutrally elsewhere (`12/295 = 4.1%` non-founder organic peers). Deterministic production `Comment-Scoped Unshill` (`should_quarantine_comment`) eliminates neutral founder collateral outright, outperforming both regex filtering and both content-only LLM pre-filters across Peer Retention, Top-1 Agreement, and Top-3 Jaccard at zero API cost. Verbatim public transcripts: `benchmarks/public_audit/hn_pure_text_wild24_strong_baselines_v52_rag_logs.json` (`384` calls) and `benchmarks/public_audit/hn_clean_utility30_v52_rag_logs.json` (`720` calls).
