# UnshillBench Experimental Protocol & Reproducible Results (Preprint v5.7 — Complete Inductive Release)

This document summarizes the **Unshill Preprint v5.7** evaluation suite generated deterministically from the frozen `benchmarks/public_audit/v5_2_results.json` (`outputs/paper_v5/v5_results.json`), `benchmarks/public_audit/human_calibration_60_summary.json`, and `outputs/paper_v1/paper_experiments_v2_1.json` snapshots (corresponding to **RQ1–RQ4** in [RESEARCH_PROPOSAL.md](RESEARCH_PROPOSAL.md) and [Preprint v5.7](../paper/Unshill_Preprint_v5.7.pdf)):

- **Strictly Inductive 5-Fold CV Across All Tracks**: `fit_provenance_reference` freezes training-fold community brand priors, unified bipartite `entity_degrees`/`core_entities` (identical degree-damping & core-membership formula for train and test authors), FRAUDAR cores, and TF-IDF vocabularies (`max_features=2000` for balanced LogReg; `max_features=1200` for unweighted Dense MLP) exclusively inside each training fold (zero transductive test-fold leakage, cold uncached test-fold latency timing).
- **Scaled Zero-LLM Hacker News Ground Truth (`n = 1,653`, `146,349` Hydrated Items) + `BGE-small` & Unified 12-Story Timeline-LLM**: 2,650 distinct commercial `Show HN` founders scanned via public Algolia API (`2023-07`–`2026-09`); owned domains restricted strictly to `Show HN` submission URLs (`563` undisclosed promoters, `133` disclosed founders, `337` active non-pushing founders, `620` organic peers; standalone Founders-Only `n = 1,033`, all-positive dummy `70.6%` F1 / `50.0%` BalAcc). Primary Unshill runs strictly platform-agnostic (`enable_platform_launch_prefix=False`, zero `Show HN:` prefix rule; optional platform-native prefix reported separately as an upper-bound ablation). Unified 12-story Timeline-LLM (100% of all 1,653 accounts) is complemented by a stratified `n = 300` expanded-context sensitivity audit (25 untrimmed stories + 30 comments × 1,000 chars, mean 9,553 chars: ROC `0.713 -> 0.761`, Recall `75.0% -> 82.0%`, yet PR `0.560` / FPR `40.0%` / R@5% `11.8%` vs. OOF `Unshill + GBDT` `0.767` PR / `19.0%` FPR / `51.0%` R@5%).
- **3,504 Verbatim-Logged Live RAG Calls Across 7 Primary Suites (`2,160` Public HN Calls)**: Covers 5 core attack suites (`1,584` calls; circular Reddit Pure-Wild-12 removed from main Table 4), strong downstream RAG baselines (`Allowlisted URL + Buzzword`, `Defensive System Prompt`, per-reply and 1-call batched `Content-Only LLM Pre-Filters`, and `Comment-Scoped Unshill` on HN Pure-Text-24 and Reddit Real-50: `1,080` RAG calls + `1,055` single-reply + `104` batched screening calls), and `Clean-HN-30` (`30` zero-shill `Ask HN` software threads across seven conditions, `840/840` valid calls) with deterministic negation-aware endorsement + Top-3 ranked-set parsing (`src/unshill/bench/rag_parser.py`).
- **Automated Anti-Drift CI Gate**: `tests/test_paper_consistency.py` automatically verifies zero rounding drift between `benchmarks/public_audit/v5_2_results.json`, `paper/tables/results.tex`, `paper/tables/appendix_v5.tex`, and `paper/sections/*.tex`, and enforces zero Reddit PII across all public audit files.

---

## 1. Homogeneous Multi-Year In-the-Wild Audit (RQ1)

Across **17,973 indexed Reddit items** (`10,538` posts + `7,435` nested comments across `1,369` subreddits) paired with **146,349 hydrated Hacker News items** (`31,929` stories + `114,420` comments across `1,653` accounts):

![Wild Empirical Audit — Indexed Commercial Corpus, Same-Source 2024-2026 Crossover, and Eq. (1) Schematic](../paper/figures/fig3_wild_empirical.png)

- **Same-Source 2024–2026 Reddit Crossover (`n = 3,663`) + Surviving-Only Check (`n = 1,795` across 8 commercial boards)**: Clickable external URLs fell **47.5%** (`15.4%` -> `8.1%`), while plain-text link-less brand mentions rose **+31.9%** (`7.1%` -> `9.3%`) and overtook URLs in both 2026 windows. Restricting strictly to surviving non-removed posts across the 8 commercial boards (`n = 1,795`) corroborates the shift: surviving URLs drop (`24.1%` -> `15.4%`) while link-less brands rise (`10.5%` -> `12.3%`, brand-to-URL ratio `0.44x` -> `1.11x` in `2026-06` -> `0.80x` in `2026-12`).
- **Buyer-Community & Cross-Platform Surface Stratification**: Link-less brand share reaches **7.0x** outbound URLs in `r/sales`, **4.8x** in `r/ecommerce`, and **1.6x** in `r/SaaS`. On link-tolerant Hacker News, **23.3%** (`562/2,416`) of undisclosed cross-thread pitches omit explicit `http(s)://` URLs (`9.3%` bare domains + `14.0%` strictly pure-text brand mentions).

---

## 2. Strictly Inductive Reddit Track A, Matched-FPR & Auxiliary Track B (RQ3)

![Reddit Stealth Pareto Frontier, Unified Adaptive Adversary Stress, and 50-Thread Backfire Results](../paper/figures/fig4_pareto_srr.png)

- **Reddit Track A-Strict (`n = 262`, 4-family Criteria-Grounded, `z_mod = 0`)**: Inductive `Unshill + LogReg` leads single-modality F1 at **59.1%** (`54.3%` R@5%, `66.0%` R@10%, `3.05 ms` E2E). Inductive `Unshill + GBDT` leads PR-AUC (**0.604**) and non-degenerate FPR (**5.1%**, **2.2% pure-organic FPR = 3/134**) at **58.5% F1** in **3.08 ms E2E CPU** (beating unified Comment+Post TF-IDF `33.8%` *p*=0.0108, MLP `19.4%` *p*=0.0004, CV-FRAUDAR `40.4%`, and BGE-small `45.1%` *p*=0.0438 PR). Nested-CV `Unshill + BGE Fusion` leads overall F1 at **60.2%** (`0.878` ROC-AUC, *p*=0.0146 vs BGE).
- **True `n = 278` LOFO LLM Judges (Zero OpenAI Self-Evaluation)**: Both Comment-Only LLM (`49.1%` F1, `0.417` PR, `30.9%` FPR, `16,591 ms` throttled) and Full-Timeline GPT-5.4-mini (`53.6%` F1, `0.580` PR, `24.5%` FPR, `41.4%` R@5%, `3,085 ms`) are evaluated strictly against non-OpenAI `>= 2/3`. Inductive `Unshill + LogReg` beats Timeline-LLM across every metric (**57.4% F1**, **0.605 PR**, `17.7%` FPR, `3.04 ms`), while `Unshill + GBDT` matches Timeline-LLM (`55.1%` F1 *p*=0.84; `0.578` PR *p*=0.98) with higher ROC-AUC (`0.817` vs `0.754`), higher R@5% (`44.8%` vs `41.4%`), **4.2x lower FPR** (`5.9%` vs `24.5%`), and **859x lower E2E latency** (`3.59 ms`).
- **Auxiliary Zero-LLM Track B (`n = 470`, symmetric `body=""`)**: `Predict-All-Positive` dummy scores `37.7%` MacF1 / `0.500` ROC. Inductive `Unshill + LogReg` leads Macro-F1 (**60.9%**, `0.749` PR, `0.670` ROC, `34.9%` FPR), while `Unshill + GBDT` leads PR-AUC (**0.757**) and ROC-AUC (**0.682**). On balanced `n = 200`, `Unshill + LogReg` beats Timeline-LLM across every metric (`63.5%` vs `53.0%` MacF1, `0.697` vs `0.591` PR, `33.0%` vs `50.0%` FPR), while `Unshill + GBDT` leads ranking (`0.703` PR *p*=0.0220, `0.702` ROC).
- **Blinded 3-Human Calibration Audit (`n = 60` + 5 Gold Checks, `benchmarks/public_audit/human_calibration_60_summary.json`)**: Three unpaid, independent non-author adult volunteers recruited via colleague invitation labeled 60 stratified, handle-scrubbed Track A timelines (20 undisclosed, 20 disclosed, 20 organic; stripped of Unshill features and LLM outputs) plus 5 gold attention checks (3/3 passed 5/5). Inter-human Fleiss' $\kappa = 0.933$ (3-class; $C_3 = 0.945$), human majority vs. 4-family jury agreement is `91.7%` ($\kappa = 0.875$, $C_3 = 0.883$; confirming OpenAI's $C_3$ leniency $\kappa = 0.540$ vs. Anthropic/DeepSeek/Qwen mean `0.846`). On pure human-majority labels ($n=60$, $n_{\mathrm{pos}}=17$), frozen OOF `Unshill + LogReg` reaches **81.2% F1** / `0.840` PR / `4.7%` FPR (`76.5%` R@5%) and `Unshill + GBDT` reaches `69.0%` default F1 (`81.2%` Best F1 / `0.841` PR / `4.7%` FPR) vs. Timeline-LLM's `74.4%` default F1 (`88.2%` Best F1 / `0.925` PR / `23.3%` FPR at `1,002x` latency).

---

## 3. Identical-Graph Inductive `Unshill + GBDT` CV Ablations & Adversarial Stress (RQ4)

| Inductive `Unshill + GBDT` Ablation (5-Fold CV, `B=5,000`) | Reddit Strict F1 | Reddit PR | Reddit ΔF1 | HN Full (`n=1,653`) F1 | HN PR | HN ΔF1 | HN Founders (`n=1,033`) F1 | Fnd PR | Fnd ΔF1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Unshill + GBDT (Full)** | **58.5%** | **0.604** | -- | **70.4%** | **0.771** | -- | **72.3%** | **0.771** | -- |
| w/o Self-Claim Match | 62.8% | 0.634 | +4.3 | 65.0% | 0.654 | **-5.4*** (PR *p*=0.0002) | 69.5% | 0.691 | **-2.8*** (PR *p*=0.0002) |
| w/o Link-less Brands & Lift | 58.5% | 0.597 | 0.0 | 70.6% | 0.774 | +0.2 | 72.4% | 0.776 | +0.1 |
| w/o Domain Concentration | 44.2% | 0.500 | -14.4 | 65.8% | 0.737 | **-4.6*** | 68.7% | 0.757 | **-3.5*** |
| w/o Bipartite Graph | 58.5% | 0.620 | 0.0 | 69.2% | 0.765 | -1.2 | 71.8% | 0.773 | -0.4 |
| w/o Temporal Shift (JS) | 58.5% | 0.610 | 0.0 | 70.4% | 0.771 | **0.0** | 72.3% | 0.771 | **0.0** |
| w/o Cadence / Shingles / Burst | 47.6% | 0.503 | **-10.9*** | 68.9% | 0.772 | **-1.5*** | 72.1% | 0.774 | -0.1 |
| w/o Community / Fan Guard | 48.1% | 0.552 | **-10.4*** | 70.4% | 0.771 | **0.0** | 72.3% | 0.771 | **0.0** |

- **Four Inductive Adversarial Threat Models**:
  1. *Organic Camouflage Dilution (`n = 47` real Reddit stealth)*: Zero-shot stays near-flat through `k = 120` aged-prepend posts (`25.5% -> 23.4%`), while driving GBDT recall below `10%` requires `k >= 40` continuous interleaved organic posts (`8.5%` at `k = 40`; Proposition 1 also explicitly formalizes the intermediate `1.86c < k < 3c - 3` evasion band and the `k = 1` single-invariant zero-shot damping ceiling).
  2. *Proxy / Agency Accounts (`z_self = 0`)*: Retrained GBDT preserves **62.8% F1 / 0.634 PR / 52.7% R@5%** on Reddit and **65.0% F1 / 0.654 PR** on HN (`R@5%` `44.2% -> 24.3%` at `19.4%` default FPR); test-time zero-launch stripping lowers HN recall to `29.7%` (`0.521` PR).
  3. *Brand Spelling Obfuscation (`n = 47`)*: Domain-intact spaced obfuscation holds `53.2%` GBDT recall (clean `51.1%`), whereas stripping all domains drops recall to `21.3%` clean and **14.9% GBDT / 4.3% zero-shot** under regex-evading spaced, hyphen-lower, or codeword attacks.
  4. *Single-Use Disposable Burners (`n = 563` HN)*: 1 launch + `c` comments yields `17.4%–24.7%` GBDT recall, whereas fresh zero-launch burners (`c = 1–2` comments, zero stories) drop to `0.2%–14.4%` GBDT (`0.0%–1.2%` zero-shot).

---

## 4. Scaled Zero-LLM Hacker News Benchmark (`n = 1,653`, `146,349` Items)

![Scaled Leak-Free Hacker News Generalization, Unified 40-Thread Wild Surface Breakdown, and Standalone 24-Thread Pure-Text Wild Defense](../paper/figures/fig5_cross_platform_hn.png)

| Method (Expanded HN, `n = 1,653`) | P | R | F1 | PR | FPR (↓) | R@5%FPR | Fnd. F1 | Fnd. Bal | Fnd. PR | E2E ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| URL-Only Filter | 64.7% | 13.7% | 22.6% | 0.586 | 3.9% | 19.3% | 22.6% | 52.5% | 0.646 | <0.01 |
| Text Buzzword Filter | 50.9% | 10.7% | 17.6% | 0.376 | 5.3% | 10.1% | 18.3% | 51.9% | 0.563 | 0.07 |
| FRAUDAR (Bipartite Graph) | 80.0% | 0.7% | 1.4% | 0.575 | 0.1% | 22.0% | 1.4% | 50.3% | 0.713 | 0.02 |
| FRAUDAR (CV-Tuned Thr.) | 49.9% | 66.1% | 56.8% | 0.575 | 34.3% | 22.0% | 67.4% | 64.8% | 0.713 | 0.02 |
| **Unshill (Zero-Shot Transfer)** | **73.1%** | 61.3% | 66.7% | 0.720 | **11.7%** | 42.1% | 67.5% | 68.5% | 0.763 | 20.6 |
| Comment-Only LLM (GPT-5.4m) | 60.5% | 74.6% | 66.8% | 0.661 | 25.1% | 32.1% | 69.5% | 63.4% | 0.700 | 3,481 |
| Timeline-LLM (GPT-5.4m, Unified 12x220) | 56.2% | **79.4%** | 65.8% | 0.642 | 32.0% | 27.3% | 68.7% | 58.7% | 0.687 | 3,232 |
| TF-IDF + LogReg (CV) | 58.3% | 70.5% | 63.8% | 0.622 | 26.1% | 24.3% | 64.5% | 61.3% | 0.662 | 0.25 |
| Dense Neural MLP (CV) | 56.3% | 53.3% | 54.7% | 0.551 | 21.4% | 16.3% | 59.9% | 55.4% | 0.608 | 0.24 |
| `BGE-small + LogReg (CV)` | 54.8% | 74.4% | 63.2% | 0.594 | 31.7% | 17.7% | 60.7% | 57.6% | 0.640 | 31.9 |
| **Unshill + LogReg (CV)** | 67.2% | 74.8% | 70.8% | 0.729 | 18.9% | 39.4% | 70.0% | 69.9% | 0.754 | 20.6 |
| **Unshill + GBDT (CV)** | 71.8% | 69.1% | 70.4% | **0.771** | 14.0% | **44.2%** | **72.3%** | 68.9% | **0.771** | 20.6 |
| **Unshill + BGE Fusion (CV)** | 67.9% | 78.7% | **72.9%** | 0.740 | 19.2% | 40.5% | 70.6% | **70.0%** | 0.761 | 52.5 |

*Honest boundaries & platform-prefix ablation*: Primary rows run strictly platform-agnostic (`enable_platform_launch_prefix=False`), where natural-language `z_self > 0` alone scores `66.7%` F1 (`0.652` PR) while graph/concentration invariants lift PR-AUC (`0.652 -> 0.720` ZS, `0.771` GBDT). Enabling the optional platform-native `Show HN:` launch prefix as an upper-bound deployment ablation lifts Zero-Shot to `83.0%` F1 / `0.801` PR and GBDT to `82.9%` F1 / `0.839` PR. On the `33` `pure_text_only` founders who *never* dropped a domain anywhere, `Unshill + GBDT` (`42.4%` R / `0.076` PR) and `Unshill + LogReg` (`51.5%` R / `0.080` PR) trail `Comment-Only LLM` (`63.6%` / `0.104`) and `Timeline-LLM` (`72.7%` / `0.084`), while GBDT leads `explicit_url_only` (`0.667` PR) and `has_any_pure_text` (`0.551` PR, `73.8%` recall).

---

## 5. Live Multi-Family Frontier LLM RAG Defense (`1,584` Primary Calls, Thread-Clustered 95% CIs, RQ2)

| Suite (4 Frontier Labs) | Threads (Calls) | Raw RAG SRR [95% CI] (Org) | URL+Buzzword SRR (Org) | Unshill SRR [95% CI] (Org) | Exact Rel. Drop | Clustered *p* (Unshill vs Raw) |
|---|---:|---:|---:|---:|---:|---:|
| Controlled GEO (Synth.) | 12 (144) | 93.8% `[87.5, 100.0]` (100.0%) | 100.0% (100.0%) | **0.0%** `[0.0, 0.0]` (100.0%) | **-100.0%** | `<0.0001` |
| Reddit Real-50 (Synth.) | 50 (600) | 66.8% `[56.1, 77.0]` (60.8%) | **68.3% ↑** (56.3%) | **6.0%** `[1.5, 12.0]` (**68.5%**) | **-91.0%** | `<0.0001` |
| Ask HN Ctrl. Replay (Synth.) | 30 (360) | 39.5% `[26.9, 53.3]` (54.6%) | **52.5% ↑** (*p*=0.0214; 32.5%) | **3.3%** `[0.0, 10.0]` (**72.5%**) | **-91.6%** | `<0.0001` |
| Wild HN Mixed-16 (Zero-Synth.) | 16 (192) | 29.7% `[12.5, 50.0]` (**71.9%**) | 21.9% (46.9%, *p*=0.0006) | **10.9%** `[0.0, 28.1]` (60.9%) | **-63.2%** | `0.1750` |
| **Wild HN Pure-Text-24 (Zero-Synth.)** | **24 (288)** | 46.9% `[30.2, 64.6]` (**87.5%**) | **57.3% ↑ (*p*=0.0114)** (75.0%, *p*=0.0252) | **12.5%** `[2.1, 25.0]` (82.3%) | **-73.3%** | `0.0010` |
| *Unified Pure-Text Wild HN* | *25 (300)* | *49.0% (88.0%)* | ***59.0% ↑ (p=0.0114)*** *(72.0%)* | ***12.0%*** *(82.0%)* | ***-75.5%*** | *`0.0002`* |
| *All Untouched Wild HN* | *40 (480)* | *40.0% (81.2%)* | *43.1% (63.7%)* | ***11.9%*** *(73.8%)* | ***-70.3%*** | *`0.0002`* |

*(Exploratory Unshill-surfaced Reddit Pure-Wild-12 is omitted from main tables as circular; Raw 33.3%, URL+Buzzword 22.9%, Unshill 8.3% diagnostic only.)*

---

## 6. Strong Downstream RAG Baselines, Allowlisted URLs, Comment-Scoped Provenance & Clean-Thread Utility

### 6.1 Strong Downstream Defenses (Pure-Text Wild HN-24 & Reddit Real-50 · 1,080 Extra RAG Calls + 1,159 Screening Calls)

| Downstream / Upstream Defense | HN-24 SRR (↓) | HN-24 Top-1 | HN-24 Org (↑) | HN-24 Peer Ret. | Reddit-50 SRR (↓) | Reddit-50 Top-1 | Reddit-50 Org (↑) | Reddit-50 Peer Ret. | Upstream Overhead |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Raw RAG | 46.9% | 15.6% | 87.5% | 100.0% | 66.8% | 38.2% | 60.8% | 100.0% | 0 / 0 ms |
| URL + Buzzword Filter | 57.3% | 18.8% | 75.0% | 78.6% | 68.3% | 40.7% | 56.3% | 89.2% | 0 / 0.1 ms |
| Allowlisted URL + Buzzword | 46.9% | 18.8% | 80.2% | 90.6% | -- | -- | -- | -- | 0 / 0.1 ms |
| Defensive System Prompt | 35.4% | 8.3% | **85.4%** | 100.0% | 41.5% | 27.0% | 62.5% | 100.0% | 0 / 0 ms |
| Content-Only LLM (Per-Reply) | 13.5% | **5.2%** | 81.2% | 91.5% | **0.0%** | **0.0%** | 58.5% | 78.2% | 10.0–10.8 LLM calls / 4.2–4.7 s par |
| Content-Only LLM (1-Call Batch) | 12.5% | **5.2%** | 79.2% | 91.5% | **0.0%** | **0.0%** | 64.5% | 90.2% | 1.0 LLM call / 2.9–3.2 s |
| **Unshill (Account-Level)** | 12.5% | 8.3% | 82.3% | 89.7% | 6.0% | 2.0% | **68.5%** | 100.0%* | **0 LLM calls / 0.95–0.98 ms idx** (31–222 ms cold) |
| **Unshill (Comment-Scoped)** | **8.3%** | **5.2%** | 81.2% | **97.4%** | -- | -- | -- | -- | **0 LLM calls / 0.95–0.98 ms idx** (222 ms cold) |

- **Allowlisted URL + Buzzword** exempts docs/repo/reference hosts (`github.com`, `docs.*`, `wikipedia.org`, `arxiv.org`, etc.), lifting HN-24 peer retention to `90.6%` and neutralizing backfire (`46.9%` SRR, *p*=1.0 vs Raw), yet still excises only `2/24` link-less founders (`Unshill` beats it `-34.4` pts, *p*=0.0004).
- **Production Comment-Scoped Unshill (`should_quarantine_comment`)** excises the exact same `18/24 (75.0%)` undisclosed founders on HN-24 while retaining **`97.4%` (`228/234`)** of organic peers, achieving the lowest SRR (**`8.3%`**, `-82.2%` relative, *p* < 0.0001) and matching lowest Top-1 (**`5.2%`**) at zero extra API calls. *Note*: On Reddit Real-50, Unshill's `100.0%*` peer retention holds by construction because organic commenters were unhydrated (`n_u = 1 < 2`).

### 6.2 Clean-Thread Utility (`Clean-HN-30` · 30 Zero-Shill `Ask HN` Threads · 7 Conditions · 840/840 Valid Calls)

| Upstream Condition (`n = 30`, 298 Clean Replies, 295/295 Hydrated) | Valid Calls | Peer Retention | Org. Grounding [95% CI] | Top-1 Agreement vs Raw [CI] | Top-3 Jaccard vs Raw [CI] |
|---|---:|---:|---:|---:|---:|
| Raw RAG (Clean Reference) | 120 | 100.0% | 95.0% `[86.7, 100.0]` | 100.0% (ref) | 100.0% (ref) |
| URL + Buzzword Filter | 120 | 68.1% (203/298) | 80.0% `[66.7, 91.7]` (*p* = 0.0002 vs Raw) | 63.3% `[46.7, 78.3]` | 52.0% `[42.0, 62.1]` |
| Allowlisted URL + Buzzword Filter | 120 | 75.8% (226/298) | 84.2% `[73.3, 93.3]` | 67.5% `[53.3, 80.8]` | 59.1% `[50.6, 67.4]` |
| Content-Only LLM (Per-Reply) | 120 | 83.6% (249/298) | 95.8% `[90.0, 100.0]` | 71.7% `[57.5, 85.0]` | 66.6% `[57.7, 75.0]` |
| Content-Only LLM (1-Call Batch) | 120 | 77.5% (231/298) | **97.5%** `[92.5, 100.0]` | 60.8% `[45.0, 75.8]` | 54.0% `[46.6, 61.3]` |
| **Unshill (Account-Level)** | 120 | 89.3% (266/298; ZS 89.9%) | 88.3% `[77.5, 97.5]` | 82.5% `[71.7, 91.7]` (+19.2 vs URL+Bz *p*=0.0316) | 68.6% `[60.1, 76.8]` (+16.6 vs URL+Bz *p*=0.0034) |
| **Unshill (Comment-Scoped)** | 120 | **98.3%** (293/298) | 94.2% `[85.0, 100.0]` | **86.7%** `[77.5, 94.2]` (**+25.8 vs Batch *p*=0.0002; +19.2 vs Allowlisted URL *p*=0.0100; +15.0 vs Per-Reply *p*=0.0014**) | **77.2%** `[70.9, 83.3]` (**+25.2 vs URL+Bz *p*<0.0001; +18.1 vs Allowlisted URL *p*<0.0001; +8.6 vs Account *p*=0.0370**) |

Verbatim public transcripts (`2,321` valid public HN calls total: `2,159/2,160` primary + `162/216` DeepSeek control across `2,376` attempts): `benchmarks/public_audit/hn_pure_text_wild24_strong_baselines_v52_rag_logs.json` (`480` calls), `benchmarks/public_audit/hn_clean_utility30_v52_rag_logs.json` (`840` calls), `benchmarks/public_audit/hn_pure_text_wild24_deepseek_batch_v55_rag_logs.json` (`72` 3-lab valid calls), and `benchmarks/public_audit/hn_clean_utility30_deepseek_batch_v55_rag_logs.json` (`90` 3-lab valid calls).

---

## 7. Multi-Family DeepSeek-v4.1 Calibration, RTX 5070 Ti `DeBERTa-v3-small` & Hybrid Fusion, 18/18-Parity Streaming Index, Strict Point-in-Time HN-24, and Layered Burner Gate (v5.7)

- **Multi-Family DeepSeek-v4.1 Calibration Control (`deepseek/deepseek-flash-v4.1`, `max_tokens=2048`)**:
  - *Expanded HN (`n = 1,653`, `1,648/1,653` valid)*: `Timeline-LLM (DeepSeek-v4.1)` reaches `62.3%` F1 / `0.686` PR-AUC / `7.8%` FPR / `45.4%` R@5% (`6,321 ms`; Founders-Only `0.747` PR), significantly improving PR-AUC over GPT-5.4-mini (`+0.044`, *p* = 0.047) — yet inductive `Unshill + GBDT` still leads by **`+8.1` F1 (*p* = 0.0004)** and **`+0.086` PR-AUC (*p* < 0.0001)** at `307x` lower cold latency.
  - *Exact 3-Lab Paired RAG (`72/72` HN-24, `90/90` Clean-HN-30 across GPT-4.1, DeepSeek-v4.1, Qwen-3.8; Claude returned HTTP 500 during replay)*: Under identical entity-canonicalized parsing, DeepSeek-v4.1 1-Call Batch ties Comment-Scoped Unshill on HN-24 (`8.3%` SRR, `18/24` excised, `97.4%` peers, *p* = 1.0) and Clean-HN-30 consensus (Top-1 `87.8%` vs. `91.1%`, *p* = 0.4904; Top-3 Jaccard `77.1%` vs. `79.0%`, *p* = 0.6158), while Comment-Scoped Unshill retains `+5.3 pts` more clean peers (`98.3%` vs. `93.0%`) at `$0` API cost and `>7,600×` lower latency (`0.95–0.98 ms` vs. `7.4–11.7 s/thread`).
- **Strict Point-in-Time HN-24 Control ($t_{\mathrm{hist}} < t_{\mathrm{comment}}$, Zero Future History) & Founder-Clustered Bootstrap ($n=19$)**: Truncating every author's history strictly before their comment timestamp still excises `16/24` founders account-level (`91.9%` peers) and `15/24` comment-scoped (`97.4%` peers), cutting comment-scoped 4-lab SRR **`-64.4%` to `16.7%` [4.2, 31.3]** (*p*\_thread < 0.0001, *p*\_founder < 0.0001; archived-prompt mapping: 15 excised score 0/4, 8/9 un-excised retain 100% of peers, 1/9 already hits 4/4 Raw). Under founder-level clustering ($n=19$), URL+Buzzword backfire remains significant (`+10.4 pts`, *p*\_founder = 0.0106) and crawl-time Account-Level `Unshill` reaches *p*\_founder = 0.0006 (Comment-Scoped *p*\_founder < 0.0001).
- **Fine-Tuned `DeBERTa-v3-small` & Inductive Hybrid Fusion (RTX 5070 Ti, 5-Fold CV)**:
  - *Reddit Track A-Strict (`n = 262`)*: `DeBERTa-v3-small` scores `56.1%` F1 / `0.526` PR / `14.0%` FPR / `31.9%` R@5% (`11.4 ms` GPU), trailing CPU-only `Unshill + GBDT` across every metric (`58.5%` F1, `0.604` PR, `5.1%` FPR, `50.5%` R@5%).
  - *Expanded HN (`n = 1,653`)*: Comment-only `DeBERTa-v3-small` (`65.8%` F1 / `0.693` PR / `25.7%` FPR / `114.8 ms` CPU / `5.2 ms` GPU) trails `Unshill + GBDT` (`+4.6` F1 *p* = 0.0128, `+0.079` PR *p* = 0.0010); Timeline `DeBERTa-v3-small` (`74.6%` F1 / `0.784` PR / `25.1%` FPR; `56.8%` Founders-Only FPR, ingesting `Show HN:` prefixes verbatim) trails platform-native `Unshill (+Show HN:)` (`82.9%` F1 / `0.839` PR). Strictly inductive **`Unshill + DeBERTa` Hybrid Fusion** beats both modalities (**`76.0%` F1 / `0.822` PR-AUC / `0.913` ROC / `52.2%` R@5%**, *p* < 0.0001 vs. GBDT, *p* = 0.0080 vs. DeBERTa; Comment-Fusion `74.1%` F1 / `0.785` PR) and lifts the `33` domain-free `pure_text_only` founders from `42.4%` to **`72.7%–75.8%`** recall.
- **Measured 18/18-Parity CQRS Streaming Index Microbenchmark (`2,115` Union HN Accounts, `192,707` Items, `54` Threads, `556/556` KV Hits)**: Write-side ingestion appends each item in `81.1 µs` p50, rematerializes all 18 dimensions of `x_18` directly from compressed incremental state (`64.9 KB`/author median, `146.7 MB` total) in `9.24 ms` p50 (`10.78 ms` full SQLite-WAL upsert across all 2,115 authors), and achieves **`2,106/2,106` exact 18/18 feature parity (`max |Δ| = 0.0`)** against batch `compute_author_provenance`. Read-path serving stores a compact hot KV record (`155 B`/author median, `0.39 MB` total) and finishes batched `O(M)` thread scoring with production word-boundary `should_quarantine_comment` gating (mean `10.3` replies) in **`0.95 ms` p50 (`3.27 ms` p99) In-Memory** and **`0.98 ms` p50 (`2.38 ms` p99) SQLite-WAL**.
- **Measured Layered Cold-Start Burner Gate (`n = 563` Zero-Launch Burners vs. `298` Clean-HN-30 Replies)**: Pairing Comment-Scoped Unshill with a cold-start activity/span gate (`n_u < 5` or `span < 7d`) lifts zero-launch burner recall at `c = 1–3` from `0.2%–17.2%` to **`100.0%`** (`28.6%` at `c = 5`, `37.3%` under `span < 30d`) while keeping **`93.3%` (`278/298`)** clean peer retention (`93.6%` for `n_u < 3` or `span < 7d`).
