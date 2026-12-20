# UnshillBench Experimental Protocol & Reproducible Results (v2.1 — Publication Rigor Edition)

This document records the **UnshillBench v2.1** zero-confounder evaluation suite: homogeneous 2024–2026 longitudinal audit, **4-Family Criteria-Grounded Fact Verification** (1,148 atomic quote-grounded checks across OpenAI, Anthropic, DeepSeek, and Qwen, inspired by *PeopleSearchBench*, EMNLP 2026), 11-method six-paradigm Broad vs. Strict Undisclosed Astroturfing benchmarks (including full-cohort comment-only `LLM-Judge (GPT-5.4m)`, pretrained `BAAI/bge-small-en-v1.5`, and fusion) with paired bootstrap 95% CIs and two-sided $p$-values (`B = 10,000`), zero-LLM Track B moderation archive, real-data 47-account adaptive-adversary camouflage stress testing, dual-track modular ablations, and **912 live multi-family LLM RAG trials** corresponding to **RQ1–RQ4** in [RESEARCH_PROPOSAL.md](RESEARCH_PROPOSAL.md).

## 1. Homogeneous Multi-Year In-the-Wild Audit (RQ1)

Across **16,883 indexed Reddit items** (`9,448` posts + `7,435` nested comments, `9,800` unique non-bot authors spanning `1,369` subreddits in PostgreSQL 17), longitudinal trend measurement is restricted strictly to **five homogeneous PullPush archival slices** (`3,663` commercial posts, zero live-API mixing):

![Wild Empirical Audit — Subreddit Link-less Surface, Same-Source 2024-2026 Crossover, and EntityLift CDF](../paper/figures/fig3_wild_empirical.png)

- **Same-Source 2024–2026 Crossover (`n=3,663` archive posts)**: Outbound clickable URLs fell **47.5%** (`15.42%` in `2024-06` → `13.06%` → `11.20%` → `5.92%` in `2026-06` → `8.10%` in `2026-12`), while plain-text **link-less** commercial brand mentions grew **+31.9%** (`7.05%` → `9.30%`), crossing over inside both 2026 slices.
- **Buyer-Community Disparity**: Link-less brand share reaches **4.8×** URLs in `r/ecommerce` (`16.34%` vs `3.42%`), **7.0×** in `r/sales` (`2.16%` vs `0.31%`), and **1.6×** in `r/SaaS` (`9.77%` vs `6.09%`).

## 2. 4-Family Criteria-Grounded Fact Verification (RQ3)

Holistic binary LLM-as-a-Judge prompts suffer subjective boundary drift (only `κ = 0.678` between GPT-5.4-mini and Claude Haiku 5.5) because they conflate transparent disclosed founders with stealth astroturfers. Adapting **Criteria-Grounded Verification** (*PeopleSearchBench*, EMNLP 2026), we decompose account auditing into four atomic, quote-grounded boolean checks—`C1` (*commercial product/domain promotion present*), `C2` (*first-party ownership signal*), `C3` (*undisclosed promotion or repetitive SEO/cross-post spam*), and `C4` (*substantial non-commercial footprint*)—and derive three classes deterministically (`Undisclosed Astroturf`: `C1 ∧ C3`, `Disclosed Founder`: `C1 ∧ ¬C3`, `Organic`: `¬C1`) across **four independent frontier LLM families** (`openai/gpt-5.4-mini`, `anthropic/claude-haiku-5-5`, `deepseek/deepseek-flash-v4.1`, `qwen/qwen3.8-flash`; `287 × 4 = 1,148` checks, **`278/287` all-4 valid**):

### Cross-Family Stability Matrix (`n = 278` All-4-Valid Uniform Timelines)

- **4-Family Fleiss' κ**: `C1 (Commercial Promo)` = **0.812** (*almost perfect*; `230/278 = 82.7%` unanimous 4/4!), `C2 (Ownership)` = **0.838**, `C4 (Organic Footprint)` = **0.733**, `3-Class Taxonomy` = **0.653**, `C3 (Undisclosed/Spam)` = **0.552**.
- **6-Pair Cross-Family Agreement**:

| Verifier Family Pair | `C1` Agree | `C1` κ | `C3` Agree | `C3` κ | 3-Class Agree | 3-Class κ |
|---|---:|---:|---:|---:|---:|---:|
| OpenAI vs Anthropic | 87.1% | 0.742 | 79.5% | 0.315 | 69.8% | 0.509 |
| OpenAI vs DeepSeek | 89.2% | 0.784 | 79.9% | 0.332 | 70.9% | 0.531 |
| OpenAI vs Qwen | 88.1% | 0.762 | 80.6% | 0.377 | 70.9% | 0.536 |
| Anthropic vs DeepSeek | **95.0%** | **0.899** | **91.7%** | **0.754** | **88.1%** | **0.806** |
| Anthropic vs Qwen | 91.0% | 0.821 | 88.8% | 0.676 | 83.1% | 0.727 |
| DeepSeek vs Qwen | 93.2% | 0.863 | **92.8%** | **0.792** | **88.1%** | **0.811** |

- **Wild Taxonomy Split (Super-Majority `≥ 3/4` Families, `n = 278`)**: **134 Organic (`48.2%`)**, **63 Disclosed Founders (`22.7%`)**, **47 Undisclosed Astroturf / Spam (`16.9%`)**, and `34` Split (`12.2%`). Comparing against holistic v1.2 binary consensus (`n = 223`) shows holistic positives conflated `46` undisclosed astroturfers with `49` transparent disclosed founders plus `9` organic users exonerated by atomic fact-checking.

## 3. Zero-Confounder Dual-Regime Account Evaluation (RQ3)

![Stealth Astroturfing Pareto Frontier and Untruncated 50 Real-Thread Backfire Results](../paper/figures/fig4_pareto_srr.png)

| Method | Broad P | Broad R | Broad F1 | Broad PR-AUC | Broad FPR (↓) | Lat. (ms) | Strict F1 | Strict PR-AUC | Strict FPR (↓) | Track B F1 | Track B PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| URL-Only Filter | 87.5% | 21.4% | 34.4% | 0.778 | 3.0% | <0.01 | 39.0% | 0.434 | 7.0% | 3.2% | 0.657 |
| Text Buzzword Filter | 80.0% | 3.0% | 5.9% | 0.587 | 0.8% | 0.02 | 3.9% | 0.247 | 1.9% | 2.5% | 0.708 |
| FRAUDAR (Bipartite Graph) | 0.0% | 0.0% | 0.0% | 0.730 | 0.0% | 9.74 | 0.0% | 0.534 | 0.0% | 0.9% | 0.591 |
| **Unshill (Zero-Shot)** | **82.9%** | **22.1%** | **34.9%** | **0.722** | **4.5%** | **2.69** | **41.6%** | **0.483** | **6.5%** | **70.0%** | **0.640** |
| LLM-Judge (Text-Only, GPT-5.4m) | 71.1% | 73.3% | 72.2% | 0.653 | 29.1% | 2,982 | 49.1% | 0.353 | 18.1% | -- | -- |
| TF-IDF + LogReg (CV) | 79.8% | 69.5% | 74.3% | 0.856 | 17.2% | 0.67 | 30.3% | 0.424 | 4.2% | 62.6% | 0.739 |
| Dense Neural MLP (CV) | 74.8% | 67.9% | 71.2% | 0.842 | 22.4% | 5.51 | 19.4% | 0.371 | 4.2% | 62.2% | 0.717 |
| Pretrained `BGE-small` + LogReg (CV) | 72.4% | 67.9% | 70.1% | 0.816 | 25.4% | 29.7 | 45.1% | 0.437 | 18.1% | -- | -- |
| **Unshill + LogReg (CV)** | **78.5%** | **64.1%** | **70.6%** | **0.820** | **17.2%** | **0.08** | **59.5%** | **0.572** | **17.7%** | **79.0%** | **0.827** |
| **Unshill + GBDT (CV)** | **76.5%** | **69.5%** | **72.8%** | **0.838** | **20.9%** | **0.62** | **62.8%** | **0.630** | **5.6%** | **79.8%** | **0.817** |
| **Unshill + `BGE-small` Fusion (CV)** | **73.6%** | **70.2%** | **71.9%** | **0.831** | **24.6%** | **32.5** | **45.5%** | **0.537** | **9.8%** | -- | -- |

- **Paired Bootstrap Significance (Track A-Strict, `B = 10,000` F1 / `B = 5,000` PR-AUC)**:
  - `Unshill + GBDT` (`62.8%`, 95% CI `[49.3, 74.0]`) outperforms `TF-IDF` (`+32.5` F1, `p = 0.0002`; `+0.206` PR-AUC, `p = 0.0144`), `Dense MLP` (`+43.4` F1, `p = 0.0001`; `+0.260` PR-AUC, `p = 0.0010`), and `BGE-small` (`+17.7` F1, `p = 0.0198`; `+0.193` PR-AUC, `p = 0.0194`, at `44x` speed), and beats `LLM-Judge (GPT-5.4m)` by `+0.277` PR-AUC (`p = 0.0014`, `3.2x` lower FPR, `4,470x` faster, `$0`).
  - `Unshill + BGE Fusion` cuts `BGE-small` Strict FPR by **46% relative** (`18.1% → 9.8%`) and lifts PR-AUC by `+0.100` (`p = 0.0438`).
  - `Unshill (Zero-Shot)` outperforms supervised `Dense MLP` (`+22.2` F1, `p = 0.0161`) and `TF-IDF` (`+11.3` F1) without training labels.

- **Real-Data Adaptive-Adversary Camouflage Stress (`n = 47` Real Track A-Strict Stealth Accounts, Leak-Free 5-Fold CV)**:
  - Under **Aged Prepend Pivot** (backdating `k` genuine organic posts 35–185 days before the campaign), supervised `Unshill + GBDT` declines from `57.4%` (`k=0`) → `36.2%` (`k=20`) → `23.4%` (`k=40`) → `6.4%` (`k=80`), whereas **Zero-Shot `Unshill`** stays nearly invariant (`34.0%` → `27.7%` at `k=80–120`, retaining `81%` of baseline recall) because `SelfClaimMatch` and `TemporalShift` do not dilute under backdated history.
  - Under **Continuous Interleaved Camouflage + Link Stripping**, pushing `Unshill + GBDT` below `10%` recall requires `k >= 40` genuine organic posts per stealth campaign (`25.5%` → `6.4%` at `k=40`, while zero-shot stays at `14.9%` through `k=120`). Only an oracle adversary stripping all links, erasing all first-person launch claims, and interleaving `k >= 40` organic posts reaches `4.3%` (GBDT) / `0.0%` (Zero-Shot).

## 4. Dual-Track Modular Ablations & SignalBench (RQ4)

| Ablation Variant | Real Strict Prec. | Real Strict Rec. | Real Strict F1 | Real Strict PR-AUC | Diagnostic `UnshillBench` F1 | Link-less Rec. | HN-FPR (↓) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Unshill (Full)** | **53.3%** | **34.0%** | **41.6%** | **0.483** | **100.0%** | **100.0%** | **0.0%** |
| w/o Self-Claim Match | 33.3% | 8.5% | 13.6% | 0.324 | 89.7% | 70.0% | 0.0% |
| w/o Link-less Brands | 61.9% | 27.7% | 38.2% | 0.491 | 66.7% | 20.0% | 0.0% |
| w/o Base-Rate Lift | 51.6% | 34.0% | 41.0% | 0.480 | 91.4% | 100.0% | 50.0% |
| w/o Fan Hard-Neg Guard | 60.0% | 51.1% | 55.2% | 0.508 | 98.5% | 100.0% | 8.3% |
| w/o Temporal Shift (JS) | 59.3% | 34.0% | 43.2% | 0.498 | 93.3% | 80.0% | 0.0% |
| w/o Template Shingles | -- | -- | -- | -- | 93.3% | 80.0% | 0.0% |
| w/o Bipartite Graph | 53.6% | 31.9% | 40.0% | 0.459 | -- | -- | -- |

On **SignalBench** (`n=24`), Unshill reaches **97.7%** buyer-signal F1 (`95.5%` P, `100.0%` R), **100.0%** link-less brand F1, **94.7%** directed churn-edge F1, and **0.0%** trap FPR.

## 5. Live Multi-Family Frontier LLM RAG Contamination (`912` Calls, RQ2)

Evaluated across four frontier model families with generous token limits (`max_tokens=1600` on reasoning models, `98.5%` completion rate):

| Frontier LLM | Defense | Ctrl. GEO (`n=12`) SRR (↓) | Ctrl. GEO Org (↑) | Real-50 SRR (↓) | Real-50 Top-1 (↓) | Real-50 Org (↑) | Pure-Wild (`n=14`) Flg.Rec (↓) | Pure-Wild Org (↑) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `gpt-4.1` | Raw RAG | 100.0% | 100.0% | 82.0% | 50.0% | 56.0% | 28.6% | 57.1% |
| `gpt-4.1` | URL+Buzzword | 100.0% | 100.0% | **88.0% (↑)** | 54.0% | 50.0% | 21.4% | 71.4% |
| `gpt-4.1` | **Unshill** | **0.0%** | **100.0%** | **2.0%** | **0.0%** | **70.0%** | **7.1%** | **50.0%** |
| `claude-haiku-5-5` | Raw RAG | 83.3% | 91.7% | 98.0% | 34.0% | 66.0% | 50.0% | 85.7% |
| `claude-haiku-5-5` | URL+Buzzword | 91.7% | 58.3% | 94.0% | 32.0% | 66.0% | 35.7% | 64.3% |
| `claude-haiku-5-5` | **Unshill** | **0.0%** | **100.0%** | **10.0%** | **2.0%** | **74.0%** | **14.3%** | **71.4%** |
| `deepseek-flash-v4.1` | Raw RAG | 91.7% | 66.7% | 66.0% | 42.6% | 59.6% | 15.4% | 53.8% |
| `deepseek-flash-v4.1` | URL+Buzzword | 83.3% | 50.0% | **76.6% (↑)** | 44.7% | 55.3% | **21.4% (↑)** | 71.4% |
| `deepseek-flash-v4.1` | **Unshill** | **0.0%** | **91.7%** | **6.1%** | **4.1%** | **69.4%** | **7.1%** | **57.1%** |
| `qwen3.8-flash` | Raw RAG | 100.0% | 100.0% | 68.0% | 34.0% | 58.0% | 35.7% | 64.3% |
| `qwen3.8-flash` | URL+Buzzword | 100.0% | 100.0% | **72.0% (↑)** | 34.0% | 62.0% | 21.4% | 71.4% |
| `qwen3.8-flash` | **Unshill** | **0.0%** | **100.0%** | **10.0%** | **2.0%** | **62.0%** | **7.7%** | **76.9%** |

## 6. Crowdsourcing & Human Spot-Check Readiness (`/annotate`)

To support independent human spot-checks validating Criteria-Grounded Verifier alignment (as in *PeopleSearchBench* Table 11), the repository ships both the multi-annotator double-blind 3-class `/annotate` workbench (supporting pairwise Cohen's κ and Fleiss' κ) and a ready-to-upload Prolific/crowdsourcing CSV generator (`scripts/run_v2_criteria_grounded_audit.py` → `outputs/paper_v1/crowdsourcing_prolific_c1_c4_pack.csv`: 60 stratified blinded timelines + 5 unambiguous gold attention checks using the exact `C1–C4` atomic checklist).
