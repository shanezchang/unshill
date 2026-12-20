# UnshillBench Experimental Protocol & Reproducible Results (v1.2 — Zero-Confounder Edition)

This document records the **UnshillBench** v1.2 zero-confounder evaluation suite, homogeneous 2024–2026 longitudinal audit, dual-track same-source account benchmarks (including pretrained `BAAI/bge-small-en-v1.5` and multimodal fusion), real-world & diagnostic ablations, and **912 live multi-family LLM RAG trials** across three protocols corresponding to **RQ1–RQ4** in [RESEARCH_PROPOSAL.md](RESEARCH_PROPOSAL.md).

## 1. Homogeneous Multi-Year In-the-Wild Audit (RQ1)

Across **16,883 indexed Reddit items** (`9,448` posts + `7,435` nested comments, `9,800` unique non-bot authors spanning `1,369` subreddits in PostgreSQL 17), we restrict longitudinal trend measurement strictly to **five homogeneous PullPush archival slices** (`3,663` commercial posts, zero live-API mixing):

![Wild Empirical Audit — Subreddit Link-less Surface, Same-Source 2024-2026 Crossover, and EntityLift CDF](../paper/figures/fig3_wild_empirical.png)

- **Same-Source 2024–2026 Crossover (`n=3,663` archive posts)**: Outbound clickable URLs fell **47.5%** (`15.42%` in `2024-06` → `13.06%` → `11.20%` → `5.92%` in `2026-06` → `8.10%` in `2026-12`), while plain-text **link-less** commercial brand mentions grew **+31.9%** (`7.05%` → `9.30%`), crossing over inside both 2026 slices (independently corroborated on 2026 live-API posts at `10.3–11.1%` link-less vs `4.4–8.5%` URLs).
- **Buyer-Community Disparity**: Link-less brand share reaches **4.8×** URLs in `r/ecommerce` (`16.34%` vs `3.42%`), **7.0×** in `r/sales` (`2.16%` vs `0.31%`), and **1.6×** in `r/SaaS` (`9.77%` vs `6.09%`).

## 2. Zero-Confounder Dual-Track Account Evaluation (RQ3)

To eliminate collection-source confounding (preventing post-only archives from ever being contrasted against comment-tree live accounts), we evaluate strictly within two homogeneous tracks:

- **Track A (Same-Source Full Cross-Reddit Timelines)**: Complete census of `286` multi-item live commenters uniformly enriched via `/reddit/user/posts` (`+3,387` cross-Reddit posts across `1,349` hobby & tech subreddits; zero archival mixing). Audited transparently by an independent cross-family frontier LLM jury (`gpt-5.4-mini` vs `claude-haiku-5-5`; `284/286` valid, **83.8% agreement**, **Cohen's κ = 0.678**), yielding **238 unanimous consensus accounts** (`134` commercial promo, `104` organic).
- **Track B (Homogeneous PullPush-Only Archive)**: Strictly PullPush posts-only accounts (`218` mod-removed `>= 2` vs `139` surviving `== 0`, zero live-comment mixing, `[removed]` tokens stripped).

![Zero-Confounder Pareto Frontier and Untruncated 50 Real-Thread Backfire Results](../paper/figures/fig4_pareto_srr.png)

| Method | Track A Prec. | Track A Rec. | Track A F1 | Track A PR-AUC | Track A FPR (↓) | Latency (ms) | Track B F1 | Track B PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| URL-Only Filter | 100.0% | 18.7% | 31.4% | 0.798 | 0.0% | 0.01 | 3.2% | 0.657 |
| Text Buzzword Filter | 85.7% | 4.5% | 8.5% | 0.636 | 1.0% | 0.24 | 2.5% | 0.708 |
| FRAUDAR (Bipartite Graph) | 100.0% | 0.8% | 1.5% | 0.779 | 0.0% | 2.62 | 0.9% | 0.591 |
| **Unshill (Zero-Shot)** | **89.7%** | **19.4%** | **31.9%** | **0.769** | **2.9%** | **2.72** | **70.0%** | **0.640** |
| TF-IDF + LogReg (5-fold CV) | 72.6% | 85.1% | 78.3% | 0.868 | 41.3% | 0.57 | 62.6% | 0.739 |
| Dense Neural MLP (5-fold CV) | 75.7% | 79.1% | 77.4% | 0.863 | 32.7% | 2.54 | 62.2% | 0.717 |
| Pretrained `BGE-small` + LogReg (CV) | 75.0% | 73.9% | 74.4% | 0.852 | 31.7% | 29.62 | -- | -- |
| LLM-Judge (Comment Text-Only, GPT-5.4m)* | 75.0% | 67.5% | 71.0% | 0.828 | 22.5% | 2846.50 | -- | -- |
| **Unshill + LogReg (5-fold CV)** | **85.4%** | **65.7%** | **74.3%** | **0.842** | **14.4%** | **0.05** | **79.0%** | **0.827** |
| **Unshill + GBDT (5-fold CV)** | **79.0%** | **81.3%** | **80.2%** | **0.844** | **27.9%** | **0.71** | **79.8%** | **0.817** |
| **Unshill + `BGE-small` Fusion (CV)** | **82.5%** | **70.1%** | **75.8%** | **0.876** | **19.2%** | **32.34** | -- | -- |

*\*Comment-only LLM-Judge evaluated on 80 balanced Track A accounts ($0.05/1K).*

## 3. Dual-Track Modular Ablations & SignalBench (RQ4)

| Ablation Variant | Real Track A Prec. | Real Track A Rec. | Real Track A F1 | Real Track A FPR (↓) | Diagnostic `UnshillBench` F1 | Link-less Rec. | HN-FPR (↓) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Unshill (Full)** | **89.7%** | **19.4%** | **31.9%** | **2.9%** | **100.0%** | **100.0%** | **0.0%** |
| w/o Self-Claim Match | 72.7% | 6.0% | 11.0% | 2.9% | 89.7% | 70.0% | 0.0% |
| w/o Link-less Brands | 94.7% | 13.4% | 23.5% | 1.0% | 66.7% | 20.0% | 0.0% |
| w/o Base-Rate Lift | 86.7% | 19.4% | 31.7% | 3.9% | 91.4% | 100.0% | 50.0% |
| w/o Fan Hard-Neg Guard | 92.3% | 26.9% | 41.6% | 2.9% | 98.5% | 100.0% | 8.3% |
| w/o Temporal Shift (JS) | 92.3% | 17.9% | 30.0% | 1.9% | 93.3% | 80.0% | 0.0% |
| w/o Template Shingles | -- | -- | -- | -- | 93.3% | 80.0% | 0.0% |
| w/o Bipartite Graph | 89.3% | 18.7% | 30.9% | 2.9% | -- | -- | -- |

On **SignalBench** (`n=24`), Unshill reaches **97.7%** buyer-signal F1 (`95.5%` P, `100.0%` R), **100.0%** link-less brand F1, **94.7%** directed churn-edge F1, and **0.0%** trap FPR.

## 4. Live Multi-Family Frontier LLM RAG Contamination (`912` Calls, RQ2)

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

## 5. Blinded Human Calibration Workbench (`/annotate`)

A clean, zero-confounder **60-account blinded human calibration queue** (`25` consensus positive, `25` consensus negative, `10` OpenAI-vs-Anthropic disagreement boundary cases from Track A) is exported to `data/unshillbench/human_calibration_60.jsonl` and served at `/annotate` inside `uv run unshill serve` with keyboard shortcuts (`1`/`2`/`3`) and automatic three-way Cohen's κ reporting.
