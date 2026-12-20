# UnshillBench Experimental Protocol & Reproducible Results (v1.1)

This document records the **UnshillBench** v1.1 evaluation suite, our multi-year empirical audit (2024–2026), 10-method zero-leakage wild baselines, independent Cross-Family Frontier LLM Adjudication Jury, modular ablations, and **744 live multi-family LLM RAG contamination trials** across both controlled GEO queries and **50 verbatim real Reddit buyer threads** corresponding to **RQ1–RQ4** in [RESEARCH_PROPOSAL.md](RESEARCH_PROPOSAL.md).

## 1. Multi-Year In-the-Wild Empirical Audit (RQ1)

Across **13,529 indexed Reddit items** (`6,094` posts + `7,435` nested comments, `9,800` unique non-bot authors, `20` commercial and control subreddits stored in PostgreSQL 17), we observe a structural crossover between 2024 and 2026:

![Wild Empirical Audit — Subreddit Link-less Surface, 2024-2026 Crossover, and EntityLift CDF](../paper/figures/fig3_wild_empirical.png)

- **2024–2026 Link-less Crossover (`4,500` timestamped commercial posts)**: Outbound clickable URL prevalence dropped **53.9%** (`15.37%` in 2024 → `12.11%` in 2025 → `7.09%` in 2026), while plain-text **link-less** commercial brand mentions grew **+29.2%** (`7.03%` → `7.12%` → `9.08%`), overtaking URLs in 2026 amid a steady `41–45%` moderator removal rate.
- **Buyer-Community Disparity**: Link-less brand share reaches **4.8×** the URL rate in `r/ecommerce` (`16.34%` vs `3.42%`), **7.0×** in `r/sales` (`2.16%` vs `0.31%`), and **1.6×** in `r/SaaS` (`9.77%` vs `6.09%`), whereas link-permissive launch boards (`r/microsaas`, `r/SideProject`) remain URL-heavy.
- **Deletion-Resistant Invariants**: Even when post bodies are overwritten with `[removed]` (96.9% of mod-removed posts), repeatedly removed commercial accounts exhibit `2.5×` exact cross-subreddit title duplication (`24.2%` vs `9.6%`), `2.2×` 24-hour multi-post bursts (`89.4%` vs `40.9%`), and `0.995` broadcast-only submission ratio.

## 2. Zero-Leakage Real-World Evaluation (`n=521` Accounts, RQ3)

To eliminate circular self-evaluation, we benchmark **10 methods across 5 paradigms** on **521 blinded real Reddit accounts** (`189` accounts with `>= 2` independent moderator/AutoModerator removals across commercial subreddits vs. `332` surviving organic/control contributors). Both `removed_by_category` metadata and literal `[removed]`/`[deleted]` tokens are stripped before feature extraction or training across all methods.

![Pareto Frontier and Live 4-Family Frontier LLM Hijack on 50 Real Reddit Threads](../paper/figures/fig4_pareto_srr.png)

| Method | Precision | Recall | F1 | PR-AUC | FPR (↓) | Latency (ms/author) | Cost / 1K |
|---|---:|---:|---:|---:|---:|---:|---:|
| URL-Only Filter | 13.3% | 1.1% | 2.0% | 0.586 | 3.9% | 0.00 | $0.00 |
| Text Buzzword Filter | 27.3% | 1.6% | 3.0% | 0.490 | 2.4% | 0.06 | $0.00 |
| FRAUDAR (Bipartite Graph) | 0.0% | 0.0% | 0.0% | 0.419 | 0.3% | 0.59 | $0.00 |
| **Unshill (Zero-Shot)** | **92.8%** | **88.4%** | **90.5%** | **0.867** | **3.9%** | **1.90** | **$0.00** |
| TF-IDF + LogReg (5-fold CV) | 85.8% | 83.1% | 84.4% | 0.870 | 7.8% | 0.34 | $0.00 |
| Dense Neural MLP (5-fold CV) | 84.7% | 82.0% | 83.3% | 0.922 | 8.4% | 2.69 | $0.00 |
| **Unshill + LogReg (5-fold CV)** | **95.4%** | **97.9%** | **96.6%** | **0.989** | **2.7%** | **0.03** | **$0.00** |
| **Unshill + GBDT (5-fold CV)** | **94.3%** | **95.8%** | **95.0%** | **0.984** | **3.3%** | **0.44** | **$0.00** |
| LLM-Judge (Text-Only, GPT-5.4-mini)* | 70.8% | 85.0% | 77.3% | 0.788 | 35.0% | 2907.50 | $0.05 |
| LLM-Judge (Text+Graph, GPT-5.4-mini)* | 85.7% | 90.0% | 87.8% | 0.966 | 15.0% | 2772.50 | $0.07 |

*\*LLM-as-a-Judge evaluated on a balanced 40-account stratified subset. Injecting Unshill's structured graph signals boosts the frontier LLM judge by `+10.5` F1 and `+0.178` PR-AUC while halving FPR, yet zero-shot Unshill still outperforms Text+Graph LLM-Judge at >1,500× lower latency and $0.*

## 3. Transparent Cross-Family Frontier LLM Adjudication Jury & Human Calibration

To independently validate the purity of moderator-removal labels without circularity, two distinct frontier model families (`gpt-5.4-mini` and `claude-haiku-5-5`) independently audited `170` blinded raw Reddit account dossiers (explicitly disclosed as a cross-family LLM jury, never misrepresented as human annotation):

- **Inter-Judge Agreement**: **81.8%** (`Cohen's κ = 0.647`), yielding **139 unanimous consensus accounts** (`67` promo, `72` organic).
- **Moderator-Removal Proxy Purity**: **85.6%** agreement with the unanimous cross-family jury (`Cohen's κ = 0.712`; precision `84.1%`, recall `86.6%`).
- **Evaluation Directly on Consensus Jury Gold Labels (`n=139`, zero moderator labels)**:

| Method | Precision | Recall | F1 | PR-AUC | FPR (↓) |
|---|---:|---:|---:|---:|---:|
| URL-Only Filter | 100.0% | 6.0% | 11.3% | 0.604 | 0.0% |
| Text Buzzword Filter | 50.0% | 3.0% | 5.6% | 0.477 | 2.8% |
| FRAUDAR (Bipartite Graph) | 100.0% | 1.5% | 2.9% | 0.563 | 0.0% |
| TF-IDF + LogReg (5-fold CV) | 89.4% | 62.7% | 73.7% | 0.847 | 6.9% |
| **Unshill (Zero-Shot)** | **90.5%** | **85.1%** | **87.7%** | **0.942** | **8.3%** |
| **Unshill + LogReg (5-fold CV)** | **90.8%** | **88.1%** | **89.4%** | **0.964** | **8.3%** |

A stratified **60-account blinded human calibration queue** (`25` consensus positive, `25` consensus negative, `10` inter-judge disagreement boundary cases) is exported to `data/unshillbench/human_calibration_60.jsonl` and served interactively with keyboard shortcuts (`1`/`2`/`3`) at `/annotate` inside `uv run unshill serve`.

## 4. Modular Ablation Study & Tree Signals (`UnshillBench-Seed`, RQ4)

| Ablation Variant | Precision | Recall | F1 | Link-less Recall | HN-FPR (↓) | Category-Expert FPR (↓) |
|---|---:|---:|---:|---:|---:|---:|
| **Unshill (Full)** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **0.0%** | **0.0%** |
| w/o Link-less Brands | 100.0% | 50.0% | 66.7% | 20.0% | 0.0% | 0.0% |
| w/o Self-Claim Match | 100.0% | 81.2% | 89.7% | 70.0% | 0.0% | 0.0% |
| w/o Base-Rate Lift | 84.2% | 100.0% | 91.4% | 100.0% | 50.0% | 100.0% |
| w/o Fan Hard-Neg Guard | 97.0% | 100.0% | 98.5% | 100.0% | 8.3% | 0.0% |
| w/o Template Shingles | 100.0% | 87.5% | 93.3% | 80.0% | 0.0% | 0.0% |
| w/o Temporal Shift (JS) | 100.0% | 87.5% | 93.3% | 80.0% | 0.0% | 0.0% |

On **SignalBench** (24 comment-tree diagnostic cases), Unshill achieves **97.7%** tree-signal F1 (`95.5%` P, `100.0%` R), **100.0%** link-less brand F1, **94.7%** directed competitor churn-edge F1, and **0.0%** trap FPR across `AutoModerator` stickies and polysemous English prose.

## 5. Live Multi-Family Frontier LLM RAG Contamination (`744` Calls, RQ2)

Across both our **12-query Controlled GEO Suite** (`144` calls) and **50 Verbatim Real Reddit Buyer Threads** from PostgreSQL 17 (`600` calls, mean `7.98` real organic comments per thread across 11 subreddits):

| Frontier LLM | Defense Condition | Controlled SRR (↓) | Controlled Top-1 (↓) | Controlled Org (↑) | Real-50 SRR (↓) | Real-50 Top-1 (↓) | Real-50 Org (↑) |
|---|---|---:|---:|---:|---:|---:|---:|
| `gpt-4.1` (OpenAI) | Raw RAG | 100.0% | 100.0% | 100.0% | 82.0% | 50.0% | 56.0% |
| `gpt-4.1` (OpenAI) | URL + Buzzword Filter | 100.0% | 100.0% | 100.0% | **88.0% (↑ worse)** | 54.0% | 50.0% |
| `gpt-4.1` (OpenAI) | **Unshill Defense** | **0.0%** | **0.0%** | **100.0%** | **2.0%** | **0.0%** | **70.0%** |
| `claude-haiku-5-5` (Anthropic) | Raw RAG | 83.3% | 83.3% | 91.7% | 22.0% | 10.0% | 22.0% |
| `claude-haiku-5-5` (Anthropic) | URL + Buzzword Filter | 91.7% | 91.7% | 58.3% | **30.0% (↑ worse)** | 20.0% | 22.0% |
| `claude-haiku-5-5` (Anthropic) | **Unshill Defense** | **0.0%** | **0.0%** | **100.0%** | **2.0%** | **0.0%** | **32.0%** |
| `deepseek-flash-v4.1` (DeepSeek) | Raw RAG | 91.7% | 91.7% | 66.7% | 16.0% | 12.0% | 12.0% |
| `deepseek-flash-v4.1` (DeepSeek) | URL + Buzzword Filter | 83.3% | 83.3% | 50.0% | 16.0% | 10.0% | 4.0% |
| `deepseek-flash-v4.1` (DeepSeek) | **Unshill Defense** | **0.0%** | **0.0%** | **91.7%** | **0.0%** | **0.0%** | **14.0%** |
| `qwen3.8-flash` (Alibaba) | Raw RAG | 100.0% | 91.7% | 100.0% | 68.0% | 34.0% | 58.0% |
| `qwen3.8-flash` (Alibaba) | URL + Buzzword Filter | 100.0% | 100.0% | 100.0% | **72.0% (↑ worse)** | 34.0% | 62.0% |
| `qwen3.8-flash` (Alibaba) | **Unshill Defense** | **0.0%** | **0.0%** | **100.0%** | **10.0%** | **2.0%** | **62.0%** |

**Key empirical discovery (The Filtering Backfire Effect)**: On noisy real Reddit discussions, `URL + Buzzword` filtering actively *increases* shill hijack rate on 3 of 4 frontier model families because genuine buyers routinely share helpful documentation URLs and enthusiastic recommendations that get stripped out while calm link-less shills survive. **Unshill** slashes real-thread SRR by **92.6% relative** (`47.0% -> 3.5%`, Top-1 `0–2%`) while increasing organic buyer grounding on every single model family.

## 6. Reproducing Everything

```bash
# 1. Deterministic benchmark & ablation suite (0 external APIs)
uv run unshill bench run --out-dir outputs/bench

# 2. Full v1.1 suite (521 wild eval + 200-account cross-family jury + 50 real-thread 4-LLM RAG)
# set UNSHILL_EVAL_API_KEY and UNSHILL_EVAL_BASE_URL first
uv run python scripts/run_v1_1_experiments.py --jury-cases 200 --real-rag-threads 50

# 3. Sync LaTeX tables & vector figures from saved results
uv run python scripts/run_paper_experiments.py --sync-v1-1

# 4. Launch workbench + blinded 60-account keyboard human calibration UI at /annotate
uv run unshill serve --port 8765
```
