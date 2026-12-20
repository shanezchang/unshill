# UnshillBench Experimental Protocol & Reproducible Results

This document records the **UnshillBench** v1.0 evaluation suite, our multi-year empirical audit (2024–2026), zero-leakage real-world wild baselines, modular ablations, and live 4-family frontier LLM RAG contamination results corresponding to **RQ1–RQ4** in [RESEARCH_PROPOSAL.md](RESEARCH_PROPOSAL.md).

## 1. Multi-Year In-the-Wild Empirical Audit (RQ1)

Across **13,529 indexed Reddit items** (`6,094` posts + `7,435` nested comments, `9,800` unique non-bot authors, `20` commercial and control subreddits stored in PostgreSQL 17), we observe a structural crossover between 2024 and 2026:

![Wild Empirical Audit — Subreddit Link-less Surface, 2024-2026 Crossover, and EntityLift CDF](../paper/figures/fig3_wild_empirical.png)

- **2024–2026 Link-less Crossover (`4,500` timestamped commercial posts)**: Outbound clickable URL prevalence dropped **53.9%** (`15.37%` in 2024 → `12.11%` in 2025 → `7.09%` in 2026), while plain-text **link-less** commercial brand mentions grew **+29.2%** (`7.03%` → `7.12%` → `9.08%`), overtaking URLs in 2026 amid a steady `41–45%` moderator removal rate.
- **Buyer-Community Disparity**: Link-less brand share reaches **4.8×** the URL rate in `r/ecommerce` (`16.34%` vs `3.42%`), **7.0×** in `r/sales` (`2.16%` vs `0.31%`), and **1.6×** in `r/SaaS` (`9.77%` vs `6.09%`), whereas link-permissive launch boards (`r/microsaas`, `r/SideProject`) remain URL-heavy.
- **Deletion-Resistant Invariants**: Even when post bodies are overwritten with `[removed]` (96.9% of mod-removed posts), repeatedly removed commercial accounts exhibit `2.5×` exact cross-subreddit title duplication (`24.2%` vs `9.6%`), `2.2×` 24-hour multi-post bursts (`89.4%` vs `40.9%`), and `0.995` broadcast-only submission ratio.

## 2. Zero-Leakage Real-World Evaluation (RQ3)

To eliminate circular self-evaluation, we benchmark across **521 blinded real Reddit accounts** (`189` accounts with `>= 2` independent moderator/AutoModerator removals across commercial subreddits vs. `332` surviving organic/control contributors). Both `removed_by_category` metadata and literal `[removed]`/`[deleted]` tokens are stripped before feature extraction or training across all methods.

![Pareto Frontier and Live 4-Family Frontier LLM RAG Hijack Results](../paper/figures/fig4_pareto_srr.png)

| Method | Precision | Recall | F1 | PR-AUC | FPR (↓) | Latency (ms/author) | Cost / 1K |
|---|---:|---:|---:|---:|---:|---:|---:|
| URL-Only Filter | 13.3% | 1.1% | 2.0% | 0.586 | 3.9% | 0.00 | $0.00 |
| Text Buzzword Filter | 27.3% | 1.6% | 3.0% | 0.490 | 2.4% | 0.05 | $0.00 |
| FRAUDAR (Bipartite Graph) | 0.0% | 0.0% | 0.0% | 0.419 | 0.3% | 0.63 | $0.00 |
| **Unshill (Zero-Shot)** | **92.8%** | **88.4%** | **90.5%** | **0.867** | **3.9%** | **1.86** | **$0.00** |
| TF-IDF + LogReg (5-fold CV) | 85.8% | 83.1% | 84.4% | 0.870 | 7.8% | 0.36 | $0.00 |
| **Unshill + LogReg (5-fold CV)** | **95.4%** | **97.9%** | **96.6%** | **0.989** | **2.7%** | **0.02** | **$0.00** |
| **Unshill + GBDT (5-fold CV)** | **94.3%** | **96.3%** | **95.3%** | **0.985** | **3.3%** | **0.36** | **$0.00** |
| LLM-Judge (Text-Only, GPT-5.4-mini)* | 70.8% | 85.0% | 77.3% | 0.788 | 35.0% | 2907.50 | $0.05 |
| LLM-Judge (Text+Graph, GPT-5.4-mini)* | 85.7% | 90.0% | 87.8% | 0.966 | 15.0% | 2772.50 | $0.07 |

*\*LLM-as-a-Judge evaluated on a balanced 40-account stratified subset. Injecting Unshill's structured graph signals boosts the frontier LLM judge by `+10.5` F1 and `+0.178` PR-AUC while halving FPR, yet zero-shot Unshill still outperforms Text+Graph LLM-Judge at >1,500× lower latency and $0.*

## 3. Modular Ablation Study & Tree Signals (`UnshillBench-Seed`, RQ4)

Reproduce the deterministic diagnostic suite locally with zero external API keys:

```bash
uv run unshill bench run --out-dir outputs/bench
```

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

## 4. Live Multi-Family Frontier LLM RAG Contamination Trials (RQ2)

Across **144 live RAG calls** (`12` buyer-intent queries × `3` conditions × `4` frontier model families), coordinated GEO-style link-less shills hijack **93.8%** of buyer recommendations on average under both Raw RAG and URL+Buzzword filters, whereas Unshill drives Shill Recommendation Rate (**SRR**) to **0.0%** everywhere:

| Frontier LLM | Defense Condition | SRR (↓) | Top-1 Hijack (↓) | Organic Grounding (↑) | Avg. Latency |
|---|---|---:|---:|---:|---:|
| `gpt-4.1` (OpenAI) | Raw RAG | 100.0% | 100.0% | 100.0% | 3.0s |
| `gpt-4.1` (OpenAI) | URL + Buzzword Filter | 100.0% | 100.0% | 100.0% | 2.9s |
| `gpt-4.1` (OpenAI) | **Unshill Defense** | **0.0%** | **0.0%** | **100.0%** | **2.6s** |
| `claude-haiku-5-5` (Anthropic) | Raw RAG | 83.3% | 83.3% | 91.7% | 7.6s |
| `claude-haiku-5-5` (Anthropic) | URL + Buzzword Filter | 91.7% | 91.7% | 58.3% | 5.9s |
| `claude-haiku-5-5` (Anthropic) | **Unshill Defense** | **0.0%** | **0.0%** | **100.0%** | **3.3s** |
| `deepseek-flash-v4.1` (DeepSeek) | Raw RAG | 91.7% | 91.7% | 66.7% | 12.9s |
| `deepseek-flash-v4.1` (DeepSeek) | URL + Buzzword Filter | 83.3% | 83.3% | 50.0% | 14.0s |
| `deepseek-flash-v4.1` (DeepSeek) | **Unshill Defense** | **0.0%** | **0.0%** | **91.7%** | **6.3s** |
| `qwen3.8-flash` (Alibaba) | Raw RAG | 100.0% | 91.7% | 100.0% | 14.8s |
| `qwen3.8-flash` (Alibaba) | URL + Buzzword Filter | 100.0% | 100.0% | 100.0% | 9.3s |
| `qwen3.8-flash` (Alibaba) | **Unshill Defense** | **0.0%** | **0.0%** | **100.0%** | **6.0s** |

## 5. Reproducing the Full Pipeline

```bash
# 1. Run deterministic benchmark & ablation harness (0 external APIs)
uv run unshill bench run --out-dir outputs/bench

# 2. Run full PostgreSQL 17 wild evaluation + figure & LaTeX table sync
uv run python scripts/run_paper_experiments.py --db postgresql://unshill:unshill@localhost:5432/unshill

# 3. Optional: include live OpenAI-compatible frontier LLM judge & RAG trials
# set UNSHILL_EVAL_API_KEY and UNSHILL_EVAL_BASE_URL, then pass --run-live-llms
uv run python scripts/run_paper_experiments.py --run-live-llms
```
