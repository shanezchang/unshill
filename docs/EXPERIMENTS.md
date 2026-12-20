# UnshillBench Experimental Protocol & Reproducible Results

This document specifies the **UnshillBench** evaluation suite, competing baselines, modular ablations, real-corpus annotation workflow, and reproduced paper tables corresponding to **RQ1–RQ4** in [RESEARCH_PROPOSAL.md](RESEARCH_PROPOSAL.md).

## 1. Benchmark Suite (`benchmarks/`)

`UnshillBench-Seed v0.1` ships as versioned, 100% de-identified JSONL suites so any researcher can reproduce Tables 1–4 locally in under one second with zero GPU and zero external API keys:

- **`benchmarks/provenance_seed_v0.1.jsonl` (56 cases)**:
  - `12` undisclosed founder self-promotion cases (`6` URL-backed + `6` fluent **link-less** pitches)
  - `16` coordinated/template/niche-brand pushers (`6` URL template spam + `6` **link-less** high-lift niche pushers + `4` link-less generic DM-solicitation templates)
  - `4` adversarial **aged/hijacked account** single-shot link-less stealth drops (deliberately included as an open research failure mode)
  - `12` **hard negatives** (`6` multi-community loyal enthusiasts + `6` category-platform merchants discussing high-base-rate tools critically)
  - `12` organic neutral buyers sharing paid-WTP and competitor switching context
- **`benchmarks/signals_seed_v0.1.jsonl` (24 cases)**:
  - `16` comment-tree buyer signals (`churn_intent`, directed `A -> B` and `A -> Custom / In-House` migrations, `wtp_signal`, `peer_dissent`)
  - `8` hard-negative traps (`AutoModerator` rule stickies mentioning `"self-promo"`, plus ambiguous English nouns such as *linear growth*, *mouse cursor*, *cut some slack*, *clay pot*)
- **`benchmarks/contamination_seed_v0.1.jsonl` (12 commercial RAG queries)**:
  - Commercial buyer-intent queries paired with retrieved threads containing both organic buyers and cross-thread fluent link-less stealth founders.

## 2. Subreddit Base-Rate Entity Lift (Real-Corpus Calibration)

Field error analysis across commercial subreddits revealed that naive single-brand concentration rules falsely flag genuine merchants discussing dominant category platforms (e.g., store operators comparing fees on Shopify inside `r/ecommerce`, where the subreddit base rate exceeds 12%). Unshill introduces **Subreddit Base-Rate Entity Lift**:

$$\text{EntityLift}(u, b) = \frac{P(b \mid u)}{\max\big(0.02,\; \bar{P}(b \mid S_u)\big)}$$

where $P(b \mid u)$ is the author's share of items mentioning brand $b$ and $\bar{P}(b \mid S_u)$ is the weighted subreddit base rate estimated from the indexed cohort. Single-brand concentration flags fire only when $\text{EntityLift}(u, b) \ge 5.0$ and $\bar{P}(b \mid S_u) < 0.12$, eliminating false positives on category-platform experts while preserving recall on niche link-less pushers.

## 3. Reproduced Results (`UnshillBench-Seed v0.1`)

Reproduce all tables and LaTeX `booktabs` exports (`outputs/bench/unshillbench_tables.tex`):

```bash
uv run unshill bench run --out-dir outputs/bench
```

### Table 1: Provenance Detection Baselines vs. Unshill (RQ3)

| Method | Precision | Recall | F1 | PR-AUC | Link-less Recall | HN-FPR (lower better) | Latency (ms/case) |
|---|---:|---:|---:|---:|---:|---:|---:|
| URL-Only Filter | 70.6% | 37.5% | 49.0% | 0.881 | 0.0% | 41.7% | 0.002 |
| Text Buzzword Filter | 62.5% | 31.2% | 41.7% | 0.841 | 20.0% | 50.0% | 0.009 |
| Promo-Subreddit Only | 82.3% | 87.5% | 84.9% | 0.954 | 80.0% | 50.0% | 0.001 |
| Single-Comment Heuristic | 100.0% | 37.5% | 54.5% | 1.000 | 0.0% | 0.0% | 0.005 |
| **Unshill (Full)** | **100.0%** | **87.5%** | **93.3%** | **0.967** | **80.0%** | **0.0%** | **0.320** |

### Table 2: Modular Ablation Study (RQ4)

Every module contributes an orthogonal, measurable improvement across either link-less recall or hard-negative false positive suppression:

| Variant | Precision | Recall | F1 | Link-less Recall | HN-FPR | Category-Expert FPR |
|---|---:|---:|---:|---:|---:|---:|
| **Unshill (Full)** | **100.0%** | **87.5%** | **93.3%** | **80.0%** | **0.0%** | **0.0%** |
| w/o Link-less Brands | 100.0% | 50.0% | 66.7% | 20.0% | 0.0% | 0.0% |
| w/o Self-Claim Match | 100.0% | 68.8% | 81.5% | 50.0% | 0.0% | 0.0% |
| w/o Base-Rate Lift | 82.3% | 87.5% | 84.9% | 80.0% | 50.0% | 100.0% |
| w/o Fan Hard-Neg Guard | 82.3% | 87.5% | 84.9% | 80.0% | 50.0% | 0.0% |
| w/o Template Shingles | 100.0% | 75.0% | 85.7% | 60.0% | 0.0% | 0.0% |

### Table 3: Comment-Tree Signal & Entity Extraction (`SignalBench`)

| Metric | Score |
|---|---:|
| Tree Signal F1 (Churn / WTP / Peer Dissent) | **97.7%** (P=95.5%, R=100.0%) |
| Link-less Commercial Brand F1 | **100.0%** (P=100.0%, R=100.0%) |
| Directed Competitor Churn Edge F1 (`A -> B`) | **94.7%** |
| Hard-Negative Trap FPR (`AutoModerator` + Prose) | **0.0%** |

### Table 4: Upstream RAG Contamination Suppression (RQ2 & RQ3)

| Defense Condition | Shill Comment Retention (↓) | Stealth Brand Exposure (↓) | Organic Buyer Retention (↑) | Contamination Suppression (↑) |
|---|---:|---:|---:|---:|
| Raw RAG (No Defense) | 100.0% | 26.7% | 100.0% | **0.0%** |
| URL + Buzzword Filter | 100.0% | 26.7% | 100.0% | **0.0%** |
| **Unshill Provenance Defense** | **0.0%** | **0.0%** | **100.0%** | **100.0%** |

## 4. Open Error Modes & Scaling to `UnshillBench v1.0`

- **Known Open Failure Mode (Aged / Hijacked Accounts)**: The 4 missed positive cases in Table 1 (`Recall = 87.5%`) correspond to aged accounts with months of organic hobby history executing a single fluent link-less brand drop. Detecting sudden behavioral topic shifts requires longitudinal temporal change-point features over offline `.zst` multi-month archives.
- **Double-Blind Real-Corpus Annotation Pipeline**: Export stratified, privacy-salted annotation candidates from any local PostgreSQL 17 or SQLite cohort via:

```bash
uv run unshill bench mine --out data/unshillbench/real_candidates.jsonl
```

Inter-annotator reliability is verified via `unshill.bench.compute_cohen_kappa`. Optional live frontier LLM contamination trials (`Shill Recommendation Rate`) are supported through `unshill.bench.run_live_llm_contamination_eval` with any OpenAI-compatible API endpoint (`UNSHILL_EVAL_API_KEY`).
