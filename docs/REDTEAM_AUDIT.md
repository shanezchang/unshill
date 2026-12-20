# Red-Team Area-Chair Audit of Unshill (v0.2 -> v1.0 Roadmap)

This document applies a ruthless mock review from three premier-venue Area Chairs (**KDD Graph Mining**, **EMNLP Benchmarks & Evaluation**, and **WWW / USENIX Security**) to the current `Unshill` codebase and manuscript draft (`paper/main.tex`). Its purpose is to eliminate every high-probability rejection risk before scaling experiments or submitting to a top venue.

---

## Executive Verdict on Current v0.2 State

- **As an open-source engineering prototype**: **Strong (`8.5 / 10`)** — clean layered Python 3.13 codebase, PostgreSQL 17 + SQLite WAL parity, crisp interactive workbench, deterministic testing, and real-world live audit proof-of-concept.
- **As a top-conference submission today (EMNLP / KDD / WWW)**: **Borderline Reject (`2.5 / 5.0`)** if submitted as-is. The central thesis (*link-less Reddit astroturfing poisoning LLM market intelligence + upstream account-graph defense*) is timely and high-value, **but seven concrete methodological gaps must be closed to reach Strong Accept (`4.5 / 5.0`)**.

---

## Seven Concrete Flaws Identified by Mock Reviewers

### Flaw 1 (Fatal): Circular Evaluation Risk in `UnshillBench-Seed v0.1`
- **Critique**: `benchmarks/provenance_seed_v0.1.jsonl` (56 cases) was synthetically constructed alongside the detector's own heuristics (`I built X`, `lift >= 5x`, 5-gram shingles). Reporting `93.3% F1` on author-written test cases triggers immediate **Circular Evaluation** flags under ACL Rolling Review and KDD benchmark standards.
- **Required Fix**:
  - Explicitly demote `benchmarks/*_seed_v0.1.jsonl` to a **deterministic diagnostic sanity & regression suite** (never the primary paper evaluation table).
  - Build **`UnshillBench v1.0`** strictly from **real-world multi-month archived Reddit data** using **independent ground-truth anchors** that the scorer never sees at inference time: (a) moderator removal metadata (`removed_by_category = moderator / automod_filtered`), (b) externally verified founder disclosures (profile/flair/GitHub/ProductHunt links), and (c) **300–500 double-blind human annotations** reporting inter-annotator reliability (Cohen's $\kappa \ge 0.80$).

### Flaw 2 (Fatal): Truncated Author History Horizon in Live-Only 8-Subreddit Scans
- **Critique**: Our live snapshot (`603` posts, `4,079` comments across 8 commercial subreddits) only observes each user *inside* those 8 promotional subreddits. Consequently, `non_promo_subreddits` is artificially zero for nearly all live-indexed users, masking genuine multi-community hobbyists (`r/nba`, `r/cooking`, `r/python`) and shrinking empirical scale well below WWW / ICWSM / KDD norms.
- **Required Fix**:
  - Ingest **6–12 months of offline monthly community archives** (`.zst`) targeting **100K–500K+ comments** across our commercial cohort **plus full Reddit-wide author activity histories** for every sampled participant.
  - Add a **longitudinal temporal trend analysis** (e.g., 2024 vs. 2025 vs. 2026) measuring whether link-less commercial brand mentions accelerated after ChatGPT Search and AI Overviews rollout — turning RQ1 into an unforgettable empirical figure.

### Flaw 3 (High): Unmeasured End-to-End Downstream LLM Contamination (`RQ2`)
- **Critique**: Current Table 4 evaluates *upstream prompt token suppression* (`100%` shill removal on 12 synthetic threads) rather than querying real frontier search/RAG LLMs. Security and NLP reviewers will reject a paper claiming to defend LLM market intelligence without measuring real **Shill Recommendation Rate (SRR)** and **Organic Grounding Precision (OGP)** across multiple production LLMs.
- **Required Fix**:
  - Execute `run_live_llm_contamination_eval` across **3+ distinct model families** (e.g., GPT, Gemini, Claude) over **100–200 real anonymized threads** under three conditions: `Raw RAG`, `Text/AIGT Filter`, and `Unshill Provenance + Tree Defense`.
  - Report both **Shill Recommendation Rate reduction ($\Delta$SRR)** and **Head-to-Head Buyer Utility Win-Rate** (to prove purification does not starve the LLM of helpful product information).

### Flaw 4 (High): Strawman Baselines Missing Modern Competitors
- **Critique**: Comparing against simple URL/buzzword heuristics is necessary for ablations, but insufficient as the main Table 1. Reviewers expect modern, competitive baselines across paradigms.
- **Required Fix**: Add four strong baselines to `UnshillBench v1.0`:
  1. **Zero-shot AIGT detectors**: *Fast-DetectGPT* (ICLR 2024) and *Binoculars* (ICML 2024) on raw comment prose.
  2. **LLM-as-a-Judge**: Frontier LLM prompted in two regimes — (a) text-only comment judgment and (b) text + author history — plotted on an **F1 vs. Inference Cost/Latency Pareto curve** (showing Unshill achieves competitive/superior F1 at `<1ms` and `$0` vs. dollars per 1K threads).
  3. **Graph Fraud Mining**: Column-weighted bipartite dense-subgraph peeling (*FRAUDAR*, KDD 2016) over the `Users x Entities` graph.
  4. **Supervised Tabular ML**: 5-fold cross-validated Logistic Regression and XGBoost over the extracted graph features (establishing the supervised ceiling vs. zero-shot transfer).

### Flaw 5 (High): Arbitrary Magic Scoring Constants (`-45`, `-28`, `-25`, `+10`)
- **Critique**: `src/unshill/analysis/provenance.py` currently aggregates hand-tuned integer deductions (`100 - 25 - 28 - 15 + 10`). KDD and WWW reviewers routinely penalize unprincipled magic weights as brittle and overfit.
- **Required Fix**:
  - Replace ad-hoc point deductions with a **principled, unified probabilistic / bipartite graph formulation**:
    - Model the author–entity bipartite graph $B = (\mathcal{U}, \mathcal{E}, W)$ with **log-lift column weights** $w_{u,e} = \log(1 + \operatorname{EntityLift}(u, e))$ (mathematically unifying our Base-Rate Entity Lift discovery with FRAUDAR's camouflage-resistant column weighting).
    - Combine standardized feature z-scores / log-likelihood ratios via a zero-parameter unsupervised rank-fusion score **and** a 5-fold calibrated logistic model.
    - Add a concise **Camouflage Trade-Off Proposition** proving that to lower lift below detection threshold, an adversary must dilute brand-mention density or incur linear cross-community karma cost.
    - Include **threshold sensitivity curves** confirming flat, robust F1 across broad parameter ranges.

### Flaw 6 (Medium-High): Open Vulnerability to Aged/Hijacked Accounts & Long-Tail Lexicon Bias
- **Critique**:
  1. Static aggregate provenance fails on **aged/purchased accounts** with years of genuine hobby posts that suddenly pivot to stealth brand shilling (4/4 misses in our own diagnostic suite).
  2. A curated 120-brand SaaS lexicon misses unknown emerging startups (`Cromaleta`, `TidyBill`) unless they happen to match `"I built X"`.
- **Required Fix**:
  - **Temporal Regime-Shift Feature**: Compute **Jensen-Shannon Divergence** $D_{\mathrm{JS}}\!\left(P_{<t}(S \mid u) \,\|\, P_{\ge t}(S \mid u)\right)$ between each author's historical subreddit distribution and recent 30-day window, plus dormancy-burst gap ratios.
  - **Open-Vocabulary Commercial Entity Discovery**: Augment the curated lexicon with recommendation-frame syntactic extraction (`"switched to [NP]"`, `"try [NP] for"`, `"[NP] vs [NP]"`, capitalized unknown product tokens appearing across `>= 2` authors in commercial threads) weighted by `EntityLift`.

### Flaw 7 (Medium): Weak "Money Figure 1" & Missing Visual Data Plots
- **Critique**: `paper/figures/pipeline.tex` is currently a generic 4-box engineering flowchart (`Stage 1 -> Stage 4`). Top-conference papers reserve Page 1 Figure 1 for a **vivid, self-contained failure-vs-defense contrast**, placing the system diagram in Section 5 as Figure 2.
- **Required Fix**:
  - Redesign **Figure 1** as a real (anonymized) two-panel visual case study: *(Left)* fluent link-less stealth comment hijacking a search-RAG assistant; *(Right)* cross-subreddit graph + 50x EntityLift + reply-tree dissent restoring organic buyer consensus.
  - Move the pipeline architecture to **Figure 2** (Section 5) and add two empirical vector plots: **Figure 3** (longitudinal link-less surge + subreddit URL vs. brand gap + EntityLift CDF) and **Figure 4** (F1 vs. cost/latency Pareto frontier + sensitivity curves).

---

## v0.2 -> v1.0 Execution Sequence (Ordered by Research Leverage)

1. **Milestone 1 — Longitudinal Archive Ingestion (`UnshillBench v1.0` Corpus)**: Stream 6–12 months of offline `.zst` Reddit archives into PostgreSQL 17, indexing 100K+ commercial comments, moderator removals, and full Reddit-wide author histories.
2. **Milestone 2 — Principled Graph Scorer & Temporal Shift Engine**: Implement log-lift bipartite suspicion (`FRAUDAR`-style), `D_JS` temporal regime-shift detection for aged hijacked accounts, and open-vocabulary recommendation-frame entity mining.
3. **Milestone 3 — Double-Blind Real Annotation & Strong Baselines**: Label 300–500 stratified real accounts (Cohen's $\kappa \ge 0.80$) and benchmark against *Fast-DetectGPT*, *Binoculars*, *FRAUDAR*, *XGBoost*, and *LLM-as-a-Judge*.
4. **Milestone 4 — Live Multi-LLM Contamination Trials (`RQ2`)**: Run 3 frontier LLMs across 100–200 real buyer queries measuring real `SRR` and `OGP` before vs. after Unshill.
5. **Milestone 5 — Paper Upgrade & Figure Suite**: Upgrade Figure 1 to the real case-study contrast, generate Figures 3–4 from real archive data, strip all `\todo{}` placeholders, and compile final camera-ready PDF.


---

## v1.2 Forensic Red-Team Resolution Log

A second-pass hostile Area-Chair audit uncovered and eliminated five subtle experimental and manuscript defects before release:

1. **Collection-Source Confounder Eliminated (Track A & Track B Split)**: Forensic auditing revealed that mixing PullPush posts-only records with live comment-tree accounts allowed post-to-comment ratios to shortcut detection. Replaced with two strictly homogeneous tracks: **Track A** (full census of 286 live commenters uniformly enriched via `/reddit/user/posts` across 1,369 subreddits; 238 unanimous OpenAI/Anthropic consensus accounts, $\kappa=0.678$) and **Track B** (strictly PullPush posts-only archive, $n=357$, `[removed]` stripped).
2. **Syntactic Ownership Binding**: Replaced bag-of-entities ownership attribution with direct-object syntactic binding (`_extract_claimed_entities`) to prevent stack mentions (*"I built an app on Shopify/Obsidian/Claude Code"*) from triggering false self-promotion alerts, eliminating all 5 observed developer false positives on Track A.
3. **Code-to-Paper Formula & Dimension Sync**: Aligned every constant, threshold, and feature dimension (`11` core normalized features / `18` calibrated vector, $1-e^{-h}$, $\log(1+45)$, $\log_2(2+\deg(e))$, 75%/25% split, $\jsdiv \ge 0.85$) byte-for-byte between `provenance.py`/`graph_scorer.py` and `paper/sections/05_framework.tex`.
4. **Reasoning-Token Truncation & Pure-Wild Zero-Injection Track**: Increased `max_tokens` from 400 to 1,600 for reasoning LLMs on the 50 verbatim real Reddit threads (restoring 98.5% completion and confirming the URL+Buzzword backfire effect across 3/4 frontier labs), and added a **14-thread pure-wild zero-injection RAG track** (cutting flagged recommendations by 72.0% relative with zero synthetic text).
5. **Pretrained Transformer Baseline, Multimodal Fusion, & Exact 8-Page Main Body**: Added 5-fold pretrained `BAAI/bge-small-en-v1.5` (`74.4% F1`, `29.6ms`) and `Unshill + BGE-small Fusion` (`0.876 PR-AUC`, cutting BGE FPR by 39% relative), verified all 2026 arXiv citations (`2605.24245`, `2609.06027`, `2603.27476`), and tightened the Tectonic-compiled PDF strictly into an **8.0-page ACL/EMNLP main body** (Pages 1–8) + Limitations, Ethics, and References on Pages 9–10 with zero overfull boxes.
