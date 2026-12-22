<p align="center">
  <img src="assets/banner.png" alt="Unshill — Auditing and defending LLM market intelligence against undisclosed community astroturfing" width="100%" />
</p>

<p align="center">
  <a href="https://github.com/shanezchang/unshill/actions/workflows/ci.yml"><img src="https://github.com/shanezchang/unshill/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <a href="https://unshill-web.pages.dev"><img src="https://img.shields.io/badge/live%20demo-unshill--web.pages.dev-BC5215?style=flat" alt="Live Demo" /></a>
  <a href="https://unshill-api.shanechang.workers.dev/mcp"><img src="https://img.shields.io/badge/MCP-2025--03--26%20HTTP-24837B?style=flat" alt="Remote MCP 2025-03-26" /></a>
  <a href="paper/Unshill_Preprint_v5.2.pdf"><img src="https://img.shields.io/badge/preprint-v5.2%20PDF-3A648C?style=flat" alt="Preprint v5.2 PDF" /></a>
  <img src="https://img.shields.io/badge/python-3.13%2B-111315?style=flat" alt="Python 3.13+" />
  <img src="https://img.shields.io/badge/storage-PostgreSQL%2017%20%7C%20SQLite-111315?style=flat" alt="PostgreSQL 17 or SQLite" />
  <img src="https://img.shields.io/badge/managed%20by-uv-111315?style=flat" alt="uv" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-2E7D6F?style=flat" alt="MIT License" /></a>
</p>

---

**Unshill** is a deterministic, zero-GPU, zero-LLM inductive provenance defense and interactive auditing workbench for **detecting undisclosed community astroturfing and purifying buyer discussions** across Reddit and Hacker News before they contaminate search-augmented LLMs or autonomous market-research agents.

## Paper Overview & Abstract (v5.2)

**Unshill: Defending Search-Augmented LLMs Against Link-less Astroturfing via Cross-Community Provenance**  
*Shuai Zhang* — [Live Demo](https://unshill-web.pages.dev) · [Preprint PDF (v5.2)](paper/Unshill_Preprint_v5.2.pdf) · [LaTeX Source](paper/main.tex) · [Layered SVG Figures](paper/figures/) · [Experimental Protocol](docs/EXPERIMENTS.md) · [Public Audit Logs](benchmarks/public_audit/) · [Prolific Human-Audit Kit](benchmarks/prolific_human_audit/)

> Search-augmented language models rely on Reddit and Hacker News for software recommendations. As moderation strips links, undisclosed promotion has shifted to fluent, *link-less* brand mentions that evade URL blocklists, keyword rules, and text detectors. Across five Reddit archival windows (2024–2026), outbound URLs fell 47.5% while link-less brands rose 31.9% and overtook URLs, including on surviving posts alone. Across 2,680 verbatim-logged multi-family RAG trials under negation-aware parsing, URL+Buzzword filtering backfires by deleting link-bearing organic replies while sparing plain-text pitches, raising shill recommendations on `Ask HN` replay (40.8% to 50.8%, *p* = 0.040) and standalone pure-text wild threads (46.9% to 56.8%, *p* = 0.011). We present **Unshill**, a deterministic inductive provenance gate scoring cross-community behavior via ownership binding, base-rate lift, bipartite peeling, and temporal shift before prompt assembly. Across Reddit, a moderation archive, and scaled Hacker News (*n* = 1,653, 146k items), Unshill beats text, neural, and tuned graph baselines in milliseconds of CPU time, beating fair full-timeline GPT-5.4-mini on Hacker News PR-AUC (0.761 vs. 0.645, *p* = 0.0002) and 5%-FPR recall (44.2–44.4% vs. 28.8%) at 2.6–3.8x lower FPR. Upstream quarantine cuts live hijacking by 91.0% on Reddit and 77.8% on pure-text wild Hacker News, beating defensive system prompts (*p* <= 0.021) and matching per-reply LLM pre-filtering on wild threads without 10–11x extra LLM calls. On 30 zero-shill `Ask HN` threads, Unshill also preserves significantly higher Top-1 agreement (82.9% vs. 62.9%, *p* = 0.020) and Top-3 overlap (66.1% vs. 50.9%, *p* = 0.005) than regex filtering.

<p align="center">
  <img src="paper/figures/fig1_teaser_backfire.png" alt="Figure 1: Link-less astroturfing, the filtering backfire effect, and Unshill upstream provenance defense" width="100%" />
</p>

*Figure 1 — Overview of link-less astroturfing, the URL+Buzzword filtering backfire effect (66.8% to 68.3% strict positive Shill Recommendation Rate on Reddit Real-50 while organic grounding drops 60.8% to 56.3%), and strictly inductive Unshill upstream provenance quarantine (-91.0% relative SRR in 2.92 ms E2E CPU).*

### Key Empirical Highlights (v5.2 Complete Inductive Release · 2,680 Logged RAG Trials · 146k-Item Zero-LLM HN)

| Evaluation Axis | Surface / Neural / Graph / LLM Baselines | Unshill (Strictly Inductive · Zero-GPU / Zero-LLM) | Takeaway |
| :--- | :--- | :--- | :--- |
| **Reddit Track A-Strict** (4-family Criteria-Grounded, *n* = 262, `z_mod = 0`) | TF-IDF 33.8% · MLP 19.4% · CV-FRAUDAR 40.8% · BGE 45.1% · Comment-LLM 49.1% (LOFO) | **LogReg 59.1% F1 (57.4% R@5%) · GBDT 58.8% F1 / 0.631 PR-AUC / 6.0% FPR (2.2% org FPR)** (2.92 ms E2E); **+BGE 63.2% F1 · 0.880 ROC** | All graphs, priors, and 2k-vocab TF-IDF fitted strictly inside CV folds; GBDT beats TF-IDF (*p* = 0.0076), MLP (*p* = 0.0002), BGE (*p* = 0.0164 PR), and CV-FRAUDAR (+18.0 F1) |
| **True LOFO LLM Judges** (all *n* = 278 valid Track A accounts, non-OpenAI `>=2/3`) | Comment-LLM: 49.1% F1 / 30.9% FPR · Timeline-LLM: 53.6% F1 / 0.580 PR / 24.6% FPR (3,085 ms) | **57.4% F1 · 0.603 PR · 0.819 ROC · 6.4% FPR · 46.6% R@5%** (2.96 ms E2E) | Zero OpenAI self-eval for both LLM judges; matches Timeline-LLM in F1/PR (*p* = 0.58 / 0.77) with **3.8x lower FPR**, higher ROC/R@5%, and **1,042x lower E2E latency** |
| **Aux. Reddit Track B** (symmetric title-only zero-LLM, *n* = 470) | Majority Dummy 37.7% MacF1 · CV-FRAUDAR 37.6% · TF-IDF 57.4% · Timeline-LLM 53.0% (*n* = 200) | **LogReg 61.1% MacF1 · GBDT 0.758 PR / 0.684 ROC** (0.10 ms E2E) | On symmetric *n* = 200, LogReg beats Timeline-LLM across every metric (63.9% vs. 53.0% MacF1, 0.698 vs. 0.591 PR *p* = 0.0354, 32.0% vs. 50.0% FPR) while GBDT leads PR/ROC (0.708 *p* = 0.0182 / 0.707) |
| **Expanded Leak-Free HN** (zero-LLM, *n* = 1,653 / 146k items; Founders *n* = 1,033) | URL-Only 22.6% · CV-FRAUDAR 57.2% (33.3% FPR) · TF-IDF 63.8% · Comment-LLM 66.8% · Fair Timeline-LLM 66.2% (3,132 ms) | **LogReg 70.1% F1 (69.4% Fnd.Bal) · GBDT 68.2% F1 / 0.761 PR / 0.872 ROC / 44.2% R@5% (1.3% org FPR) · Zero-Shot 0.714 PR / 44.4% R@5%** (19.6 ms E2E) | Fair non-truncated Timeline-LLM (`Show HN` prioritized first); GBDT beats Timeline-LLM PR-AUC (*p* = 0.0002), Founders-Only PR (*p* = 0.0006, 71.4% F1 vs. 70.6% dummy), and R@5% at **2.6x lower FPR** & **160x lower latency** |
| **Live 4-Family RAG Defense** (2,680 verbatim-logged calls, 8 suites) | URL+Buzzword backfires (**46.9% -> 56.8%**, *p* = 0.0114); Defensive Prompt leaves **35.8%** HN-24 (*p* = 0.062 vs Raw) & **41.5%** Reddit-50; Content-Only LLM Pre-Filter adds **10.0–10.8 extra LLM calls/thread** (4.2–4.7 s par) & drops 21.8% of Reddit peers | **6.0% Reddit Real-50 (-91.0%, 68.5% Org) · 10.4% HN Pure-Text Wild (-77.8%) · 3.1% HN Mixed (-89.5%) · 0 extra LLM calls (<1 ms compute)** | Beats Defensive Prompt on both platforms (*p* = 0.021 HN, *p* < 0.0001 Reddit) and statistically ties per-reply frontier LLM screening on 100%-hydrated wild HN-24 (*p* = 0.78; 90.6% vs 91.5% peers) at zero API spend |
| **Clean-Thread Utility (`Clean-HN-30`)** (30 zero-shill `Ask HN` threads, 360 calls) | URL+Buzzword deletes **31.9%** of clean replies (68.1% kept), cuts Org (**95.7% -> 79.8%**, *p* = 0.0002), drops Top-1 Agr. to **62.9%** & Top-3 Jaccard to **50.9%** | **87.6% Peer Ret. (90.3% ZS) · 89.2% Org (*p* = 0.184 vs Raw) · 82.9% Top-1 Agr. (+19.8, *p* = 0.020) · 66.1% Top-3 Jaccard (+15.1, *p* = 0.0052)** | Significantly less collateral damage than regex filtering; 24/37 flagged clean authors were prior `Show HN` founders commenting neutrally elsewhere (non-founder FPR only **13/295 = 4.4%**) |

## Upstream Provenance Architecture & Detection Frontier

<p align="center">
  <img src="paper/figures/fig3_architecture.png" alt="Figure 3: Unshill three-stage zero-LLM upstream provenance architecture" width="100%" />
</p>

*Figure 3 — Three-stage upstream provenance pipeline: link-less entity and syntactic self-claim binding (Stage 1), 11 inductive zero-LLM graph and temporal invariants with hard-negative fan protection (Stage 2), and rooted reply-tree pruning plus structured churn/WTP/dissent extraction for any downstream LLM (Stage 3).*

<p align="center">
  <img src="paper/figures/fig4_pareto_srr.png" alt="Figure 5: Six-paradigm detection Pareto frontier, adaptive camouflage stress, and live RAG hijacking" width="100%" />
</p>

*Figure 5 — (a) Strictly inductive stealth detection Pareto frontier with 95% bootstrap CIs across all 13 methods (including CV-tuned FRAUDAR and LOFO LLM judges); (b) real-data adaptive adversary stress across all 47 stealth accounts; (c) strict positive-endorsement shill hijacking and URL+Buzzword backfire across 50 verbatim Reddit buyer threads.*

<p align="center">
  <img src="paper/figures/fig5_cross_platform_hn.png" alt="Figure 6: Expanded n=1,653 zero-LLM Hacker News provenance transfer, unified 40-thread wild surface breakdown, and standalone 24-thread pure-text wild HN defense" width="100%" />
</p>

*Figure 6 — Scaled leak-free generalization on Hacker News: (a) on 1,653 zero-LLM accounts (146,349 hydrated items; neutral `hn_general`), Unshill+LogReg leads F1 (70.1%) and Unshill+GBDT leads PR-AUC (0.761, p = 0.0002 vs. fair Timeline-LLM) in 19.6 ms end-to-end; (b) under one unified v5.1 protocol across all 40 untouched wild HN threads (480 calls), URL+Buzzword blocks explicit URLs (n=8) while backfiring on bare-domain (n=7) and pure-text brand threads (n=25: 49.0% -> 58.6%, p = 0.0114); (c) on standalone 24 untouched pure-text wild HN threads (0 URLs/domains, anonymized handles), URL+Buzzword backfires significantly (+9.9 pts, p = 0.0114) while inductive OOF Unshill cuts strict SRR 77.8% (46.9% -> 10.4%, p < 0.0001).*

<details>
<summary><strong>Additional Paper Figures: 2024–2026 Homogeneous Archival Crossover (Fig. 2) &amp; 4-Family Audit / Error Anatomy (Fig. 4)</strong></summary>

<p align="center">
  <img src="paper/figures/fig3_wild_empirical.png" alt="Figure 2: In-the-wild 2024-2026 homogeneous archival crossover and EntityLift schematic" width="100%" />
</p>

*Figure 2 — (a) Across the indexed commercial corpus (archival posts plus live comments), link-less brand mentions outnumber URLs 7.0x in `r/sales`, 4.8x in `r/ecommerce`, and 1.6x in `r/SaaS`; (b) homogeneous 2024–2026 archival crossover (URLs -47.5%, link-less brands +31.9%, corroborated on surviving-only posts); (c) schematic illustration of Eq. (1) base-rate normalization decision regions.*

<p align="center">
  <img src="paper/figures/fig4_criteria_audit_errors.png" alt="Figure 4: Four-family Criteria-Grounded kappa matrix, 3-class taxonomy separation, and inductive Track A-Strict error anatomy" width="100%" />
</p>

*Figure 4 — (a) Dual-triangle 4x4 pairwise Cohen's kappa across four verifier families (`C1` upper 0.74–0.90; `C3` lower isolating OpenAI disclosure leniency vs. Anthropic/DeepSeek/Qwen consensus); (b) deterministic 3-class taxonomy separation; (c) inductive 22 FN / 13 FP error anatomy on Track A-Strict (10/13 disclosed founders; only 3/134 = 2.2% pure-organic false alarms).*

</details>

## Live Interactive Workbench & Remote MCP

<p align="center">
  <a href="https://unshill-web.pages.dev">
    <img src="assets/dashboard.png" alt="Unshill Cloud live workbench featuring interactive Provenance X-Ray Sieve, real-time thread auditing, and Remote MCP" width="100%" />
  </a>
</p>

Try the hosted edge demo at **[unshill-web.pages.dev](https://unshill-web.pages.dev)** (free, no login required; rate-limited with 24-hour caching) or connect any Streamable HTTP MCP client (`Cursor`, `Claude Code`, `Claude Desktop`, `Codex`) directly to `https://unshill-api.shanechang.workers.dev/mcp`.

- **Policy-Compliant & RFR-Ready Data Layer**: Ships strictly compliant providers (`HackerNewsAlgoliaProvider` for public Hacker News Algolia feeds, `RFRArchiveProvider` for official *Reddit for Researchers* BigQuery `.jsonl`/`.jsonl.gz`/`.zst`/`.parquet` exports, and `OfficialRedditOAuthProvider` requiring user-provided authorized OAuth credentials) backed by **PostgreSQL 17** or **SQLite WAL**. Zero unofficial third-party scrapers and zero raw Reddit data redistribution.
- **Link-less Brand & Churn Graph**: Captures plain-text B2B SaaS mentions, polysemy-guarded names, indie launch claims (`"I built X"` / `"Show HN:"`), and directed competitor migrations (`Brand A -> Brand B` or `Custom / In-House`) when zero clickable URLs appear.
- **Strictly Inductive Zero-LLM Provenance**: Combines syntactic self-claim binding, **Subreddit Base-Rate Entity Lift**, `O(|E| log |V|)` log-lift bipartite peeling with frozen `ProvenanceReference` inductive scoring (`fit_provenance_reference`), cross-thread 5-gram shingling, broadcast bursts, and temporal **Jensen–Shannon divergence** regime-shift detection into a bit-deterministic inspectable log-odds gate (`0–100`).
- **Incremental Serving & Blind Prolific Kit**: Designed for 2–4 KB/author streaming index maintenance with `O(M)` query lookups (`<0.05 ms`/author inference) and graceful `unverified` cold-start fallback; ships a 65-item blinded Prolific evaluation kit (`benchmarks/prolific_human_audit/`, `scripts/build_prolific_pack.py`, `scripts/export_prolific_oof_scores.py`, and `scripts/grade_prolific_human_audit.py --oof-scores`) plus automated anti-drift tests (`tests/test_paper_consistency.py`).

## Quick Start

Requires **Python 3.13+** and [`uv`](https://docs.astral.sh/uv/). Works out-of-the-box with **SQLite WAL**, or point `UNSHILL_DATABASE_URL` to **PostgreSQL 17+**.

```bash
# 1. Install dependencies and verify test suite (including anti-drift paper consistency checks)
uv sync --extra dev
uv run ruff check . && uv run pytest -v

# 2. Optional: use PostgreSQL 17 (omit to default to SQLite WAL at data/unshill.db)
export UNSHILL_DATABASE_URL="postgresql://unshill:unshill@localhost:5432/unshill"

# 3. Audit live public Hacker News discussions (zero credentials required)
uv run unshill ingest --provider hn-algolia --subreddit ask_hn --limit 50

# 4. Ingest official Reddit for Researchers (RFR) BigQuery exports (.jsonl / .jsonl.gz / .zst / .parquet)
uv run unshill ingest --provider rfr-archive --archive-posts path/to/rfr_submissions.jsonl.gz --archive-comments path/to/rfr_comments.jsonl.gz

# 5. Launch the interactive workbench & live thread diagnostic UI
uv run unshill serve --port 8765

# 6. Reproduce UnshillBench baselines, ablations, and LaTeX paper tables
uv run unshill bench run --out-dir outputs/bench
```

## Repository Layout

```text
unshill/
├── assets/         # Vector logo mark, banner, and workbench methodology preview
├── benchmarks/     # UnshillBench & SignalBench JSONL suites, public_audit/ v5.2 logs & unbiased Prolific kit
├── configs/        # Declarative YAML cohort scan configs (RFR-ready)
├── docs/           # Research proposal, architecture, v5.2 experiments, and UI design spec
├── paper/          # v5.2 Preprint PDF, modular ACL/CCS/USENIX LaTeX source, layered SVG/PDF figures & tables
├── scripts/        # Public HN expansion/curation, v5.2 inductive & strong-baseline runners, figure publisher & Prolific grader
├── src/unshill/    # providers/ (HN, RFR archive, official OAuth), storage/, analysis/ (inductive ProvenanceReference), bench/ (rag_parser.py), reporting/, api.py, web/, cli.py
└── tests/          # Inductive provenance, provider, RAG parser, Prolific grader, anti-drift consistency, LaTeX & policy-hygiene tests
```

## Citation

```bibtex
@misc{zhang2026unshill,
  title  = {Unshill: Defending Search-Augmented LLMs Against Link-less Astroturfing via Cross-Community Provenance},
  author = {Shuai Zhang},
  year   = {2026},
  url    = {https://github.com/shanezchang/unshill}
}
```

## Ethics & Data Governance

Passive observation and defensive context purification only — Unshill never automates posting, voting, or outbound marketing, removes all unofficial third-party Reddit scraper adapters, redistributes zero raw Reddit text or user IDs, and applies deterministic salted hashing to ordinary usernames and small vendor domains in public exports.

- [Live Interactive Demo & Remote MCP (`unshill-web.pages.dev`)](https://unshill-web.pages.dev)
- [Preprint PDF (v5.2)](paper/Unshill_Preprint_v5.2.pdf)
- [LaTeX Manuscript (`paper/main.tex`)](paper/main.tex)
- [Public Forensic Audit Logs (`benchmarks/public_audit/`)](benchmarks/public_audit/)
- [Prolific 60-Item Human Audit Kit (`benchmarks/prolific_human_audit/`)](benchmarks/prolific_human_audit/)
- [Experimental Protocol & Results (`docs/EXPERIMENTS.md`)](docs/EXPERIMENTS.md)
- [MIT License](LICENSE)
