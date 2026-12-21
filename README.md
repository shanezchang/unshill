<p align="center">
  <img src="assets/banner.png" alt="Unshill — Auditing and defending LLM market intelligence against undisclosed community astroturfing" width="100%" />
</p>

<p align="center">
  <a href="https://github.com/shanezchang/unshill/actions/workflows/ci.yml"><img src="https://github.com/shanezchang/unshill/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <a href="https://unshill-web.pages.dev"><img src="https://img.shields.io/badge/live%20demo-unshill--web.pages.dev-BC5215?style=flat" alt="Live Demo" /></a>
  <a href="https://unshill-api.shanechang.workers.dev/mcp"><img src="https://img.shields.io/badge/MCP-2025--03--26%20HTTP-24837B?style=flat" alt="Remote MCP 2025-03-26" /></a>
  <a href="paper/Unshill_Preprint_v4.3.pdf"><img src="https://img.shields.io/badge/preprint-v4.3%20PDF-3A648C?style=flat" alt="Preprint v4.3 PDF" /></a>
  <img src="https://img.shields.io/badge/python-3.13%2B-111315?style=flat" alt="Python 3.13+" />
  <img src="https://img.shields.io/badge/storage-PostgreSQL%2017%20%7C%20SQLite-111315?style=flat" alt="PostgreSQL 17 or SQLite" />
  <img src="https://img.shields.io/badge/managed%20by-uv-111315?style=flat" alt="uv" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-2E7D6F?style=flat" alt="MIT License" /></a>
</p>

---

**Unshill** is a deterministic, zero-GPU, zero-LLM upstream provenance defense and interactive auditing workbench for **detecting undisclosed community astroturfing and purifying buyer discussions** across Reddit and Hacker News before they contaminate search-augmented LLMs or autonomous market-research agents.

## Paper Overview & Abstract (v4.3)

**Unshill: Defending Search-Augmented LLMs Against Link-less Astroturfing via Cross-Community Provenance**  
*Shuai Zhang* — [Live Demo](https://unshill-web.pages.dev) · [Preprint PDF (v4.3)](paper/Unshill_Preprint_v4.3.pdf) · [LaTeX Source](paper/main.tex) · [Layered SVG Figures](paper/figures/) · [Experimental Protocol](docs/EXPERIMENTS.md)

> Search-augmented language models rely on Reddit and Hacker News for software recommendations. As moderation strips links, undisclosed promotion has shifted to fluent, *link-less* brand mentions that evade URL blocklists, keyword rules, and text detectors. Across five uniform Reddit archival windows (2024–2026), outbound URLs fell 47.5% while plain-text brand mentions rose 31.9% and overtook URLs. In 1,440 full-log multi-family RAG trials scored with negation-aware endorsement parsing, URL and keyword filtering actively *backfires* on both platforms. Regex rules discard link-bearing organic replies and spare link-less pitches; this raises mean shill recommendations on Reddit (67.3% to 69.3%) and controlled `Ask HN` replay (43.7% to 53.3%, backfiring on all four labs) and hurts organic grounding. We present **Unshill**, a deterministic, zero-LLM provenance gate scoring cross-community account behavior before prompt assembly via ownership binding, base-rate lift, bipartite peeling, and temporal shift. Across Reddit verification, a symmetric moderation archive, and a leak-free Hacker News benchmark, Unshill outperforms text, neural, and tuned graph baselines in milliseconds of CPU time. It matches full-timeline LLM judges on F1 at 2.0–3.9x lower false-positive rates and leads PR-AUC on Hacker News and Track B. In live defense, Unshill cuts RAG hijacking 90.3% on Reddit, 56.2% on controlled `Ask HN` replay, and 78.9% on untouched pure-wild Hacker News threads.

<p align="center">
  <img src="paper/figures/fig1_teaser_backfire.png" alt="Figure 1: Link-less astroturfing, the filtering backfire effect, and Unshill upstream provenance defense" width="100%" />
</p>

*Figure 1 — Overview of link-less astroturfing, the URL+Buzzword filtering backfire effect (67.3% to 69.3% strict positive Shill Recommendation Rate on Reddit Real-50 while organic grounding drops 62.3% to 57.3%), and Unshill upstream provenance quarantine (-90.3% relative SRR).*

### Key Empirical Highlights (v4.3 Forensic Audit, Full-Log Negation-Aware RAG & Policy-Compliant Providers)

| Evaluation Axis | Surface / Neural / Graph / LLM Baselines | Unshill (Zero-GPU / Zero-LLM) | Takeaway |
| :--- | :--- | :--- | :--- |
| **Reddit Track A-Strict** (4-family Criteria-Grounded, *n* = 262, `z_mod = 0`) | TF-IDF 29.9% · MLP 19.4% · CV-FRAUDAR 39.6% · BGE 45.1% · Comment-LLM 49.1% (2,995 ms) | **GBDT 60.2% F1 · 0.636 PR-AUC · 5.1% FPR (2.2% org FPR)** (6.27 ms E2E); **+BGE 62.5% F1 · 0.877 ROC** | Beats TF-IDF (*p* = 0.0007), MLP (*p* = 0.0001), BGE (*p* = 0.0474 F1 / *p* = 0.0130 PR), CV-FRAUDAR (+20.6 F1), and Comment-LLM (+0.283 PR, *p* = 0.0014, 478x faster) |
| **True LOFO Timeline-LLM** (all *n* = 278 valid Track A accounts) | Full-Timeline GPT-5.4m: 53.6% F1 · 0.580 PR · 24.6% FPR (3,085 ms) | **56.0% F1 · 0.580 PR · 0.816 ROC · 6.4% FPR** (6.24 ms E2E) | Matches Full-Timeline frontier LLM in F1/PR (*p* = 0.74 / 1.00) with **3.9x lower FPR**, higher ROC, and **494x lower E2E latency** at $0 API |
| **Reddit Track B Archive** (symmetric title-only zero-LLM, *n* = 470) | Majority Dummy 75.3% · CV-FRAUDAR 19.9% · TF-IDF 60.9% · MLP 63.8% · Timeline-LLM 54.4% (*n* = 200) | **77.1% F1 · 0.762 PR · 0.689 ROC** (0.46 ms E2E); LogReg **60.7% Macro-F1** | Only model beating the 75.3% majority dummy on F1; beats TF-IDF (+16.2 F1, *p* = 0.0001) and Timeline-LLM on *n* = 200 (+14.8 F1, *p* = 0.0002; +0.121 PR, *p* = 0.014) |
| **Leak-Free Hacker News** (zero-LLM Show HN, *n* = 513; CV Founders *n* = 333) | URL-Only 25.6% · CV-FRAUDAR 64.2% (50.8% FPR) · TF-IDF 68.2% · Comment-LLM 73.0% · Timeline-LLM 71.3% (2,856 ms) | **Zero-Shot 0.804 PR / 0.841 Fnd. PR / 69.4% Fnd. BalAcc (1.7% org FPR) · GBDT 72.7% F1 / 0.869 ROC (3.3% org FPR)** (26.9 ms E2E) | Zero `Show HN` tag shortcut & standardized unweighted GBDT; beats Timeline-LLM PR-AUC on Full (*p* = 0.0104 / 0.0126) & Founders-Only (*p* = 0.0044) at half the FPR and 106x lower latency |
| **Live 4-Family RAG Defense** (1,440 verbatim-logged calls, strict negation-aware parser) | URL+Buzzword backfires on Reddit Real-50 (**67.3% -> 69.3%**) & Ask HN Replay (**43.7% -> 53.3%**, all 4/4 labs), cutting organic grounding | **6.6% Reddit Real-50 (-90.3%) · 19.2% Ask HN Replay (-56.2%) · 6.3% Untouched Pure-Wild HN (-78.9%, 0.0% GPT-4.1 & Qwen-3.8)** | All 1,440 verbatim transcripts archived (1,435/1,440 = 99.7% valid; 107 negated/excluded mentions filtered); untouched Pure-Wild HN (n=16, 161/161 hydrated, zero synthetic splicing) excises 13/16 real founders |

## Upstream Provenance Architecture & Detection Frontier

<p align="center">
  <img src="paper/figures/fig3_architecture.png" alt="Figure 3: Unshill three-stage zero-LLM upstream provenance architecture" width="100%" />
</p>

*Figure 3 — Three-stage upstream provenance pipeline: link-less entity and syntactic self-claim binding (Stage 1), 11 zero-LLM graph and temporal invariants with hard-negative fan protection (Stage 2), and rooted reply-tree pruning plus structured churn/WTP/dissent extraction for any downstream LLM (Stage 3).*

<p align="center">
  <img src="paper/figures/fig4_pareto_srr.png" alt="Figure 5: Six-paradigm detection Pareto frontier, adaptive camouflage stress, and live RAG hijacking" width="100%" />
</p>

*Figure 5 — (a) Six-paradigm stealth detection Pareto frontier with 95% bootstrap CIs (including CV-tuned FRAUDAR); (b) real-data adaptive adversary stress across all 47 stealth accounts; (c) strict positive-endorsement shill hijacking and URL+Buzzword backfire across 50 verbatim Reddit buyer threads.*

<p align="center">
  <img src="paper/figures/fig5_cross_platform_hn.png" alt="Figure 6: Zero-LLM Hacker News cross-platform provenance transfer, controlled Ask HN replay, and untouched pure-wild Hacker News defense" width="100%" />
</p>

*Figure 6 — Leak-free cross-platform generalization on Hacker News: (a) on 513 objective zero-LLM accounts (including 96 non-pushing `Show HN` founders and zero subreddit-tag shortcut), zero-shot Reddit transfer leads PR-AUC at 0.804 (0.841 Founders-Only, 69.4% Balanced Accuracy, 1.7% organic FPR) and standardized unweighted GBDT reaches 72.7% F1 / 0.869 ROC in 26.9 ms end-to-end; (b) on 30 username-stripped controlled `Ask HN` replay threads (246/246 commenters hydrated), URL+Buzzword backfires on all 4/4 labs (43.7% to 53.3% strict SRR) while out-of-fold Unshill cuts SRR 56.2% to 19.2%; (c) on 16 completely untouched Pure-Wild Hacker News threads (zero synthetic splicing, 161/161 hydrated), Unshill excises 13/16 real undisclosed founders and cuts strict SRR 78.9% from 29.7% to 6.3% (0.0% on GPT-4.1 and Qwen-3.8).*

<details>
<summary><strong>Additional Paper Figures: 2024–2026 Homogeneous Archival Crossover (Fig. 2) &amp; 4-Family Audit / Error Anatomy (Fig. 4)</strong></summary>

<p align="center">
  <img src="paper/figures/fig3_wild_empirical.png" alt="Figure 2: In-the-wild 2024-2026 homogeneous archival crossover and EntityLift separation" width="100%" />
</p>

*Figure 2 — (a) Link-less brand mentions outnumber outbound URLs 7.0x in `r/sales`, 4.8x in `r/ecommerce`, and 1.6x in `r/SaaS`; (b) homogeneous 2024–2026 archival crossover (URLs -47.5%, link-less brands +31.9%); (c) community base-rate normalization regimes (Eq. 1) protecting high-prior platform merchants while isolating low-prior niche advocacy.*

<p align="center">
  <img src="paper/figures/fig4_criteria_audit_errors.png" alt="Figure 4: Four-family Criteria-Grounded kappa matrix, 3-class taxonomy separation, and Track A-Strict error anatomy" width="100%" />
</p>

*Figure 4 — (a) Dual-triangle 4x4 pairwise Cohen's kappa across four verifier families (`C1` upper 0.74–0.90; `C3` lower isolating OpenAI disclosure leniency vs. Anthropic/DeepSeek/Qwen consensus); (b) deterministic 3-class taxonomy separation; (c) unified 22 FN / 11 FP error anatomy on Track A-Strict (8/11 disclosed/borderline; only 3/134 = 2.2% pure-organic false alarms).*

</details>

## Live Interactive Workbench & Remote MCP

<p align="center">
  <a href="https://unshill-web.pages.dev">
    <img src="assets/dashboard.png" alt="Unshill Cloud live workbench featuring interactive Provenance X-Ray Sieve, real-time thread auditing, and Remote MCP" width="100%" />
  </a>
</p>

Try the hosted edge demo at **[unshill-web.pages.dev](https://unshill-web.pages.dev)** (free, no login required; rate-limited with 24-hour caching) or connect any Streamable HTTP MCP client (`Cursor`, `Claude Code`, `Claude Desktop`, `Codex`) directly to `https://unshill-api.shanechang.workers.dev/mcp`.

- **Policy-Compliant & RFR-Ready Data Layer**: Ships strictly compliant providers (`HackerNewsAlgoliaProvider` for public Hacker News Algolia feeds, `RFRArchiveProvider` for official *Reddit for Researchers* BigQuery `.jsonl`/`.jsonl.gz`/`.zst`/`.parquet` exports, and `OfficialRedditOAuthProvider` requiring user-supplied authorized OAuth credentials) backed by **PostgreSQL 17** or **SQLite WAL**. Zero unofficial third-party scrapers and zero raw Reddit data redistribution.
- **Link-less Brand & Churn Graph**: Captures plain-text B2B SaaS mentions, polysemy-guarded names, indie launch claims (`"I built X"` / `"Show HN:"`), and directed competitor migrations (`Brand A -> Brand B` or `Custom / In-House`) when zero clickable URLs appear.
- **Zero-LLM Account-Graph Provenance**: Combines syntactic self-claim binding, **Subreddit Base-Rate Entity Lift**, `O(|E| log |V|)` log-lift bipartite peeling, cross-thread 5-gram shingling, broadcast bursts, and temporal **Jensen–Shannon divergence** regime-shift detection into a bit-deterministic inspectable log-odds gate (`0–100`) with hard-negative guards for genuine multi-community fans.
- **Local Diagnostics & Calibration (`unshill serve`)**: Self-hosted FastAPI workbench featuring `POST /api/diagnose` (supports raw transcripts and live `hn_story` auditing), static HTML exports (`unshill report --format html`), and a keyboard-driven 3-class calibration UI at `/annotate`.

## Quick Start

Requires **Python 3.13+** and [`uv`](https://docs.astral.sh/uv/). Works out-of-the-box with **SQLite WAL**, or point `UNSHILL_DATABASE_URL` to **PostgreSQL 17+**.

```bash
# 1. Install dependencies and verify test suite
uv sync --extra dev
uv run ruff check src tests && uv run pytest -v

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
├── benchmarks/     # Versioned, de-identified UnshillBench & SignalBench JSONL suites
├── configs/        # Declarative YAML cohort scan configs (RFR-ready)
├── docs/           # Research proposal, architecture, experiments, and UI design spec
├── paper/          # v4.3 Preprint PDF, modular ACL/EMNLP/WWW LaTeX source, layered SVG/PDF figures & tables
├── scripts/        # Public HN curation, benchmark runners, figure publisher & editable exporter
├── src/unshill/    # providers/ (HN, RFR archive, official OAuth), storage/, analysis/, bench/ (incl. rag_parser.py), reporting/, api.py, web/, cli.py
└── tests/          # Provenance, provider, negation-aware RAG parser, benchmark, API, LaTeX & policy-hygiene tests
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
- [Preprint PDF (v4.3)](paper/Unshill_Preprint_v4.3.pdf)
- [LaTeX Manuscript (`paper/main.tex`)](paper/main.tex)
- [Research Proposal & Paper Blueprint](docs/RESEARCH_PROPOSAL.md)
- [Experimental Protocol & Results](docs/EXPERIMENTS.md)
- [System Architecture & Data Pipeline](docs/ARCHITECTURE.md)
- [Workbench Design Specification](docs/DESIGN.md)
- [MIT License](LICENSE)
