<p align="center">
  <img src="assets/banner.png" alt="Unshill — Auditing and defending LLM market intelligence against undisclosed Reddit astroturfing" width="100%" />
</p>

<p align="center">
  <a href="https://github.com/shanezchang/unshill/actions/workflows/ci.yml"><img src="https://github.com/shanezchang/unshill/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <a href="https://unshill-web.pages.dev"><img src="https://img.shields.io/badge/live%20demo-unshill--web.pages.dev-BC5215?style=flat" alt="Live Demo" /></a>
  <a href="https://unshill-api.shanechang.workers.dev/mcp"><img src="https://img.shields.io/badge/MCP-2025--03--26%20HTTP-24837B?style=flat" alt="Remote MCP 2025-03-26" /></a>
  <a href="paper/Unshill_Preprint_v4.2.pdf"><img src="https://img.shields.io/badge/preprint-v4.2%20PDF-3A648C?style=flat" alt="Preprint v4.2 PDF" /></a>
  <img src="https://img.shields.io/badge/python-3.13%2B-111315?style=flat" alt="Python 3.13+" />
  <img src="https://img.shields.io/badge/storage-PostgreSQL%2017%20%7C%20SQLite-111315?style=flat" alt="PostgreSQL 17 or SQLite" />
  <img src="https://img.shields.io/badge/managed%20by-uv-111315?style=flat" alt="uv" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-2E7D6F?style=flat" alt="MIT License" /></a>
</p>

---

**Unshill** is a deterministic, zero-GPU, zero-LLM upstream provenance defense and interactive auditing workbench for **detecting undisclosed Reddit astroturfing and purifying buyer discussions** before they contaminate search-augmented LLMs or autonomous market-research agents.

## Paper Overview & Abstract (v4.2)

**Unshill: Defending Search-Augmented LLMs Against Link-less Astroturfing via Cross-Community Provenance**  
*Shuai Zhang* — [Live Demo](https://unshill-web.pages.dev) · [Preprint PDF (v4.2)](paper/Unshill_Preprint_v4.2.pdf) · [LaTeX Source](paper/main.tex) · [Layered SVG Figures](paper/figures/) · [Experimental Protocol](docs/EXPERIMENTS.md)

> Search-augmented language models rely on Reddit and Hacker News threads for software recommendations. Because automated moderation strips external links, undisclosed promotion has shifted to fluent, *link-less* brand mentions that evade URL blocklists, keyword rules, and text detectors. Across five homogeneous Reddit archival windows (2024–2026), outbound URLs fell 47.5% while plain-text brand mentions rose 31.9% and overtook URLs. In 1,272 live multi-family RAG trials, URL and keyword filtering actively *backfires* on three of four frontier model families on both platforms. Regex rules discard link-bearing organic replies while sparing calm link-less pitches, raising shill recommendation rates on Reddit (78.5% to 82.7%) and Hacker News (55.5% to 67.3%). We present **Unshill**, a deterministic, zero-LLM provenance gate scoring cross-community account behavior before prompt assembly via ownership binding, base-rate lift, bipartite peeling, and temporal shift detection. Across Criteria-Grounded Reddit verification, a symmetric moderation archive, and a leak-free Hacker News benchmark, Unshill beats text and neural baselines in milliseconds of CPU time. It matches full-timeline LLM judges on F1 at 2.0–3.2x lower false-positive rates on Reddit Track A and Hacker News, and exceeds them on PR-AUC on Hacker News and symmetric Track B. In live defense, Unshill cuts RAG hijacking by 91.1% on Reddit and 56.4% on 100%-hydrated `Ask HN` threads.

<p align="center">
  <img src="paper/figures/fig1_teaser_backfire.png" alt="Figure 1: Link-less astroturfing, the filtering backfire effect, and Unshill upstream provenance defense" width="100%" />
</p>

*Figure 1 — Overview of link-less astroturfing, the URL+Buzzword filtering backfire effect (78.5% to 82.7% Shill Recommendation Rate across three of four frontier LLM families), and Unshill upstream provenance quarantine (-91.1% relative SRR).*

### Key Empirical Highlights (v4.2 Zero-Leakage, Nested CV & 100%-Hydrated End-to-End Defense)

| Evaluation Axis | Surface / Neural / LLM Baselines | Unshill (Zero-GPU / Zero-LLM) | Takeaway |
| :--- | :--- | :--- | :--- |
| **Reddit Track A-Strict** (4-family Criteria-Grounded, *n* = 262, `z_mod = 0`) | TF-IDF 29.9% · MLP 19.4% · BGE 45.1% · Comment-LLM 49.1% (2,995 ms) | **GBDT 58.8% F1 · 0.639 PR-AUC · 1.5% org FPR** (5.96 ms E2E); **+BGE 63.7% F1 · 0.870 ROC** | Beats TF-IDF (*p* = 0.0016), MLP (*p* = 0.0001), BGE (+0.202 PR, *p* = 0.0104), and Comment-LLM (+0.286 PR, *p* = 0.0008, 502x faster); nested-CV BGE fusion leads F1 on both Broad (78.1%) and Strict (63.7%) |
| **True LOFO Timeline-LLM** (all *n* = 278 valid Track A accounts) | Full-Timeline GPT-5.4m: 53.6% F1 · 0.580 PR · 24.6% FPR (3,085 ms) | **52.9% F1 · 0.577 PR · 0.826 ROC · 7.7% FPR** (5.93 ms E2E) | Matches Full-Timeline frontier LLM in F1/PR (*p* = 0.92 / 0.97) with **3.2x lower FPR**, higher ROC, and **520x lower E2E latency** at $0 API |
| **Reddit Track B Archive** (symmetric title-only zero-LLM, *n* = 470) | Majority Dummy 75.3% · TF-IDF 60.9% · MLP 63.8% · Timeline-LLM 54.4% (*n* = 200) | **77.1% F1 · 0.762 PR · 0.689 ROC** (0.50 ms E2E); LogReg **60.7% Macro-F1** | Only model beating the 75.3% majority dummy on F1; beats TF-IDF (+16.2 F1, *p* = 0.0001) and Timeline-LLM on *n* = 200 (+14.8 F1, *p* = 0.0002; +0.121 PR, *p* = 0.014) |
| **Leak-Free Hacker News** (zero-LLM Show HN, *n* = 513; standalone CV Founders *n* = 333) | URL-Only 25.6% · TF-IDF 68.2% (Stories+Comments 69.5%) · Comment-LLM 73.0% · Timeline-LLM 71.3% (2,856 ms) | **Zero-Shot 0.804 PR / 0.841 Fnd. PR (1.7% org FPR) · GBDT 72.7% F1 / 0.869 ROC (3.3% org FPR)** (26.9 ms E2E) | Zero `Show HN` tag shortcut & standardized unweighted GBDT; beats Timeline-LLM PR-AUC on Full (*p* = 0.0104 / 0.0126) & Founders-Only (*p* = 0.0044) at half the FPR and 106x lower latency |
| **Live 4-Family RAG Defense** (1,272 calls: 912 Reddit + 360 Ask HN) | URL+Buzzword backfires on 3/4 labs on Reddit (**78.5% -> 82.7%**) and Ask HN (**55.5% -> 67.3%**) | **7.0% Reddit SRR (-91.1%) · 24.2% Real Ask HN SRR (-56.4% vs Raw / -64.0% vs URL+Buzz)** | 100% hydrated Ask HN timelines (246/246 commenters, 297/300 scorable replies) excise 20/30 real founders while retaining 90.7% (272/300) organic replies and lifting grounding to 63.3% |

## Upstream Provenance Architecture & Detection Frontier

<p align="center">
  <img src="paper/figures/fig3_architecture.png" alt="Figure 3: Unshill three-stage zero-LLM upstream provenance architecture" width="100%" />
</p>

*Figure 3 — Three-stage upstream provenance pipeline: link-less entity and syntactic self-claim binding (Stage 1), 11 zero-LLM graph and temporal invariants with hard-negative fan protection (Stage 2), and rooted reply-tree pruning plus structured churn/WTP/dissent extraction for any downstream LLM (Stage 3).*

<p align="center">
  <img src="paper/figures/fig4_pareto_srr.png" alt="Figure 5: Six-paradigm detection Pareto frontier, adaptive camouflage stress, and live RAG hijacking" width="100%" />
</p>

*Figure 5 — (a) Six-paradigm stealth detection Pareto frontier with 95% bootstrap CIs; (b) real-data adaptive adversary stress across all 47 stealth accounts; (c) live shill hijacking and URL+Buzzword backfire across 50 verbatim Reddit buyer threads.*

<p align="center">
  <img src="paper/figures/fig5_cross_platform_hn.png" alt="Figure 6: Zero-LLM Hacker News cross-platform provenance transfer and live Ask HN filtering backfire replication" width="100%" />
</p>

*Figure 6 — Leak-free cross-platform generalization on Hacker News: (a) on 513 objective zero-LLM accounts (including 96 non-pushing `Show HN` founders and zero subreddit-tag shortcut), zero-shot Reddit transfer leads PR-AUC at 0.804 (0.841 Founders-Only, 1.7% organic FPR) and standardized unweighted GBDT reaches 72.7% F1 / 0.869 ROC (3.3% organic FPR) in 26.9 ms end-to-end; (b) URL+Buzzword filtering backfires identically on 30 real `Ask HN` threads (55.5% to 67.3% SRR), while 100%-hydrated live out-of-fold Unshill cuts SRR 56.4% relative to 24.2% (-64.0% vs. URL+Buzzword) while retaining 90.7% of organic replies.*

<details>
<summary><strong>Additional Paper Figures: 2024–2026 Homogeneous Archival Crossover (Fig. 2) &amp; 4-Family Audit / Error Anatomy (Fig. 4)</strong></summary>

<p align="center">
  <img src="paper/figures/fig3_wild_empirical.png" alt="Figure 2: In-the-wild 2024-2026 homogeneous archival crossover and EntityLift separation" width="100%" />
</p>

*Figure 2 — (a) Link-less brand mentions outnumber outbound URLs 7.0x in `r/sales`, 4.8x in `r/ecommerce`, and 1.6x in `r/SaaS`; (b) homogeneous 2024–2026 archival crossover (URLs -47.5%, link-less brands +31.9%); (c) community base-rate normalization regimes (Eq. 1) protecting high-prior platform merchants while isolating low-prior niche advocacy.*

<p align="center">
  <img src="paper/figures/fig4_criteria_audit_errors.png" alt="Figure 4: Four-family Criteria-Grounded kappa matrix, 3-class taxonomy separation, and Track A-Strict error anatomy" width="100%" />
</p>

*Figure 4 — (a) Dual-triangle 4x4 pairwise Cohen's kappa across four verifier families (`C1` upper 0.74–0.90; `C3` lower isolating OpenAI disclosure leniency vs. Anthropic/DeepSeek/Qwen consensus); (b) deterministic 3-class taxonomy separation; (c) unified 22 FN / 13 FP error anatomy on Track A-Strict (11/13 disclosed/borderline; only 2/134 = 1.5% pure-organic false alarms).*

</details>

## Live Interactive Workbench & Remote MCP

<p align="center">
  <a href="https://unshill-web.pages.dev">
    <img src="assets/dashboard.png" alt="Unshill Cloud live workbench featuring interactive Provenance X-Ray Sieve, real-time Reddit URL auditing, and Remote MCP" width="100%" />
  </a>
</p>

Try the hosted edge demo at **[unshill-web.pages.dev](https://unshill-web.pages.dev)** (free, no login required; rate-limited with 24-hour caching) or connect any Streamable HTTP MCP client (`Cursor`, `Claude Code`, `Claude Desktop`, `Codex`) directly to `https://unshill-api.shanechang.workers.dev/mcp` (exposing `unshill_audit_reddit_url`, `unshill_audit_thread`, `unshill_discover_opportunities`, and `unshill_competitor_churn`).

- **Live Reddit URL & Dual-Track Ingestion**: Audit public Reddit thread URLs in real time (with cross-subreddit author history enrichment) or run self-hosted cohorts via pluggable **Reddit API** adapters and offline `.zst` / `.jsonl` archives backed by **PostgreSQL 17** or **SQLite WAL**.
- **Link-less Brand & Churn Graph**: Captures plain-text B2B SaaS mentions, polysemy-guarded names, indie launch claims (`"I built X"`), and directed competitor migrations (`Brand A -> Brand B` or `Custom / In-House`) when zero clickable URLs appear.
- **Zero-LLM Account-Graph Provenance**: Combines syntactic self-claim binding, **Subreddit Base-Rate Entity Lift**, `O(|E| log |V|)` log-lift bipartite peeling, cross-thread 5-gram shingling, broadcast bursts, and temporal **Jensen–Shannon divergence** regime-shift detection into an inspectable log-odds gate (`0–100`) with hard-negative guards for genuine multi-community fans.
- **Local Diagnostics & Calibration (`unshill serve`)**: Self-hosted FastAPI workbench featuring `POST /api/diagnose`, static HTML exports (`unshill report --format html`), and a keyboard-driven 3-class calibration UI at `/annotate` with live inter-annotator agreement reporting.

## Quick Start

Requires **Python 3.13+** and [`uv`](https://docs.astral.sh/uv/). Works out-of-the-box with **SQLite WAL**, or point `UNSHILL_DATABASE_URL` to **PostgreSQL 17+**.

```bash
# 1. Install dependencies and verify test suite
uv sync --extra dev
uv run ruff check . && uv run pytest -v

# 2. Optional: use PostgreSQL 17 (omit to default to SQLite WAL at data/unshill.db)
export UNSHILL_DATABASE_URL="postgresql://unshill:unshill@localhost:5432/unshill"

# 3. Run cohort ingestion + export anonymized JSON / Markdown / interactive HTML
export REDDIT_API_TOKEN="<your-reddit-api-token>"
uv run python scripts/run_cohort_audit.py --config configs/commercial_cohort.yaml

# 4. Launch the interactive workbench & live thread diagnostic UI
uv run unshill serve --port 8765

# 5. Reproduce UnshillBench baselines, ablations, and LaTeX paper tables
uv run unshill bench run --out-dir outputs/bench
```

Offline `.jsonl` / `.zst` monthly archives are supported via `uv sync --extra archive` and `unshill ingest --provider archive ...` for reproducible longitudinal audits.

## Repository Layout

```text
unshill/
├── assets/         # Vector logo mark, banner, and workbench methodology preview
├── benchmarks/     # Versioned, de-identified UnshillBench & SignalBench JSONL suites
├── configs/        # Declarative YAML cohort scan configs
├── docs/           # Research proposal, architecture, experiments, and UI design spec
├── paper/          # v4.2 Preprint PDF, modular ACL/EMNLP/WWW LaTeX source, layered SVG/PDF figures & tables
├── scripts/        # Cohort ingestion, benchmark runners, SVG figure generator & editable paper exporter
├── src/unshill/    # providers/, storage/, analysis/, bench/, reporting/, api.py, web/, cli.py
└── tests/          # Provenance, benchmark, API, PostgreSQL, LaTeX integrity, and English-only tests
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

## Ethics & Documentation

Passive observation and defensive context purification only — Unshill never automates posting, voting, or outbound marketing, and applies deterministic salted hashing to ordinary usernames and small vendor domains in public exports.

- [Live Interactive Demo & Remote MCP (`unshill-web.pages.dev`)](https://unshill-web.pages.dev)
- [Preprint PDF (v4.2)](paper/Unshill_Preprint_v4.2.pdf)
- [LaTeX Manuscript (`paper/main.tex`)](paper/main.tex)
- [Research Proposal & Paper Blueprint](docs/RESEARCH_PROPOSAL.md)
- [Experimental Protocol & Results](docs/EXPERIMENTS.md)
- [System Architecture & Data Pipeline](docs/ARCHITECTURE.md)
- [Workbench Design Specification](docs/DESIGN.md)
- [MIT License](LICENSE)
