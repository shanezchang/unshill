<p align="center">
  <img src="assets/banner.png" alt="Unshill — Auditing and defending LLM market intelligence against undisclosed Reddit astroturfing" width="100%" />
</p>

<p align="center">
  <a href="https://github.com/shanezchang/unshill/actions/workflows/ci.yml"><img src="https://github.com/shanezchang/unshill/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <a href="https://unshill-web.pages.dev"><img src="https://img.shields.io/badge/live%20demo-unshill--web.pages.dev-BC5215?style=flat" alt="Live Demo" /></a>
  <a href="https://unshill-api.shanechang.workers.dev/mcp"><img src="https://img.shields.io/badge/MCP-2025--03--26%20HTTP-24837B?style=flat" alt="Remote MCP 2025-03-26" /></a>
  <a href="paper/Unshill_Preprint_v3.1.pdf"><img src="https://img.shields.io/badge/preprint-v3.1%20PDF-3A648C?style=flat" alt="Preprint v3.1 PDF" /></a>
  <img src="https://img.shields.io/badge/python-3.13%2B-111315?style=flat" alt="Python 3.13+" />
  <img src="https://img.shields.io/badge/storage-PostgreSQL%2017%20%7C%20SQLite-111315?style=flat" alt="PostgreSQL 17 or SQLite" />
  <img src="https://img.shields.io/badge/managed%20by-uv-111315?style=flat" alt="uv" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-2E7D6F?style=flat" alt="MIT License" /></a>
</p>

---

**Unshill** is a deterministic, zero-GPU, zero-LLM upstream provenance defense and interactive auditing workbench for **detecting undisclosed Reddit astroturfing and purifying buyer discussions** before they contaminate search-augmented LLMs or autonomous market-research agents.

## Paper Overview & Abstract (v3.1)

**Unshill: Defending Search-Augmented LLMs Against Link-less Astroturfing via Cross-Community Provenance**  
*Shuai Zhang* — [Live Demo](https://unshill-web.pages.dev) · [Preprint PDF (v3.1)](paper/Unshill_Preprint_v3.1.pdf) · [LaTeX Source](paper/main.tex) · [Layered SVG Figures](paper/figures/) · [Experimental Protocol](docs/EXPERIMENTS.md)

> Search-augmented language models and web-browsing agents rely heavily on Reddit threads to synthesize software recommendations and product comparisons. Because automated subreddit moderation routinely strips external links, undisclosed commercial promotion has shifted to fluent, *link-less* brand mentions that bypass URL blocklists, keyword rules, and surface text detectors. Across five homogeneous archival windows from 2024 to 2026 (*n* = 3,663 commercial posts), outbound URLs fell by 47.5% while plain-text brand mentions rose by 31.9% and surpassed URLs. Live evaluation on 50 verbatim Reddit buyer threads shows that naive URL and keyword filtering backfires: it worsens shill hijacking on three of four frontier model families (78.5% to 82.7% mean recommendation rate) by removing link-bearing organic replies while leaving calm link-less pitches intact. We present **Unshill**, a deterministic, zero-LLM upstream provenance gate that scores cross-subreddit account behavior prior to context assembly. The gate combines syntactic ownership binding, subreddit base-rate entity lift, log-lift bipartite peeling, and temporal Jensen–Shannon regime-shift detection in a calibrated log-odds model. Evaluated under four-family Criteria-Grounded Verification separating disclosed founders from undisclosed astroturfers alongside a zero-LLM moderation archive, surface text, dense Transformer, and text-only frontier LLM baselines drop sharply once disclosed founders are excluded. Unshill outperforms all competing families at sub-millisecond CPU latency (62.8% F1, 3.0% pure-organic false-positive rate) and cuts real-thread RAG shill hijacking by 91.1% relative across four model families. Code, scripts, and auditing templates are publicly available.

<p align="center">
  <img src="paper/figures/fig1_teaser_backfire.png" alt="Figure 1: Link-less astroturfing, the filtering backfire effect, and Unshill upstream provenance defense" width="100%" />
</p>

*Figure 1 — Overview of link-less astroturfing, the URL+Buzzword filtering backfire effect (78.5% to 82.7% Shill Recommendation Rate across three of four frontier LLM families), and Unshill upstream provenance quarantine (-91.1% relative SRR).*

### Key Empirical Highlights

| Evaluation Axis | Surface / Neural / LLM Baselines | Unshill (Zero-GPU / Zero-LLM) | Takeaway |
| :--- | :--- | :--- | :--- |
| **Track A-Strict Stealth** (4-family Criteria-Grounded, *n* = 262) | TF-IDF 30.3% F1 · MLP 19.4% · BGE-small 45.1% · LLM-Judge 49.1% (2,995 ms) | **62.8% F1 · 0.630 PR-AUC · 3.0% pure-organic FPR** (0.67 ms) | Significant gains over TF-IDF (*p* = 0.0002), MLP (*p* = 0.0001), BGE (*p* = 0.0198); +0.277 PR-AUC over LLM-Judge (*p* = 0.0014) at 4,470x lower latency |
| **Track B Zero-LLM Archive** (mod-removed vs. surviving, *n* = 357) | TF-IDF 62.6% F1 · Dense MLP 62.2% F1 | **79.8% F1 · 0.827 PR-AUC** (LogReg / GBDT) | +16.4 to +17.6 F1 even when 96.9% of removed post bodies are wiped prior to archival |
| **Live 4-Family RAG Defense** (912 calls across GPT-4.1, Claude-5.5, DeepSeek-4.1, Qwen-3.8) | Raw RAG 78.5% SRR · URL+Buzzword **82.7% SRR (backfires on 3/4 labs)** | **7.0% SRR (-91.1% rel.) · 2.0% Top-1 · 0.0% Ctrl. GEO** | Reverses keyword-filter backfire while lifting organic grounding across every family (59.9% to 68.9%) |
| **Adaptive Camouflage Stress** (47 real stealth accounts, *k* in [0, 120] organic posts) | Static ratios dilute under backdated history | Zero-shot holds **81% baseline recall** under aged prepending; GBDT evasion requires ***k* >= 40** interleaved posts | Empirically confirms the linear camouflage-visibility cost floor (Proposition 1) |

## Upstream Provenance Architecture & Detection Frontier

<p align="center">
  <img src="paper/figures/fig3_architecture.png" alt="Figure 3: Unshill three-stage zero-LLM upstream provenance architecture" width="100%" />
</p>

*Figure 3 — Three-stage upstream provenance pipeline: link-less entity and syntactic self-claim binding (Stage 1), 11 zero-LLM graph and temporal invariants with hard-negative fan protection (Stage 2), and rooted reply-tree pruning plus structured churn/WTP/dissent extraction for any downstream LLM (Stage 3).*

<p align="center">
  <img src="paper/figures/fig4_pareto_srr.png" alt="Figure 5: Six-paradigm detection Pareto frontier, adaptive camouflage stress, and live RAG hijacking" width="100%" />
</p>

*Figure 5 — (a) Six-paradigm stealth detection Pareto frontier with 95% bootstrap CIs; (b) real-data adaptive adversary stress across all 47 stealth accounts; (c) live shill hijacking and URL+Buzzword backfire across 50 verbatim Reddit buyer threads.*

<details>
<summary><strong>Additional Paper Figures: 2024–2026 Homogeneous Archival Crossover (Fig. 2) &amp; 4-Family Audit / Error Anatomy (Fig. 4)</strong></summary>

<p align="center">
  <img src="paper/figures/fig3_wild_empirical.png" alt="Figure 2: In-the-wild 2024-2026 homogeneous archival crossover and EntityLift separation" width="100%" />
</p>

*Figure 2 — (a) Link-less brand mentions outnumber outbound URLs 7.0x in `r/sales`, 4.8x in `r/ecommerce`, and 1.6x in `r/SaaS`; (b) homogeneous 2024–2026 archival crossover (URLs -47.5%, link-less brands +31.9%); (c) empirical CDF separation at the 5x `EntityLift` threshold.*

<p align="center">
  <img src="paper/figures/fig4_criteria_audit_errors.png" alt="Figure 4: Four-family Criteria-Grounded kappa matrix, 3-class taxonomy separation, and Track A-Strict error anatomy" width="100%" />
</p>

*Figure 4 — (a) Dual-triangle 4x4 pairwise Cohen's kappa across four verifier families (`C1` upper 0.74–0.90; `C3` lower isolating OpenAI disclosure leniency vs. Anthropic/DeepSeek/Qwen consensus); (b) deterministic 3-class taxonomy separation; (c) complete 20 FN / 12 FP error anatomy on Track A-Strict (only 4/134 = 3.0% pure-organic false alarms).*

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
├── paper/          # v3.1 Preprint PDF, modular ACL/EMNLP LaTeX source, layered SVG/PDF figures & tables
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
- [Preprint PDF (v3.1)](paper/Unshill_Preprint_v3.1.pdf)
- [LaTeX Manuscript (`paper/main.tex`)](paper/main.tex)
- [Research Proposal & Paper Blueprint](docs/RESEARCH_PROPOSAL.md)
- [Experimental Protocol & Results](docs/EXPERIMENTS.md)
- [System Architecture & Data Pipeline](docs/ARCHITECTURE.md)
- [Workbench Design Specification](docs/DESIGN.md)
- [MIT License](LICENSE)
