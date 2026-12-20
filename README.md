<p align="center">
  <img src="assets/banner.png" alt="Unshill — Auditing and defending LLM market intelligence against undisclosed Reddit astroturfing" width="100%" />
</p>

<p align="center">
  <a href="https://github.com/shanezchang/unshill/actions/workflows/ci.yml"><img src="https://github.com/shanezchang/unshill/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <img src="https://img.shields.io/badge/python-3.13%2B-111315?style=flat" alt="Python 3.13+" />
  <img src="https://img.shields.io/badge/storage-PostgreSQL%2017%20%7C%20SQLite-111315?style=flat" alt="PostgreSQL 17 or SQLite" />
  <img src="https://img.shields.io/badge/managed%20by-uv-111315?style=flat" alt="uv" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-E14B32?style=flat" alt="MIT License" /></a>
</p>

---

**Unshill** is a zero-GPU, zero-LLM provenance auditing engine and interactive workbench for **detecting undisclosed Reddit astroturfing and extracting verified competitor churn and willingness-to-pay (WTP) signals** before they contaminate search-augmented LLMs or market-research agents.

Because subreddit moderators strip outbound links across commercial communities, modern promotional accounts omit URLs and drop plain-text brand names in fluent LLM-written prose. Unshill shifts defense upstream to **cross-subreddit account graphs**, **link-less commercial entity tracking**, and **nested comment-tree structure**.

## System Methodology & Workbench

<p align="center">
  <img src="assets/dashboard.png" alt="Unshill Reddit Defense Workbench showing the four-stage anti-astroturfing methodology, structural threat contrast, and illustrative thread diagnostics" width="100%" />
</p>

- **Dual-Track Reddit Ingestion**: Pluggable live **Reddit API** adapter (multi-sort listings, cohort-scoped keyword search, concurrent nested comment trees) paired with offline `.zst` / `.jsonl` monthly archive streaming into **PostgreSQL 17** or zero-setup **SQLite WAL**.
- **Link-less Brand & Churn Graph**: Captures plain-text commercial SaaS mentions, indie launch claims (`"I built X"`), and directed competitor migrations (`Brand A -> Brand B` or `Custom / In-House`) even when zero clickable URLs appear.
- **Zero-LLM Account-Graph Provenance**: Combines cross-thread undisclosed self-claim matching, **Subreddit Base-Rate Entity Lift**, `O(|E| log |V|)` log-lift bipartite graph peeling, cross-thread template shingling, broadcast-burst invariants, and temporal **Jensen–Shannon divergence** regime-shift detection into a smooth log-odds risk model (`0–100`) with hard-negative guards protecting genuine multi-community fans.
- **Interactive Workbench, Live Diagnostics & Blinded Calibration (`unshill serve`)**: FastAPI UI backed by PostgreSQL 17 / SQLite WAL with `POST /api/diagnose` to audit any pasted Reddit discussion or live thread URL, offline HTML exports (`unshill report --format html`), and a keyboard-driven blinded human calibration workbench at `/annotate` (`1`/`2`/`3` shortcuts + live three-way Cohen's kappa reporting).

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

Offline `.jsonl` / `.zst` monthly archives are supported via `uv sync --extra archive` and `unshill ingest --provider archive ...` for reproducible longitudinal experiments.

## Repository Layout

```text
unshill/
├── assets/         # Vector logo mark, banner, and workbench methodology view
├── benchmarks/     # Versioned, de-identified UnshillBench JSONL evaluation suites
├── configs/        # Declarative YAML cohort scan configs
├── docs/           # Research proposal, architecture, experiments, and UI design spec
├── paper/          # Complete Overleaf/ACL/KDD LaTeX manuscript, TikZ & empirical figures, tables
├── scripts/        # Cohort ingestion and reproducible benchmark runners
├── src/unshill/    # providers/, storage/, analysis/, bench/, reporting/, api.py, web/, cli.py
└── tests/          # Provenance, benchmark, API, PostgreSQL, and English-only hygiene tests
```

## Ethics & Documentation

Passive observation and defense only — Unshill never automates posting, voting, or solicitation, and applies salted one-way hashing to usernames and small vendor domains in public exports.

- [Research Proposal & Paper Blueprint](docs/RESEARCH_PROPOSAL.md)
- [UnshillBench Experimental Protocol & Results](docs/EXPERIMENTS.md)
- [LaTeX Manuscript Draft (`paper/main.tex`)](paper/main.tex)
- [System Architecture & Data Pipeline](docs/ARCHITECTURE.md)
- [Workbench Design Specification](docs/DESIGN.md)
- [MIT License](LICENSE)
