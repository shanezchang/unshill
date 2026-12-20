<p align="center">
  <img src="assets/banner.png" alt="Unshill — Auditing and defending LLM market intelligence against undisclosed Reddit astroturfing" width="100%" />
</p>

<p align="center">
  <a href="https://github.com/shanezchang/unshill/actions/workflows/ci.yml"><img src="https://github.com/shanezchang/unshill/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <img src="https://img.shields.io/badge/python-3.11%2B-111315?style=flat" alt="Python 3.11+" />
  <img src="https://img.shields.io/badge/storage-PostgreSQL%2017%20%7C%20SQLite-111315?style=flat" alt="PostgreSQL 17 or SQLite" />
  <img src="https://img.shields.io/badge/managed%20by-uv-111315?style=flat" alt="uv" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-E14B32?style=flat" alt="MIT License" /></a>
</p>

---

**Unshill** is a zero-GPU, zero-LLM provenance auditing engine and interactive workbench for **detecting undisclosed Reddit astroturfing and extracting verified competitor churn and willingness-to-pay (WTP) signals** before they contaminate LLM search or market-research agents.

Because AutoModerator strips outbound links across commercial subreddits, modern promotional accounts omit URLs and drop plain-text brand names in casual LLM-written prose. Unshill moves detection upstream to **account-graph provenance**, **link-less commercial entity tracking**, and **nested comment-tree structure**.

## Workbench & Live Diagnostic

<p align="center">
  <img src="assets/dashboard.png" alt="Unshill interactive workbench backed by PostgreSQL 17 showing URL vs link-less brand surface, purification funnel, and live diagnostics" width="100%" />
</p>

- **Interactive Dashboard (`unshill serve`)**: FastAPI workbench backed by **PostgreSQL 17** (or zero-setup **SQLite WAL**) visualizing subreddit stealth rates, URL vs. link-less brand density, competitor switching flows, and anonymized provenance profiles.
- **Live Thread & Snippet Diagnostic (`POST /api/diagnose`)**: Paste any multi-turn Reddit discussion or supply a live Reddit thread URL to score trust risk, surface link-less brand pitches, and cross-check commenters against local cohort history.
- **Static Snapshot Export (`unshill report --format html`)**: Compiles a zero-dependency, offline interactive HTML workbench with self-hosted fonts and salted anonymization.

## Field Audit Snapshot (8 Commercial Subreddits)

Indexed live across `r/SaaS`, `r/ecommerce`, `r/sales`, `r/SideProject`, `r/Entrepreneur`, `r/startups`, `r/marketing`, and `r/microsaas` into local PostgreSQL 17 (`configs/commercial_cohort.yaml`):

| Metric | Observed Value | Takeaway |
|---|---:|---|
| Indexed corpus | `603` posts · `4,079` comments · `2,920` authors | Zero off-topic pollution via cohort-scoped ingestion |
| URL-bearing comments | `2.34%` | Naive URL-only filters miss >97% of comment activity |
| Link-less commercial brand comments | `6.10%` (**2.6x** URL rate) | `r/sales`: `17` brand items vs `0` URLs; `r/ecommerce`: `111` vs `10` |
| Flagged multi-item authors (`>= 2` items) | `6 / 519` (`1.2%`) | Captures undisclosed founder self-promo & 5/5 link-less single-brand pushers |
| Comment-tree buyer signals | `98` (`14` churn · `77` WTP · `7` dissent) | Separates high-trust buyer migrations (`Shopify -> Custom / In-House`) from noise |

## Quick Start

Requires **Python 3.11+** and [`uv`](https://docs.astral.sh/uv/). Works out-of-the-box with **SQLite WAL**, or point `UNSHILL_DATABASE_URL` to **PostgreSQL 17+**.

```bash
# 1. Install dependencies and verify test suite
uv sync --extra dev
uv run ruff check . && uv run pytest -v

# 2. Optional: use PostgreSQL 17 (omit to default to SQLite WAL at data/unshill.db)
export UNSHILL_DATABASE_URL="postgresql://unshill:unshill@localhost:5432/unshill"

# 3. Run multi-subreddit cohort scan + export JSON / Markdown / interactive HTML
export ENSEMBLEDATA_API_TOKEN="<your-token>"
uv run python scripts/run_cohort_audit.py --config configs/commercial_cohort.yaml

# 4. Launch the interactive workbench & live thread diagnostic UI
uv run unshill serve --port 8765
```

Offline `.jsonl` / `.zst` monthly archives (`ArcticShiftArchiveProvider`) are supported via `uv sync --extra archive` and `unshill ingest --provider archive ...` for longitudinal academic reproducibility.

## Repository Layout

```text
unshill/
├── assets/         # Vector logo mark, banner, and workbench screenshot
├── configs/        # Declarative YAML cohort scan configs
├── docs/           # Research proposal, architecture, and UI design spec
├── scripts/        # End-to-end cohort ingestion & report runner
├── src/unshill/    # providers/, storage/ (PG17 + SQLite), analysis/, reporting/, api.py, web/, cli.py
└── tests/          # Provenance, hard-negative, API, PostgreSQL, and English-only hygiene tests
```

## Ethics & Documentation

Passive observation and defense only — Unshill never automates posting, voting, or solicitation, and applies salted one-way hashing to usernames and small vendor domains in public exports.

- [Research Proposal & Paper Blueprint](docs/RESEARCH_PROPOSAL.md)
- [System Architecture & Data Pipeline](docs/ARCHITECTURE.md)
- [Workbench Design Specification](docs/DESIGN.md)
- [MIT License](LICENSE)
