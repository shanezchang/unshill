<p align="center">
  <img src="assets/banner.png" alt="Unshill — Auditing and defending LLM market intelligence against undisclosed Reddit astroturfing" width="100%" />
</p>

<p align="center">
  <a href="https://github.com/shanezchang/unshill/actions/workflows/ci.yml"><img src="https://github.com/shanezchang/unshill/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <img src="https://img.shields.io/badge/python-3.11%2B-111315?style=flat" alt="Python 3.11+" />
  <img src="https://img.shields.io/badge/managed%20by-uv-111315?style=flat" alt="uv" />
  <img src="https://img.shields.io/badge/compute-zero--GPU-E14B32?style=flat" alt="Zero-GPU" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-111315?style=flat" alt="MIT License" /></a>
</p>

---

**Unshill** is an open-source research framework and market-intelligence auditing engine for **detecting undisclosed Reddit astroturfing and extracting evidence-grounded competitor churn and willingness-to-pay (WTP) signals** before they contaminate LLM search or research agents.

Search-augmented LLMs (ChatGPT Search, Perplexity, Google AI Overviews) and market-research agents rely heavily on Reddit to judge product quality and market gaps. Modern promotional accounts use LLMs to mimic casual community slang, rendering text-only and perplexity-based detectors ineffective. Unshill shifts the defense upstream to **non-text account-graph provenance** and **nested comment-tree structure**.

---

## Architecture

```mermaid
flowchart LR
    A["Pluggable Providers\n(EnsembleData Live / Arctic Shift .zst)"] --> B["SQLite WAL Store\n(Posts, Nested Trees, Run Logs)"]
    B --> C["Zero-LLM Provenance Engine\n(Self-Claim, Domain HHI, Clusters)"]
    B --> D["Comment-Tree Signal Miner\n(Peer Dissent, Churn, Paid WTP)"]
    C --> E["Anonymized Cohort Audit\n(JSON / Markdown / UnshillBench)"]
    D --> E
```

### Core Engineering Principles

- **Non-text-first provenance (Zero LLM cost).** Computes transparent, inspectable behavioral features across subreddits: founder self-claim cross-matching (*"I built X"* in a launch post vs. undisclosed *"try X"* in an advice thread), non-generic outbound domain Herfindahl concentration (HHI), cross-thread template duplication, coordinated multi-account domain clusters, and hard-negative guards protecting genuine multi-community enthusiasts.
- **Dual-track pluggable data layer.** Never hard-coupled to a single fragile scraper:
  - **Live Cohort Radar (`EnsembleDataProvider`)**: Real-time subreddit listings, keyword search, and complete nested comment trees with retry/backoff and strict token redaction.
  - **Reproducible Offline Research (`ArcticShiftArchiveProvider`)**: Streaming `.jsonl` / `.zst` reader for monthly community archives, recovering mod-removed spam and Reddit-wide author histories.
- **Privacy-preserving by construction.** Raw scraped databases (`data/`, `outputs/`) are strictly gitignored. Public research exports replace ordinary usernames with deterministic salted hashes (`u_<hash>`) and anonymize small commercial domains (`vendor_<hash>`).

---

## Repository Structure

```text
unshill/
├── .github/workflows/       # GitHub Actions CI (uv + ruff + pytest)
├── assets/                  # Vector brand mark (logo.svg) and hero banner (banner.png)
├── configs/                 # Declarative YAML cohort scan configurations
├── docs/                    # Research proposal, threat model, and system architecture
├── scripts/                 # Reusable end-to-end cohort ingestion & audit runners
├── src/unshill/
│   ├── config.py            # Typed Pydantic YAML configuration loader
│   ├── models.py            # Canonical thread, comment-tree, provenance, and audit models
│   ├── storage/             # SQLite WAL repository + salted anonymization helpers
│   ├── providers/           # Pluggable live (EnsembleData) and offline (Arctic Shift) adapters
│   ├── analysis/            # Account-graph provenance, cluster detection, and tree signal mining
│   ├── reporting/           # Anonymized Markdown audit report generator
│   └── cli.py               # Modular CLI (`doctor`, `ingest`, `scan`, `audit`, `report`)
└── tests/                   # Provenance, hard-negative, pipeline, and repository hygiene tests
```

---

## Quick Start

Requires **Python 3.11+** and [`uv`](https://docs.astral.sh/uv/).

```bash
# 1. Install package and development tools
uv sync --extra dev

# 2. Verify tests and lint checks
uv run ruff check .
uv run pytest -v

# 3. Inspect configured data providers
uv run unshill doctor
```

### Live Multi-Subreddit Cohort Scan

Set `ENSEMBLEDATA_API_TOKEN` in your environment (never commit tokens to disk), then run a declarative cohort scan:

```bash
# Ingest 8 commercial subreddits + high-intent search queries into SQLite WAL
uv run unshill scan --config configs/commercial_cohort.yaml

# Run zero-LLM provenance, cluster, and comment-tree signal audit
uv run unshill audit --db data/cohort_8subs.db --json-out outputs/audit.json

# Export a privacy-preserving anonymized Markdown audit report
uv run unshill report --db data/cohort_8subs.db --out outputs/audit.md --anonymize
```

Or execute the full reproducible pipeline via the bundled script:

```bash
uv run python scripts/run_cohort_audit.py --config configs/commercial_cohort.yaml
```

### Offline Archive Mode (Academic Reproducibility)

```bash
uv sync --extra archive
uv run unshill ingest \
  --provider archive \
  --subreddit SaaS \
  --archive-posts /path/to/RS_2026-11.zst \
  --archive-comments /path/to/RC_2026-11.zst
```

---

## Ethics & Non-Goals

- **Passive observation and defense only.** Unshill never automates posting, commenting, voting, or outbound solicitation.
- **Inspectable metrics, never defamatory verdicts.** The provenance engine reports objective behavioral risk indicators rather than accusing named companies of misconduct.
- **Ethical research publication.** All `UnshillBench` datasets and public audit reports apply salted one-way username hashing and vendor anonymization.

---

## Documentation

- [Research Proposal & Paper Blueprint](docs/RESEARCH_PROPOSAL.md)
- [System Architecture & Data Pipeline](docs/ARCHITECTURE.md)

## License

[MIT](LICENSE)
