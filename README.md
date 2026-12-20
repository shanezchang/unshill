# Unshill

**Auditing and defending LLM market intelligence against undisclosed Reddit astroturfing.**

AI search engines (ChatGPT, Perplexity, AI Overviews) and market-research agents increasingly rely on community forums like Reddit to answer product-selection and opportunity-discovery queries. In parallel, undisclosed self-promotion and coordinated astroturfing have flooded commercial subreddits—using LLMs to mimic casual community tone and bypass text-only detectors.

**Unshill** takes a non-text-first approach: before an LLM synthesizes market opportunities or product recommendations, Unshill audits **account-graph provenance** (cross-subreddit history, domain concentration, founder self-claim cross-matching, temporal burst clusters) and **nested comment-tree structure** (peer dissent, verified competitor churn paths, and willingness-to-pay signals).

---

## Why Unshill?

- **Text-only detectors fail in the wild.** Modern LLMs can mimic lowercase community slang in one prompt. They cannot forge a multi-year organic cross-subreddit behavioral graph that isn't concentrated on promoting a single commercial domain.
- **Pluggable data layer (never tied to one fragile scraper).**
  - **Live Radar Mode**: `EnsembleData` real-time Reddit adapter (posts, keyword search, complete nested comment trees) or BYO official Reddit OAuth.
  - **Reproducible Research Mode**: Streaming `Arctic Shift` monthly `.zst` / JSONL archive adapter for complete offline author graphs and mod-removed post baselines.
- **Evidence-grounded outputs.** Every authenticity flag and market signal is backed by inspectable behavioral metrics or source comment quotes—never opaque black-box verdicts.
- **Dual-track artifact.** Built both as a practical open-source tool (CLI + upcoming MCP server & single-file war-room HTML) and as the research codebase behind **UnshillBench**.

---

## Repository Layout

```text
unshill/
├── docs/
│   ├── RESEARCH_PROPOSAL.md   # Research questions (RQ1-RQ4), threat model, paper blueprint
│   └── ARCHITECTURE.md        # Pluggable providers, SQLite WAL schema, scoring signals
├── configs/
│   └── saas_radar.example.yaml
├── src/unshill/
│   ├── models.py              # Canonical thread, comment-tree, provenance, and signal schemas
│   ├── store.py               # Local SQLite WAL persistence + salted author-hash anonymization
│   ├── providers/             # Pluggable backends (EnsembleData live, Arctic Shift offline)
│   ├── graph/provenance.py    # Zero-LLM deterministic account-graph provenance engine
│   ├── miner/tree.py          # Nested comment-tree traversal, peer-dissent & churn/WTP extraction
│   └── cli.py                 # CLI entrypoint (`unshill doctor`, `unshill ingest`, `unshill audit`)
└── tests/
```

---

## Quick Start

```bash
# Install dependencies via uv
uv sync --extra dev

# Run unit tests
uv run pytest

# Check environment and configured data providers
uv run unshill doctor

# Ingest live subreddit threads + full nested comment trees (requires ENSEMBLEDATA_API_TOKEN)
uv run unshill ingest --provider ensembledata --subreddit SaaS --sort new --limit 25 --with-comments 10

# Run zero-LLM account-graph provenance audit on local SQLite store
uv run unshill audit --db data/unshill.db
```

---

## Ethics & Responsible Use

- **Passive observation & defense only.** Unshill never automates posting, commenting, voting, or outreach.
- **No defamatory labeling.** Authenticity scores expose objective, inspectable behavioral risk features (e.g., domain concentration, undisclosed founder cross-match) rather than accusatory brand judgments.
- **Privacy-preserving research exports.** Public benchmark datasets (`UnshillBench`) strictly replace ordinary usernames with salted one-way hashes and anonymize small commercial vendors.

---

## Documentation

- [Research Proposal & Paper Blueprint](docs/RESEARCH_PROPOSAL.md)
- [System Architecture & Data Pipeline](docs/ARCHITECTURE.md)

## License

[MIT](LICENSE)
