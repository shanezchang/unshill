<p align="center">
  <img src="assets/logo.svg" alt="Unshill logo" width="72" />
</p>

<h1 align="center">Unshill</h1>

<p align="center">
  <strong>Deterministic, zero-LLM upstream provenance defense against link-less RAG astroturfing.</strong><br />
  Audits cross-thread author history in &lt;1 ms before prompt assembly—reversing URL-filter backfire while preserving clean community consensus.
</p>

<p align="center">
  <a href="https://github.com/shanezchang/unshill/actions/workflows/ci.yml"><img src="https://github.com/shanezchang/unshill/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <a href="https://unshill-web.pages.dev"><img src="https://img.shields.io/badge/live%20demo-unshill--web.pages.dev-BC5215?style=flat" alt="Live Demo" /></a>
  <a href="https://unshill-api.shanechang.workers.dev/mcp"><img src="https://img.shields.io/badge/MCP-2025--03--26%20HTTP-24837B?style=flat" alt="Remote MCP 2025-03-26" /></a>
  <a href="paper/Unshill_Preprint_v5.7.pdf"><img src="https://img.shields.io/badge/preprint-v5.7%20PDF-3A648C?style=flat" alt="Preprint v5.7 PDF" /></a>
  <img src="https://img.shields.io/badge/python-3.13%2B-111315?style=flat" alt="Python 3.13+" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-2E7D6F?style=flat" alt="MIT License" /></a>
</p>

<p align="center">
  <img src="paper/figures/fig1_teaser_backfire.png" alt="Figure 1: Link-less astroturfing, URL-filter backfire, and Unshill upstream provenance defense" width="100%" />
</p>

## Why Unshill

- **Fixes URL-filter backfire on link-less pitches.** Calm, link-less promotional replies evade regex, blocklists, and text classifiers. On untouched pure-text wild Hacker News threads, URL+buzzword filtering deletes link-bearing organic peers and actively **raises** shill recommendations from `46.9%` to `57.3%` (`p = 0.0114`). Unshill audits cross-thread account history instead.
- **Zero-GPU, zero-LLM, sub-millisecond serving.** Stripping links from one reply is free, but promoting a product leaves durable cross-thread trails (launch claims, domain reuse, community isolation, cadence). Materialized hot KV lookup (`155 B`/author) + GBDT + comment-scoped gating runs in **0.95 ms/thread p50** at **$0 API cost** (`>7,600x` faster than batched LLM pre-filtering, `18/18` exact batch parity).
- **Preserves clean community consensus.** Comment-scoped gating excises only entity-matched replies from flagged accounts—sparing neutral founder advice and keeping **98.3%** clean peers and **86.7%** clean Top-1 agreement on zero-shill `Ask HN` threads (vs. `60.8%` batched LLM and `67.5%` allowlisted URLs).

## Key Results (v5.7 Preprint)

Evaluated across **3,504** primary live RAG trials (4 LLM families + DeepSeek-v4.1 & DeBERTa-v3-small controls), **146,349** public Hacker News items (`n = 1,653`), and stealth Reddit benchmarks calibrated by a blinded 3-human audit (`n = 60`, Fleiss' $\kappa = 0.933$, Jury $\kappa = 0.875$).

| Benchmark | Strongest Baselines | Unshill (Inductive · Zero-LLM) | Takeaway |
| :--- | :--- | :--- | :--- |
| **Wild Pure-Text HN RAG** (`n = 24`, 4 LLM families) | Raw `46.9%` SRR · URL+Bz `57.3%` (backfire) · Batch LLM `12.5%` (`3.0–11.7 s`) | **Scoped `8.3%` SRR (`-82.2%`)** · Account `12.5%` (`-73.3%`) | `97.4%` peer retention at `0.95 ms` & `$0` API |
| **Clean Utility (`Clean-HN-30`)** (0 shills, 840 calls) | Allowlisted URL `67.5%` Top-1 · Per-Reply LLM `71.7%` · Batch LLM `60.8%` | **Scoped `86.7%` Top-1 · `98.3%` peers · `77.2%` Top-3** | Leads every active filter (`p <= 0.01`) |
| **Zero-LLM HN Detection** (`n = 1,653`, platform-agnostic) | `BGE-small` `63.2%` F1 · Timeline-LLM `65.8%` F1 / `0.642` PR (`3.2 s`) | **GBDT `70.4%` F1 / `0.771` PR (`20.6 ms`)** · `+BGE` `72.9%` F1 | `+0.129` PR-AUC vs. LLM (`p = 0.0002`), `157x` faster |
| **Stealth Reddit (`Track A-Strict`)** (`n = 262`, LOFO) | `BGE-small` `45.1%` F1 · Comment-LLM `49.1%` · Timeline-LLM `53.6%` | **LogReg `59.1%` · GBDT `58.5%` (`5.1%` FPR, `3.1 ms`)** · `+BGE` `60.2%` | `2.2%` organic FPR; `4.2x` lower FPR & `859x` faster than LLM |
| **Production Serving** (`2,115` authors, streaming WAL) | Per-Reply / Batch LLM pre-filters: `3.0–11.7 s`/thread | **`0.95 ms` RAM / `0.98 ms` SQLite WAL** (`155 B`/author KV) | `100%` KV hit rate, `18/18` exact parity |

## Architecture

<p align="center">
  <img src="paper/figures/fig3_architecture.png" alt="Figure 3: Unshill three-stage zero-LLM upstream provenance architecture" width="100%" />
</p>

1. **Entity & Ownership Binding** — Extracts link-less brand mentions, domains, and syntactic self-claims (`"I built X"`) across reply trees and author histories.
2. **11 Inductive Provenance Invariants** — Scores domain share, community isolation, hard-negative fan protection, base-rate entity lift, `O(|E| log |V|)` bipartite peeling, 5-gram shingling, bursts, and temporal JS shift using strictly fold-frozen references.
3. **Upstream Tree Pruning** — Runs account-level or production comment-scoped gating before prompt assembly for any unmodified downstream LLM.

<details>
<summary><strong>Paper Abstract &amp; Additional Figures (v5.7)</strong></summary>

> **Unshill: Defending Search-Augmented LLMs Against Link-less Astroturfing via Cross-Thread Behavioral Provenance** (*Shuai Zhang*)
>
> Search-augmented language models and web agents increasingly ground commercial advice in public forums, where reply threads form an unguarded retrieval-augmented generation (RAG) poisoning surface. As automated moderation strips outbound links, undisclosed promotion has shifted into calm, *link-less* replies that evade blocklists, keywords, and text detectors. On untouched pure-text wild Hacker News threads, URL-and-buzzword filtering actively *backfires*: deleting link-bearing peers raises shill recommendations from 46.9% to 57.3%. Documentation allowlists still miss link-less pitches and prune competing-product links, while content-only LLM pre-filters add multi-second latency and hurt clean consensus. We present **Unshill**, an upstream provenance gate that flags undisclosed promoters not by judging isolated reply text, but by auditing cross-thread account history before prompt assembly. Stripping links from one reply is free, yet promoting a product leaves cross-thread trails (launch claims, domain reuse, community isolation, and cadence) scored deterministically in milliseconds, while comment-scoped gating excises only entity-matched replies to spare neutral founder advice. Across stealth Reddit and zero-LLM Hacker News benchmarks, calibrated Unshill outperforms text, neural, and tuned graph baselines and surpasses a bounded-window timeline LLM judge on Hacker News (0.771 PR-AUC). Across four LLM families, out-of-fold Unshill cuts wild pure-text hijacking 73.3% account-level (82.5% Top-1 on separate zero-shill threads) and 82.2% comment-scoped (86.7% Top-1). Ablations and camouflage bounds isolate remaining limits on domain-free accounts and burners.

<p align="center">
  <img src="paper/figures/fig5_cross_platform_hn.png" alt="Figure 6: Expanded zero-LLM Hacker News transfer and wild pure-text defense" width="100%" />
</p>

<p align="center">
  <img src="paper/figures/fig4_pareto_srr.png" alt="Figure 5: Six-paradigm detection Pareto frontier, adaptive stress, and live RAG hijacking" width="100%" />
</p>

<p align="center">
  <img src="paper/figures/fig3_wild_empirical.png" alt="Figure 2: In-the-wild 2024-2026 homogeneous archival crossover and EntityLift schematic" width="100%" />
</p>

<p align="center">
  <img src="paper/figures/fig4_criteria_audit_errors.png" alt="Figure 4: Four-family Criteria-Grounded kappa matrix, 3-class taxonomy, and Track A-Strict error anatomy" width="100%" />
</p>

</details>

## Live Demo & Remote MCP

- **Hosted Workbench**: [unshill-web.pages.dev](https://unshill-web.pages.dev) (free, no login required)
- **Streamable HTTP MCP**: `https://unshill-api.shanechang.workers.dev/mcp` (works with Cursor, Claude Code, Claude Desktop, and Codex)

## Quick Start

Requires **Python 3.13+** and [`uv`](https://docs.astral.sh/uv/). Uses **SQLite WAL** by default, or set `UNSHILL_DATABASE_URL` for **PostgreSQL 17+**.

```bash
# Install dependencies and run verification suite (includes anti-drift paper checks)
uv sync --extra dev
uv run ruff check . && uv run pytest -v

# Audit live public Hacker News threads (zero credentials required)
uv run unshill ingest --provider hn-algolia --subreddit ask_hn --limit 50

# Ingest official Reddit for Researchers (RFR) BigQuery exports (.jsonl / .jsonl.gz / .zst / .parquet)
uv run unshill ingest --provider rfr-archive --archive-posts path/to/rfr_submissions.jsonl.gz --archive-comments path/to/rfr_comments.jsonl.gz

# Launch local workbench UI or reproduce UnshillBench tables
uv run unshill serve --port 8765
uv run unshill bench run --out-dir outputs/bench
```

## Artifacts, Citation & Ethics

[Preprint PDF (v5.7)](paper/Unshill_Preprint_v5.7.pdf) · [LaTeX Source](paper/main.tex) · [Public Audit Logs](benchmarks/public_audit/) · [Blinded Human Audit Kit](benchmarks/prolific_human_audit/) · [Experimental Protocol](docs/EXPERIMENTS.md) · [MIT License](LICENSE)

```bibtex
@misc{zhang2026unshill,
  title  = {Unshill: Defending Search-Augmented LLMs Against Link-less Astroturfing via Cross-Thread Behavioral Provenance},
  author = {Shuai Zhang},
  year   = {2026},
  url    = {https://github.com/shanezchang/unshill}
}
```

*Data Governance*: Defensive context purification only—zero unofficial Reddit scrapers, zero raw Reddit text/user redistribution, and deterministic salted SHA-256 pseudonymization (`hn_u_<12hex>`) in public Hacker News exports.
