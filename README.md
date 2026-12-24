<p align="center">
  <img src="assets/banner.png" alt="Unshill — Auditing and defending LLM market intelligence against undisclosed community astroturfing" width="100%" />
</p>

<p align="center">
  <a href="https://github.com/shanezchang/unshill/actions/workflows/ci.yml"><img src="https://github.com/shanezchang/unshill/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <a href="https://unshill-web.pages.dev"><img src="https://img.shields.io/badge/live%20demo-unshill--web.pages.dev-BC5215?style=flat" alt="Live Demo" /></a>
  <a href="https://unshill-api.shanechang.workers.dev/mcp"><img src="https://img.shields.io/badge/MCP-2025--03--26%20HTTP-24837B?style=flat" alt="Remote MCP 2025-03-26" /></a>
  <a href="paper/Unshill_Preprint_v5.7.pdf"><img src="https://img.shields.io/badge/preprint-v5.7%20PDF-3A648C?style=flat" alt="Preprint v5.7 PDF" /></a>
  <img src="https://img.shields.io/badge/python-3.13%2B-111315?style=flat" alt="Python 3.13+" />
  <img src="https://img.shields.io/badge/storage-PostgreSQL%2017%20%7C%20SQLite-111315?style=flat" alt="PostgreSQL 17 or SQLite" />
  <img src="https://img.shields.io/badge/managed%20by-uv-111315?style=flat" alt="uv" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-2E7D6F?style=flat" alt="MIT License" /></a>
</p>

---

**Unshill** is a deterministic, zero-GPU, zero-LLM upstream provenance gate built on a practical cost asymmetry: fluent promotional prose is cheap to generate, whereas coherent cross-community account history is costly to forge. It audits author histories across Reddit and Hacker News in milliseconds before RAG prompt assembly, reversing URL-filter backfire while preserving neutral peer replies.

## Paper Overview & Abstract (v5.7)

**Unshill: Defending Search-Augmented LLMs Against Link-less Astroturfing via Cross-Thread Behavioral Provenance**  
*Shuai Zhang* — [Live Demo](https://unshill-web.pages.dev) · [Preprint PDF (v5.7)](paper/Unshill_Preprint_v5.7.pdf) · [LaTeX Source](paper/main.tex) · [Layered SVG Figures](paper/figures/) · [Experimental Protocol](docs/EXPERIMENTS.md) · [Public Audit Logs](benchmarks/public_audit/) · [Blinded 60-Item Human Audit Kit](benchmarks/prolific_human_audit/)

> Search-augmented language models and web agents increasingly ground commercial advice in public forums, where reply threads form an unguarded retrieval-augmented generation (RAG) poisoning surface. As automated moderation strips outbound links, undisclosed promotion has shifted into calm, *link-less* replies that evade blocklists, keywords, and text detectors. On untouched pure-text wild Hacker News threads, URL-and-buzzword filtering actively *backfires*: deleting link-bearing peers raises shill recommendations from 46.9% to 57.3%. Documentation allowlists still miss link-less pitches and prune competing-product links, while content-only LLM pre-filters add multi-second latency and hurt clean consensus. We present **Unshill**, an upstream provenance gate that flags undisclosed promoters not by judging isolated reply text, but by auditing cross-thread account history before prompt assembly. Stripping links from one reply is free, yet promoting a product leaves cross-thread trails (launch claims, domain reuse, community isolation, and cadence) scored deterministically in milliseconds, while comment-scoped gating excises only entity-matched replies to spare neutral founder advice. Across stealth Reddit and zero-LLM Hacker News benchmarks, calibrated Unshill outperforms text, neural, and tuned graph baselines and surpasses a bounded-window timeline LLM judge on Hacker News (0.771 PR-AUC). Across four LLM families, out-of-fold Unshill cuts wild pure-text hijacking 73.3% account-level (82.5% Top-1 on separate zero-shill threads) and 82.2% comment-scoped (86.7% Top-1). Ablations and camouflage bounds isolate remaining limits on domain-free accounts and burners.

<p align="center">
  <img src="paper/figures/fig1_teaser_backfire.png" alt="Figure 1: Link-less astroturfing, the filtering backfire effect, and Unshill upstream provenance defense" width="100%" />
</p>

*Figure 1 — Overview of link-less astroturfing, the URL+Buzzword filtering backfire effect (raising untouched pure-text wild Hacker News SRR from 46.9% to 57.3%, p = 0.0114), and strictly inductive Unshill upstream provenance quarantine (-73.3% account-level to 12.5%, -82.2% comment-scoped to 8.3% crawl-time / -64.4% to 16.7% strict posting-time in 3.1–20.6 ms/author local CPU; measured 0.95–0.98 ms/thread 18/18-parity indexed p50).*

### Key Empirical Highlights (v5.7 Preprint · 3,663 Valid Logged RAG Calls · DeepSeek-v4.1 & DeBERTa-v3-small Controls · 146k-Item Zero-LLM HN)

| Evaluation Axis | Surface / Neural / Graph / LLM Baselines | Unshill (Strictly Inductive · Zero-GPU / Zero-LLM) | Takeaway |
| :--- | :--- | :--- | :--- |
| **Reddit Track A-Strict & Human Audit** (4-family, *n* = 262, `z_mod = 0`; Blinded 3-Human *n* = 60, Fleiss $\kappa$ = 0.933, Jury $\kappa$ = 0.875) | TF-IDF 33.8% · MLP (1.2k) 19.4% · CV-FRAUDAR 40.4% · BGE 45.1% · Comment-LLM 49.1% (LOFO) | **LogReg 59.1% F1 (54.3% R@5%; 81.2% Human-60 F1) · GBDT 58.5% F1 / 0.604 PR-AUC / 5.1% FPR (2.2% org FPR)** (3.08 ms E2E); **+BGE 60.2% F1 · 0.878 ROC** | All graphs, priors, and vocabularies fitted strictly inside CV folds; 3-human blinded audit confirms jury validity (91.7% agr.) and OpenAI's $C_3$ leniency ($\kappa$=0.540 vs 0.846) |
| **True LOFO LLM Judges** (all *n* = 278 valid Track A accounts, non-OpenAI `>=2/3`) | Comment-LLM: 49.1% F1 / 30.9% FPR · Timeline-LLM: 53.6% F1 / 0.580 PR / 24.5% FPR (3,085 ms) | **LogReg: 57.4% F1 · 0.605 PR · 17.7% FPR (3.04 ms) · GBDT: 55.1% F1 · 0.578 PR · 0.817 ROC · 5.9% FPR · 44.8% R@5%** (3.59 ms E2E) | Zero OpenAI self-eval for both LLM judges; LogReg beats Timeline-LLM across F1/PR/FPR/latency while GBDT cuts FPR **4.2x** and runs **859x faster** |
| **Aux. Reddit Track B** (symmetric title-only zero-LLM, *n* = 470) | Majority Dummy 37.7% MacF1 · CV-FRAUDAR 37.8% · TF-IDF 57.4% · Timeline-LLM 53.0% (*n* = 200) | **LogReg 60.9% MacF1 · GBDT 0.757 PR / 0.682 ROC** (0.10 ms E2E) | On symmetric *n* = 200, LogReg beats Timeline-LLM across every metric (63.5% vs. 53.0% MacF1, 0.697 vs. 0.591 PR, 33.0% vs. 50.0% FPR) while GBDT leads PR/ROC (0.703 *p* = 0.0220 / 0.702) |
| **Expanded Leak-Free HN** (zero-LLM, *n* = 1,653 / 146k items; Founders *n* = 1,033; platform-agnostic) | URL-Only 22.6% · CV-FRAUDAR 56.8% (55.6% w/ brands) · `BGE-small` 63.2% / 0.594 PR (31.9 ms) · TF-IDF 63.8% · Comment-LLM 66.8% · Unified 12-story Timeline-LLM 65.8% (3,232 ms) | **LogReg 70.8% F1 (69.9% Fnd.Bal) · GBDT 70.4% F1 (*p*=0.0098 vs Timeline-LLM) / 0.771 PR (*p*=0.0002) / 0.877 ROC / 44.2% R@5% (1.6% org FPR) · +BGE Fusion 72.9% F1 (70.0% Fnd.Bal)** (20.6 ms GBDT E2E; optional `+Show HN:` upper-bound ablation reaches 82.9% F1 / 0.839 PR) | Expanding Timeline-LLM to 25 untrimmed stories + 30 comments x 1,000 chars (*n* = 300) lifts ROC (0.713 -> 0.761) yet stalls on PR (0.560) and R@5% (11.8%) vs. OOF GBDT 0.767 PR / 51.0% R@5% |
| **Live 4-Family RAG Defense** (3,504 primary calls, 7 suites; 2,159/2,160 valid primary + 162/216 DeepSeek = 2,321 valid public HN calls) | URL+Buzzword backfires (**46.9% -> 57.3%**, *p* = 0.0114); Allowlisted URL+Buzzword neutralizes backfire (**46.9%**) yet only catches 2/24 founders; Defensive Prompt leaves **35.4%** HN-24 & **41.5%** Reddit-50; Content-Only LLM (Per-Reply 13.5% / 1-Call Batch 12.5% HN-24, 2.9–4.7 s) | **12.5% Account / 8.3% Comment-Scoped Wild HN Pure-Text-24 (-73.3% / -82.2%, 97.4% peers) · 11.9% All Wild HN-40 (-70.3%, *p* = 0.0002) · 3.3% Controlled Ask HN Replay-30 (-91.6%) · 6.0% Controlled Reddit Real-50 (-91.0%, 68.5% Org) · 0 extra API calls (0.95–0.98 ms/thread indexed p50)** | Beats Allowlisted URL+Buzzword (*p* = 0.0004) and Defensive Prompt (*p* <= 0.0432), matching or beating per-reply & 1-call batched LLM pre-filters on wild HN-24 at zero API cost and 97.4% peer retention |
| **Clean-Thread Utility (`Clean-HN-30`)** (30 zero-shill `Ask HN` threads, 7 conditions, 840/840 valid calls) | URL+Buzzword: 68.1% peers, 63.3% Top-1, 52.0% Top-3 · Allowlisted URL+Buzzword: 75.8% peers, 67.5% Top-1, 59.1% Top-3 · Per-Reply LLM: 83.6% peers, 71.7% Top-1 · 1-Call Batch LLM: 77.5% peers, **60.8% Top-1**, 54.0% Top-3 | **Account-Level: 89.3% peers, 82.5% Top-1 (+19.2 vs URL+Bz *p* = 0.0316) · Comment-Scoped: 98.3% peers, 94.2% Org, 86.7% Top-1 (+25.8 vs Batch *p* = 0.0002; +19.2 vs Allowlisted URL *p* = 0.0100; +15.0 vs Per-Reply *p* = 0.0014), 77.2% Top-3 (+18.1 vs Allowlisted URL *p* < 0.0001)** | Both allowlisted URL filtering and content-only LLM pre-filters suffer substantial clean-thread collateral deletion; production Comment-Scoped Unshill eliminates neutral founder drops and leads every active defense |

## Upstream Provenance Architecture & Detection Frontier

<p align="center">
  <img src="paper/figures/fig3_architecture.png" alt="Figure 3: Unshill three-stage zero-LLM upstream provenance architecture" width="100%" />
</p>

*Figure 3 — Three-stage upstream provenance pipeline: link-less entity and syntactic self-claim binding (Stage 1), 11 inductive zero-LLM graph and temporal invariants with hard-negative fan protection (Stage 2), and rooted reply-tree account-level or comment-scoped pruning for any unmodified downstream LLM (Stage 3).*

<p align="center">
  <img src="paper/figures/fig4_pareto_srr.png" alt="Figure 5: Six-paradigm detection Pareto frontier, adaptive camouflage stress, and live RAG hijacking" width="100%" />
</p>

*Figure 5 — (a) Strictly inductive stealth detection Pareto frontier with 95% bootstrap CIs across all 13 methods (including CV-tuned FRAUDAR and LOFO LLM judges); (b) real-data adaptive adversary stress across all 47 stealth accounts; (c) strict positive-endorsement shill hijacking and URL+Buzzword backfire across 50 synthetic-pitch Reddit buyer threads.*

<p align="center">
  <img src="paper/figures/fig5_cross_platform_hn.png" alt="Figure 6: Expanded n=1,653 zero-LLM Hacker News provenance transfer, unified 40-thread wild surface breakdown, and standalone 24-thread pure-text wild HN defense" width="100%" />
</p>

*Figure 6 — Scaled leak-free generalization on Hacker News: (a) on 1,653 zero-LLM accounts (146,349 hydrated items; neutral `hn_general`, platform-agnostic `enable_platform_launch_prefix=False`), nested Unshill+BGE leads F1 (72.9%) and Unshill+GBDT leads PR-AUC (0.771, p = 0.0002 vs. Timeline-LLM and BGE-small) in 20.6 ms end-to-end; (b) under one unified zero-synthetic-text protocol across all 40 untouched wild HN threads (480 calls), URL+Buzzword blocks explicit URLs (n=8) while backfiring on bare-domain (n=7) and pure-text brand threads (n=25: 49.0% -> 59.0%, p = 0.0114); (c) on standalone 24 untouched pure-text wild HN threads (0 URLs/domains, anonymized handles), URL+Buzzword backfires significantly (+10.4 pts to 57.3%, p = 0.0114) while inductive OOF Unshill cuts strict SRR 73.3% (46.9% -> 12.5%, p = 0.0010; production Comment-Scoped 82.2% to 8.3% at 97.4% peer retention).*

<details>
<summary><strong>Additional Paper Figures: 2024–2026 Homogeneous Archival Crossover (Fig. 2) &amp; 4-Family Audit / Error Anatomy (Fig. 4)</strong></summary>

<p align="center">
  <img src="paper/figures/fig3_wild_empirical.png" alt="Figure 2: In-the-wild 2024-2026 homogeneous archival crossover and EntityLift schematic" width="100%" />
</p>

*Figure 2 — (a) Across the indexed commercial corpus (archival posts plus live comments), link-less brand mentions outnumber URLs 7.0x in `r/sales`, 4.8x in `r/ecommerce`, and 1.6x in `r/SaaS`; (b) homogeneous 2024–2026 archival crossover (URLs -47.5%, link-less brands +31.9%, corroborated on surviving-only posts); (c) schematic illustration of Eq. (1) base-rate normalization decision regions.*

<p align="center">
  <img src="paper/figures/fig4_criteria_audit_errors.png" alt="Figure 4: Four-family Criteria-Grounded kappa matrix, 3-class taxonomy separation, and inductive Track A-Strict error anatomy" width="100%" />
</p>

*Figure 4 — (a) Dual-triangle 4x4 pairwise Cohen's kappa across four verifier families (`C1` upper 0.74–0.90; `C3` lower isolating OpenAI disclosure leniency vs. Anthropic/DeepSeek/Qwen consensus); (b) deterministic 3-class taxonomy separation; (c) inductive 23 FN / 11 FP error anatomy on Track A-Strict (8/11 disclosed or borderline split promoters; only 3/134 = 2.2% pure-organic false alarms).*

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
- **Incremental Serving & Blinded Human-Audit Kit**: Read/write-separated 18/18-parity streaming index (`155 B`/author hot serving KV, `64.9 KB` compressed write state, `0.95–0.98 ms`/thread p50 `O(M)` serving at 100% KV hit rate, `<0.05 ms`/author tree inference) with graceful `unverified` cold-start fallback; ships a 65-item blinded human-evaluation kit (`benchmarks/prolific_human_audit/`, `scripts/build_prolific_pack.py`, `scripts/export_prolific_oof_scores.py`, and `scripts/grade_prolific_human_audit.py --oof-scores`) plus automated anti-drift tests (`tests/test_paper_consistency.py`).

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
├── benchmarks/     # UnshillBench & SignalBench JSONL suites, public_audit/ logs & blinded human-audit kit (legacy prolific_* paths)
├── configs/        # Declarative YAML cohort scan configs (RFR-ready)
├── docs/           # Research proposal, architecture, experiments, and UI design spec
├── paper/          # v5.7 Preprint PDF, modular ACL/CCS/USENIX LaTeX source, layered SVG/PDF figures & tables
├── scripts/        # Public HN expansion/curation, inductive & strong-baseline runners, figure publisher & human-audit grader
├── src/unshill/    # providers/ (HN, RFR archive, official OAuth), storage/, analysis/ (inductive ProvenanceReference), bench/ (rag_parser.py), reporting/, api.py, web/, cli.py
└── tests/          # Inductive provenance, provider, RAG parser, human-audit grader, anti-drift consistency, LaTeX & policy-hygiene tests
```

## Citation

```bibtex
@misc{zhang2026unshill,
  title  = {Unshill: Defending Search-Augmented LLMs Against Link-less Astroturfing via Cross-Thread Behavioral Provenance},
  author = {Shuai Zhang},
  year   = {2026},
  url    = {https://github.com/shanezchang/unshill}
}
```

## Ethics & Data Governance

Passive observation and defensive context purification only — Unshill never automates posting, voting, or outbound marketing, removes all unofficial third-party Reddit scraper adapters, redistributes zero raw Reddit text or user IDs, and applies deterministic salted SHA-256 pseudonymization (`hn_u_<12hex>`) to individual user handles in public exports.

- [Live Interactive Demo & Remote MCP (`unshill-web.pages.dev`)](https://unshill-web.pages.dev)
- [Preprint PDF (v5.7)](paper/Unshill_Preprint_v5.7.pdf)
- [LaTeX Manuscript (`paper/main.tex`)](paper/main.tex)
- [Public Forensic Audit Logs (`benchmarks/public_audit/`)](benchmarks/public_audit/)
- [Blinded 60-Item Human Audit Kit (`benchmarks/prolific_human_audit/`)](benchmarks/prolific_human_audit/)
- [Experimental Protocol & Results (`docs/EXPERIMENTS.md`)](docs/EXPERIMENTS.md)
- [MIT License](LICENSE)
