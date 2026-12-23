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
*Shuai Zhang* — [Live Demo](https://unshill-web.pages.dev) · [Preprint PDF (v5.2)](paper/Unshill_Preprint_v5.2.pdf) · [LaTeX Source](paper/main.tex) · [Layered SVG Figures](paper/figures/) · [Experimental Protocol](docs/EXPERIMENTS.md) · [Public Audit Logs](benchmarks/public_audit/) · [Blinded 60-Item Human Audit Kit](benchmarks/prolific_human_audit/)

> Search-augmented language models rely on Reddit and Hacker News for software recommendations. As moderation strips links, undisclosed promotion has shifted to fluent, *link-less* brand mentions that evade URL blocklists, keyword rules, and text detectors. Across five Reddit archival windows (2024–2026), outbound URLs fell 47.5% while link-less brands rose 31.9% and overtook URLs (with surviving non-removed posts likewise showing a 33.2% URL drop and rising link-less-to-URL ratio). Across 3,432 verbatim-logged multi-family RAG trials under negation-aware parsing, URL+Buzzword filtering backfires by deleting link-bearing organic replies while sparing plain-text pitches, raising shill recommendations on `Ask HN` replay (40.8% to 50.8%, *p* = 0.040) and standalone pure-text wild threads (46.9% to 56.8%, *p* = 0.011). We present **Unshill**, a deterministic inductive provenance gate exposing in-thread link-less stealth primarily via cross-thread domain concentration, syntactic ownership binding, and community isolation (complemented by base-rate lift, bipartite peeling, and temporal guards) before prompt assembly. Across Reddit, a moderation archive, and scaled Hacker News (*n* = 1,653, 146k items; strictly platform-agnostic), Unshill beats text, neural, and tuned graph baselines in milliseconds of CPU time, beating bounded-window and expanded-context timeline GPT-5.4-mini on Hacker News PR-AUC (0.774 vs. 0.645, *p* = 0.0002) and 5%-FPR recall (42.3–42.5% vs. 28.8%) at 2.3–4.2x lower FPR. Upstream quarantine cuts live hijacking by 91.0% on controlled Reddit threads (75.0% wild) and 73.3% on pure-text wild Hacker News (82.2% comment-scoped), beating defensive system prompts (*p* <= 0.043) and matching per-reply and 1-call batched LLM pre-filters on wild threads at zero extra API calls. On 30 zero-shill `Ask HN` threads, Unshill (especially comment-scoped quarantine) preserves significantly higher Top-1 agreement than regex filtering (81.7–89.2% vs. 63.3%, *p* <= 0.030) and content-only LLM pre-filters (60.8–71.7%, *p* <= 0.0054 vs. batched; comment-scoped *p* = 0.0008 vs. per-reply).

<p align="center">
  <img src="paper/figures/fig1_teaser_backfire.png" alt="Figure 1: Link-less astroturfing, the filtering backfire effect, and Unshill upstream provenance defense" width="100%" />
</p>

*Figure 1 — Overview of link-less astroturfing, the URL+Buzzword filtering backfire effect (66.8% to 68.3% strict positive Shill Recommendation Rate on Reddit Real-50 while organic grounding drops 60.8% to 56.3%), and strictly inductive Unshill upstream provenance quarantine (-91.0% relative SRR in 3.06 ms E2E CPU).*

### Key Empirical Highlights (v5.2 Complete Inductive Release · 3,432 Logged RAG Trials · 146k-Item Zero-LLM HN · Blinded 3-Human Calibration)

| Evaluation Axis | Surface / Neural / Graph / LLM Baselines | Unshill (Strictly Inductive · Zero-GPU / Zero-LLM) | Takeaway |
| :--- | :--- | :--- | :--- |
| **Reddit Track A-Strict & Human Audit** (4-family, *n* = 262, `z_mod = 0`; Blinded 3-Human *n* = 60, Fleiss $\kappa$ = 0.933, Jury $\kappa$ = 0.875) | TF-IDF 33.8% · MLP (1.2k) 19.4% · CV-FRAUDAR 40.8% · BGE 45.1% · Comment-LLM 49.1% (LOFO) | **LogReg 58.6% F1 (54.3% R@5%; 78.8% Human-60 F1) · GBDT 57.1% F1 / 0.607 PR-AUC / 6.0% FPR (2.2% org FPR)** (3.06 ms E2E); **+BGE 60.2% F1 · 0.877 ROC** | All graphs, priors, and TF-IDF vocabularies fitted strictly inside CV folds; 3-human blinded audit confirms jury validity (91.7% agr.) and OpenAI's $C_3$ leniency ($\kappa$=0.540 vs 0.846) |
| **True LOFO LLM Judges** (all *n* = 278 valid Track A accounts, non-OpenAI `>=2/3`) | Comment-LLM: 49.1% F1 / 30.9% FPR · Timeline-LLM: 53.6% F1 / 0.580 PR / 24.6% FPR (3,085 ms) | **56.6% F1 · 0.575 PR · 0.813 ROC · 5.9% FPR · 46.6% R@5%** (3.21 ms E2E) | Zero OpenAI self-eval for both LLM judges; matches Timeline-LLM in F1/PR (*p* = 0.68 / 0.96) with **4.2x lower FPR**, higher ROC/R@5%, and **961x lower E2E latency** |
| **Aux. Reddit Track B** (symmetric title-only zero-LLM, *n* = 470) | Majority Dummy 37.7% MacF1 · CV-FRAUDAR 37.6% · TF-IDF 57.4% · Timeline-LLM 53.0% (*n* = 200) | **LogReg 61.1% MacF1 · GBDT 0.758 PR / 0.684 ROC** (0.10 ms E2E) | On symmetric *n* = 200, LogReg beats Timeline-LLM across every metric (63.9% vs. 53.0% MacF1, 0.698 vs. 0.591 PR *p* = 0.0354, 32.0% vs. 50.0% FPR) while GBDT leads PR/ROC (0.708 *p* = 0.0182 / 0.707) |
| **Expanded Leak-Free HN** (zero-LLM, *n* = 1,653 / 146k items; Founders *n* = 1,033; platform-agnostic) | URL-Only 22.6% · CV-FRAUDAR 57.2% (55.8% w/ brands) · TF-IDF 63.8% · Comment-LLM 66.8% · Bounded Timeline-LLM 66.2% (3,132 ms) | **LogReg 70.8% F1 (69.7% Fnd.Bal) · GBDT 69.8% F1 (*p*=0.044 vs Timeline-LLM) / 0.774 PR / 0.877 ROC / 42.5% R@5% (1.8% org FPR) · Zero-Shot 0.721 PR / 42.3% R@5%** (20.7 ms E2E; optional `+Show HN:` prefix reaches 82.9% F1 / 0.836 PR) | Expanding Timeline-LLM to 25 untrimmed stories + 30 comments x 1,000 chars (*n* = 300) still stalls at 0.560 PR / 40.0% FPR / 11.8% R@5% vs. OOF GBDT 0.764 PR / 18.0% FPR / 43.0% R@5% |
| **Live 4-Family RAG Defense** (3,432 verbatim-logged calls, 8 suites) | URL+Buzzword backfires (**46.9% -> 56.8%**, *p* = 0.0114); Defensive Prompt leaves **35.4%** HN-24 & **41.5%** Reddit-50; Content-Only LLM (Per-Reply 13.5% / 1-Call Batch 12.5% HN-24, 2.9–4.7 s) | **6.0% Reddit Real-50 (-91.0%, 68.5% Org) · 12.5% Account / 8.3% Comment-Scoped HN Pure-Text Wild (-73.3% / -82.2%, 97.4% peers) · 14.2% Ask HN Replay (-65.3%) · 0 extra API calls (<1 ms compute)** | Beats Defensive Prompt on both platforms (*p* <= 0.043) and matches or beats per-reply & 1-call batched LLM pre-filters on wild HN-24 at zero API cost and 97.4% peer retention |
| **Clean-Thread Utility (`Clean-HN-30`)** (30 zero-shill `Ask HN` threads, 6 conditions, 720/720 valid calls) | URL+Buzzword: 68.1% peers, 63.3% Top-1, 52.0% Top-3 · Per-Reply LLM: 83.6% peers, 71.7% Top-1 · 1-Call Batch LLM: 77.5% peers, **60.8% Top-1**, 54.0% Top-3 | **Account-Level: 88.3% peers, 81.7% Top-1 (+18.3 vs URL+Bz *p* = 0.030; +20.8 vs Batch *p* = 0.0054) · Comment-Scoped: 98.0% peers, 92.5% Org, 89.2% Top-1 (+28.3 vs Batch *p* < 0.0001; +17.5 vs Per-Reply *p* = 0.0008), 76.6% Top-3** | Both content-only LLM pre-filters suffer heavy clean-thread collateral deletion; production Comment-Scoped Unshill eliminates neutral founder drops and leads every active defense |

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

*Figure 6 — Scaled leak-free generalization on Hacker News: (a) on 1,653 zero-LLM accounts (146,349 hydrated items; neutral `hn_general`, platform-agnostic `enable_platform_launch_prefix=False`), Unshill+LogReg leads F1 (70.8%) and Unshill+GBDT leads PR-AUC (0.774, p = 0.0002 vs. bounded-window Timeline-LLM) in 20.7 ms end-to-end; (b) under one unified zero-synthetic-text protocol across all 40 untouched wild HN threads (480 calls), URL+Buzzword blocks explicit URLs (n=8) while backfiring on bare-domain (n=7) and pure-text brand threads (n=25: 49.0% -> 58.6%, p = 0.0114); (c) on standalone 24 untouched pure-text wild HN threads (0 URLs/domains, anonymized handles), URL+Buzzword backfires significantly (+9.9 pts, p = 0.0114) while inductive OOF Unshill cuts strict SRR 73.3% (46.9% -> 12.5%, p = 0.0010; production Comment-Scoped 82.2% to 8.3% at 97.4% peer retention).*

<details>
<summary><strong>Additional Paper Figures: 2024–2026 Homogeneous Archival Crossover (Fig. 2) &amp; 4-Family Audit / Error Anatomy (Fig. 4)</strong></summary>

<p align="center">
  <img src="paper/figures/fig3_wild_empirical.png" alt="Figure 2: In-the-wild 2024-2026 homogeneous archival crossover and EntityLift schematic" width="100%" />
</p>

*Figure 2 — (a) Across the indexed commercial corpus (archival posts plus live comments), link-less brand mentions outnumber URLs 7.0x in `r/sales`, 4.8x in `r/ecommerce`, and 1.6x in `r/SaaS`; (b) homogeneous 2024–2026 archival crossover (URLs -47.5%, link-less brands +31.9%, corroborated on surviving-only posts); (c) schematic illustration of Eq. (1) base-rate normalization decision regions.*

<p align="center">
  <img src="paper/figures/fig4_criteria_audit_errors.png" alt="Figure 4: Four-family Criteria-Grounded kappa matrix, 3-class taxonomy separation, and inductive Track A-Strict error anatomy" width="100%" />
</p>

*Figure 4 — (a) Dual-triangle 4x4 pairwise Cohen's kappa across four verifier families (`C1` upper 0.74–0.90; `C3` lower isolating OpenAI disclosure leniency vs. Anthropic/DeepSeek/Qwen consensus); (b) deterministic 3-class taxonomy separation; (c) inductive 23 FN / 13 FP error anatomy on Track A-Strict (10/13 disclosed or borderline split promoters; only 3/134 = 2.2% pure-organic false alarms).*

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
- **Incremental Serving & Blinded Human-Audit Kit**: Designed for 2–4 KB/author streaming index maintenance with `O(M)` query lookups (`<0.05 ms`/author inference) and graceful `unverified` cold-start fallback; ships a 65-item blinded human-evaluation kit (`benchmarks/prolific_human_audit/`, `scripts/build_prolific_pack.py`, `scripts/export_prolific_oof_scores.py`, and `scripts/grade_prolific_human_audit.py --oof-scores`) plus automated anti-drift tests (`tests/test_paper_consistency.py`).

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
- [Blinded 60-Item Human Audit Kit (`benchmarks/prolific_human_audit/`)](benchmarks/prolific_human_audit/)
- [Experimental Protocol & Results (`docs/EXPERIMENTS.md`)](docs/EXPERIMENTS.md)
- [MIT License](LICENSE)
