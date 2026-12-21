<p align="center">
  <img src="assets/banner.png" alt="Unshill — Auditing and defending LLM market intelligence against undisclosed community astroturfing" width="100%" />
</p>

<p align="center">
  <a href="https://github.com/shanezchang/unshill/actions/workflows/ci.yml"><img src="https://github.com/shanezchang/unshill/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <a href="https://unshill-web.pages.dev"><img src="https://img.shields.io/badge/live%20demo-unshill--web.pages.dev-BC5215?style=flat" alt="Live Demo" /></a>
  <a href="https://unshill-api.shanechang.workers.dev/mcp"><img src="https://img.shields.io/badge/MCP-2025--03--26%20HTTP-24837B?style=flat" alt="Remote MCP 2025-03-26" /></a>
  <a href="paper/Unshill_Preprint_v5.0.pdf"><img src="https://img.shields.io/badge/preprint-v5.0%20PDF-3A648C?style=flat" alt="Preprint v5.0 PDF" /></a>
  <img src="https://img.shields.io/badge/python-3.13%2B-111315?style=flat" alt="Python 3.13+" />
  <img src="https://img.shields.io/badge/storage-PostgreSQL%2017%20%7C%20SQLite-111315?style=flat" alt="PostgreSQL 17 or SQLite" />
  <img src="https://img.shields.io/badge/managed%20by-uv-111315?style=flat" alt="uv" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-2E7D6F?style=flat" alt="MIT License" /></a>
</p>

---

**Unshill** is a deterministic, zero-GPU, zero-LLM upstream provenance defense and interactive auditing workbench for **detecting undisclosed community astroturfing and purifying buyer discussions** across Reddit and Hacker News before they contaminate search-augmented LLMs or autonomous market-research agents.

## Paper Overview & Abstract (v5.0)

**Unshill: Defending Search-Augmented LLMs Against Link-less Astroturfing via Cross-Community Provenance**  
*Shuai Zhang* — [Live Demo](https://unshill-web.pages.dev) · [Preprint PDF (v5.0)](paper/Unshill_Preprint_v5.0.pdf) · [LaTeX Source](paper/main.tex) · [Layered SVG Figures](paper/figures/) · [Experimental Protocol](docs/EXPERIMENTS.md) · [Public Audit Logs](benchmarks/public_audit/) · [Prolific Human-Audit Kit](benchmarks/prolific_human_audit/)

> Search-augmented language models rely on Reddit and Hacker News for software recommendations. As moderation strips links, undisclosed promotion has shifted to fluent, *link-less* brand mentions that evade URL blocklists, keyword rules, and text detectors. Across five uniform Reddit archival windows (2024–2026), outbound URLs fell 47.5% while plain-text brand mentions rose 31.9% and overtook URLs. In 1,728 full-log multi-family RAG trials scored with negation-aware endorsement parsing, URL and keyword filtering backfires under link-less-dominated retrieval on both platforms. Regex rules delete link-bearing organic replies while sparing link-less pitches, raising shill recommendations on Reddit (66.8% to 68.3%), controlled `Ask HN` replay (40.8% to 50.8%, *p* = 0.040), and untouched strictly pure-text wild Hacker News threads (46.5% to 58.0%, *p* = 0.039) while degrading organic grounding. We present **Unshill**, a deterministic, zero-LLM provenance gate scoring cross-community account behavior before prompt assembly via ownership binding, base-rate lift, bipartite peeling, and temporal shift. Across Reddit verification, an auxiliary symmetric moderation archive, and a scaled leak-free Hacker News benchmark (*n* = 1,653, 146k hydrated items), Unshill outperforms text, neural, and tuned graph baselines in milliseconds of CPU time. It outperforms full-timeline GPT-5.4-mini on Hacker News F1, PR-AUC, and fixed-5%-FPR recall (46.0% vs. 26.8%) at 2.4–3.6x lower false-positive rates, and cuts live RAG hijacking by 91.0% on Reddit, 53.1% on controlled `Ask HN` replay, and 70.1–78.9% on untouched pure-wild Hacker News threads.

<p align="center">
  <img src="paper/figures/fig1_teaser_backfire.png" alt="Figure 1: Link-less astroturfing, the filtering backfire effect, and Unshill upstream provenance defense" width="100%" />
</p>

*Figure 1 — Overview of link-less astroturfing, the URL+Buzzword filtering backfire effect (66.8% to 68.3% strict positive Shill Recommendation Rate on Reddit Real-50 while organic grounding drops 60.8% to 56.3%), and Unshill upstream provenance quarantine (-91.0% relative SRR).*

### Key Empirical Highlights (v5.0 Main-Conference Upgrade, 1,728 Logged RAG Trials & 146k-Item Zero-LLM HN)

| Evaluation Axis | Surface / Neural / Graph / LLM Baselines | Unshill (Zero-GPU / Zero-LLM) | Takeaway |
| :--- | :--- | :--- | :--- |
| **Reddit Track A-Strict** (4-family Criteria-Grounded, *n* = 262, `z_mod = 0`) | TF-IDF 29.8% · MLP 19.4% · CV-FRAUDAR 39.6% · BGE 45.1% · Comment-LLM 49.1% (2,995 ms) | **GBDT 59.5% F1 · 0.631 PR-AUC · 5.6% FPR (2.2% org FPR) · 53.2% R@5%FPR** (5.33 ms E2E); **+BGE 62.5% F1 · 0.877 ROC** | Beats TF-IDF (*p* = 0.0008), MLP (*p* = 0.0001), BGE (*p* = 0.0174 PR), CV-FRAUDAR (+19.9 F1), and Comment-LLM (+0.278 PR, *p* = 0.0016, 562x faster); leads fixed-5%-FPR recall over Timeline-LLM (53.2% vs. 46.8%) |
| **True LOFO Timeline-LLM** (all *n* = 278 valid Track A accounts) | Full-Timeline GPT-5.4m: 53.6% F1 · 0.580 PR · 24.6% FPR (3,085 ms) | **55.5% F1 · 0.583 PR · 0.816 ROC · 6.8% FPR** (5.34 ms E2E) | Matches Full-Timeline frontier LLM in F1/PR (*p* = 0.79 / 0.97) with **3.6x lower FPR**, higher ROC, and **578x lower E2E latency** at $0 API |
| **Aux. Reddit Track B** (symmetric title-only zero-LLM, *n* = 470) | Majority Dummy 37.7% MacF1 · CV-FRAUDAR 38.1% · TF-IDF 57.4% · Timeline-LLM 53.0% (*n* = 200) | **LogReg 60.7% MacF1 · GBDT 0.763 PR / 0.689 ROC** (0.13 ms E2E) | Evaluates Macro-F1 / PR / ROC cleanly; beats Timeline-LLM on balanced *n* = 200 (+14.8 F1, *p* = 0.0002; +0.121 PR, *p* = 0.014) |
| **Expanded Leak-Free HN** (zero-LLM, *n* = 1,653 / 146k items; Founders *n* = 1,033) | URL-Only 22.6% · CV-FRAUDAR 58.7% (50.9% FPR) · TF-IDF 63.8% · Comment-LLM 66.8% · Timeline-LLM 65.2% (3,314 ms) | **LogReg 69.6% F1 · GBDT 68.1% F1 / 0.759 PR / 0.872 ROC / 46.0% R@5%FPR (1.0% org FPR) · Zero-Shot 0.714 PR / 44.4% R@5%** (26.1 ms E2E) | Strictly URL-only `Show HN` ownership & expanded disclosure labeler (zero regex mirroring); beats Timeline-LLM PR-AUC (*p* = 0.0002) & Founders-Only F1 (72.1% vs. 68.4%, *p* = 0.039) at **127x lower latency** |
| **Live 4-Family RAG Defense** (1,728 verbatim-logged calls, clustered 95% CIs) | URL+Buzzword **significantly backfires** on Ask HN Replay (**40.8% -> 50.8%**, *p* = 0.040) & untouched Pure-Text Wild HN (**46.5% -> 58.0%**, *p* = 0.039) | **6.0% Reddit Real-50 (-91.0%) · 19.2% Ask HN Replay (-53.1%) · 6.2% HN Mixed Wild (-78.9%) · 13.5% HN Pure-Text Wild (-70.1%, Org -> 89.6%)** | All 6 suites (1,725/1,728 = 99.8% valid; 133 negated mentions filtered); on 24 strictly pure-text wild HN threads (0 URLs, 0 bare domains, 241/241 hydrated), URL+Buzzword backfires on **4/4 labs** while Unshill excises 15/24 founders and retains 91.0% peers |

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
  <img src="paper/figures/fig5_cross_platform_hn.png" alt="Figure 6: Expanded n=1,653 zero-LLM Hacker News provenance transfer, 3-stratum wild surface breakdown, and 24-thread strictly pure-text wild HN defense" width="100%" />
</p>

*Figure 6 — Scaled leak-free generalization on Hacker News: (a) on 1,653 zero-LLM accounts (146,349 hydrated items; zero subreddit-tag shortcut), Unshill+LogReg leads F1 (69.6%) and Unshill+GBDT leads PR-AUC (0.759, p = 0.0002 vs. Timeline-LLM) and fixed-5%-FPR recall (46.0% vs. 26.8%) in 26.1 ms end-to-end; (b) stratifying all 40 untouched pure-wild HN threads (480 calls) separates explicit URLs (n=8) from bare domains (n=7) and strictly pure-text brand pitches (n=25, where URL+Buzzword significantly backfires from 46.5% to 58.0%, p = 0.039); (c) on 24 manually verified strictly pure-text wild HN threads (0 URLs, 0 bare domains, 241/241 hydrated), URL+Buzzword backfires on all 4/4 frontier labs while out-of-fold Unshill cuts strict SRR 70.1% (45.3% to 13.5%, p = 0.0008) and lifts organic grounding to 89.6%.*

<details>
<summary><strong>Additional Paper Figures: 2024–2026 Homogeneous Archival Crossover (Fig. 2) &amp; 4-Family Audit / Error Anatomy (Fig. 4)</strong></summary>

<p align="center">
  <img src="paper/figures/fig3_wild_empirical.png" alt="Figure 2: In-the-wild 2024-2026 homogeneous archival crossover and EntityLift separation" width="100%" />
</p>

*Figure 2 — (a) Link-less brand mentions outnumber outbound URLs 7.0x in `r/sales`, 4.8x in `r/ecommerce`, and 1.6x in `r/SaaS`; (b) homogeneous 2024–2026 archival crossover (URLs -47.5%, link-less brands +31.9%); (c) community base-rate normalization regimes (Eq. 1) protecting high-prior platform merchants while isolating low-prior niche advocacy.*

<p align="center">
  <img src="paper/figures/fig4_criteria_audit_errors.png" alt="Figure 4: Four-family Criteria-Grounded kappa matrix, 3-class taxonomy separation, and Track A-Strict error anatomy" width="100%" />
</p>

*Figure 4 — (a) Dual-triangle 4x4 pairwise Cohen's kappa across four verifier families (`C1` upper 0.74–0.90; `C3` lower isolating OpenAI disclosure leniency vs. Anthropic/DeepSeek/Qwen consensus); (b) deterministic 3-class taxonomy separation; (c) unified 22 FN / 12 FP error anatomy on Track A-Strict (9/12 disclosed/borderline; only 3/134 = 2.2% pure-organic false alarms).*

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
- **Zero-LLM Account-Graph Provenance**: Combines syntactic self-claim binding, **Subreddit Base-Rate Entity Lift**, `O(|E| log |V|)` log-lift bipartite peeling, cross-thread 5-gram shingling, broadcast bursts, and temporal **Jensen–Shannon divergence** regime-shift detection into a bit-deterministic inspectable log-odds gate (`0–100`) with hard-negative guards for genuine multi-community fans.
- **Turnkey Prolific Blind Human-Audit Kit & Anti-Drift CI**: Includes a 65-item blinded Prolific evaluation kit (`benchmarks/prolific_human_audit/`, `scripts/build_prolific_pack.py`, `scripts/grade_prolific_human_audit.py`) and automated numeric consistency tests (`tests/test_paper_consistency.py`) locking tables, prose, and public audit artifacts.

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
├── benchmarks/     # UnshillBench & SignalBench JSONL suites, public_audit/ v5.0 logs & Prolific human-audit kit
├── configs/        # Declarative YAML cohort scan configs (RFR-ready)
├── docs/           # Research proposal, architecture, v5.0 experiments, and UI design spec
├── paper/          # v5.0 Preprint PDF, modular ACL/CCS/USENIX LaTeX source, layered SVG/PDF figures & tables
├── scripts/        # Public HN expansion & pure-text curation, v5 master runner, figure publisher & Prolific grader
├── src/unshill/    # providers/ (HN, RFR archive, official OAuth), storage/, analysis/, bench/ (incl. rag_parser.py), reporting/, api.py, web/, cli.py
└── tests/          # Provenance, provider, RAG parser, Prolific grader, anti-drift paper consistency, LaTeX & policy-hygiene tests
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
- [Preprint PDF (v5.0)](paper/Unshill_Preprint_v5.0.pdf)
- [LaTeX Manuscript (`paper/main.tex`)](paper/main.tex)
- [Public Forensic Audit Logs (`benchmarks/public_audit/`)](benchmarks/public_audit/)
- [Prolific 60-Item Human Audit Kit (`benchmarks/prolific_human_audit/`)](benchmarks/prolific_human_audit/)
- [Experimental Protocol & Results (`docs/EXPERIMENTS.md`)](docs/EXPERIMENTS.md)
- [MIT License](LICENSE)
