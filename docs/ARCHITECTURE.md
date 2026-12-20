# Unshill Architecture & Data Pipeline

## Layered Architecture (`src/unshill/`)

1. **Pluggable Ingestion Layer (`unshill.providers`)**
   - `EnsembleDataProvider`: Live Reddit collection via `/reddit/subreddit/posts`, `/reddit/post/comments`, and `/reddit/keyword/search` with concurrent comment-tree workers, token redaction, and explicit HTTP error mapping.
   - `ArcticShiftArchiveProvider`: Offline streaming reader for `.jsonl` and `.zst` monthly archive dumps (posts + comments), enabling longitudinal cross-subreddit author graphs and mod-removed post recovery.

2. **Dual-Backend Storage Layer (`unshill.storage`)**
   - `PostgresStore` (`psycopg` v3, JSONB columns, indexed cohort tables): Recommended for multi-window cohort ingestion and interactive workbench queries (`UNSHILL_DATABASE_URL=postgresql://...`).
   - `SQLiteStore` (SQLite WAL mode): Zero-setup local fallback for quick CLI testing and offline archival audits.
   - `open_store(target)` resolves PostgreSQL DSNs vs. SQLite paths transparently and provides deterministic salted hashing (`hash_author`, `anonymize_domain`).

3. **Zero-LLM Analysis & Diagnostic Layer (`unshill.analysis`)**
   - `entities.py`: Link-less commercial brand entity extractor (~120 unambiguous SaaS/marketing/e-com products, case-guarded contextual nouns, and indie launch claims) plus directed competitor churn pair extraction (`from_brand -> to_brand`).
   - `provenance.py`: Deterministic Account-Graph Provenance scorer (`0..100`) and multi-account entity cluster detector tracking undisclosed self-promotion, single-domain/single-brand concentration, cross-thread template duplication, promo-only subreddit ratio, and moderator removal history — calibrated against genuine multi-community fan hard negatives.
   - `signals.py`: Comment-tree signal miner (`churn_intent`, `wtp_signal`, `peer_dissent`) with automated moderator noise filtering.
   - `diagnostic.py`: Single-thread and pasted-transcript diagnostic engine combining thread-local risk signals with cross-thread historical provenance lookups.

4. **Reporting & Interactive Workbench (`unshill.reporting`, `unshill.api`, `unshill.web`)**
   - `render_markdown_report`: Privacy-preserving English Markdown audit report.
   - `render_html_report`: Zero-dependency standalone interactive HTML workbench with base64-inlined `Geist` / `Geist Mono` fonts and anonymized cohort JSON.
   - `unshill serve` (FastAPI + Uvicorn): Live workbench dashboard plus `POST /api/diagnose` supporting both offline snippet diagnostics and live Reddit thread URL auditing.
