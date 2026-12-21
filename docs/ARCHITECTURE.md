# Unshill Architecture & Data Pipeline

## Layered Architecture (`src/unshill/`)

1. **Policy-Compliant Pluggable Provider Layer (`unshill.providers`)**
   - `HackerNewsAlgoliaProvider`: Open, zero-auth live provider backed by the public Hacker News Algolia API (`hn.algolia.com/api/v1`), covering `Ask HN` / `Show HN` story listings, full nested comment trees, and author timelines for 100% reproducible live audits.
   - `RFRArchiveProvider` (`LocalArchiveProvider`): Plug-and-play streaming reader for authorized **Reddit for Researchers (RFR)** BigQuery exports (`.jsonl`, `.jsonl.gz`, `.zst`, `.parquet`) and peer-reviewed local academic archives, supporting institutional IRB-approved Reddit replication without third-party scrapers.
   - `OfficialRedditOAuthProvider`: Read-only OAuth2 adapter targeting `https://oauth.reddit.com` strictly when the user supplies officially authorized Reddit Data API credentials (`REDDIT_CLIENT_ID`, `REDDIT_CLIENT_SECRET`, `REDDIT_USER_AGENT`).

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
   - `unshill serve` (FastAPI + Uvicorn): Live workbench dashboard plus `POST /api/diagnose` supporting offline transcript diagnostics, live public Hacker News story auditing (`mode="hn_story"`), and official OAuth-authorized Reddit auditing.
