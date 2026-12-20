# Unshill Architecture & Data Pipeline

## Layered Pipeline

1. **Pluggable Ingestion Layer (`unshill.providers`)**
   - `EnsembleDataProvider`: Live Reddit collection via `/reddit/subreddit/posts`, `/reddit/post/comments`, and `/reddit/keyword/search`. Enforces strict token redaction and status-code mapping (`429` rate limit, `493/495` quota exhausted, `491/492` disabled).
   - `ArcticShiftArchiveProvider`: Offline streaming reader for `.jsonl` and `.zst` monthly archive dumps (posts + comments), enabling full cross-subreddit author graphs and mod-removed post recovery with zero API fragility.
   - Planned: `RedditOAuthProvider` (official 100 req/min free tier) and cross-platform adapters (HN / G2 / GitHub Discussions).

2. **Canonical Local Storage (`unshill.store`)**
   - SQLite in WAL mode (`posts`, `comments`, `author_stats`, `audit_runs`, `signals`) for zero-setup open-source usage.
   - Every item stores canonical `id`, `parent_id`, `link_id`, `subreddit`, `author`, `created_utc`, `score`, `body`, `permalink`, `removed_by_category`, and extracted normalized domains.
   - `hash_author(username, salt)` provides deterministic one-way anonymization for `UnshillBench` exports.

3. **Zero-LLM Account-Graph Provenance Engine (`unshill.graph.provenance`)**
   - Computes transparent, deterministic risk features per author from all locally indexed threads:
     - `promo_sub_ratio`: fraction of activity concentrated in commercial/promotion subreddits.
     - `domain_hhi` & `top_domain_share`: Herfindahl-Hirschman concentration of non-generic outbound domains.
     - `undisclosed_self_promo`: cross-thread match where an author claimed ownership of a brand/domain in a launch post (`"I built ..."`) and later recommended it in an advice thread without disclosure.
     - `template_duplication_ratio`: normalized shingle similarity across comments in distinct threads.
     - `activity_span_days` & `auto_handle_pattern`: burst lifespan and default handle indicator (used only as weak secondary signal, never standalone).
   - Produces an explainable `authenticity_score` (`0..100`) and structured `flags` list.

4. **Comment-Tree Signal Miner (`unshill.miner.tree`)**
   - Reconstructs parent-child reply chains from nested Reddit listings.
   - Extracts **peer-dissent edges** (child replies calling out promotion, pricing traps, or counter-evidence), **competitor churn mentions** (`switched from X to Y`, `alternative to X`), and **WTP indicators** (team size, budget, active paid subscription vs. free-tier complaint).

5. **Delivery Surfaces (MVP → v0.2)**
   - CLI (`unshill doctor`, `unshill ingest`, `unshill audit`).
   - Planned v0.2: `unshill report` (single-file interactive HTML war-room) and `unshill mcp` + `SKILL.md` for Agent-Native tool use.
