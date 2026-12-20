# AGENTS.md — Unshill Repository Rules

1. **Strict English-only policy**: Every tracked file in this repository (code, docs, UI, tests, commit messages) must remain 100% English. Verified automatically by `tests/test_repo_hygiene.py`.
2. **Zero plaintext secrets**: Never commit API tokens, OAuth secrets, `.env` files, or raw query URLs containing `?token=...`. Providers must read credentials strictly from environment variables and redact tokens from error messages and HTTP logs.
3. **Zero raw scraped PII in Git**: `data/`, `outputs/`, `*.db`, `*.jsonl`, `*.zst`, and `*.parquet` are gitignored. Any public report, screenshot, or benchmark fixture must apply salted one-way hashing (`hash_author`) to ordinary usernames and anonymize small commercial vendors.
4. **Storage backends**: Supports both PostgreSQL 17+ (`UNSHILL_DATABASE_URL=postgresql://...`, default local dev DB `postgresql://unshill:unshill@localhost:5432/unshill`) and zero-setup SQLite WAL (`data/unshill.db`). Keep both backends parity-tested via `unshill.storage.open_store`.
5. **Passive defense only**: Never add automated posting, commenting, voting, or spam/marketing features to this repository.
6. **Scientific rigor over hype**: Every heuristic or provenance score must emit transparent, reproducible feature values and be validated against hard negatives (genuine passionate fans of popular tools) as well as high-precision positive anchors.
7. **Toolchain**: Python >= 3.11 managed via `uv`; run `uv run ruff check .` and `uv run pytest -v` before committing.
