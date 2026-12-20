# AGENTS.md — Unshill Repository Rules

1. **Zero plaintext secrets**: Never commit API tokens, OAuth secrets, `.env` files, or raw query URLs containing `?token=...`. Providers must read credentials strictly from environment variables and redact tokens from error messages and HTTP logs.
2. **Zero raw scraped PII in Git**: `data/`, `outputs/`, `*.db`, `*.jsonl`, `*.zst`, and `*.parquet` are gitignored. Any public benchmark fixture exported for `UnshillBench` must apply salted one-way hashing (`store.hash_author`) to ordinary usernames and anonymize small commercial vendors.
3. **Passive defense only**: Never add automated posting, commenting, voting, or spam/marketing features to this repository.
4. **Scientific rigor over hype**: Every heuristic or provenance score must emit transparent, reproducible feature values and be validated against hard negatives (genuine passionate fans of popular tools) as well as high-precision positive anchors (undisclosed founder self-promotion, mod-removed spam, coordinated clusters).
5. **Toolchain**: Python >= 3.11 managed via `uv`; run `uv run pytest` and `uv run ruff check .` before committing.
