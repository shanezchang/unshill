# Unshill v4.3 Public Forensic Audit Artifacts

This directory contains strictly **public, zero-Reddit-PII** audit artifacts corresponding to **Unshill Preprint v4.3**:

- `v4_3_results.json`: Single-source-of-truth aggregate metrics across all Reddit Track A, Track B, Hacker News (`n=513` + Founders-Only `n=333`), ablations, adaptive camouflage stress, and all five full-log multi-family RAG suites (`1,440` calls).
- `hn_pure_wild_v43_rag_logs.json`: All `192` complete verbatim LLM outputs and deterministic `rag_parser.py` classifications for the `16` untouched Pure-Wild Hacker News threads (public Algolia API; zero synthetic text/brands/splicing).
- `ask_hn_controlled_replay_v43_rag_logs.json`: All `360` complete verbatim LLM outputs and `rag_parser.py` classifications for the `30` username-stripped Ask HN Controlled Pitch Injection + Real-Founder OOF Replay threads.

Out of respect for Reddit's Public Content Policy, verbatim Reddit-derived transcripts (`reddit_ctrl_geo12_v43.json`, `reddit_real50_v43.json`, `reddit_pure_wild_v43.json`) and raw Reddit text/IDs are **not redistributed** in this public repository; institutional researchers holding official *Reddit for Researchers (RFR)* access can reproduce them via `RFRArchiveProvider`.
