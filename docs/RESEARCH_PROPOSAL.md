# Research Proposal: Unshill

> **Archive Note**: Initial project kickoff proposal; superseded in final title, cross-platform Hacker News + Reddit evaluation protocol, and sealed metrics by **Preprint v5.7** ([`README.md`](../README.md), [`docs/EXPERIMENTS.md`](EXPERIMENTS.md), and [`paper/Unshill_Preprint_v5.7.pdf`](../paper/Unshill_Preprint_v5.7.pdf)).

> **Working Title**: *Unshill: Auditing and Defending LLM Market Intelligence Against Undisclosed Astroturfing on Reddit*  
> **Alternative Title**: *Unshilling the Crowd: Account-Graph Provenance Against In-the-Wild UGC Poisoning in LLM Search*  
> **Target Venues**: WWW / KDD / EMNLP (Industry or Findings) / ACL Findings / ICWSM  
> **Compute Profile**: Zero-GPU (offline archive analytics + deterministic graph scoring + API-based LLM evaluation)

---

## 1. Background & Motivation

Search-augmented LLMs (ChatGPT Search, Perplexity, Google AI Overviews) and autonomous market-research agents rely heavily on user-generated content (UGC)—especially Reddit—to answer product comparisons, buyer recommendations, and opportunity-discovery queries.

Recent 2026 security studies demonstrate that even short adversarial text snippets injected into UGC platforms can steer deep-research agents (e.g., *Deep-Research Agents Can Be Poisoned via User-Generated Content*, arXiv:2605.24245; *HAE-GEO*, arXiv:2609.06027). Meanwhile, text-only defenses (perplexity filters, AI-text classifiers) fail against fluent, persona-aligned promotional comments that mimic organic community norms.

Two critical gaps remain largely unexplored in current literature:
1. **In-the-Wild Commercial Audit**: How prevalent is undisclosed promotional astroturfing across active commercial/SaaS subreddits in 2025–2026, and how frequently do off-the-shelf LLM search and market-research agents absorb those promoted claims as organic user consensus?
2. **Non-Text Provenance & Comment-Tree Defense**: While an LLM can imitate human phrasing effortlessly, it cannot easily forge a multi-year organic cross-subreddit behavioral graph or erase peer dissent inside nested comment trees.

---

## 2. Core Research Questions (RQ1–RQ4)

- **RQ1 (In-the-Wild Prevalence & Taxonomy)**: What is the empirical prevalence, temporal trend, and tactic distribution of undisclosed self-promotion and coordinated astroturfing across high-commercial-intent Reddit communities (`r/SaaS`, `r/Entrepreneur`, `r/marketing`, `r/sales`, `r/ecommerce`, etc.)?
- **RQ2 (Downstream LLM Contamination)**: When frontier search/RAG agents answer real buyer-intent and market-opportunity queries over these threads, how often do undisclosed promotional comments distort top recommendations or induce hallucinated market opportunities?
- **RQ3 (Account-Graph & Comment-Tree Defense)**: Does a zero-LLM **Account-Graph Provenance Scorer** combined with **Comment-Tree Dissent & Willingness-to-Pay (WTP) Modeling** outperform text-only AI detectors and LLM-as-a-Judge baselines in filtering promotional noise and extracting verifiable competitor churn / opportunity signals?
- **RQ4 (Ablation & Hard-Negative Robustness)**: What is each module's marginal contribution, and how effectively does the graph scorer separate *undisclosed promotional accounts* from *genuine loyal fans* (hard negatives)?

---

## 3. Ground-Truth Construction Strategy (Avoiding Subjective Labeling)

To avoid circular or subjective "shill" accusations, UnshillBench builds ground truth from three verifiable empirical anchors combined with double-blind human adjudication (Cohen's κ):

1. **Undisclosed Founder Self-Promotion (High-Precision Anchor)**: Accounts that explicitly claim ownership of Product X in one thread (e.g., *"I built X"*, *"Launching my tool X"*) and subsequently recommend Product X in third-party advice threads *without disclosing affiliation*.
2. **Moderator-Removed Promotional Content**: Posts/comments retained in offline archives with explicit removal metadata (`removed_by_category = moderator / automod_filtered`) matching commercial solicitation rules.
3. **Coordinated Promotion Clusters**: Multiple accounts exhibiting synchronized bursts, high domain-mention Herfindahl concentration (HHI), and cross-subreddit copy similarity targeting the same niche domain.
4. **Hard Negatives (Genuine Advocates)**: Passionate real users who frequently recommend established open-source/dev tools while maintaining broad, organic multi-year activity across unrelated communities and balanced pros/cons discussion.

---

## 4. Policy-Compliant Cross-Platform Data Strategy

- **Open Public Hacker News Track**: Public Hacker News Algolia API (`HackerNewsAlgoliaProvider`) covering commercial `Show HN` founders, `Ask HN` buyer threads, and 100% reproducible live audits with zero authentication or scraping barriers.
- **Institutional Reddit for Researchers (RFR) Track**: Official *Reddit for Researchers (RFR)* BigQuery archive ingestion (`RFRArchiveProvider` streaming `.jsonl`/`.jsonl.gz`/`.zst`/`.parquet`) alongside user-provided official OAuth2 credentials (`OfficialRedditOAuthProvider`), with zero unofficial third-party scrapers and zero raw Reddit data redistribution.

---

## 5. Planned 7-Section Paper Outline

1. **Abstract & Introduction (~1.5 pp)**: Figure 1 side-by-side real (anonymized) case showing a fluent Reddit recommendation echoed by an LLM vs. its exposed account-graph provenance; 3 falsifiable contributions.
2. **Related Work (~0.75 pp)**: Synthetic UGC/GEO poisoning vs. social bot/MGT detection vs. LLM market-research agents (positioning table).
3. **Problem Formulation & Threat Model (~1.0 pp)**: Formalization of comment tree $T$, heterogeneous author-subreddit-domain graph $G = (U, S, D, E)$, and objective risk categories.
4. **In-the-Wild Empirical Audit (~2.0 pp)**: Answers RQ1 & RQ2 across 6–10 commercial subreddits.
5. **The Unshill Framework (~2.0 pp)**: Account-Graph Provenance Scorer + Comment-Tree Dissent/Churn/WTP Miner + Evidence-Grounded Verifier.
6. **Experiments, Ablations & Error Analysis (~2.5 pp)**: Answers RQ3 & RQ4 on `UnshillBench`, including false-positive analysis on hard-negative loyal fans and aged purchased-account failure cases.
7. **Limitations & Ethics Statement (~0.5 pp)**: Passive observation only, salted one-way username hashing, small-vendor anonymization, and language/platform scope boundaries.
