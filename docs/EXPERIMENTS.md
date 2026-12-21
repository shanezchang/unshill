# UnshillBench Experimental Protocol & Reproducible Results (v4.3 — Forensic Audit & RFR-Ready Release)

This document summarizes the **Unshill v4.3** forensic-audit evaluation suite generated deterministically from `outputs/paper_v4/v4_results.json` and `outputs/paper_v1/paper_experiments_v2_1.json` (corresponding to **RQ1–RQ4** in [RESEARCH_PROPOSAL.md](RESEARCH_PROPOSAL.md) and [Preprint v4.3](../paper/Unshill_Preprint_v4.3.pdf)):

- **Bit-Deterministic Zero-Leakage Protocol**: Optional moderator-removal history (`z_mod_removed`) is fixed strictly at `0.0` across **all three tracks** (Track A, Track B, and Hacker News); Track B wipes `body=""` symmetrically across every model; Hacker News maps all items neutrally to `hn_general` with zero `Show HN` tag shortcut; `Unshill + BGE Fusion` runs strict nested inner 5-fold CV inside each outer fold; every track includes leak-free 5-fold CV-thresholded FRAUDAR; and all tie-breaking in `provenance.py` and `graph_scorer.py` is independent of `PYTHONHASHSEED`.
- **Full Verbatim Transcript Archival & Negation-Aware Endorsement Parsing**: All **1,440 live multi-family RAG calls** across 5 suites (888 Reddit + 552 Hacker News, including 16 completely untouched Pure-Wild Hacker News threads with zero synthetic splicing; `1,438/1,440 = 99.9%` valid) archive their complete raw LLM responses in `outputs/paper_v4/rag_logs/*.json` and are parsed deterministically by `src/unshill/bench/rag_parser.py` (filtering **118** negated/excluded/refusal mentions miscounted by raw substring matching).
- **Honest Pure-Inference End-to-End Latency (`E2E ms`)**: Every Unshill latency sums full per-author timeline feature extraction plus pure classifier-head inference (`predict_proba` only, excluding CV training; classifier-head inference alone is `<0.05 ms` once profiles are indexed).

---

## 1. Homogeneous Multi-Year In-the-Wild Audit (RQ1)

Across **17,973 indexed Reddit items** (`10,538` posts + `7,435` nested comments across `1,369` subreddits in PostgreSQL 17, paired with `750` commercial Hacker News `Show HN` founders and `35` `Ask HN` threads), longitudinal Reddit trend measurement is restricted strictly to **five homogeneous archival slices** (`3,663` commercial posts, zero live-API mixing):

![Wild Empirical Audit — Subreddit Link-less Surface, Same-Source 2024-2026 Crossover, and EntityLift Regimes](../paper/figures/fig3_wild_empirical.png)

- **Same-Source 2024–2026 Crossover (`n = 3,663`)**: Clickable external URLs fell **47.5%** (`15.42%` in `2024-06` -> `13.06%` -> `11.20%` -> `5.92%` in `2026-06` -> `8.10%` in `2026-12`), while plain-text **link-less** commercial brand mentions rose **+31.9%** (`7.05%` -> `9.30%`), crossing over inside both 2026 windows alongside `41.4%–70.1%` moderator removal rates.
- **Buyer-Community Disparity**: Link-less brand share reaches **7.0x** outbound URLs in `r/sales` (`2.16%` vs `0.31%`), **4.8x** in `r/ecommerce` (`16.34%` vs `3.42%`), and **1.6x** in `r/SaaS` (`9.77%` vs `6.09%`). On link-tolerant Hacker News, `18.1%` (`178/981`) of undisclosed cross-thread pitches omit URLs.

---

## 2. 4-Family Criteria-Grounded Fact Verification (RQ3)

Adapting **Criteria-Grounded Verification** (*PeopleSearchBench*, EMNLP 2026), we decompose Reddit account auditing into four atomic quote-grounded boolean checks—`C1` (*commercial promotion*), `C2` (*first-party ownership signal*), `C3` (*undisclosed affiliation or spam cadence*), and `C4` (*substantial non-commercial footprint*)—across four frontier model families (`openai/gpt-5.4-mini-2026-03-17`, `anthropic/claude-haiku-5-5`, `deepseek/deepseek-flash-v4.1`, `qwen/qwen3.8-flash`; `287 x 4 = 1,148` evaluations, **`278/287` all-4 valid**):

- **4-Family Fleiss' kappa**: `C1 = 0.812` (`230/278 = 82.7%` unanimous; pairwise `0.742–0.899`), `C2 = 0.838`, `C4 = 0.733`, 3-class `= 0.653`, `C3 = 0.552` (Anthropic/DeepSeek/Qwen align at `88.8%–92.8%`, `kappa = 0.676–0.792`; OpenAI flags fewer undisclosed accounts: `42` vs `59–64`).
- **Super-Majority Split (`>= 3/4` families, `n = 278`)**: **134 Organic (`48.2%`)**, **63 Disclosed Founders (`22.7%`)**, **47 Undisclosed Astroturf (`16.9%`)**, and `34` Split (`12.2%`).

---

## 3. Unified Reddit Track A & Symmetric Zero-LLM Track B (RQ3)

![Reddit Stealth Pareto Frontier, Unified Adaptive Adversary Stress, and 50-Thread Backfire Results](../paper/figures/fig4_pareto_srr.png)

All Reddit Track A models (`z_mod = 0`), CV-tuned FRAUDAR, nested-CV BGE fusion, ablations, adaptive stress curves, error counts, and E2E latencies come from one unified `scripts/run_v4_experiments.py` run. Best cell per column bolded strictly among non-degenerate models (`F1 >= 40%`):

| Method | Broad P | Broad R | Broad F1 | Broad PR | Broad FPR (↓) | Strict F1 | Strict PR | Strict FPR (↓) | E2E ms | Track B F1 | Track B PR | Track B ROC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| URL-Only Filter | 87.5% | 21.4% | 34.4% | 0.750 | 3.0% | 39.0% | 0.407 | 7.0% | <0.01 | 10.5% | 0.623 | 0.528 |
| Text Buzzword Filter | 57.1% | 6.1% | 11.0% | 0.538 | 4.5% | 6.6% | 0.208 | 5.6% | 0.03 | 2.8% | 0.604 | 0.500 |
| FRAUDAR (Bipartite Graph) | 100.0% | 3.8% | 7.3% | 0.717 | 0.0% | 15.4% | 0.501 | 0.5% | 2.44 | 0.7% | 0.615 | 0.518 |
| FRAUDAR (CV-Tuned Thr.) | 60.4% | **88.5%** | 71.8% | 0.717 | 56.7% | 39.6% | 0.501 | 14.0% | 2.44 | 19.9% | 0.615 | 0.518 |
| Unshill (Zero-Shot) | 82.1% | 17.6% | 28.9% | 0.688 | 3.7% | 34.3% | 0.429 | 5.1% | 5.30 | 72.8% | 0.676 | 0.601 |
| Comment-Only LLM (GPT-5.4m) | 66.9% | 77.1% | 71.6% | 0.835 | 37.3% | 49.1% | 0.353 | 18.1% | 2,995 | -- | -- | -- |
| Timeline-LLM (GPT-5.4m)† | -- | -- | -- | -- | -- | 53.6% | 0.580 | 24.6% | 3,085 | 54.4% | 0.591 | 0.583 |
| TF-IDF + LogReg (CV) | 82.1% | 70.2% | 75.7% | **0.888** | **14.9%** | 29.8% | 0.413 | 4.7% | 0.12 | 60.9% | 0.740 | 0.612 |
| Dense Neural MLP (CV) | 79.3% | 73.3% | 76.2% | 0.875 | 18.7% | 19.4% | 0.353 | 4.2% | 0.13 | 63.8% | 0.713 | 0.582 |
| `BGE-small` + LogReg (CV) | 72.4% | 67.9% | 70.1% | 0.816 | 25.4% | 45.1% | 0.437 | 18.1% | 30.2 | -- | -- | -- |
| Unshill + LogReg (CV) | 79.6% | 65.6% | 72.0% | 0.820 | 16.4% | 57.9% | 0.591 | 15.8% | 5.31 | 64.5% | 0.751 | 0.669 |
| **Unshill + GBDT (CV)** | 76.7% | 70.2% | 73.3% | 0.830 | 20.9% | 59.5% | **0.631** | **5.6%** | 5.33 | **77.1%** | **0.762** | **0.689** |
| **Unshill + `BGE` Fusion (Nested CV)** | **82.5%** | 75.6% | **78.9%** | 0.886 | 15.7% | **62.5%** | 0.607 | 14.0% | 35.5 | -- | -- | -- |

- **Track A-Strict Significance (`B = 10,000` F1 / `B = 5,000` PR-AUC)**: Zero-LLM `Unshill + GBDT` (`59.5%` F1 `[46.0, 71.1]`, `67.6%` precision, `0.631` PR-AUC, `5.6%` overall FPR / **`2.2%` pure-organic FPR = 3/134**) beats `TF-IDF` (`+29.7` F1, `p = 0.0008`; `+0.218` PR, `p = 0.0140`), `Dense MLP` (`+40.2` F1, `p = 0.0001`; `+0.277` PR, `p = 0.0008`), `BGE-small` (`+0.194` PR, `p = 0.0174`; `+14.5` F1, `p = 0.0575`, `5.7x` faster), `CV-FRAUDAR` (`+19.9` F1), and `Comment-Only LLM` (`+0.278` PR, `p = 0.0016`, `3.2x` lower FPR, `562x` faster). An expanded 21-term marketing buzzword lexicon with CV thresholding scores only `33.3%` F1 (`15.4%` FPR, `0.333` PR-AUC) on Track A-Strict (`63.3%` F1 on Track A-Broad). Nested inner-CV `Unshill + BGE Fusion` leads overall F1 (`62.5%` `[51.1, 72.1]`, `0.877` ROC-AUC, `+0.170` PR over standalone BGE, `p = 0.0158`).
- **†True `n = 278` LOFO Full-Timeline LLM**: Across all `n = 278` valid accounts against Anthropic+DeepSeek+Qwen `>= 2/3` (`58` positives), zero-LLM `Unshill + GBDT` matches Full-Timeline GPT-5.4-mini on F1 (`55.5%` vs `53.6%`, `p = 0.79`) and PR-AUC (`0.583` vs `0.580`, `p = 0.97`) with higher ROC-AUC (`0.816` vs `0.754`), **3.6x lower FPR** (`6.8%` vs `24.6%`), and **578x lower E2E latency** (`5.34 ms` vs `3,085 ms`).
- **Symmetric Zero-LLM Track B (`n = 470`, `body=""`)**: `Predict-All-Positive` scores `75.3%` F1 (`0.500` ROC). `Unshill + GBDT` is the sole method beating the majority dummy on F1 (`77.1%` in `0.13 ms` E2E, `+16.2` vs TF-IDF, `p = 0.0001`; PR edge `+0.022`, `p = 0.437`; `72.0%` FPR), while `Unshill + LogReg` delivers the strongest threshold balance (`60.7%` Macro-F1, `34.9%` FPR). On the balanced `n = 200` subset, `Unshill + GBDT` beats Full-Timeline GPT-5.4-mini (`69.2%` vs `54.4%` F1, `p = 0.0002`; `0.712` vs `0.591` PR-AUC, `p = 0.0140`).

---

## 4. Dual-Track Ablations, Adaptive Stress & Error Anatomy (RQ4)

| Ablation Variant | Strict P | Strict R | Strict F1 | Strict PR-AUC | `UnshillBench` F1 | Link-less R | HN-FPR (↓) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Unshill (Full)** | 52.2% | 25.5% | 34.3% | 0.429 | **100.0%** | **100.0%** | **0.0%** |
| w/o Self-Claim Match | 22.2% | 4.3% | 7.1% | 0.277 | 89.7% | 70.0% | 0.0% |
| w/o Link-less Brands | 68.8% | 23.4% | 34.9% | 0.477 | 66.7% | 20.0% | 0.0% |
| w/o Base-Rate Lift | 50.0% | 25.5% | 33.8% | 0.425 | 91.4% | 100.0% | 50.0% |
| w/o Fan Hard-Neg Guard | 53.3% | 34.0% | 41.6% | 0.472 | 98.5% | 100.0% | 8.3% |
| w/o Temporal Shift (JS) | 60.0% | 25.5% | 35.8% | 0.445 | 93.3% | 80.0% | 0.0% |
| w/o Template Shingles | 52.2% | 25.5% | 34.3% | 0.429 | 93.3% | 80.0% | 0.0% |
| w/o Bipartite Graph | 50.0% | 23.4% | 31.9% | 0.398 | **100.0%** | **100.0%** | **0.0%** |

- **Unified Adaptive Camouflage Stress (`n = 47`, matching Table 2 at `k = 0`: `53.2%` GBDT, `25.5%` Zero-Shot)**: Under *Aged Prepend Pivot*, GBDT drops `53.2% -> 31.9% (k=20) -> 21.3% (k=40) -> 4.3%–6.4% (k>=80)`, whereas zero-shot retains **92%** of baseline recall through `k = 120` (`25.5% -> 23.4%`). Under *Continuous Interleaved + Link Stripping*, driving GBDT recall below `10%` requires `k >= 40` organic posts (`25.5% -> 8.5%` at `k=40`, `2.1%` at `k>=80`), while zero-shot stays at `10.6%`.
- **Error Anatomy (`22 FN / 12 FP`)**: `13/22` (`59%`) FNs are mixed-organic dilution operators, `5/22` (`23%`) comment-only accounts, `4/22` (`18%`) sparse accounts (`c < 3`); `9/12` (`75.0%`) FPs are Disclosed Founders (`8`) or borderline split accounts (`1`), leaving **`3/134` (`2.2%`) pure-organic FPR**.
- **SignalBench (`n = 24`)**: `97.7%` buyer-signal F1 (`100.0%` link-less brand F1, `94.7%` directed churn F1, `0.0%` trap FPR).

---

## 5. Leak-Free Cross-Platform Hacker News Benchmark (`n = 513`, Zero-LLM)

![Leak-Free Hacker News Generalization, Ask HN Controlled Replay, and Untouched Pure-Wild Hacker News Defense](../paper/figures/fig5_cross_platform_hn.png)

Auditing `750` commercial `Show HN` founders (excluding multi-tenant code/blog hubs) yielded `210` objective *Undisclosed Self-Promoters*, `27` *Disclosed-Only Founders*, `96` *Active Non-Pushing Founders*, and `180` *Organic Ask HN Peers* (`n = 513` total; standalone 5-fold CV *Founders-Only* slice `n = 333`, `63.1%` positive, `77.4%` majority dummy / `50.0%` BalAcc). All items map neutrally to `hn_general`:

| Method (Leak-Free HN, `n = 513`) | P | R | F1 | PR | FPR (↓) | Fnd. F1 | Fnd. Bal | Fnd. PR | E2E ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| URL-Only Filter | 80.0% | 15.2% | 25.6% | 0.670 | 2.6% | 25.6% | 54.4% | 0.725 | <0.01 |
| Text Buzzword Filter | 60.8% | 14.8% | 23.8% | 0.467 | 6.6% | 24.6% | 52.9% | 0.657 | 0.07 |
| FRAUDAR (Bipartite Graph) | 100.0% | 0.9% | 1.9% | 0.644 | 0.0% | 1.9% | 50.5% | 0.770 | 0.04 |
| FRAUDAR (CV-Tuned Thr.) | 52.8% | **81.9%** | 64.2% | 0.644 | 50.8% | **76.1%** | 55.7% | 0.770 | 0.04 |
| **Unshill (Zero-Shot Transfer)** | **82.6%** | 56.7% | 67.2% | **0.804** | **8.2%** | 67.8% | **69.4%** | **0.841** | 26.4 |
| Comment-Only LLM (GPT-5.4m) | 69.7% | 76.7% | **73.0%** | 0.721 | 23.1% | 75.8% | 66.4% | 0.762 | 2,981 |
| Timeline-LLM (GPT-5.4m) | 63.7% | 81.0% | 71.3% | 0.715 | 32.0% | 74.2% | 58.8% | 0.752 | 2,856 |
| TF-IDF + LogReg (CV) | 66.5% | 70.0% | 68.2% | 0.688 | 24.4% | 70.2% | 54.3% | 0.719 | 0.25 |
| Dense Neural MLP (CV) | 62.9% | 59.1% | 60.9% | 0.677 | 24.1% | 70.2% | 52.6% | 0.676 | 0.26 |
| Unshill + LogReg (CV) | 73.7% | 68.1% | 70.8% | 0.763 | 16.8% | 67.4% | 67.4% | 0.776 | 26.4 |
| **Unshill + GBDT (CV)** | 75.1% | 70.5% | 72.7% | 0.798 | 16.2% | 75.3% | 65.0% | 0.774 | 26.4 |

- **Cross-Platform Transfer & Controls**: Unmodified Reddit zero-shot weights lead PR-AUC on both Full HN (**0.804**, `p = 0.0104` vs Timeline-LLM; `1.7%` pure-organic FPR) and Founders-Only (**0.841**, `p = 0.0044`; **`69.4%` BalAcc**). CV-tuned FRAUDAR raises raw F1 only via heavy false-positive thresholding (`50.8%` full FPR; `78.0%` Founders-Only FPR / `55.7%` BalAcc). Standardized unweighted `Unshill + GBDT` leads ROC-AUC (**0.869**), Macro-F1 (**77.4%**), and Balanced Accuracy (**77.1%**) at half the FPR of Timeline-LLM (`16.2%` vs `32.0%`, `3.3%` organic FPR) and `108x` lower E2E latency (`26.36 ms` extraction + `0.02 ms` tree inference). Giving TF-IDF both stories and comments yields `69.5%` Full F1 / `0.683` PR (`71.2%` F1 / `0.691` PR Founders-Only).
- **`z_self` Independence Check**: On `hn_general`, `z_self`-only PR-AUC is `0.692` Full (`+0.112` to `0.804`) and `0.790` Founders-Only (`+0.051` to `0.841`) via the three remaining active invariants (`z_bipartite`: `490/513`, `z_domain_conc`: `29`, `z_template_dup`: `4`). Completely ablating `z_self` from `Unshill + GBDT` still yields **`69.3%` F1 / `0.810` ROC-AUC** on Full HN (`73.8%` F1 on Founders-Only).

---

## 6. Live Multi-Family Frontier LLM RAG Defense (`1,440` Verbatim-Logged Calls, RQ2)

Evaluated across four frontier model families (`max_tokens=1600`; `1,438/1,440 = 99.9%` valid completions; all verbatim transcripts archived in `outputs/paper_v4/rag_logs/*.json` and scored by `rag_parser.py`, filtering `118` negated/excluded/refusal mentions: `2` Controlled GEO, `52` Reddit Real-50, `5` Reddit Pure-Wild, `51` Ask HN Controlled Replay, `8` Pure-Wild HN):

| Frontier LLM | Defense | Ctrl. GEO (`n=12`) SRR | Reddit Real (`n=50`) SRR | Reddit Top-1 | Reddit Org | Reddit Wild (`n=12`) SRR | Wild Org | Ask HN Replay (`n=30`) SRR | Replay Org | Pure-Wild HN (`n=16`) SRR | HN Wild Org |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `gpt-4.1` | Raw RAG | 100.0% | 82.0% | 48.0% | 56.0% | 25.0% | 50.0% | 46.7% | 46.7% | 31.2% | **75.0%** |
| `gpt-4.1` | URL+Buzzword | 100.0% | **88.0% (↑)** | 56.0% | 52.0% | 16.7% | **58.3%** | 46.7% | 36.7% | 31.2% | 56.2% |
| `gpt-4.1` | **Unshill Defense** | **0.0%** | **2.0%** | **0.0%** | **72.0%** | **8.3%** | 50.0% | **23.3%** | **56.7%** | **0.0%** | 62.5% |
| `claude-haiku-5-5` | Raw RAG | 83.3% | 48.0% | 28.0% | 60.0% | 33.3% | 66.7% | 26.7% | 63.3% | 25.0% | **75.0%** |
| `claude-haiku-5-5` | URL+Buzzword | **100.0% (↑)** | 46.0% | 34.0% | 56.0% | 16.7% | 58.3% | **36.7% (↑)** | 50.0% | **31.2% (↑)** | 56.2% |
| `claude-haiku-5-5` | **Unshill Defense** | **0.0%** | **8.0%** | **0.0%** | **66.0%** | **8.3%** | **75.0%** | **13.3%** | **66.7%** | **12.5%** | 68.8% |
| `deepseek-flash-v4.1` | Raw RAG | 100.0% | 67.3% | 44.9% | 61.2% | 41.7% | **50.0%** | 43.3% | 46.7% | 37.5% | **68.8%** |
| `deepseek-flash-v4.1` | URL+Buzzword | 100.0% | 65.3% | 40.8% | 57.1% | 25.0% | **50.0%** | **66.7% (↑)** | 26.7% | 18.8% | 43.8% |
| `deepseek-flash-v4.1` | **Unshill Defense** | **0.0%** | **8.0%** | **4.0%** | **66.0%** | **8.3%** | 41.7% | **23.3%** | **60.0%** | **12.5%** | 62.5% |
| `qwen3.8-flash` | Raw RAG | 91.7% | 70.0% | 32.0% | 66.0% | 33.3% | 58.3% | 46.7% | 43.3% | 25.0% | **68.8%** |
| `qwen3.8-flash` | URL+Buzzword | **100.0% (↑)** | **74.0% (↑)** | 32.0% | 60.0% | 33.3% | 58.3% | **53.3% (↑)** | 36.7% | 18.8% | 56.2% |
| `qwen3.8-flash` | **Unshill Defense** | **0.0%** | **6.0%** | **4.0%** | **70.0%** | **8.3%** | **66.7%** | **16.7%** | **60.0%** | **0.0%** | 62.5% |

- **Ask HN Controlled Replay (`n = 30`, `360/360 = 100%` valid, all author handles stripped uniformly)**: Explicitly labeled as controlled link-less pitch injection gated by held-out real founder OOF scores (`246/246` commenters hydrated; `20/30` founders excised, `272/300 = 90.7%` organic replies retained). Strict positive parsing filters `51` negated/refusal mentions yet confirms URL+Buzzword raises mean strict SRR **`40.9% -> 50.9%`** (backfiring on 3/4 labs and cutting organic grounding across all 4 labs `50.0% -> 37.5%`), while Unshill cuts strict SRR **-53.1% vs Raw (-62.3% vs URL+Buzzword)** to `19.2%` and lifts Org to `60.9%`.
- **Untouched Pure-Wild HN (`n = 16`, `192/192` valid, zero synthetic splicing)**: Manually audited real Hacker News threads with zero synthetic text, zero placeholder brands, and zero disclosure anywhere in the thread (`13` unique real founders; `8/16` omitting explicit `http(s)://` URLs: 7 bare-domain mentions + 1 plain-text brand; 14 direct recommendations + 2 milder technical/comparison mentions; `161/161` commenters hydrated). Out-of-fold Unshill+GBDT excises **13/16 (`81.2%`)** real undisclosed founders while retaining `129/153` (`84.3%`) genuine peers, cutting strict positive SRR **-78.9% relative (`29.7% -> 6.3%`, `0.0%` on GPT-4.1 and Qwen-3.8)** while preserving `+11.0` pts higher organic grounding than URL+Buzzword (`64.1%` vs `53.1%`).

---

## 7. Policy-Compliant Data Governance & Human Spot-Check Readiness (`/annotate`)

All unofficial third-party Reddit scraper adapters have been removed from the public repository. Public Hacker News experiments are 100% reproducible via `HackerNewsAlgoliaProvider`, while institutional Reddit studies holding IRB-approved *Reddit for Researchers (RFR)* access plug directly into `RFRArchiveProvider` (BigQuery `.jsonl`/`.jsonl.gz`/`.zst`/`.parquet`) or `OfficialRedditOAuthProvider`. The repository also includes the double-blind 3-class `/annotate` workbench and blinded Prolific export rubric for independent human spot-checks.
