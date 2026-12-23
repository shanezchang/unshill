"""Standalone offline reproduction of the public zero-LLM Hacker News benchmark (Table 5).

Requires zero Reddit credentials, zero PostgreSQL database, and zero LLM API keys.
First unpack the frozen public Hacker News corpus via:
    uv run python benchmarks/public_audit/hn_datasets/unpack_hn_datasets.py
Then run:
    uv run --extra research python scripts/reproduce_public_hn_offline.py
"""

from __future__ import annotations

import json
import pathlib
import sys
import time
from decimal import ROUND_HALF_UP, Decimal

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "src"))

import run_v4_experiments as v4
import run_v5_experiments as v5

from unshill.config import ProvenanceConfig


def main() -> int:
    corpus_path = REPO / "outputs" / "paper_v5" / "hn_expanded_corpus_v5.json"
    if not corpus_path.exists():
        print(f"Missing {corpus_path}. Run benchmarks/public_audit/hn_datasets/unpack_hn_datasets.py first.")
        return 1

    data = json.loads(corpus_path.read_text(encoding="utf-8"))
    accounts = data["accounts"]
    authors = [a["author"] for a in accounts]
    y = np.asarray([1 if a["objective_label"] == "undisclosed_promo" else 0 for a in accounts], dtype=int)
    posts, comments = v4._hn_accounts_to_records(accounts)

    p_by_a: dict[str, list] = {a: [] for a in authors}
    c_by_a: dict[str, list] = {a: [] for a in authors}
    for p in posts:
        if p.author in p_by_a:
            p_by_a[p.author].append(p)
    for c in comments:
        if c.author in c_by_a:
            c_by_a[c.author].append(c)

    print(f"Loaded {len(accounts):,} public HN accounts ({len(posts):,} stories + {len(comments):,} comments)")
    t0 = time.perf_counter()
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cfg = ProvenanceConfig(min_activity=2, flag_score_threshold=75)

    res = v5._inductive_cv_unshill(
        authors,
        y,
        posts,
        comments,
        cfg,
        skf,
        measure_cold_latency=False,
    )

    own_sids = {a: {p.id for p in p_by_a[a]} for a in authors}
    tp_text = [
        "\n".join([c.body[:400] for c in c_by_a[a] if c.link_id not in own_sids[a]][:15])
        for a in authors
    ]
    oof_tfidf = np.zeros(len(authors))
    for tr_idx, te_idx in skf.split(np.zeros(len(authors)), y):
        tf = make_pipeline(
            TfidfVectorizer(max_features=2000, ngram_range=(1, 2), sublinear_tf=True),
            LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000),
        )
        tf.fit([tp_text[i] for i in tr_idx], y[tr_idx])
        oof_tfidf[te_idx] = tf.predict_proba([tp_text[i] for i in te_idx])[:, 1]

    elapsed = time.perf_counter() - t0
    print(f"Completed strictly inductive 5-fold CV in {elapsed:.1f}s\n")
    print(f"{'Model (Full HN n=1,653)':30s} {'F1%':>6s} {'PR':>7s} {'FPR%':>6s} {'R@5%':>6s}")
    print("-" * 60)
    def _r1(val: float) -> str:
        return str(Decimal(f"{val:.6f}").quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))

    def _r3(val: float) -> str:
        return str(Decimal(f"{val:.6f}").quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))

    for name, sc, preds in (
        ("Unshill (Zero-Shot Transfer)", res["oof_zs_prob"], res["oof_zs_pred"]),
        ("TF-IDF + LogReg (CV)", oof_tfidf, (oof_tfidf >= 0.50).astype(int)),
        ("Unshill + LogReg (CV)", res["oof_lr"], (res["oof_lr"] >= 0.50).astype(int)),
        ("Unshill + GBDT (CV)", res["oof_gb"], (res["oof_gb"] >= 0.50).astype(int)),
    ):
        m = v4._exact_metrics(name, [bool(v) for v in y], sc.tolist(), [bool(p) for p in preds], 0.0)
        mf = v5._matched_fpr_operating_points(y, sc)
        print(
            f"{name:30s} {_r1(m['f1'] * 100):>6s} {_r3(m['pr_auc']):>7s} {_r1(m['fpr'] * 100):>6s} {_r1(mf['fpr_5']['recall_pct']):>6s}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
