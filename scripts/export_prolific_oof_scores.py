"""Export frozen strictly inductive Track A-Strict OOF scores for the 60 blinded Prolific cases.

Enables `scripts/grade_prolific_human_audit.py --oof-scores ...` to immediately compute
human-majority-subset detection metrics (F1, Precision, Recall, PR-AUC, FPR) across Unshill
and text/LLM baselines once genuine Prolific annotator responses arrive — with zero Reddit
usernames stored in the exported mapping (keyed strictly by salted_id).
"""

from __future__ import annotations

import collections
import hashlib
import json
import os
import pathlib
import sys
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import run_v4_experiments as v4
import run_v5_experiments as v5

from unshill.config import ProvenanceConfig
from unshill.models import CommentRecord, PostRecord
from unshill.storage import open_store, resolve_database_target

OUT_PATH = pathlib.Path("outputs/paper_v5/prolific_launch_pack/prolific_oof_scores_60.json")
KEY_PATH = pathlib.Path("outputs/paper_v5/prolific_launch_pack/prolific_private_key.json")


def _salted_id(author: str) -> str:
    return hashlib.sha256(f"unshill-v5-prolific:{author}".encode()).hexdigest()[:12]


def main() -> int:
    key_obj = json.loads(KEY_PATH.read_text(encoding="utf-8"))
    target_salted = {
        rec["salted_id"]
        for rec in key_obj["tasks"].values()
        if rec.get("row_type") == "blind_eval" and rec.get("salted_id")
    }

    target = resolve_database_target(
        os.environ.get("UNSHILL_DATABASE_URL", "postgresql://unshill:unshill@127.0.0.1:5432/unshill")
    )
    with open_store(target) as st:
        all_posts = st.list_posts()
        all_comments = st.list_comments()

    live_posts = [
        p.model_copy(update={"removed_by_category": None})
        for p in all_posts
        if p.source_provider in {"ensembledata", "reddit-api", "user-timeline", "rfr-archive", "reddit-oauth"}
    ]
    live_comments = [c.model_copy(update={"removed_by_category": None}) for c in all_comments]
    p_by_a: dict[str, list[PostRecord]] = collections.defaultdict(list)
    c_by_a: dict[str, list[CommentRecord]] = collections.defaultdict(list)
    for p in live_posts:
        p_by_a[p.author].append(p)
    for c in live_comments:
        c_by_a[c.author].append(c)

    fams = ["openai", "anthropic", "deepseek", "qwen"]
    caches = {f: json.loads((v4.V1_DIR / f"v2_cg_cache_{f}.json").read_text(encoding="utf-8")) for f in fams}
    common_authors = sorted(set.intersection(*(set(c.keys()) for c in caches.values())))

    strict_authors: list[str] = []
    strict_y: list[bool] = []
    for a in common_authors:
        vs = [caches[f][a] for f in fams]
        if not all(v.get("valid") for v in vs):
            continue
        c3_v = sum(1 for v in vs if v.get("c1") and v.get("c3"))
        if c3_v >= 3:
            strict_authors.append(a)
            strict_y.append(True)
        elif c3_v <= 1:
            strict_authors.append(a)
            strict_y.append(False)

    y_arr = np.array([1 if y else 0 for y in strict_y], dtype=int)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    bge_res = json.loads((v4.V1_DIR / "v2_cg_bge_results.json").read_text(encoding="utf-8"))
    bge_in = json.loads((v4.V1_DIR / "v2_cg_bge_inputs.json").read_text(encoding="utf-8"))
    bge_strict_map = dict(zip(bge_in["strict"]["authors"], bge_res["strict"]["oof_bge"], strict=True))

    co_dual_cache: dict[str, dict[str, Any]] = json.loads(
        (v5.V4_DIR / "track_a_comment_llm_dual_prob_cache.json").read_text(encoding="utf-8")
    )
    tl_st_cache: dict[str, dict[str, Any]] = json.loads(
        (v5.V4_DIR / "track_a_timeline_llm_cache.json").read_text(encoding="utf-8")
    )

    # Strictly inductive 5-fold CV for Unshill (Zero-Shot, LogReg, GBDT)
    ind = v5._inductive_cv_unshill(
        strict_authors,
        y_arr,
        live_posts,
        live_comments,
        ProvenanceConfig(min_activity=2),
        skf,
        measure_cold_latency=False,
    )

    # Unified-input TF-IDF + LogReg (CV)
    texts = {
        a: " ".join(
            [v4._clean_no_leak_text(c.body)[:400] for c in c_by_a[a][:8]]
            + [v4._clean_no_leak_text(p.title)[:180] + " " + v4._clean_no_leak_text(p.body)[:220] for p in p_by_a[a][:6]]
        ).strip()
        for a in strict_authors
    }
    txt_list = [texts[a] for a in strict_authors]
    oof_tf = np.zeros(len(strict_authors), dtype=float)
    for tr, te in skf.split(txt_list, y_arr):
        pipe = Pipeline(
            [
                ("tfidf", TfidfVectorizer(max_features=2000, ngram_range=(1, 2), sublinear_tf=True)),
                ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", C=1.0)),
            ]
        )
        pipe.fit([txt_list[i] for i in tr], y_arr[tr])
        oof_tf[te] = pipe.predict_proba([txt_list[i] for i in te])[:, 1]

    models_out: dict[str, dict[str, dict[str, Any]]] = {
        "Unshill + GBDT (CV)": {},
        "Unshill + LogReg (CV)": {},
        "Unshill (Zero-Shot)": {},
        "TF-IDF + LogReg (CV)": {},
        "BGE-small + LogReg (CV)": {},
        "Timeline-LLM (GPT-5.4m)": {},
        "Comment-Only LLM (GPT-5.4m)": {},
    }

    matched = 0
    for i, a in enumerate(strict_authors):
        sid = _salted_id(a)
        if sid not in target_salted:
            continue
        matched += 1
        models_out["Unshill + GBDT (CV)"][sid] = {
            "score": round(float(ind["oof_gb"][i]), 5),
            "pred": bool(ind["oof_gb"][i] >= 0.5),
        }
        models_out["Unshill + LogReg (CV)"][sid] = {
            "score": round(float(ind["oof_lr"][i]), 5),
            "pred": bool(ind["oof_lr"][i] >= 0.5),
        }
        models_out["Unshill (Zero-Shot)"][sid] = {
            "score": round(float(ind["oof_zs_prob"][i]), 5),
            "pred": bool(ind["oof_zs_pred"][i]),
        }
        models_out["TF-IDF + LogReg (CV)"][sid] = {
            "score": round(float(oof_tf[i]), 5),
            "pred": bool(oof_tf[i] >= 0.5),
        }
        bge_s = float(bge_strict_map.get(a, 0.1))
        models_out["BGE-small + LogReg (CV)"][sid] = {
            "score": round(bge_s, 5),
            "pred": bool(bge_s >= 0.5),
        }
        if a in tl_st_cache:
            tl_p = bool(tl_st_cache[a].get("stealth", False))
            tl_s = float(tl_st_cache[a].get("risk_prob", 0.9 if tl_p else 0.1))
            models_out["Timeline-LLM (GPT-5.4m)"][sid] = {"score": round(tl_s, 5), "pred": tl_p}
        if a in co_dual_cache:
            co_p = bool(co_dual_cache[a].get("strict_undisclosed", False))
            co_s = float(co_dual_cache[a].get("strict_risk_prob", 0.9 if co_p else 0.1))
            models_out["Comment-Only LLM (GPT-5.4m)"][sid] = {"score": round(co_s, 5), "pred": co_p}

    payload = {
        "protocol": "Frozen strictly inductive v5.2 Track A-Strict OOF scores keyed strictly by Prolific salted_id (zero Reddit PII)",
        "matched_blind_items": matched,
        "target_blind_items": len(target_salted),
        "models": models_out,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=True), encoding="utf-8")
    print(f"[DONE] Exported frozen inductive OOF scores for {matched}/{len(target_salted)} Prolific items -> {OUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
