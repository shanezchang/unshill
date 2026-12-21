"""Run 5-fold CV for Pretrained BGE-small + LogReg and Unshill + BGE-small Fusion on v2.0 Criteria-Grounded regimes.

Execute via:
  uv run --python 3.12 --with sentence-transformers --with scikit-learn --with numpy python scripts/run_v2_bge_fusion.py
"""

from __future__ import annotations

import json
import pathlib
import time
from typing import Any

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def _metrics(name: str, y_true: list[bool], probs: list[float], preds: list[bool], lat_ms: float) -> dict[str, Any]:
    tp = sum(y and p for y, p in zip(y_true, preds, strict=True))
    fp = sum((not y) and p for y, p in zip(y_true, preds, strict=True))
    tn = sum((not y) and (not p) for y, p in zip(y_true, preds, strict=True))
    fn = sum(y and (not p) for y, p in zip(y_true, preds, strict=True))
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    fpr = fp / max(1, fp + tn)
    pr_auc = float(average_precision_score(y_true, probs)) if len(set(y_true)) > 1 else 0.0
    roc_auc = float(roc_auc_score(y_true, probs)) if len(set(y_true)) > 1 else 0.0
    return {
        "model": name,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "fpr": round(fpr, 4),
        "pr_auc": round(pr_auc, 4),
        "roc_auc": round(roc_auc, 4),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "latency_ms_per_case": round(lat_ms, 2),
        "est_cost_per_1k_usd": 0.0,
    }


def _eval_regime(model: SentenceTransformer, block: dict[str, Any]) -> dict[str, Any]:
    texts: list[str] = block["texts"]
    y_true: list[bool] = [bool(v) for v in block["y_true"]]
    x_un = np.array(block["x_un"], dtype=float)
    y_arr = np.array([1 if y else 0 for y in y_true], dtype=int)

    t0 = time.perf_counter()
    embs = model.encode(texts, normalize_embeddings=True, batch_size=32, show_progress_bar=False)
    enc_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(texts))

    n_splits = min(5, max(2, min(int(y_arr.sum()), int((1 - y_arr).sum()))))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    oof_bge = np.zeros(len(texts))
    t0 = time.perf_counter()
    for tr, te in skf.split(embs, y_arr):
        clf = LogisticRegression(max_iter=1000, class_weight="balanced", C=1.0)
        clf.fit(embs[tr], y_arr[tr])
        oof_bge[te] = clf.predict_proba(embs[te])[:, 1]
    bge_ms = enc_ms + (time.perf_counter() - t0) * 1000.0 / max(1, len(texts))

    x_fus = np.hstack([embs, x_un])
    oof_fus = np.zeros(len(texts))
    t0 = time.perf_counter()
    for tr, te in skf.split(x_fus, y_arr):
        pipe = Pipeline([("sc", StandardScaler()), ("lr", LogisticRegression(max_iter=1000, class_weight="balanced", C=0.25))])
        pipe.fit(x_fus[tr], y_arr[tr])
        oof_fus[te] = pipe.predict_proba(x_fus[te])[:, 1]
    fus_ms = enc_ms + 2.72 + (time.perf_counter() - t0) * 1000.0 / max(1, len(texts))

    return {
        "bge": _metrics("Pretrained BGE-small + LogReg (5-fold CV)", y_true, oof_bge.tolist(), [bool(p >= 0.5) for p in oof_bge], bge_ms),
        "fusion": _metrics("Unshill + BGE-small Fusion (5-fold CV)", y_true, oof_fus.tolist(), [bool(p >= 0.5) for p in oof_fus], fus_ms),
        "oof_bge": [round(float(x), 6) for x in oof_bge],
        "oof_fusion": [round(float(x), 6) for x in oof_fus],
        "enc_ms": round(float(enc_ms), 3),
        "_embs": embs.astype(np.float32),
    }


def main() -> int:
    out_dir = pathlib.Path("outputs/paper_v1")
    inp = json.loads((out_dir / "v2_cg_bge_inputs.json").read_text(encoding="utf-8"))
    model = SentenceTransformer("BAAI/bge-small-en-v1.5")
    res = {
        "broad": _eval_regime(model, inp["broad"]),
        "strict": _eval_regime(model, inp["strict"]),
    }
    np.savez_compressed(
        out_dir / "v2_cg_bge_embeddings.npz",
        broad_embs=res["broad"].pop("_embs"),
        strict_embs=res["strict"].pop("_embs"),
    )
    out_path = out_dir / "v2_cg_bge_results.json"
    out_path.write_text(json.dumps(res, indent=2, ensure_ascii=True), encoding="utf-8")
    for rk in ("broad", "strict"):
        print(f"=== {rk.upper()} ===")
        for mk in ("bge", "fusion"):
            m = res[rk][mk]
            print(f"  {m['model']:42s} P={m['precision']*100:5.1f}% R={m['recall']*100:5.1f}% F1={m['f1']*100:5.1f}% PR-AUC={m['pr_auc']:.3f} ROC-AUC={m['roc_auc']:.3f} FPR={m['fpr']*100:4.1f}% lat={m['latency_ms_per_case']:.2f}ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
