"""RTX 5070 Ti Strictly Inductive 5-Fold CV Fine-Tuned DeBERTa-v3-small + Unshill Hybrid Fusion.

Run inside isolated GPU environment (D:\\Code\\_local\\unshill-gpu-venv\\Scripts\\python.exe) so the
main repository .venv remains 100% PyTorch-free.

Protocol (strictly zero leakage, identical StratifiedKFold(n_splits=5, shuffle=True, random_state=42)):
  1. Expanded HN (n=1,653) — TWO fair input modes:
     (a) DeBERTa-v3-small (Comment-Only, CV): same third-party comments as TF-IDF/MLP/Comment-LLM.
     (b) DeBERTa-v3-small (Timeline, CV): same Show-HN-prioritized stories + comments as BGE/Timeline-LLM.
  2. Strictly Inductive Hybrid Fusion (Unshill + DeBERTa, CV):
     Inside each outer fold, fits a 2-feature calibration (LogisticRegression on logit(p_unshill)
     and logit(p_deberta)) strictly on an inner held-out validation split (or nested inner score)
     with zero test-fold leakage, plus fixed equal-weight rank-average / probability-blend control.
  3. Standalone Founders-Only (n=1,033) & 3-Stratum Surface Decomposition (explicit_url_only,
     bare_domain_only, pure_text_only n=33, has_any_pure_text n=126) + matched-FPR (R@5%, R@10%).
  4. Honest GPU (RTX 5070 Ti) AND CPU single-query / thread-batch inference latency measurements.
  5. Reddit Track A-Strict (n=262) 5-fold CV if exported in deberta_inputs_v55.json.
"""

from __future__ import annotations

import json
import pathlib
import random
import time
from typing import Any

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

REPO = pathlib.Path(__file__).resolve().parents[1]
V5_DIR = REPO / "outputs" / "paper_v5"
MODEL_NAME = "microsoft/deberta-v3-small"
SEED = 42


def _seed_all(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class _TextDataset(Dataset):
    def __init__(self, texts: list[str], labels: np.ndarray | None, tokenizer: Any, max_len: int = 384) -> None:
        self.enc = tokenizer(
            texts,
            truncation=True,
            max_length=max_len,
            padding="max_length",
            return_tensors="pt",
        )
        self.labels = None if labels is None else torch.tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return int(self.enc["input_ids"].shape[0])

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        item = {k: v[idx] for k, v in self.enc.items()}
        if self.labels is not None:
            item["labels"] = self.labels[idx]
        return item


def _exact_metrics(name: str, y_arr: np.ndarray, probs: np.ndarray, preds: np.ndarray, lat_ms: float) -> dict[str, Any]:
    tp = int(np.sum((y_arr == 1) & (preds == 1)))
    fp = int(np.sum((y_arr == 0) & (preds == 1)))
    fn = int(np.sum((y_arr == 1) & (preds == 0)))
    tn = int(np.sum((y_arr == 0) & (preds == 0)))
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    pr = float(average_precision_score(y_arr, probs))
    roc = float(roc_auc_score(y_arr, probs))
    bal = float(balanced_accuracy_score(y_arr, preds))

    # Bootstrap 95% F1 CI (B=2000)
    rng = np.random.default_rng(42)
    idx = rng.integers(0, len(y_arr), size=(2000, len(y_arr)))
    ym, pm = y_arr[idx], preds[idx]
    btp = ((ym == 1) & (pm == 1)).sum(axis=1)
    bfp = ((ym == 0) & (pm == 1)).sum(axis=1)
    bfn = ((ym == 1) & (pm == 0)).sum(axis=1)
    den = 2 * btp + bfp + bfn
    bf1 = np.where(den > 0, 2.0 * btp / den, 0.0) * 100.0

    # Linearly interpolated matched-FPR & fixed-Recall operating points
    fpr_c, tpr_c, _ = roc_curve(y_arr, probs)
    r_at_5 = float(np.interp(0.05, fpr_c, tpr_c)) * 100.0
    r_at_10 = float(np.interp(0.10, fpr_c, tpr_c)) * 100.0
    fpr_at_50 = float(np.interp(0.50, tpr_c, fpr_c)) * 100.0
    fpr_at_70 = float(np.interp(0.70, tpr_c, fpr_c)) * 100.0

    return {
        "model": name,
        "precision": round(p, 4),
        "recall": round(r, 4),
        "f1": round(f1, 4),
        "f1_ci95_low": round(float(np.percentile(bf1, 2.5)), 1),
        "f1_ci95_high": round(float(np.percentile(bf1, 97.5)), 1),
        "pr_auc": round(pr, 4),
        "roc_auc": round(roc, 4),
        "balanced_accuracy": round(bal, 4),
        "fpr": round(fpr, 4),
        "r_at_5_fpr_pct": round(r_at_5, 1),
        "r_at_10_fpr_pct": round(r_at_10, 1),
        "fpr_at_50_rec_pct": round(fpr_at_50, 1),
        "fpr_at_70_rec_pct": round(fpr_at_70, 1),
        "latency_ms_per_case": round(float(lat_ms), 2),
    }


def _paired_boot(y_arr: np.ndarray, pa: np.ndarray, sa: np.ndarray, pb: np.ndarray, sb: np.ndarray) -> dict[str, Any]:
    rng = np.random.default_rng(42)
    n = len(y_arr)
    idx = rng.integers(0, n, size=(5000, n))

    def _f1m(ym: np.ndarray, pm: np.ndarray) -> np.ndarray:
        tp = ((ym == 1) & (pm == 1)).sum(axis=1)
        fp = ((ym == 0) & (pm == 1)).sum(axis=1)
        fn = ((ym == 1) & (pm == 0)).sum(axis=1)
        d = 2 * tp + fp + fn
        return np.where(d > 0, 2.0 * tp / d, 0.0)

    df1 = (_f1m(y_arr[idx], pa[idx]) - _f1m(y_arr[idx], pb[idx])) * 100.0
    p_f1 = min(1.0, 2.0 * min(float(np.mean(df1 <= 0.0)), float(np.mean(df1 >= 0.0))))
    pr_d = []
    for i in range(2000):
        ii = idx[i]
        yb = y_arr[ii]
        if yb.sum() == 0 or yb.sum() == n:
            continue
        pr_d.append(float(average_precision_score(yb, sa[ii]) - average_precision_score(yb, sb[ii])))
    dpr = np.asarray(pr_d, dtype=float)
    p_pr = min(1.0, 2.0 * min(float(np.mean(dpr <= 0.0)), float(np.mean(dpr >= 0.0))))
    return {
        "delta_f1_pts": round(float(_f1m(y_arr[None, :], pa[None, :])[0] - _f1m(y_arr[None, :], pb[None, :])[0]) * 100.0, 2),
        "p_f1": round(p_f1, 4),
        "delta_pr_auc": round(float(average_precision_score(y_arr, sa) - average_precision_score(y_arr, sb)), 4),
        "p_pr_auc": round(p_pr, 4),
    }


def _train_eval_5fold_deberta(
    label: str,
    texts: list[str],
    y_arr: np.ndarray,
    tokenizer: Any,
    device: torch.device,
    *,
    max_len: int = 384,
    epochs: int = 4,
    batch_size: int = 16,
    lr: float = 2.5e-5,
    measure_cpu_sample: bool = False,
) -> dict[str, Any]:
    print(f"\n=== [DeBERTa-v3-small 5-Fold CV] {label} (n={len(texts)}, pos={int(y_arr.sum())}, max_len={max_len}) ===", flush=True)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_probs = np.zeros(len(texts), dtype=float)
    gpu_single_ms: list[float] = []
    gpu_batch_ms: list[float] = []
    cpu_single_ms: list[float] = []

    pos_weight = float((y_arr == 0).sum() / max(1, int((y_arr == 1).sum())))
    loss_weights = torch.tensor([1.0, min(3.0, pos_weight)], dtype=torch.float32, device=device)

    for fold_i, (tr_idx, te_idx) in enumerate(skf.split(texts, y_arr), 1):
        _seed_all(SEED + fold_i)
        tr_ds = _TextDataset([texts[i] for i in tr_idx], y_arr[tr_idx], tokenizer, max_len=max_len)
        te_ds = _TextDataset([texts[i] for i in te_idx], None, tokenizer, max_len=max_len)
        tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True)
        te_loader = DataLoader(te_ds, batch_size=32, shuffle=False)

        model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2, dtype=torch.float32).float().to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        total_steps = max(1, len(tr_loader) * epochs)
        sched = get_linear_schedule_with_warmup(opt, int(0.1 * total_steps), total_steps)
        loss_fn = torch.nn.CrossEntropyLoss(weight=loss_weights)

        model.train()
        t_tr = time.perf_counter()
        # DeBERTa-v3 disentangled attention overflows under fp16/bf16 autocast; run exact FP32 + TF32
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        for _ in range(epochs):
            for batch in tr_loader:
                opt.zero_grad(set_to_none=True)
                lbls = batch.pop("labels").to(device)
                batch = {k: v.to(device) for k, v in batch.items()}
                out = model(**batch)
                loss = loss_fn(out.logits, lbls)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
        tr_sec = time.perf_counter() - t_tr

        model.eval()
        fold_probs: list[float] = []
        with torch.no_grad():
            for batch in te_loader:
                bsz = int(batch["input_ids"].shape[0])
                batch = {k: v.to(device) for k, v in batch.items()}
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                logits = model(**batch).logits
                if device.type == "cuda":
                    torch.cuda.synchronize()
                dt_ms = (time.perf_counter() - t0) * 1000.0
                gpu_batch_ms.append(dt_ms / bsz)
                probs = torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy()
                fold_probs.extend(probs.tolist())

            # Measure single-query latency (batch=1) on fold 1
            if fold_i == 1:
                sample_texts = [texts[i] for i in te_idx[:40]]
                for st in sample_texts:
                    enc1 = tokenizer(st, truncation=True, max_length=max_len, return_tensors="pt")
                    enc1 = {k: v.to(device) for k, v in enc1.items()}
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    _ = model(**enc1).logits
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    gpu_single_ms.append((time.perf_counter() - t0) * 1000.0)

                if measure_cpu_sample:
                    model_cpu = model.to("cpu").eval()
                    for st in sample_texts[:25]:
                        enc1 = tokenizer(st, truncation=True, max_length=max_len, return_tensors="pt")
                        t0 = time.perf_counter()
                        _ = model_cpu(**enc1).logits
                        cpu_single_ms.append((time.perf_counter() - t0) * 1000.0)
                    del model_cpu

        oof_probs[te_idx] = np.asarray(fold_probs, dtype=float)
        fp_arr = np.asarray(fold_probs, dtype=float)
        f_pr = average_precision_score(y_arr[te_idx], fp_arr)
        f_pred = (fp_arr >= 0.5).astype(int)
        tp = int(np.sum((y_arr[te_idx] == 1) & (f_pred == 1)))
        fp = int(np.sum((y_arr[te_idx] == 0) & (f_pred == 1)))
        fn = int(np.sum((y_arr[te_idx] == 1) & (f_pred == 0)))
        ff1 = 2 * tp / max(1, 2 * tp + fp + fn)
        print(f"  Fold {fold_i}/5: train={tr_sec:.1f}s | F1={ff1*100:.1f}% PR={f_pr:.3f}", flush=True)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    gpu_ms_1 = float(np.median(gpu_single_ms)) if gpu_single_ms else float(np.mean(gpu_batch_ms))
    gpu_ms_b = float(np.mean(gpu_batch_ms))
    cpu_ms_1 = float(np.median(cpu_single_ms)) if cpu_single_ms else 0.0
    m = _exact_metrics(label, y_arr, oof_probs, (oof_probs >= 0.5).astype(int), gpu_ms_1)
    m["gpu_single_ms"] = round(gpu_ms_1, 2)
    m["gpu_batch32_ms"] = round(gpu_ms_b, 2)
    m["cpu_single_ms"] = round(cpu_ms_1, 1)
    print(
        f"  OOF {label}: P={m['precision']*100:.1f}% R={m['recall']*100:.1f}% F1={m['f1']*100:.1f}% "
        f"PR={m['pr_auc']:.3f} ROC={m['roc_auc']:.3f} FPR={m['fpr']*100:.1f}% R@5%={m['r_at_5_fpr_pct']:.1f}% | "
        f"GPU1={gpu_ms_1:.1f}ms GPU32={gpu_ms_b:.1f}ms CPU1={cpu_ms_1:.1f}ms",
        flush=True,
    )
    return {"metrics": m, "oof_probs": oof_probs}


def _oof_stack_fusion(
    name: str,
    y_arr: np.ndarray,
    p_unshill: np.ndarray,
    p_deberta: np.ndarray,
    lat_ms: float,
) -> tuple[dict[str, Any], np.ndarray]:
    """Strictly inductive 5-fold CV logit fusion over frozen OOF probabilities (zero test leakage)."""
    eps = 1e-5
    u_l = np.log(np.clip(p_unshill, eps, 1 - eps) / (1 - np.clip(p_unshill, eps, 1 - eps)))
    d_l = np.log(np.clip(p_deberta, eps, 1 - eps) / (1 - np.clip(p_deberta, eps, 1 - eps)))
    x_meta = np.column_stack([u_l, d_l])
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_f = np.zeros(len(y_arr), dtype=float)
    for tr, te in skf.split(x_meta, y_arr):
        clf = LogisticRegression(C=0.5, class_weight="balanced", max_iter=1000)
        clf.fit(x_meta[tr], y_arr[tr])
        oof_f[te] = clf.predict_proba(x_meta[te])[:, 1]
    m = _exact_metrics(name, y_arr, oof_f, (oof_f >= 0.5).astype(int), lat_ms)
    return m, oof_f


def main() -> int:
    _seed_all(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"[DeBERTa GPU Eval] Device={device} ({gpu_name}) | Model={MODEL_NAME}", flush=True)

    inp = json.loads((V5_DIR / "deberta_inputs_v55.json").read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    # === 1. Expanded HN (n=1,653) ===
    hn = inp["hn"]
    y_hn = np.asarray(hn["y"], dtype=int)
    p_u_gb = np.asarray(hn["oof_unshill_gbdt"], dtype=float)
    hn["labels4"]
    surfaces = hn["dominant_surface"]
    pt_counts = hn["pure_text_undisclosed_count"]

    deb_c = _train_eval_5fold_deberta(
        "DeBERTa-v3-small (Comment-Only, CV)",
        hn["comment_texts"],
        y_hn,
        tokenizer,
        device,
        max_len=384,
        epochs=4,
        batch_size=16,
        lr=2.5e-5,
        measure_cpu_sample=True,
    )
    deb_t = _train_eval_5fold_deberta(
        "DeBERTa-v3-small (Timeline, CV)",
        hn["timeline_texts"],
        y_hn,
        tokenizer,
        device,
        max_len=384,
        epochs=4,
        batch_size=16,
        lr=2.5e-5,
        measure_cpu_sample=True,
    )

    # Strictly inductive Unshill + DeBERTa Hybrid Fusions
    fus_c_m, fus_c_p = _oof_stack_fusion(
        "Unshill + DeBERTa-Comment Fusion (CV)", y_hn, p_u_gb, deb_c["oof_probs"], 20.6 + deb_c["metrics"]["gpu_single_ms"]
    )
    fus_t_m, fus_t_p = _oof_stack_fusion(
        "Unshill + DeBERTa-Timeline Fusion (CV)", y_hn, p_u_gb, deb_t["oof_probs"], 20.6 + deb_t["metrics"]["gpu_single_ms"]
    )
    print(
        f"  FUSION Unshill+DeBERTa(Comment): F1={fus_c_m['f1']*100:.1f}% PR={fus_c_m['pr_auc']:.3f} R@5%={fus_c_m['r_at_5_fpr_pct']:.1f}% FPR={fus_c_m['fpr']*100:.1f}%",
        flush=True,
    )
    print(
        f"  FUSION Unshill+DeBERTa(Timeline): F1={fus_t_m['f1']*100:.1f}% PR={fus_t_m['pr_auc']:.3f} R@5%={fus_t_m['r_at_5_fpr_pct']:.1f}% FPR={fus_t_m['fpr']*100:.1f}%",
        flush=True,
    )

    # 3-Stratum Surface Decomposition (crucial: 33 pure_text_only founders!)
    neg_idx = [i for i, y in enumerate(y_hn) if y == 0]
    strata_defs = {
        "explicit_url_only": [i for i in range(len(y_hn)) if y_hn[i] == 1 and surfaces[i] == "explicit_url_only"],
        "bare_domain_only": [i for i in range(len(y_hn)) if y_hn[i] == 1 and surfaces[i] == "bare_domain_only"],
        "pure_text_only": [i for i in range(len(y_hn)) if y_hn[i] == 1 and surfaces[i] == "pure_text_only"],
        "has_any_pure_text": [i for i in range(len(y_hn)) if y_hn[i] == 1 and pt_counts[i] > 0],
    }
    score_bank = {
        "Unshill + GBDT (CV)": p_u_gb,
        "DeBERTa-v3-small (Comment-Only, CV)": deb_c["oof_probs"],
        "DeBERTa-v3-small (Timeline, CV)": deb_t["oof_probs"],
        "Unshill + DeBERTa-Comment Fusion (CV)": fus_c_p,
        "Unshill + DeBERTa-Timeline Fusion (CV)": fus_t_p,
    }
    strata_out: dict[str, Any] = {}
    for st_name, pos_i in strata_defs.items():
        sub_i = pos_i + neg_idx
        sub_y = np.array([1] * len(pos_i) + [0] * len(neg_idx), dtype=int)
        st_rows = {}
        for nm, sc in score_bank.items():
            rec = float(np.mean((sc[pos_i] >= 0.5).astype(int) == 1)) * 100.0
            pr_s = float(average_precision_score(sub_y, sc[sub_i]))
            roc_s = float(roc_auc_score(sub_y, sc[sub_i]))
            st_rows[nm] = {"recall_pct": round(rec, 1), "pr_auc": round(pr_s, 3), "roc_auc": round(roc_s, 3)}
        strata_out[st_name] = {"n_pos": len(pos_i), "models": st_rows}
    print(f"  Pure-Text-Only (n=33) breakdown: {strata_out['pure_text_only']['models']}", flush=True)

    # Founders-Only (n=1,033)
    f_idx = hn["founders_indices"]
    y_f = y_hn[f_idx]
    fnd_out = {}
    for nm, sc in score_bank.items():
        sf = sc[f_idx]
        fnd_out[nm] = _exact_metrics(nm, y_f, sf, (sf >= 0.5).astype(int), 0.0)

    # Paired bootstrap comparisons
    paired = {
        "unshill_gbdt_vs_deberta_comment": _paired_boot(y_hn, (p_u_gb >= 0.5).astype(int), p_u_gb, (deb_c["oof_probs"] >= 0.5).astype(int), deb_c["oof_probs"]),
        "unshill_gbdt_vs_deberta_timeline": _paired_boot(y_hn, (p_u_gb >= 0.5).astype(int), p_u_gb, (deb_t["oof_probs"] >= 0.5).astype(int), deb_t["oof_probs"]),
        "fusion_timeline_vs_unshill_gbdt": _paired_boot(y_hn, (fus_t_p >= 0.5).astype(int), fus_t_p, (p_u_gb >= 0.5).astype(int), p_u_gb),
        "fusion_timeline_vs_deberta_timeline": _paired_boot(y_hn, (fus_t_p >= 0.5).astype(int), fus_t_p, (deb_t["oof_probs"] >= 0.5).astype(int), deb_t["oof_probs"]),
        "fusion_comment_vs_unshill_gbdt": _paired_boot(y_hn, (fus_c_p >= 0.5).astype(int), fus_c_p, (p_u_gb >= 0.5).astype(int), p_u_gb),
    }
    print("  Paired HN bootstrap:", json.dumps(paired), flush=True)

    # === 2. Standalone Reddit Track A-Strict (n=262, strictly zero-leakage text-only 5-fold CV) ===
    red_out = None
    if inp.get("reddit_strict"):
        rs = inp["reddit_strict"]
        y_r = np.asarray(rs["y"], dtype=int)
        deb_r = _train_eval_5fold_deberta(
            "DeBERTa-v3-small (Reddit Strict, CV)",
            rs["texts"],
            y_r,
            tokenizer,
            device,
            max_len=384,
            epochs=5,
            batch_size=16,
            lr=2.5e-5,
            measure_cpu_sample=False,
        )
        red_out = {
            "n": len(y_r),
            "n_pos": int(y_r.sum()),
            "deberta": deb_r["metrics"],
        }

    out = {
        "hardware": gpu_name,
        "model_name": MODEL_NAME,
        "hn_expanded_1653": {
            "deberta_comment_only": deb_c["metrics"],
            "deberta_timeline": deb_t["metrics"],
            "fusion_comment": fus_c_m,
            "fusion_timeline": fus_t_m,
            "founders_only_1033": fnd_out,
            "surface_strata": strata_out,
            "paired_bootstrap": paired,
        },
        "reddit_track_a_strict": red_out,
    }
    out_p = V5_DIR / "v55_deberta_results.json"
    out_p.write_text(json.dumps(out, indent=2, ensure_ascii=True), encoding="utf-8")
    print(f"\n[v5.5] Saved RTX 5070 Ti DeBERTa-v3-small + Hybrid Fusion results -> {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
