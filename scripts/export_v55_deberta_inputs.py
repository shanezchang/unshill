"""Export zero-leakage folded inputs for isolated RTX 5070 Ti DeBERTa-v3-small evaluation.

Reads Expanded HN (n=1,653) and cached Reddit Track A-Strict (n=262) using the exact same
StratifiedKFold(n_splits=5, shuffle=True, random_state=42) splits and inductive Unshill+GBDT
OOF scores as run_v5_experiments.py, writing outputs/paper_v5/deberta_inputs_v55.json.
"""

from __future__ import annotations

import collections
import json
import pathlib
import sys
from typing import Any

import numpy as np
from sklearn.model_selection import StratifiedKFold

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "src"))

import run_v4_experiments as v4
import run_v5_experiments as v5

from unshill.config import ProvenanceConfig
from unshill.models import CommentRecord, PostRecord

V1_DIR = REPO / "outputs" / "paper_v1"
V5_DIR = REPO / "outputs" / "paper_v5"


def export_hn() -> dict[str, Any]:
    hn_data = json.loads((V5_DIR / "hn_expanded_corpus_v5.json").read_text(encoding="utf-8"))
    accounts = hn_data["accounts"]
    authors = [a["author"] for a in accounts]
    y_arr = np.array([1 if a["objective_label"] == "undisclosed_promo" else 0 for a in accounts], dtype=int)
    labels4 = [a["objective_label"] for a in accounts]
    surfaces = [str(a.get("dominant_surface") or "") for a in accounts]
    pt_counts = [int(a.get("pure_text_undisclosed_count") or 0) for a in accounts]

    hn_posts, hn_comments = v4._hn_accounts_to_records(accounts)
    p_by_a: dict[str, list[PostRecord]] = collections.defaultdict(list)
    c_by_a: dict[str, list[CommentRecord]] = collections.defaultdict(list)
    for p in hn_posts:
        p_by_a[p.author].append(p)
    for c in hn_comments:
        c_by_a[c.author].append(c)
    own_sids = {a: {p.id for p in p_by_a[a]} for a in authors}
    tp_by_a = {a: [c for c in c_by_a[a] if c.link_id not in own_sids[a]] for a in authors}

    comment_texts: list[str] = []
    timeline_texts: list[str] = []
    for a, acc in zip(authors, accounts, strict=True):
        c_txt = " ".join(c.body[:400] for c in tp_by_a[a][:15]).strip() or " ".join(c.body[:300] for c in c_by_a[a][:5])
        comment_texts.append(c_txt)

        stories = acc.get("stories") or []
        prio_s = v5._prioritized_hn_stories(stories, cap=8)
        st_part = " | ".join(f"Story: {str(s.get('title', ''))[:140]}" for s in prio_s)
        st_toks = v4._unsupervised_story_tokens(stories)

        def _prio(c: CommentRecord, _toks: set[str] = st_toks) -> tuple[int, int, float]:
            low = c.body.lower()
            hit = 1 if (_toks and any(t in low for t in _toks)) else 0
            return (-hit, -(1 if c.domains else 0), -c.created_utc)

        prio_c = sorted(tp_by_a[a], key=_prio)[:8]
        cm_part = " | ".join(f"Comment: {c.body[:220]}" for c in prio_c)
        timeline_texts.append(f"{st_part} || {cm_part}".strip())

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    with v5._brand_memo_scope(True):
        ind_hn = v5._inductive_cv_unshill(
            authors, y_arr, hn_posts, hn_comments, ProvenanceConfig(min_activity=2), skf, measure_cold_latency=False
        )

    f_idx = [i for i, lbl in enumerate(labels4) if lbl != "organic"]
    f_authors = [authors[i] for i in f_idx]
    f_y = y_arr[f_idx]
    f_set = set(f_authors)
    f_posts = [p for p in hn_posts if p.author in f_set]
    f_comments = [c for c in hn_comments if c.author in f_set]
    skf_f = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    with v5._brand_memo_scope(True):
        ind_fnd = v5._inductive_cv_unshill(
            f_authors, f_y, f_posts, f_comments, ProvenanceConfig(min_activity=2), skf_f, measure_cold_latency=False
        )

    return {
        "authors": authors,
        "y": y_arr.tolist(),
        "labels4": labels4,
        "dominant_surface": surfaces,
        "pure_text_undisclosed_count": pt_counts,
        "comment_texts": comment_texts,
        "timeline_texts": timeline_texts,
        "oof_unshill_gbdt": [round(float(x), 6) for x in ind_hn["oof_gb"]],
        "oof_unshill_lr": [round(float(x), 6) for x in ind_hn["oof_lr"]],
        "founders_indices": f_idx,
        "founders_oof_unshill_gbdt": [round(float(x), 6) for x in ind_fnd["oof_gb"]],
    }


def export_reddit_strict_cached() -> dict[str, Any] | None:
    bge_p = V1_DIR / "v2_cg_bge_inputs.json"
    if not bge_p.exists():
        return None
    st = json.loads(bge_p.read_text(encoding="utf-8"))["strict"]
    return {
        "authors": st["authors"],
        "y": [1 if v else 0 for v in st["y_true"]],
        "texts": st["texts"],
    }


def main() -> int:
    print("[export-v55] Exporting strictly inductive HN & Reddit inputs for DeBERTa-v3-small...", flush=True)
    hn_pkg = export_hn()
    reddit_pkg = export_reddit_strict_cached()
    out_p = V5_DIR / "deberta_inputs_v55.json"
    out_p.write_text(json.dumps({"hn": hn_pkg, "reddit_strict": reddit_pkg}, ensure_ascii=True), encoding="utf-8")
    print(f"[export-v55] Wrote {out_p} ({out_p.stat().st_size // 1024} KB)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
