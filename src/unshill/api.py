"""FastAPI workbench server for Unshill visualization and live thread diagnostics."""

from __future__ import annotations

import json
import os
import pathlib
import re
from datetime import UTC, datetime
from urllib.parse import urlparse

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field

from .analysis import diagnose_records, diagnose_text, run_cohort_audit
from .bench.evaluator import compute_cohen_kappa
from .config import ProvenanceConfig
from .providers import HackerNewsAlgoliaProvider, OfficialRedditOAuthProvider, ProviderError
from .reporting import sanitize_summary_payload
from .storage import open_store, resolve_database_target
from .storage.sqlite import anonymize_domain, hash_author

_WEB_DIR = pathlib.Path(__file__).resolve().parent / "web"
_FONT_DIR = _WEB_DIR / "fonts"

_SERVER_FONT_STYLE = """<style id="unshill-fonts">
@font-face {
  font-family: 'Geist';
  font-style: normal;
  font-weight: 100 900;
  font-display: swap;
  src: url('/fonts/geist-latin.woff2') format('woff2');
}
@font-face {
  font-family: 'Geist Mono';
  font-style: normal;
  font-weight: 100 900;
  font-display: swap;
  src: url('/fonts/geist-mono-latin.woff2') format('woff2');
}
</style>"""


class DiagnoseRequest(BaseModel):
    mode: str = Field(default="snippet", pattern="^(snippet|permalink|hn_story)$")
    text: str = ""
    permalink: str = ""
    subreddit: str = "SaaS"
    target_brand: str = ""


_VALID_3CLASS_LABELS = {"undisclosed_promo", "disclosed_founder", "organic", "uncertain"}
_VALID_LEGACY_LABELS = {"promo", "organic", "uncertain"}
_ANNOTATOR_RE = re.compile(r"^[a-zA-Z0-9_-]{1,32}$")


class AnnotationLabelRequest(BaseModel):
    case_id: str = Field(min_length=1, max_length=64)
    label: str = Field(pattern="^(undisclosed_promo|disclosed_founder|promo|organic|uncertain)$")
    annotator_id: str = Field(default="annotator_1", min_length=1, max_length=32)
    note: str = ""


class AnnotationImportRequest(BaseModel):
    annotator_id: str = Field(min_length=1, max_length=32)
    labels: dict[str, dict]


def _sanitize_annotator(raw: str) -> str:
    cleaned = (raw or "annotator_1").strip()
    if not _ANNOTATOR_RE.match(cleaned):
        raise HTTPException(
            status_code=400,
            detail="annotator_id must match ^[a-zA-Z0-9_-]{1,32}$",
        )
    return cleaned


def _multiclass_cohen_kappa(a: list[str], b: list[str]) -> float:
    n = len(a)
    if n == 0:
        return 0.0
    cats = sorted(set(a) | set(b))
    p_o = sum(1 for x, y in zip(a, b, strict=True) if x == y) / n
    p_e = sum((a.count(c) / n) * (b.count(c) / n) for c in cats)
    if abs(1.0 - p_e) < 1e-12:
        return 1.0 if abs(p_o - 1.0) < 1e-12 else 0.0
    return round((p_o - p_e) / (1.0 - p_e), 4)


def _fleiss_kappa(ratings_per_item: list[list[str]]) -> float:
    if not ratings_per_item:
        return 0.0
    n_raters = len(ratings_per_item[0])
    if n_raters < 2:
        return 0.0
    cats = sorted({c for row in ratings_per_item for c in row})
    n_items = len(ratings_per_item)
    p_cat = {c: sum(row.count(c) for row in ratings_per_item) / (n_items * n_raters) for c in cats}
    p_e = sum(v * v for v in p_cat.values())
    p_i_vals = []
    for row in ratings_per_item:
        s = sum(row.count(c) * (row.count(c) - 1) for c in cats)
        p_i_vals.append(s / (n_raters * (n_raters - 1)))
    p_bar = sum(p_i_vals) / n_items
    if abs(1.0 - p_e) < 1e-12:
        return 1.0 if abs(p_bar - 1.0) < 1e-12 else 0.0
    return round((p_bar - p_e) / (1.0 - p_e), 4)


def _normalize_reddit_permalink(raw: str) -> str:
    val = (raw or "").strip()
    if not val:
        return ""
    if val.startswith(("http://", "https://")):
        parsed = urlparse(val)
        if "reddit.com" not in (parsed.netloc or "").lower():
            raise HTTPException(status_code=400, detail="Only reddit.com thread URLs are supported.")
        val = parsed.path
    if not val.startswith("/"):
        val = "/" + val
    if "/comments/" not in val:
        raise HTTPException(
            status_code=400,
            detail="Expected a Reddit post permalink containing /r/<subreddit>/comments/<id>/...",
        )
    return val


def _live_api_configured() -> bool:
    return bool(
        os.environ.get("REDDIT_CLIENT_ID", "").strip()
        and os.environ.get("REDDIT_CLIENT_SECRET", "").strip()
    )


def create_app(
    *,
    db_target: str | pathlib.Path | None = None,
    anonymize: bool = True,
    project: str = "commercial-cohort-8subs",
    salt: str = "unshill-v0.2",
    calibration_dir: str | pathlib.Path | None = None,
) -> FastAPI:
    app = FastAPI(
        title="Unshill Workbench",
        version="1.1.0",
        description="Anti-astroturfing Reddit market intelligence workbench, live diagnostic API, and blinded human calibration audit.",
    )
    resolved_target = resolve_database_target(db_target)
    cal_dir = pathlib.Path(
        calibration_dir
        or os.environ.get("UNSHILL_CALIBRATION_DIR", "")
        or "data/unshillbench"
    )
    summary_cache: dict[tuple[int, int, int, int], dict] = {}

    @app.get("/", response_class=HTMLResponse)
    def serve_index() -> HTMLResponse:
        html = (_WEB_DIR / "index.html").read_text(encoding="utf-8")
        html = html.replace("<!--__UNSHILL_FONTS__-->", _SERVER_FONT_STYLE)
        html = html.replace("<!--__UNSHILL_BOOTSTRAP__-->", "")
        return HTMLResponse(content=html)

    @app.get("/annotate", response_class=HTMLResponse)
    def serve_annotate() -> HTMLResponse:
        html = (_WEB_DIR / "annotate.html").read_text(encoding="utf-8")
        html = html.replace("<!--__UNSHILL_FONTS__-->", _SERVER_FONT_STYLE)
        return HTMLResponse(content=html)

    def _is_3class_mode() -> bool:
        return (cal_dir / "human_audit_150_3class.jsonl").exists()

    def _annotator_dir() -> pathlib.Path:
        return cal_dir / "annotations_3class"

    def _list_annotators() -> list[str]:
        adir = _annotator_dir()
        if not adir.exists():
            return []
        return sorted(p.stem for p in adir.glob("*.json") if _ANNOTATOR_RE.match(p.stem))

    @app.get("/api/annotate/queue")
    def api_annotate_queue(annotator: str = Query(default="annotator_1")) -> dict:
        if _is_3class_mode():
            ann_id = _sanitize_annotator(annotator)
            q_file = cal_dir / "human_audit_150_3class.jsonl"
            l_file = _annotator_dir() / f"{ann_id}.json"
            items = [json.loads(ln) for ln in q_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
            saved_labels = json.loads(l_file.read_text(encoding="utf-8")) if l_file.exists() else {}
            return {
                "mode": "3class",
                "annotator_id": ann_id,
                "available_annotators": _list_annotators(),
                "items": items,
                "labels": saved_labels,
            }

        q_file = cal_dir / "human_calibration_60.jsonl"
        l_file = cal_dir / "human_calibration_60_labels.json"
        items = []
        if q_file.exists():
            for line in q_file.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line:
                    items.append(json.loads(line))
        saved_labels = json.loads(l_file.read_text(encoding="utf-8")) if l_file.exists() else {}
        return {"mode": "binary", "annotator_id": "default", "available_annotators": ["default"], "items": items, "labels": saved_labels}

    @app.post("/api/annotate/label")
    def api_annotate_label(req: AnnotationLabelRequest) -> dict:
        cal_dir.mkdir(parents=True, exist_ok=True)
        if _is_3class_mode():
            if req.label not in _VALID_3CLASS_LABELS:
                raise HTTPException(
                    status_code=400,
                    detail="3-class mode requires label in {undisclosed_promo, disclosed_founder, organic, uncertain}.",
                )
            ann_id = _sanitize_annotator(req.annotator_id)
            adir = _annotator_dir()
            adir.mkdir(parents=True, exist_ok=True)
            l_file = adir / f"{ann_id}.json"
            saved = json.loads(l_file.read_text(encoding="utf-8")) if l_file.exists() else {}
            saved[req.case_id] = {
                "label": req.label,
                "note": req.note.strip(),
                "updated_utc": datetime.now(tz=UTC).isoformat(),
            }
            l_file.write_text(json.dumps(saved, indent=2, ensure_ascii=True), encoding="utf-8")
            return {
                "status": "saved",
                "mode": "3class",
                "annotator_id": ann_id,
                "case_id": req.case_id,
                "label": req.label,
                "total_labeled": len(saved),
            }

        if req.label not in _VALID_LEGACY_LABELS:
            raise HTTPException(status_code=400, detail="Binary mode requires label in {promo, organic, uncertain}.")
        l_file = cal_dir / "human_calibration_60_labels.json"
        saved = json.loads(l_file.read_text(encoding="utf-8")) if l_file.exists() else {}
        saved[req.case_id] = {
            "label": req.label,
            "note": req.note.strip(),
            "updated_utc": datetime.now(tz=UTC).isoformat(),
        }
        l_file.write_text(json.dumps(saved, indent=2, ensure_ascii=True), encoding="utf-8")
        return {"status": "saved", "mode": "binary", "case_id": req.case_id, "label": req.label, "total_labeled": len(saved)}

    @app.post("/api/annotate/import")
    def api_annotate_import(req: AnnotationImportRequest) -> dict:
        if not _is_3class_mode():
            raise HTTPException(status_code=400, detail="Import is supported in 3-class multi-annotator mode.")
        ann_id = _sanitize_annotator(req.annotator_id)
        cleaned: dict[str, dict] = {}
        for cid, entry in req.labels.items():
            lbl = entry.get("label") if isinstance(entry, dict) else None
            if lbl in _VALID_3CLASS_LABELS:
                cleaned[str(cid)] = {
                    "label": lbl,
                    "note": str(entry.get("note", "")).strip(),
                    "updated_utc": str(entry.get("updated_utc") or datetime.now(tz=UTC).isoformat()),
                }
        adir = _annotator_dir()
        adir.mkdir(parents=True, exist_ok=True)
        out_file = adir / f"{ann_id}.json"
        existing = json.loads(out_file.read_text(encoding="utf-8")) if out_file.exists() else {}
        existing.update(cleaned)
        out_file.write_text(json.dumps(existing, indent=2, ensure_ascii=True), encoding="utf-8")
        return {"status": "imported", "annotator_id": ann_id, "imported_count": len(cleaned), "total_labeled": len(existing)}

    @app.get("/api/annotate/report")
    def api_annotate_report(annotator: str = Query(default="annotator_1")) -> dict:
        if _is_3class_mode():
            q_file = cal_dir / "human_audit_150_3class.jsonl"
            k_file = cal_dir / "human_audit_150_3class_key.json"
            if not k_file.exists():
                raise HTTPException(status_code=404, detail="3-class audit key file not found.")
            q_rows = [json.loads(ln) for ln in q_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
            core_ids = {r["case_id"] for r in q_rows if r.get("tier") == "iaa_core_60"}
            keys = json.loads(k_file.read_text(encoding="utf-8"))
            ann_ids = _list_annotators()
            ann_maps: dict[str, dict[str, str]] = {}
            per_annotator: list[dict] = []
            for aid in ann_ids:
                raw = json.loads((_annotator_dir() / f"{aid}.json").read_text(encoding="utf-8"))
                lmap = {cid: v["label"] for cid, v in raw.items() if isinstance(v, dict) and v.get("label") in _VALID_3CLASS_LABELS}
                ann_maps[aid] = lmap
                per_annotator.append(
                    {
                        "annotator_id": aid,
                        "total_labeled": len(lmap),
                        "core60_labeled": sum(1 for cid in core_ids if cid in lmap),
                        "undisclosed_promo": sum(1 for v in lmap.values() if v == "undisclosed_promo"),
                        "disclosed_founder": sum(1 for v in lmap.values() if v == "disclosed_founder"),
                        "organic": sum(1 for v in lmap.values() if v == "organic"),
                        "uncertain": sum(1 for v in lmap.values() if v == "uncertain"),
                    }
                )

            # Pairwise Human-vs-Human IAA (strict 3-class, strict binary, broad binary)
            pairwise_iaa: list[dict] = []
            decisive_3 = {"undisclosed_promo", "disclosed_founder", "organic"}
            for i in range(len(ann_ids)):
                for j in range(i + 1, len(ann_ids)):
                    a_id, b_id = ann_ids[i], ann_ids[j]
                    shared = sorted(
                        cid
                        for cid in (set(ann_maps[a_id]) & set(ann_maps[b_id]))
                        if ann_maps[a_id][cid] in decisive_3 and ann_maps[b_id][cid] in decisive_3
                    )
                    if not shared:
                        continue
                    la = [ann_maps[a_id][c] for c in shared]
                    lb = [ann_maps[b_id][c] for c in shared]
                    sa = [x == "undisclosed_promo" for x in la]
                    sb = [x == "undisclosed_promo" for x in lb]
                    ba = [x in {"undisclosed_promo", "disclosed_founder"} for x in la]
                    bb = [x in {"undisclosed_promo", "disclosed_founder"} for x in lb]
                    pairwise_iaa.append(
                        {
                            "pair": f"{a_id} vs {b_id}",
                            "n_shared": len(shared),
                            "agree_3class_pct": round(100.0 * sum(1 for x, y in zip(la, lb, strict=True) if x == y) / len(shared), 1),
                            "kappa_3class": _multiclass_cohen_kappa(la, lb),
                            "kappa_strict_binary": compute_cohen_kappa(sa, sb),
                            "kappa_broad_binary": compute_cohen_kappa(ba, bb),
                        }
                    )

            fleiss_3 = None
            fleiss_n = 0
            if len(ann_ids) >= 3:
                common = sorted(
                    cid
                    for cid in set.intersection(*(set(ann_maps[aid]) for aid in ann_ids))
                    if all(ann_maps[aid][cid] in decisive_3 for aid in ann_ids)
                )
                if common:
                    fleiss_n = len(common)
                    fleiss_3 = _fleiss_kappa([[ann_maps[aid][cid] for aid in ann_ids] for cid in common])

            # Single-annotator dual-regime view (Strict = undisclosed only; Broad = undisclosed + disclosed)
            sel_id = _sanitize_annotator(annotator)
            sel_map = ann_maps.get(sel_id, {})

            def _eval_regime(positive_set: set[str]) -> dict:
                h_j, j_j, h_u, u_u = [], [], [], []
                for cid, lbl in sel_map.items():
                    if cid not in keys or lbl not in decisive_3:
                        continue
                    hb = lbl in positive_set
                    krow = keys[cid]
                    h_u.append(hb)
                    u_u.append(bool(krow["unshill_pred"]))
                    if krow.get("jury_consensus") is not None:
                        h_j.append(hb)
                        j_j.append(bool(krow["jury_consensus"]))

                def _bin_stats(y_true: list[bool], y_pred: list[bool]) -> dict:
                    if not y_true:
                        return {"n": 0, "acc_pct": 0.0, "kappa": 0.0, "precision_pct": 0.0, "recall_pct": 0.0, "f1_pct": 0.0, "fpr_pct": 0.0}
                    tp = sum(1 for y, p in zip(y_true, y_pred, strict=True) if y and p)
                    fp = sum(1 for y, p in zip(y_true, y_pred, strict=True) if (not y) and p)
                    tn = sum(1 for y, p in zip(y_true, y_pred, strict=True) if (not y) and (not p))
                    fn = sum(1 for y, p in zip(y_true, y_pred, strict=True) if y and (not p))
                    prec = tp / max(1, tp + fp)
                    rec = tp / max(1, tp + fn)
                    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
                    fpr = fp / max(1, fp + tn)
                    acc = (tp + tn) / len(y_true)
                    return {
                        "n": len(y_true),
                        "acc_pct": round(100.0 * acc, 1),
                        "kappa": compute_cohen_kappa(y_true, y_pred),
                        "precision_pct": round(100.0 * prec, 1),
                        "recall_pct": round(100.0 * rec, 1),
                        "f1_pct": round(100.0 * f1, 1),
                        "fpr_pct": round(100.0 * fpr, 1),
                    }

                return {"jury_consensus": _bin_stats(h_j, j_j), "unshill_zero_shot": _bin_stats(h_u, u_u)}

            return {
                "mode": "3class",
                "total_queue": len(q_rows),
                "core60_size": len(core_ids),
                "selected_annotator": sel_id,
                "per_annotator": per_annotator,
                "pairwise_human_iaa": pairwise_iaa,
                "fleiss_kappa_3class": fleiss_3,
                "fleiss_n_shared": fleiss_n,
                "strict_undisclosed_only": _eval_regime({"undisclosed_promo"}),
                "broad_all_commercial": _eval_regime({"undisclosed_promo", "disclosed_founder"}),
            }

        q_file = cal_dir / "human_calibration_60.jsonl"
        l_file = cal_dir / "human_calibration_60_labels.json"
        k_file = cal_dir / "human_calibration_60_key.json"
        if not k_file.exists():
            raise HTTPException(status_code=404, detail="Calibration key file not found.")
        total_q = sum(1 for ln in q_file.read_text(encoding="utf-8").splitlines() if ln.strip()) if q_file.exists() else 0
        saved = json.loads(l_file.read_text(encoding="utf-8")) if l_file.exists() else {}
        keys = json.loads(k_file.read_text(encoding="utf-8"))

        h_mod_y: list[bool] = []
        m_mod_y: list[bool] = []
        h_jury_y: list[bool] = []
        j_jury_y: list[bool] = []
        h_un_y: list[bool] = []
        u_un_y: list[bool] = []
        uncertain = 0

        for cid, entry in saved.items():
            if cid not in keys:
                continue
            lbl = entry.get("label")
            if lbl == "uncertain":
                uncertain += 1
                continue
            if lbl not in {"promo", "organic"}:
                continue
            hb = lbl == "promo"
            krow = keys[cid]
            h_mod_y.append(hb)
            m_mod_y.append(bool(krow["mod_proxy_label"]))
            h_un_y.append(hb)
            u_un_y.append(bool(krow["unshill_pred"]))
            if krow.get("jury_consensus") is not None:
                h_jury_y.append(hb)
                j_jury_y.append(bool(krow["jury_consensus"]))

        def _agree(a: list[bool], b: list[bool]) -> dict:
            if not a:
                return {"n": 0, "agreement_pct": 0.0, "cohen_kappa": 0.0}
            ag = round(100.0 * sum(1 for x, y in zip(a, b, strict=True) if x == y) / len(a), 1)
            return {"n": len(a), "agreement_pct": ag, "cohen_kappa": compute_cohen_kappa(a, b)}

        tp = sum(1 for y, p in zip(h_un_y, u_un_y, strict=True) if y and p)
        fp = sum(1 for y, p in zip(h_un_y, u_un_y, strict=True) if (not y) and p)
        tn = sum(1 for y, p in zip(h_un_y, u_un_y, strict=True) if (not y) and (not p))
        fn = sum(1 for y, p in zip(h_un_y, u_un_y, strict=True) if y and (not p))
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        fpr = fp / max(1, fp + tn)

        return {
            "mode": "binary",
            "total_queue": total_q,
            "decisive_human_labels": len(h_mod_y),
            "uncertain_count": uncertain,
            "human_vs_mod": _agree(h_mod_y, m_mod_y),
            "human_vs_jury": _agree(h_jury_y, j_jury_y),
            "unshill_on_human": {
                "n": len(h_un_y),
                "precision_pct": round(100.0 * prec, 1),
                "recall_pct": round(100.0 * rec, 1),
                "f1_pct": round(100.0 * f1, 1),
                "fpr_pct": round(100.0 * fpr, 1),
            },
        }

    @app.get("/fonts/{filename}")
    def serve_font(filename: str) -> FileResponse:
        if filename not in {"geist-latin.woff2", "geist-mono-latin.woff2"}:
            raise HTTPException(status_code=404, detail="Font not found.")
        font_path = _FONT_DIR / filename
        if not font_path.exists():
            raise HTTPException(status_code=404, detail="Font asset missing.")
        return FileResponse(font_path, media_type="font/woff2")

    @app.get("/api/health")
    def health() -> dict:
        with open_store(resolved_target) as store:
            return {
                "status": "ok",
                "backend": store.backend_name,
                "counts": store.counts(),
                "live_permalink_enabled": _live_api_configured(),
            }

    @app.get("/api/summary")
    def api_summary(min_activity: int = 2, flag_threshold: int = 75) -> dict:
        with open_store(resolved_target) as store:
            counts = store.counts()
            cache_key = (counts["posts"], counts["comments"], min_activity, flag_threshold)
            if cache_key in summary_cache:
                return summary_cache[cache_key]
            posts = store.list_posts()
            comments = store.list_comments()
            backend = store.backend_name
        cfg = ProvenanceConfig(min_activity=min_activity, flag_score_threshold=flag_threshold)
        summary = run_cohort_audit(posts, comments, config=cfg)
        payload = sanitize_summary_payload(
            summary,
            anonymize=anonymize,
            salt=salt,
            backend=backend,
            project=project,
            live_permalink_enabled=_live_api_configured(),
        )
        summary_cache.clear()
        summary_cache[cache_key] = payload
        return payload

    @app.post("/api/diagnose")
    def api_diagnose(req: DiagnoseRequest) -> dict:
        if req.mode == "snippet":
            res = diagnose_text(
                req.text,
                subreddit=req.subreddit.strip() or "SaaS",
                target_brand=req.target_brand.strip(),
            )
            payload = res.model_dump()
            if anonymize:
                for a in payload["flagged_authors"]:
                    a["author"] = hash_author(a["author"], salt)
                    if a.get("top_domain"):
                        a["top_domain"] = anonymize_domain(a["top_domain"], salt)
                for s in payload["signals"]:
                    s["author"] = hash_author(s["author"], salt)
            return payload

        if req.mode == "hn_story":
            try:
                with HackerNewsAlgoliaProvider() as hn:
                    live_comments = hn.fetch_post_comments(req.permalink)
            except ProviderError as exc:
                raise HTTPException(status_code=502, detail=str(exc)) from exc
            if not live_comments:
                raise HTTPException(status_code=404, detail="No comments returned for this Hacker News item.")
            res = diagnose_records(
                posts=[],
                comments=live_comments,
                mode="hn_story",
                target=req.permalink,
            )
            payload = res.model_dump()
            if anonymize:
                for a in payload["flagged_authors"]:
                    a["author"] = hash_author(a["author"], salt)
                    if a.get("top_domain"):
                        a["top_domain"] = anonymize_domain(a["top_domain"], salt)
                for s in payload["signals"]:
                    s["author"] = hash_author(s["author"], salt)
            return payload

        permalink = _normalize_reddit_permalink(req.permalink)
        if not _live_api_configured():
            raise HTTPException(
                status_code=503,
                detail="Official Reddit OAuth credentials (REDDIT_CLIENT_ID/REDDIT_CLIENT_SECRET) are not configured; "
                "use Snippet mode, HN Story mode (open Algolia API), or import an official RFR BigQuery export.",
            )
        try:
            with OfficialRedditOAuthProvider() as reddit:
                live_comments = reddit.fetch_post_comments(permalink)
        except ProviderError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

        if not live_comments:
            raise HTTPException(status_code=404, detail="No comments returned for this Reddit permalink.")

        with open_store(resolved_target) as store:
            hist_posts = store.list_posts()
            hist_comments = store.list_comments()

        res = diagnose_records(
            posts=[],
            comments=live_comments,
            mode="permalink",
            target=permalink,
            extra_context_posts=hist_posts,
            extra_context_comments=hist_comments,
        )
        payload = res.model_dump()
        if anonymize:
            for a in payload["flagged_authors"]:
                a["author"] = hash_author(a["author"], salt)
                if a.get("top_domain"):
                    a["top_domain"] = anonymize_domain(a["top_domain"], salt)
            for s in payload["signals"]:
                s["author"] = hash_author(s["author"], salt)
        return payload

    return app
