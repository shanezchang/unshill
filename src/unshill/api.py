"""FastAPI workbench server for Unshill visualization and live thread diagnostics."""

from __future__ import annotations

import json
import os
import pathlib
from datetime import UTC, datetime
from urllib.parse import urlparse

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field

from .analysis import diagnose_records, diagnose_text, run_cohort_audit
from .bench.evaluator import compute_cohen_kappa
from .config import ProvenanceConfig
from .providers import ProviderError, RedditAPIProvider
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
    mode: str = Field(default="snippet", pattern="^(snippet|permalink)$")
    text: str = ""
    permalink: str = ""
    subreddit: str = "SaaS"
    target_brand: str = ""


class AnnotationLabelRequest(BaseModel):
    case_id: str = Field(min_length=1, max_length=64)
    label: str = Field(pattern="^(promo|organic|uncertain)$")
    note: str = ""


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
        os.environ.get("REDDIT_API_TOKEN", "").strip()
        or os.environ.get("ENSEMBLEDATA_API_TOKEN", "").strip()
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

    @app.get("/api/annotate/queue")
    def api_annotate_queue() -> dict:
        q_file = cal_dir / "human_calibration_60.jsonl"
        l_file = cal_dir / "human_calibration_60_labels.json"
        items: list[dict] = []
        if q_file.exists():
            for line in q_file.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line:
                    items.append(json.loads(line))
        saved_labels = json.loads(l_file.read_text(encoding="utf-8")) if l_file.exists() else {}
        return {"items": items, "labels": saved_labels}

    @app.post("/api/annotate/label")
    def api_annotate_label(req: AnnotationLabelRequest) -> dict:
        cal_dir.mkdir(parents=True, exist_ok=True)
        l_file = cal_dir / "human_calibration_60_labels.json"
        saved = json.loads(l_file.read_text(encoding="utf-8")) if l_file.exists() else {}
        saved[req.case_id] = {
            "label": req.label,
            "note": req.note.strip(),
            "updated_utc": datetime.now(tz=UTC).isoformat(),
        }
        l_file.write_text(json.dumps(saved, indent=2, ensure_ascii=True), encoding="utf-8")
        return {"status": "saved", "case_id": req.case_id, "label": req.label, "total_labeled": len(saved)}

    @app.get("/api/annotate/report")
    def api_annotate_report() -> dict:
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

        permalink = _normalize_reddit_permalink(req.permalink)
        if not _live_api_configured():
            raise HTTPException(
                status_code=503,
                detail="REDDIT_API_TOKEN is not configured; switch to Snippet mode for offline diagnostics.",
            )
        try:
            with RedditAPIProvider() as ed:
                live_comments = ed.fetch_post_comments(permalink)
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
