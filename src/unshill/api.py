"""FastAPI workbench server for Unshill visualization and live thread diagnostics."""

from __future__ import annotations

import os
import pathlib
from urllib.parse import urlparse

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field

from .analysis import diagnose_records, diagnose_text, run_cohort_audit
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
) -> FastAPI:
    app = FastAPI(
        title="Unshill Workbench",
        version="0.2.0",
        description="Anti-astroturfing Reddit market intelligence workbench and live diagnostic API.",
    )
    resolved_target = resolve_database_target(db_target)
    summary_cache: dict[tuple[int, int, int, int], dict] = {}

    @app.get("/", response_class=HTMLResponse)
    def serve_index() -> HTMLResponse:
        html = (_WEB_DIR / "index.html").read_text(encoding="utf-8")
        html = html.replace("<!--__UNSHILL_FONTS__-->", _SERVER_FONT_STYLE)
        html = html.replace("<!--__UNSHILL_BOOTSTRAP__-->", "")
        return HTMLResponse(content=html)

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
