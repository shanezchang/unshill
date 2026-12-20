"""Build the 150-account stratified 3-class double-blind human audit queue and portable HTML packs.

Sampling design (zero-confounder, drawn strictly from Track A uniform cross-Reddit timelines):
  - Tier 1 — Shared IAA Core (`aud_001`..`aud_060`, n=60):
      25 consensus-positive + 25 consensus-negative + 10 GPT-vs-Claude boundary cases (shuffled).
      Every participating human annotator labels these 60 accounts independently to establish
      true double-blind Human-vs-Human Cohen's kappa (and Fleiss' kappa for >=3 annotators).
  - Tier 2 — Stratified Expansion (`aud_061`..`aud_150`, n=90):
      50 additional consensus-positive + 40 additional consensus-negative accounts (shuffled).
      Expands the 3-class human gold set to 150 unique accounts (58.8% of the 238 consensus
      Track A census plus 10 boundary accounts).

Outputs (all local & gitignored):
  - `data/unshillbench/human_audit_150_3class.jsonl` (strictly blinded; zero scores/labels)
  - `data/unshillbench/human_audit_150_3class_key.json` (private scoring key; never served to UI)
  - `outputs/paper_v1/Unshill_Blind_Audit_Core60_Portable.html` (standalone offline pack for peers)
  - `outputs/paper_v1/Unshill_Blind_Audit_Full150_Portable.html` (standalone offline 150 pack)
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import pathlib
import random
import re
from typing import Any

from unshill.analysis.entities import extract_brands
from unshill.analysis.provenance import (
    IGNORED_AUTHORS,
    PROMO_HEAVY_SUBREDDITS,
    compute_author_provenance,
)
from unshill.storage import open_store, resolve_database_target

_REMOVED_RE = re.compile(r"\[(?:removed|deleted)\]", re.IGNORECASE)
_HTML_TEMPLATE_PLACEHOLDER = "/*__UNSHILL_PORTABLE_PAYLOAD__*/"


def _clean_text(text: str) -> str:
    return _REMOVED_RE.sub("", text or "").strip()


def _build_rich_dossier(author: str, posts: list[Any], comments: list[Any]) -> dict[str, Any]:
    its = sorted(list(posts) + list(comments), key=lambda x: x.created_utc)
    subs = collections.Counter(it.subreddit for it in its)
    non_promo = sum(1 for s in subs if s.lower() not in PROMO_HEAVY_SUBREDDITS)
    doms = collections.Counter(d for it in its for d in set(it.domains))
    brands = collections.Counter(
        b
        for it in its
        for b in set(extract_brands(f"{getattr(it, 'title', '')} {getattr(it, 'body', '')}"))
    )
    titles = [p.title.strip().lower() for p in posts if getattr(p, "title", "").strip()]
    dup_titles = sum(c - 1 for c in collections.Counter(titles).values() if c >= 2)
    ts = sorted(it.created_utc for it in its if it.created_utc)
    span_days = round((max(ts) - min(ts)) / 86400.0, 1) if len(ts) >= 2 else 0.0

    # Compute 24h max post burst
    post_ts = sorted(p.created_utc for p in posts if p.created_utc)
    max_burst = 0
    left = 0
    for right, t in enumerate(post_ts):
        while post_ts[left] < t - 86400:
            left += 1
        max_burst = max(max_burst, right - left + 1)

    snippets: list[str] = []
    for c in comments[:6]:
        txt = _clean_text(c.body)[:360]
        if txt:
            snippets.append(f"[COMMENT r/{c.subreddit}] {txt}")
    for p in posts[:8]:
        title = _clean_text(p.title)[:160]
        body = _clean_text(p.body)[:240]
        entry = f"[POST r/{p.subreddit}] {title}" + (f" :: {body}" if body else "")
        snippets.append(entry)

    return {
        "author": author,
        "posts_count": len(posts),
        "comments_count": len(comments),
        "unique_subreddits": len(subs),
        "non_promo_subreddits": non_promo,
        "span_days": span_days,
        "duplicate_titles": dup_titles,
        "burst_24h_posts": max_burst if max_burst >= 2 else 0,
        "subreddits": dict(subs.most_common(12)),
        "external_domains": dict(doms.most_common(10)),
        "brand_mentions": dict(brands.most_common(10)),
        "snippets": snippets[:12],
    }


def _render_portable_html(items: list[dict[str, Any]], title_suffix: str) -> str:
    payload_json = json.dumps(items, ensure_ascii=True).replace("</", "<\\/")
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Unshill Blinded 3-Class Human Audit — {title_suffix}</title>
  <style>
    :root {{
      --bg-canvas: #F5F4F0; --bg-surface: #FFFFFF; --bg-subtle: #ECEAE4;
      --border: #DEDBD2; --border-strong: #C7C3B6;
      --ink-primary: #14161A; --ink-secondary: #505664; --ink-tertiary: #69707F;
      --stealth: #C93B25; --stealth-soft: rgba(201,59,37,0.09);
      --disclosed: #B45309; --disclosed-soft: rgba(180,83,9,0.10);
      --organic: #0F766E; --organic-soft: rgba(15,118,110,0.10);
      --skip: #475569; --skip-soft: rgba(71,85,105,0.10);
    }}
    [data-theme="dark"] {{
      --bg-canvas: #0F1115; --bg-surface: #15181F; --bg-subtle: #1C2029;
      --border: #262B36; --border-strong: #373E4E;
      --ink-primary: #F1F2F6; --ink-secondary: #9CA3B2; --ink-tertiary: #7E8698;
      --stealth: #E14B32; --stealth-soft: rgba(225,75,50,0.15);
      --disclosed: #F59E0B; --disclosed-soft: rgba(245,158,11,0.15);
      --organic: #2DD4BF; --organic-soft: rgba(45,212,191,0.14);
      --skip: #94A3B8; --skip-soft: rgba(148,163,184,0.14);
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0; background: var(--bg-canvas); color: var(--ink-primary);
      font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
      font-size: 14px; line-height: 1.55; -webkit-font-smoothing: antialiased;
    }}
    .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-variant-numeric: tabular-nums; }}
    .topbar {{
      position: sticky; top: 0; z-index: 20; min-height: 56px;
      background: var(--bg-surface); border-bottom: 1px solid var(--border);
      display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px;
      padding: 8px 20px;
    }}
    .brand {{ display: flex; align-items: center; gap: 8px; font-weight: 700; letter-spacing: -0.01em; }}
    .badge {{
      font-size: 11px; padding: 2px 8px; border-radius: 4px;
      border: 1px solid var(--border); background: var(--bg-subtle); color: var(--ink-secondary);
    }}
    .badge.core {{ border-color: rgba(15,118,110,0.35); background: var(--organic-soft); color: var(--organic); }}
    .controls {{ display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }}
    .input-sm {{
      font: inherit; font-size: 13px; padding: 6px 10px; border-radius: 6px; width: 140px;
      border: 1px solid var(--border-strong); background: var(--bg-canvas); color: var(--ink-primary);
    }}
    .btn {{
      font: inherit; font-weight: 500; font-size: 13px; padding: 6px 12px; border-radius: 6px;
      border: 1px solid var(--border-strong); background: var(--bg-surface); color: var(--ink-primary);
      cursor: pointer; transition: background 140ms ease-out;
    }}
    .btn:hover {{ background: var(--bg-subtle); }}
    .btn.primary {{ background: var(--organic); border-color: var(--organic); color: #FFF; }}
    .btn.primary:hover {{ opacity: 0.92; }}
    .wrap {{ max-width: 980px; margin: 18px auto 48px; padding: 0 18px; }}
    .rubric {{
      background: var(--bg-surface); border: 1px solid var(--border); border-radius: 8px;
      padding: 12px 16px; margin-bottom: 14px;
    }}
    .rubric-grid {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 10px; margin-top: 8px; }}
    @media (max-width: 760px) {{ .rubric-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} }}
    .r-item {{ padding: 8px 10px; border-radius: 6px; border: 1px solid var(--border); background: var(--bg-canvas); font-size: 12px; }}
    .r-item strong {{ display: block; margin-bottom: 2px; font-size: 12.5px; }}
    .progress-bar {{
      display: flex; flex-wrap: wrap; align-items: center; gap: 12px; margin-bottom: 14px;
      padding: 10px 16px; background: var(--bg-surface); border: 1px solid var(--border); border-radius: 8px;
    }}
    .meter {{ flex: 1; min-width: 140px; height: 7px; background: var(--bg-subtle); border-radius: 4px; overflow: hidden; }}
    .meter-fill {{ height: 100%; background: var(--organic); width: 0%; transition: width 140ms ease-out; }}
    .card {{
      background: var(--bg-surface); border: 1px solid var(--border); border-radius: 8px;
      padding: 18px 20px; margin-bottom: 16px;
    }}
    .card-hdr {{
      display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px;
      padding-bottom: 12px; border-bottom: 1px solid var(--border); margin-bottom: 14px;
    }}
    .kpi-grid {{ display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 8px; margin-bottom: 14px; }}
    @media (max-width: 680px) {{ .kpi-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} }}
    .kpi {{ background: var(--bg-subtle); border: 1px solid var(--border); border-radius: 6px; padding: 8px 10px; }}
    .kpi-label {{ font-size: 10.5px; color: var(--ink-tertiary); text-transform: uppercase; letter-spacing: 0.04em; }}
    .kpi-val {{ font-size: 16px; font-weight: 600; margin-top: 2px; }}
    .pill-row {{ display: flex; flex-wrap: wrap; gap: 6px; margin: 6px 0 12px; }}
    .pill {{ font-size: 12px; padding: 2px 8px; border-radius: 4px; background: var(--bg-subtle); border: 1px solid var(--border); color: var(--ink-secondary); }}
    .pill.accent {{ background: var(--stealth-soft); border-color: rgba(201,59,37,0.3); color: var(--stealth); }}
    .snippet-list {{ list-style: none; margin: 0; padding: 0; display: flex; flex-direction: column; gap: 7px; }}
    .snippet {{ padding: 9px 12px; border-radius: 6px; background: var(--bg-canvas); border: 1px solid var(--border); font-size: 13px; word-break: break-word; }}
    .actions {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 10px; margin-top: 16px; }}
    @media (max-width: 760px) {{ .actions {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} }}
    .act-btn {{
      font: inherit; font-weight: 600; font-size: 13px; padding: 12px 10px; border-radius: 8px; cursor: pointer;
      display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 3px; text-align: center;
      border: 1.5px solid var(--border-strong); background: var(--bg-surface); color: var(--ink-primary);
      transition: all 140ms ease-out;
    }}
    .act-btn small {{ font-weight: 400; font-size: 11px; opacity: 0.82; }}
    .act-btn.stealth {{ border-color: var(--stealth); color: var(--stealth); }}
    .act-btn.stealth.selected, .act-btn.stealth:hover {{ background: var(--stealth); color: #FFF; }}
    .act-btn.disclosed {{ border-color: var(--disclosed); color: var(--disclosed); }}
    .act-btn.disclosed.selected, .act-btn.disclosed:hover {{ background: var(--disclosed); color: #FFF; }}
    .act-btn.organic {{ border-color: var(--organic); color: var(--organic); }}
    .act-btn.organic.selected, .act-btn.organic:hover {{ background: var(--organic); color: #FFF; }}
    .act-btn.skip {{ border-color: var(--skip); color: var(--skip); }}
    .act-btn.skip.selected, .act-btn.skip:hover {{ background: var(--skip); color: #FFF; }}
    .nav-row {{ display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px; margin-top: 14px; font-size: 12px; color: var(--ink-tertiary); }}
  </style>
</head>
<body>
  <header class="topbar">
    <div class="brand">
      <span>UNSHILL</span>
      <span class="badge mono">OFFLINE 3-CLASS BLIND AUDIT · {title_suffix}</span>
    </div>
    <div class="controls">
      <label class="mono" style="font-size:12px;color:var(--ink-secondary)">ID:</label>
      <input id="annotatorInput" class="input-sm mono" placeholder="e.g. ann2" />
      <button class="btn" id="btnNextUnlabeled">Next Unlabeled (U)</button>
      <button class="btn primary" id="btnExport">Download Results JSON</button>
      <button class="btn" id="btnTheme">Dark</button>
    </div>
  </header>

  <main class="wrap">
    <section class="rubric">
      <div style="display:flex;justify-content:space-between;align-items:center;">
        <strong style="font-size:13px;">3-Class Annotation Rubric (Strictly Blinded — Judge on Timeline Evidence Only)</strong>
        <span class="mono" style="font-size:11.5px;color:var(--ink-tertiary);">Auto-saved locally in browser</span>
      </div>
      <div class="rubric-grid">
        <div class="r-item"><strong style="color:var(--stealth);">[1] Undisclosed Astroturf</strong>Pushes a product/domain without disclosing affiliation, or runs repetitive corporate/SEO spam or covert reply-guy funnels.</div>
        <div class="r-item"><strong style="color:var(--disclosed);">[2] Disclosed Founder</strong>Promotes or seeks feedback on own product while explicitly disclosing ownership ("I built...", "disclosure: founder").</div>
        <div class="r-item"><strong style="color:var(--organic);">[3] Organic User</strong>Normal buyer, developer, student, hobbyist, or mentor discussing mainstream tools with no personal product push.</div>
        <div class="r-item"><strong style="color:var(--skip);">[4] Uncertain / Skip</strong>Too sparse or ambiguous to judge confidently (aim for &lt;10% of cases).</div>
      </div>
    </section>

    <div class="progress-bar">
      <span class="mono" id="progressText">0 / 0 labeled</span>
      <div class="meter"><div class="meter-fill" id="meterFill"></div></div>
      <span class="mono" id="pctText" style="color:var(--ink-secondary);">0%</span>
    </div>

    <section class="card" id="caseCard"></section>
  </main>

  <script>
    const ITEMS = {payload_json};
    let annotatorId = (localStorage.getItem('unshill-portable-annotator') || 'annotator_2').trim();
    const annInput = document.getElementById('annotatorInput');
    annInput.value = annotatorId;

    function storeKey() {{ return 'unshill-portable-labels-v2:' + annotatorId + ':' + ITEMS.length; }}
    let labels = JSON.parse(localStorage.getItem(storeKey()) || '{{}}');
    let cur = 0;

    annInput.addEventListener('change', () => {{
      const v = annInput.value.trim().replace(/[^a-zA-Z0-9_-]/g, '') || 'annotator_2';
      annotatorId = v;
      annInput.value = v;
      localStorage.setItem('unshill-portable-annotator', v);
      labels = JSON.parse(localStorage.getItem(storeKey()) || '{{}}');
      renderCase();
    }});

    function applyTheme(t) {{
      document.documentElement.setAttribute('data-theme', t);
      document.getElementById('btnTheme').textContent = t === 'dark' ? 'Light' : 'Dark';
      localStorage.setItem('unshill-theme', t);
    }}
    applyTheme(localStorage.getItem('unshill-theme') || 'light');
    document.getElementById('btnTheme').onclick = () =>
      applyTheme(document.documentElement.getAttribute('data-theme') === 'dark' ? 'light' : 'dark');

    function esc(s) {{
      return String(s ?? '').replace(/[&<>"']/g, c => ({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}}[c]));
    }}

    function updateProgress() {{
      const done = ITEMS.filter(it => labels[it.case_id] && labels[it.case_id].label).length;
      const coreDone = ITEMS.filter(it => it.tier === 'iaa_core_60' && labels[it.case_id] && labels[it.case_id].label).length;
      const coreTot = ITEMS.filter(it => it.tier === 'iaa_core_60').length;
      const pct = ITEMS.length ? Math.round((100 * done) / ITEMS.length) : 0;
      document.getElementById('progressText').textContent =
        coreTot < ITEMS.length ? `Core60: ${{coreDone}}/${{coreTot}} · Total: ${{done}}/${{ITEMS.length}}` : `${{done}} / ${{ITEMS.length}} labeled`;
      document.getElementById('meterFill').style.width = `${{pct}}%`;
      document.getElementById('pctText').textContent = `${{pct}}%`;
    }}

    function renderCase() {{
      updateProgress();
      const it = ITEMS[cur];
      const curLbl = (labels[it.case_id] || {{}}).label || '';
      const subPills = Object.entries(it.subreddits || {{}}).map(([s, n]) => `<span class="pill mono">r/${{esc(s)}} (${{n}})</span>`).join('');
      const domPills = Object.entries(it.external_domains || {{}}).map(([d, n]) => `<span class="pill accent mono">${{esc(d)}} (${{n}})</span>`).join('');
      const brandPills = Object.entries(it.brand_mentions || {{}}).map(([b, n]) => `<span class="pill accent mono">${{esc(b)}} (${{n}})</span>`).join('');
      const snippets = (it.snippets || []).map(s => `<li class="snippet">${{esc(s)}}</li>`).join('') || '<li class="snippet">No snippets captured.</li>';
      const tierBadge = it.tier === 'iaa_core_60'
        ? '<span class="badge core mono">IAA CORE (#1–#60)</span>'
        : '<span class="badge mono">EXPANSION (#61–#150)</span>';

      document.getElementById('caseCard').innerHTML = `
        <div class="card-hdr">
          <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
            <span class="mono" style="font-weight:700;font-size:15px;">${{esc(it.case_id)}}</span>
            <span class="mono" style="color:var(--ink-tertiary);">${{esc(it.author_hash)}}</span>
            ${{tierBadge}}
          </div>
          <span class="badge mono">Case ${{cur + 1}} / ${{ITEMS.length}} · ${{curLbl ? curLbl.toUpperCase() : 'UNLABELED'}}</span>
        </div>
        <div class="kpi-grid">
          <div class="kpi"><div class="kpi-label">Posts</div><div class="kpi-val mono">${{it.posts_count}}</div></div>
          <div class="kpi"><div class="kpi-label">Comments</div><div class="kpi-val mono">${{it.comments_count}}</div></div>
          <div class="kpi"><div class="kpi-label">Subreddits</div><div class="kpi-val mono">${{it.unique_subreddits}}</div></div>
          <div class="kpi"><div class="kpi-label">Span (Days)</div><div class="kpi-val mono">${{it.span_days}}</div></div>
          <div class="kpi"><div class="kpi-label">Dup Titles</div><div class="kpi-val mono">${{it.duplicate_titles}}</div></div>
        </div>
        <div style="font-size:11.5px;color:var(--ink-tertiary);font-weight:600;">ACTIVE SUBREDDITS</div>
        <div class="pill-row">${{subPills || '<span class="pill">None</span>'}}</div>
        ${{(domPills || brandPills) ? `<div style="font-size:11.5px;color:var(--ink-tertiary);font-weight:600;">DOMAINS &amp; LINK-LESS BRANDS</div><div class="pill-row">${{domPills}}${{brandPills}}</div>` : ''}}
        <div style="font-size:11.5px;color:var(--ink-tertiary);font-weight:600;margin-bottom:6px;">BLINDED ACCOUNT TIMELINE SAMPLES</div>
        <ul class="snippet-list">${{snippets}}</ul>
        <div class="actions">
          <button class="act-btn stealth ${{curLbl==='undisclosed_promo'?'selected':''}}" onclick="submitLabel('undisclosed_promo')">
            <span>[1] Undisclosed Astroturf</span><small>Stealth promo / SEO farm</small>
          </button>
          <button class="act-btn disclosed ${{curLbl==='disclosed_founder'?'selected':''}}" onclick="submitLabel('disclosed_founder')">
            <span>[2] Disclosed Founder</span><small>Explicit ownership disclosure</small>
          </button>
          <button class="act-btn organic ${{curLbl==='organic'?'selected':''}}" onclick="submitLabel('organic')">
            <span>[3] Organic User</span><small>Normal buyer / dev / hobbyist</small>
          </button>
          <button class="act-btn skip ${{curLbl==='uncertain'?'selected':''}}" onclick="submitLabel('uncertain')">
            <span>[4] Uncertain / Skip</span><small>Insufficient evidence</small>
          </button>
        </div>
        <div class="nav-row">
          <div>
            <button class="btn" onclick="step(-1)" ${{cur===0?'disabled':''}}>Prev (K)</button>
            <button class="btn" onclick="step(1)" ${{cur>=ITEMS.length-1?'disabled':''}}>Next (J)</button>
          </div>
          <span class="mono">Keys: 1 Stealth · 2 Disclosed · 3 Organic · 4 Skip · J/K Nav · U Next Unlabeled</span>
        </div>
      `;
    }}

    function step(delta) {{ cur = Math.max(0, Math.min(ITEMS.length - 1, cur + delta)); renderCase(); }}
    function jumpNextUnlabeled() {{
      const idx = ITEMS.findIndex((it, i) => i >= cur && !(labels[it.case_id] && labels[it.case_id].label));
      if (idx !== -1) {{ cur = idx; renderCase(); return; }}
      const w = ITEMS.findIndex(it => !(labels[it.case_id] && labels[it.case_id].label));
      if (w !== -1) {{ cur = w; renderCase(); }}
    }}
    function submitLabel(lbl) {{
      const it = ITEMS[cur];
      labels[it.case_id] = {{ label: lbl, updated_utc: new Date().toISOString() }};
      localStorage.setItem(storeKey(), JSON.stringify(labels));
      renderCase();
      if (cur < ITEMS.length - 1) {{ cur += 1; renderCase(); }}
    }}

    document.getElementById('btnNextUnlabeled').onclick = jumpNextUnlabeled;
    document.getElementById('btnExport').onclick = () => {{
      const payload = {{
        schema: 'unshill-3class-v2',
        annotator_id: annotatorId,
        exported_utc: new Date().toISOString(),
        total_labeled: Object.keys(labels).length,
        labels: labels
      }};
      const blob = new Blob([JSON.stringify(payload, null, 2)], {{ type: 'application/json' }});
      const a = document.createElement('a');
      a.href = URL.createObjectURL(blob);
      a.download = `unshill_audit_${{annotatorId}}_${{Object.keys(labels).length}}of${{ITEMS.length}}.json`;
      a.click();
    }};

    window.addEventListener('keydown', (e) => {{
      if (e.target && ['INPUT','TEXTAREA'].includes(e.target.tagName)) return;
      if (e.key === '1') submitLabel('undisclosed_promo');
      else if (e.key === '2') submitLabel('disclosed_founder');
      else if (e.key === '3') submitLabel('organic');
      else if (e.key === '4') submitLabel('uncertain');
      else if (e.key === 'ArrowRight' || e.key === 'j' || e.key === 'J') step(1);
      else if (e.key === 'ArrowLeft' || e.key === 'k' || e.key === 'K') step(-1);
      else if (e.key === 'u' || e.key === 'U') jumpNextUnlabeled();
    }});

    const firstUn = ITEMS.findIndex(it => !(labels[it.case_id] && labels[it.case_id].label));
    cur = firstUn !== -1 ? firstUn : 0;
    renderCase();
  </script>
</body>
</html>"""


def main() -> int:
    parser = argparse.ArgumentParser(description="Build 150-account 3-class double-blind human audit queue.")
    parser.add_argument("--db", default=os.environ.get("UNSHILL_DATABASE_URL", "postgresql://unshill:unshill@127.0.0.1:5432/unshill"))
    parser.add_argument("--cal-dir", type=pathlib.Path, default=pathlib.Path("data/unshillbench"))
    parser.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("outputs/paper_v1"))
    args = parser.parse_args()

    ta_in = json.loads((args.out_dir / "track_a_transformer_inputs.json").read_text(encoding="utf-8"))
    cons_authors: list[str] = ta_in["authors"]
    cons_y: list[bool] = ta_in["y_true"]
    cons_map = dict(zip(cons_authors, cons_y, strict=True))

    # Load v1 60-case blind queue & key to recover the exact 10 GPT-vs-Claude disagreement boundary authors
    old_q = [
        json.loads(line)
        for line in (args.cal_dir / "human_calibration_60.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    old_key = json.loads((args.cal_dir / "human_calibration_60_key.json").read_text(encoding="utf-8"))
    boundary_hashes: dict[str, dict[str, Any]] = {}
    for row in old_q:
        k = old_key.get(row["case_id"], {})
        if k.get("jury_consensus") is None:
            boundary_hashes[row["author_hash"]] = k

    target = resolve_database_target(args.db)
    with open_store(target) as st:
        all_posts = st.list_posts()
        all_comments = st.list_comments()

    live_posts = [p for p in all_posts if p.source_provider != "pullpush"]
    live_comments = [c for c in all_comments if c.source_provider != "pullpush"]
    p_by_a: dict[str, list[Any]] = collections.defaultdict(list)
    c_by_a: dict[str, list[Any]] = collections.defaultdict(list)
    for p in live_posts:
        if p.author not in IGNORED_AUTHORS:
            p_by_a[p.author].append(p)
    for c in live_comments:
        if c.author not in IGNORED_AUTHORS:
            c_by_a[c.author].append(c)

    all_live_authors = sorted(set(p_by_a) | set(c_by_a))
    boundary_authors: list[tuple[str, dict[str, Any]]] = []
    for a in all_live_authors:
        h = "u_" + hashlib.sha256(f"unshill-v12-cal:{a}".encode()).hexdigest()[:12]
        if h in boundary_hashes:
            boundary_authors.append((a, boundary_hashes[h]))

    print(f"[load] consensus={len(cons_authors)} (pos={sum(cons_y)}, neg={len(cons_y)-sum(cons_y)}), recovered_boundary={len(boundary_authors)}", flush=True)

    # Compute Unshill provenance profiles on live cohort for private key
    profiles = compute_author_provenance(live_posts, live_comments)
    pmap = {pr.author: pr for pr in profiles}

    pos_authors = [a for a, y in cons_map.items() if y]
    neg_authors = [a for a, y in cons_map.items() if not y]
    rng_core = random.Random(20261220)
    rng_core.shuffle(pos_authors)
    rng_core.shuffle(neg_authors)
    rng_core.shuffle(boundary_authors)

    # Tier 1: Shared Double-Blind IAA Core (n=60: 25 cons_pos + 25 cons_neg + 10 boundary)
    core_specs: list[tuple[str, str, bool | None, bool, bool]] = []
    for a in pos_authors[:25]:
        core_specs.append((a, "iaa_core_60", True, True, True))
    for a in neg_authors[:25]:
        core_specs.append((a, "iaa_core_60", False, False, False))
    for a, bk in boundary_authors[:10]:
        core_specs.append((a, "iaa_core_60", None, bool(bk["judge_a_label"]), bool(bk["judge_b_label"])))
    rng_core.shuffle(core_specs)

    # Tier 2: Stratified Expansion (n=90: 50 cons_pos + 40 cons_neg)
    exp_specs: list[tuple[str, str, bool | None, bool, bool]] = []
    for a in pos_authors[25:75]:
        exp_specs.append((a, "expansion_90", True, True, True))
    for a in neg_authors[25:65]:
        exp_specs.append((a, "expansion_90", False, False, False))
    rng_exp = random.Random(20261221)
    rng_exp.shuffle(exp_specs)

    full_specs = core_specs + exp_specs
    q_rows: list[dict[str, Any]] = []
    k_map: dict[str, dict[str, Any]] = {}

    for idx, (author, tier, cons_lbl, ja, jb) in enumerate(full_specs, start=1):
        cid = f"aud_{idx:03d}"
        ahash = "u_" + hashlib.sha256(f"unshill-v2-3class:{author}".encode()).hexdigest()[:12]
        d = _build_rich_dossier(author, p_by_a[author], c_by_a[author])
        q_rows.append(
            {
                "case_id": cid,
                "tier": tier,
                "author_hash": ahash,
                "posts_count": d["posts_count"],
                "comments_count": d["comments_count"],
                "unique_subreddits": d["unique_subreddits"],
                "span_days": d["span_days"],
                "duplicate_titles": d["duplicate_titles"],
                "burst_24h_posts": d["burst_24h_posts"],
                "subreddits": d["subreddits"],
                "external_domains": d["external_domains"],
                "brand_mentions": d["brand_mentions"],
                "snippets": d["snippets"],
            }
        )
        pr = pmap.get(author)
        k_map[cid] = {
            "author": author,
            "author_hash": ahash,
            "tier": tier,
            "judge_a_label": ja,
            "judge_b_label": jb,
            "jury_consensus": cons_lbl,
            "unshill_pred": bool(pr and pr.authenticity_score <= 75),
            "unshill_prob": float(pr.risk_probability) if pr else 0.05,
        }

    args.cal_dir.mkdir(parents=True, exist_ok=True)
    (args.cal_dir / "annotations_3class").mkdir(parents=True, exist_ok=True)
    q_path = args.cal_dir / "human_audit_150_3class.jsonl"
    k_path = args.cal_dir / "human_audit_150_3class_key.json"
    q_path.write_text("\n".join(json.dumps(r, ensure_ascii=True) for r in q_rows) + "\n", encoding="utf-8")
    k_path.write_text(json.dumps(k_map, indent=2, ensure_ascii=True), encoding="utf-8")

    # Render standalone zero-dependency portable HTML files for offline/remote peer annotators!
    core_items = [r for r in q_rows if r["tier"] == "iaa_core_60"]
    p60 = args.out_dir / "Unshill_Blind_Audit_Core60_Portable.html"
    p150 = args.out_dir / "Unshill_Blind_Audit_Full150_Portable.html"
    p60.write_text(_render_portable_html(core_items, "Core 60 IAA"), encoding="utf-8")
    p150.write_text(_render_portable_html(q_rows, "Full 150 Audit"), encoding="utf-8")

    print(
        f"[done] exported {len(q_rows)} accounts (core60={len(core_items)}, exp90={len(q_rows)-len(core_items)})\n"
        f"  queue -> {q_path}\n"
        f"  key   -> {k_path}\n"
        f"  html  -> {p60} ({p60.stat().st_size // 1024} KB)\n"
        f"  html  -> {p150} ({p150.stat().st_size // 1024} KB)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
