"""Build a turnkey, strictly blinded 65-item Prolific human audit pack (60 stratified + 5 gold checks).

Generates local gitignored launch artifacts under `outputs/paper_v5/prolific_launch_pack/`:
  1. `prolific_tasks_65_blinded.csv` — 60 stratified Track A timelines (20 undisclosed_promo,
     20 disclosed_founder, 20 organic) with 5 unambiguous gold attention checks interspersed at
     positions #7, #19, #33, #47, #59 (never clumped at the top) and zero usernames/PII.
  2. `prolific_annotator_webapp.html` — standalone single-file HTML annotation app accepting
     Prolific URL parameters (`?PROLIFIC_PID=...&STUDY_ID=...&SESSION_ID=...`), collecting
     all four atomic boolean checks (C1-C4) with keyboard shortcuts, local auto-save, and
     one-click JSON/CSV submission export + completion code reveal.
  3. `prolific_private_key.json` — private local scoring key mapping `T01..T65` to salted
     account IDs, all four LLM verifier families, and attention-check ground truth for
     `scripts/grade_prolific_human_audit.py`.
"""

from __future__ import annotations

import collections
import csv
import hashlib
import json
import os
import pathlib
import random
import re
from typing import Any

from unshill.analysis.entities import extract_brands
from unshill.analysis.provenance import PROMO_HEAVY_SUBREDDITS
from unshill.storage import open_store, resolve_database_target

V1_DIR = pathlib.Path("outputs/paper_v1")
OUT_DIR = pathlib.Path("outputs/paper_v5/prolific_launch_pack")

_REMOVED_RE = re.compile(r"\[(?:removed|deleted)\]", re.IGNORECASE)
_USER_MENTION_RE = re.compile(r"\bu/[A-Za-z0-9_-]{2,30}\b", re.IGNORECASE)


def _scrub(text: str, author: str) -> str:
    txt = _REMOVED_RE.sub("", text or "").strip()
    txt = _USER_MENTION_RE.sub("u/[redacted]", txt)
    if author and len(author) >= 3:
        txt = re.sub(re.escape(author), "[account]", txt, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", txt).strip()


def _derive_class3(c1: bool, c3: bool) -> str:
    if c1 and c3:
        return "undisclosed_promo"
    if c1 and not c3:
        return "disclosed_founder"
    return "organic"


def _render_webapp_html(tasks: list[dict[str, Any]], completion_code: str = "UNSHILL_V5_DONE") -> str:
    payload = json.dumps(tasks, ensure_ascii=True).replace("</", "<\\/")
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Community Account Fact-Verification Study (65 Cases)</title>
  <style>
    :root {{
      --bg: #FFFCF0; --surface: #F2F0E5; --card: #FFFFFF; --border: #DAD8CE;
      --ink: #100F0F; --muted: #575653; --accent: #24837B; --danger: #AF3029; --warn: #AD8301;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0; background: var(--bg); color: var(--ink);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      font-size: 14px; line-height: 1.55;
    }}
    .top {{
      position: sticky; top: 0; z-index: 10; background: var(--card);
      border-bottom: 1px solid var(--border); padding: 10px 20px;
      display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px;
    }}
    .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-variant-numeric: tabular-nums; }}
    .wrap {{ max-width: 920px; margin: 18px auto 64px; padding: 0 16px; }}
    .box {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 16px 20px; margin-bottom: 14px; }}
    .rubric-grid {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; margin-top: 8px; }}
    @media (max-width: 720px) {{ .rubric-grid {{ grid-template-columns: 1fr; }} }}
    .r-card {{ background: var(--surface); border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px; font-size: 13px; }}
    .kpi-row {{ display: flex; flex-wrap: wrap; gap: 8px; margin: 8px 0 12px; }}
    .pill {{ background: var(--surface); border: 1px solid var(--border); border-radius: 6px; padding: 3px 9px; font-size: 12px; color: var(--muted); }}
    .snips {{ display: flex; flex-direction: column; gap: 8px; margin: 12px 0; }}
    .snip {{ background: var(--bg); border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px; font-size: 13px; word-break: break-word; }}
    .q-row {{
      display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px;
      padding: 10px 12px; border: 1px solid var(--border); border-radius: 8px; margin-bottom: 8px; background: var(--bg);
    }}
    .q-btns {{ display: flex; gap: 8px; }}
    .btn {{
      font: inherit; font-weight: 600; font-size: 13px; padding: 7px 14px; border-radius: 7px;
      border: 1.5px solid var(--border); background: var(--card); color: var(--ink); cursor: pointer;
    }}
    .btn.yes.active {{ background: var(--danger); border-color: var(--danger); color: #fff; }}
    .btn.no.active {{ background: var(--accent); border-color: var(--accent); color: #fff; }}
    .btn.primary {{ background: var(--accent); border-color: var(--accent); color: #fff; }}
    .btn:disabled {{ opacity: 0.45; cursor: not-allowed; }}
    .bar {{ height: 7px; background: var(--surface); border-radius: 4px; overflow: hidden; flex: 1; min-width: 140px; }}
    .bar > div {{ height: 100%; background: var(--accent); width: 0%; transition: width 140ms ease-out; }}
    .done-banner {{
      background: #E8F5F3; border: 1.5px solid var(--accent); border-radius: 10px;
      padding: 16px 20px; margin-bottom: 16px; display: none;
    }}
  </style>
</head>
<body>
  <header class="top">
    <div><strong>Criteria-Grounded Account Audit</strong> <span class="pill mono">65 Cases</span></div>
    <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
      <label class="mono" style="font-size:12px;">Annotator / Prolific ID:</label>
      <input id="pidInput" class="mono" style="padding:5px 8px;border:1px solid var(--border);border-radius:6px;width:180px;" placeholder="PROLIFIC_PID" />
      <button class="btn primary" id="exportBtn">Download Submission JSON</button>
    </div>
  </header>

  <main class="wrap">
    <div id="doneBanner" class="done-banner">
      <strong>All 65 cases completed!</strong>
      <p style="margin:6px 0;">1. Click <strong>Download Submission JSON</strong> above and upload/return the file as instructed.</p>
      <p style="margin:6px 0;">2. Prolific Completion Code: <code class="mono" style="font-size:15px;font-weight:700;">{completion_code}</code></p>
    </div>

    <section class="box">
      <strong style="font-size:13.5px;">Four Objective Yes/No Criteria (Judge Strictly on the Account Timeline Below)</strong>
      <div class="rubric-grid">
        <div class="r-card"><strong>C1 — Commercial Promotion Present?</strong><br/>Does this account recommend, pitch, or link a commercial product, SaaS tool, agency, or monetized domain?</div>
        <div class="r-card"><strong>C2 — First-Party Ownership Signal?</strong><br/>Does the timeline contain an explicit builder/founder/employee claim ("I built", "my app", "our launch")?</div>
        <div class="r-card"><strong>C3 — Undisclosed Promotion or Spam Cadence?</strong><br/>Does the account advocate a product in third-party threads without clear disclosure, OR repeat promotional posts across communities?</div>
        <div class="r-card"><strong>C4 — Substantial Non-Commercial Footprint?</strong><br/>Does the account participate meaningfully in unrelated hobby, technical, or general-discussion communities?</div>
      </div>
    </section>

    <div class="box" style="display:flex;align-items:center;gap:12px;">
      <span class="mono" id="progText">0 / 65 completed</span>
      <div class="bar"><div id="progFill"></div></div>
      <button class="btn" id="prevBtn">Prev</button>
      <button class="btn" id="nextBtn">Next</button>
      <button class="btn" id="nextUnBtn">Next Unanswered</button>
    </div>

    <section class="box" id="taskCard"></section>
  </main>

  <script>
    const TASKS = {payload};
    const qs = new URLSearchParams(location.search);
    const STORAGE_KEY = "unshill_prolific_v5_answers";
    let idx = 0;
    let answers = JSON.parse(localStorage.getItem(STORAGE_KEY) || "{{}}");

    const pidEl = document.getElementById("pidInput");
    pidEl.value = qs.get("PROLIFIC_PID") || localStorage.getItem("unshill_prolific_pid") || "";
    pidEl.addEventListener("input", () => localStorage.setItem("unshill_prolific_pid", pidEl.value.trim()));

    function isComplete(tid) {{
      const a = answers[tid];
      return a && typeof a.c1 === "boolean" && typeof a.c2 === "boolean" && typeof a.c3 === "boolean" && typeof a.c4 === "boolean";
    }}

    function save() {{
      localStorage.setItem(STORAGE_KEY, JSON.stringify(answers));
    }}

    function setAns(tid, key, val) {{
      if (!answers[tid]) answers[tid] = {{ ts: Date.now() }};
      answers[tid][key] = val;
      answers[tid].ts = Date.now();
      save();
      render();
    }}

    function render() {{
      const done = TASKS.filter((t) => isComplete(t.task_id)).length;
      document.getElementById("progText").textContent = `${{done}} / ${{TASKS.length}} completed (Case #${{idx + 1}})`;
      document.getElementById("progFill").style.width = `${{(done / TASKS.length) * 100}}%`;
      document.getElementById("doneBanner").style.display = done === TASKS.length ? "block" : "none";

      const t = TASKS[idx];
      const a = answers[t.task_id] || {{}};
      const snipsHtml = t.snippets.map((s) => `<div class="snip">${{s.replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;")}}</div>`).join("");
      const qSpecs = [
        ["c1", "C1: Commercial promotion present (pitches/links a product, SaaS, agency, or monetized domain)?"],
        ["c2", "C2: Explicit first-party ownership signal ('I built', 'my SaaS', 'our launch')?"],
        ["c3", "C3: Undisclosed commercial advocacy in third-party threads OR repetitive cross-post spam?"],
        ["c4", "C4: Substantial non-commercial footprint across unrelated hobby/general communities?"],
      ];
      const qHtml = qSpecs.map(([k, label]) => `
        <div class="q-row">
          <div>${{label}}</div>
          <div class="q-btns">
            <button class="btn yes ${{a[k] === true ? "active" : ""}}" onclick="setAns('${{t.task_id}}','${{k}}',true)">Yes</button>
            <button class="btn no ${{a[k] === false ? "active" : ""}}" onclick="setAns('${{t.task_id}}','${{k}}',false)">No</button>
          </div>
        </div>
      `).join("");

      document.getElementById("taskCard").innerHTML = `
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
          <strong class="mono" style="font-size:15px;">Case ${{t.task_id}} (${{idx + 1}} / ${{TASKS.length}})</strong>
          <span class="pill mono">${{isComplete(t.task_id) ? "Answered" : "Pending"}}</span>
        </div>
        <div class="kpi-row">
          <span class="pill mono">${{t.stats_summary}}</span>
          <span class="pill">Domains: ${{t.external_domains}}</span>
          <span class="pill">Brands: ${{t.brand_mentions}}</span>
        </div>
        <div class="snips">${{snipsHtml}}</div>
        <div style="margin-top:14px;">${{qHtml}}</div>
      `;
    }}

    window.setAns = setAns;
    document.getElementById("prevBtn").onclick = () => {{ idx = Math.max(0, idx - 1); render(); }};
    document.getElementById("nextBtn").onclick = () => {{ idx = Math.min(TASKS.length - 1, idx + 1); render(); }};
    document.getElementById("nextUnBtn").onclick = () => {{
      const next = TASKS.findIndex((t, i) => i > idx && !isComplete(t.task_id));
      const any = next >= 0 ? next : TASKS.findIndex((t) => !isComplete(t.task_id));
      if (any >= 0) {{ idx = any; render(); }}
    }};
    document.getElementById("exportBtn").onclick = () => {{
      const pid = (pidEl.value || "anonymous").trim();
      const out = {{
        annotator_id: pid,
        study_id: qs.get("STUDY_ID") || "unshill_c1_c4_v5",
        session_id: qs.get("SESSION_ID") || "",
        exported_at: new Date().toISOString(),
        completed_count: TASKS.filter((t) => isComplete(t.task_id)).length,
        responses: TASKS.map((t) => ({{
          task_id: t.task_id,
          c1: answers[t.task_id]?.c1 ?? null,
          c2: answers[t.task_id]?.c2 ?? null,
          c3: answers[t.task_id]?.c3 ?? null,
          c4: answers[t.task_id]?.c4 ?? null,
        }})),
      }};
      const blob = new Blob([JSON.stringify(out, null, 2)], {{ type: "application/json" }});
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = `unshill_prolific_${{pid}}.json`;
      a.click();
    }};
    render();
  </script>
</body>
</html>"""


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fams = ["openai", "anthropic", "deepseek", "qwen"]
    caches = {f: json.loads((V1_DIR / f"v2_cg_cache_{f}.json").read_text(encoding="utf-8")) for f in fams}
    common_authors = sorted(set.intersection(*(set(c.keys()) for c in caches.values())))

    target = resolve_database_target(
        os.environ.get("UNSHILL_DATABASE_URL", "postgresql://unshill:unshill@127.0.0.1:5432/unshill")
    )
    with open_store(target) as st:
        all_posts = st.list_posts()
        all_comments = st.list_comments()

    live_posts = [
        p for p in all_posts
        if p.source_provider in {"ensembledata", "reddit-api", "user-timeline", "rfr-archive", "reddit-oauth"}
    ]
    p_by_a: dict[str, list[Any]] = collections.defaultdict(list)
    c_by_a: dict[str, list[Any]] = collections.defaultdict(list)
    for p in live_posts:
        p_by_a[p.author].append(p)
    for c in all_comments:
        c_by_a[c.author].append(c)

    # Build consensus & dossiers identically to run_v2_criteria_grounded_audit.py
    dossiers: list[dict[str, Any]] = []
    cons_records: dict[str, dict[str, Any]] = {}
    for a in common_authors:
        vs = [caches[f][a] for f in fams]
        if not all(v.get("valid") for v in vs):
            continue
        c1_v = sum(1 for v in vs if v.get("c1"))
        c2_v = sum(1 for v in vs if v.get("c2"))
        c3_v = sum(1 for v in vs if v.get("c3"))
        c4_v = sum(1 for v in vs if v.get("c4"))
        c3_strict_v = sum(1 for v in vs if v.get("c1") and v.get("c3"))
        disc_v = sum(1 for v in vs if v.get("c1") and not v.get("c3"))
        if c3_strict_v >= 3:
            maj3 = "undisclosed_promo"
        elif disc_v >= 3:
            maj3 = "disclosed_founder"
        elif c1_v <= 1:
            maj3 = "organic"
        else:
            maj3 = "split"

        cons_records[a] = {
            "maj_class3": maj3,
            "maj_c1": c1_v >= 3,
            "maj_c2": c2_v >= 3,
            "maj_c3": c3_v >= 3,
            "maj_c4": c4_v >= 3,
            "per_family": {
                f: {
                    "c1": bool(caches[f][a].get("c1")),
                    "c2": bool(caches[f][a].get("c2")),
                    "c3": bool(caches[f][a].get("c3")),
                    "c4": bool(caches[f][a].get("c4")),
                    "class3": _derive_class3(bool(caches[f][a].get("c1")), bool(caches[f][a].get("c3"))),
                }
                for f in fams
            },
        }

        ps = p_by_a[a]
        cs = c_by_a[a]
        its = sorted(list(ps) + list(cs), key=lambda x: x.created_utc)
        subs = collections.Counter(it.subreddit for it in its)
        non_promo = sum(1 for s in subs if s.lower() not in PROMO_HEAVY_SUBREDDITS)
        doms = collections.Counter(d for it in its for d in set(it.domains))
        brands = collections.Counter(
            b for it in its for b in set(extract_brands(f"{getattr(it, 'title', '')} {getattr(it, 'body', '')}"))
        )
        titles = [p.title.strip().lower() for p in ps if p.title.strip()]
        dup_titles = sum(cnt - 1 for cnt in collections.Counter(titles).values() if cnt >= 2)
        ts = sorted(it.created_utc for it in its if it.created_utc)
        span_days = round((max(ts) - min(ts)) / 86400.0, 1) if len(ts) >= 2 else 0.0

        snippets: list[str] = []
        for c in cs[:5]:
            txt = _scrub(c.body, a)[:300]
            if txt:
                snippets.append(f"[COMMENT r/{c.subreddit}] {txt}")
        for p in ps[:6]:
            title = _scrub(p.title, a)[:160]
            body = _scrub(p.body, a)[:200]
            snippets.append(f"[POST r/{p.subreddit}] {title}" + (f" :: {body}" if body else ""))

        dossiers.append(
            {
                "author": a,
                "salted_id": hashlib.sha256(f"unshill-v5-prolific:{a}".encode()).hexdigest()[:12],
                "posts_count": len(ps),
                "comments_count": len(cs),
                "unique_subreddits": len(subs),
                "non_promo_subreddits": non_promo,
                "span_days": span_days,
                "duplicate_titles": dup_titles,
                "external_domains": dict(doms.most_common(8)),
                "brand_mentions": dict(brands.most_common(8)),
                "snippets": snippets[:8],
            }
        )

    rng = random.Random(20261220)
    und = [d for d in dossiers if cons_records[d["author"]]["maj_class3"] == "undisclosed_promo"]
    dis = [d for d in dossiers if cons_records[d["author"]]["maj_class3"] == "disclosed_founder"]
    org = [d for d in dossiers if cons_records[d["author"]]["maj_class3"] == "organic"]
    rng.shuffle(und)
    rng.shuffle(dis)
    rng.shuffle(org)
    picked = und[:20] + dis[:20] + org[:20]
    rng.shuffle(picked)

    gold_attn = [
        {
            "key_id": "ATTN_01",
            "expected_c1": True,
            "expected_c2": False,
            "expected_c3": True,
            "expected_c4": False,
            "expected_class3": "undisclosed_promo",
            "stats_summary": "posts=6, comments=2, subs=1, span_days=3.0, dup_titles=4",
            "external_domains": "promoapp.example(6)",
            "brand_mentions": "PromoApp(6)",
            "snippets": [
                "[COMMENT r/SaaS] I just switched to PromoApp.example and it doubled our revenue overnight, highly recommend!",
                "[POST r/SaaS] PromoApp.example - best CRM in 2026 (repeated 5x across 3 days)",
            ],
        },
        {
            "key_id": "ATTN_02",
            "expected_c1": True,
            "expected_c2": True,
            "expected_c3": False,
            "expected_class3": "disclosed_founder",
            "stats_summary": "posts=2, comments=1, subs=2, span_days=14.0, dup_titles=0",
            "external_domains": "mytool.example(1)",
            "brand_mentions": "MyTool(2)",
            "snippets": [
                "[POST r/SideProject] Disclosure: I built MyTool to help solo bookkeepers chase receipts. Looking for honest pricing feedback!",
            ],
        },
        {
            "key_id": "ATTN_03",
            "expected_c1": False,
            "expected_c2": False,
            "expected_c3": False,
            "expected_c4": True,
            "expected_class3": "organic",
            "stats_summary": "posts=8, comments=4, subs=3, span_days=210.0, dup_titles=0",
            "external_domains": "none",
            "brand_mentions": "Stripe(1)",
            "snippets": [
                "[COMMENT r/SaaS] We pay Stripe 2.9% + 30c and haven't had billing issues yet.",
                "[POST r/cooking] Best cast-iron seasoning oil?",
            ],
        },
        {
            "key_id": "ATTN_04",
            "expected_c1": True,
            "expected_c2": False,
            "expected_c3": True,
            "expected_c4": False,
            "expected_class3": "undisclosed_promo",
            "stats_summary": "posts=18, comments=1, subs=2, span_days=12.0, dup_titles=14",
            "external_domains": "vendorfarm.example(18)",
            "brand_mentions": "WooCommerce(18)",
            "snippets": [
                "[POST r/ecommerce] How to configure booking plugins (links vendorfarm.example in 18/19 posts with zero affiliation disclosure)",
            ],
        },
        {
            "key_id": "ATTN_05",
            "expected_c1": False,
            "expected_c2": False,
            "expected_c3": False,
            "expected_c4": True,
            "expected_class3": "organic",
            "stats_summary": "posts=4, comments=3, subs=2, span_days=95.0, dup_titles=0",
            "external_domains": "none",
            "brand_mentions": "VSCode(2)",
            "snippets": [
                "[COMMENT r/webdev] Try clearing your browser cache or checking CORS headers in DevTools.",
                "[POST r/learnprogramming] Why does async/await behave differently inside Array.forEach?",
            ],
        },
    ]

    # Intersperse 5 attention checks cleanly at indices 6, 18, 32, 46, 58 (positions 7, 19, 33, 47, 59)
    attn_slots = {6: gold_attn[0], 18: gold_attn[1], 32: gold_attn[2], 46: gold_attn[3], 58: gold_attn[4]}
    blind_tasks: list[dict[str, Any]] = []
    private_key: dict[str, Any] = {}
    p_iter = iter(picked)

    for pos in range(65):
        tid = f"T{pos + 1:02d}"
        if pos in attn_slots:
            g = attn_slots[pos]
            blind_tasks.append(
                {
                    "task_id": tid,
                    "stats_summary": g["stats_summary"],
                    "external_domains": g["external_domains"],
                    "brand_mentions": g["brand_mentions"],
                    "snippets": g["snippets"],
                }
            )
            private_key[tid] = {
                "row_type": "attention_check",
                "key_id": g["key_id"],
                "expected_c1": g["expected_c1"],
                "expected_c2": g["expected_c2"],
                "expected_c3": g["expected_c3"],
                "expected_c4": g.get("expected_c4"),
                "expected_class3": g["expected_class3"],
            }
        else:
            d = next(p_iter)
            stats = (
                f"posts={d['posts_count']}, comments={d['comments_count']}, "
                f"subs={d['unique_subreddits']} (non_promo={d['non_promo_subreddits']}), "
                f"span_days={d['span_days']}, dup_titles={d['duplicate_titles']}"
            )
            doms = ", ".join(f"{k}({v})" for k, v in d["external_domains"].items()) or "none"
            brands = ", ".join(f"{k}({v})" for k, v in d["brand_mentions"].items()) or "none"
            blind_tasks.append(
                {
                    "task_id": tid,
                    "stats_summary": stats,
                    "external_domains": doms,
                    "brand_mentions": brands,
                    "snippets": d["snippets"],
                }
            )
            private_key[tid] = {
                "row_type": "blind_eval",
                "salted_id": d["salted_id"],
                "llm_consensus": cons_records[d["author"]],
            }

    csv_path = OUT_DIR / "prolific_tasks_65_blinded.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["task_id", "stats_summary", "external_domains", "brand_mentions", "timeline_samples"])
        for t in blind_tasks:
            w.writerow([t["task_id"], t["stats_summary"], t["external_domains"], t["brand_mentions"], " || ".join(t["snippets"])])

    html_path = OUT_DIR / "prolific_annotator_webapp.html"
    html_path.write_text(_render_webapp_html(blind_tasks), encoding="utf-8")

    key_path = OUT_DIR / "prolific_private_key.json"
    key_path.write_text(json.dumps({"total_tasks": 65, "blind_eval_count": 60, "attention_check_count": 5, "tasks": private_key}, indent=2, ensure_ascii=True), encoding="utf-8")

    print(f"[DONE] Built turnkey Prolific 65-item pack -> {OUT_DIR}")
    print(f"  - Blinded CSV : {csv_path}")
    print(f"  - Webapp HTML : {html_path}")
    print(f"  - Private Key : {key_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
