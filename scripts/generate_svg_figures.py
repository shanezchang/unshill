"""Generate publication-grade, pure-white-canvas academic vector SVG figures for Unshill.

Print-scale typography invariant (USENIX two-column full width = 7.00 in = 504 pt):
  - viewBox width W = 1008 px  =>  exact 0.50 pt per SVG px at 100% print width.
  - Every body/label font size is >= 14.0 px (>= 7.0 pt in print); headers 16.0-17.5 px (8.0-8.75 pt).
  - Pure #FFFFFF background, Paul Tol Muted academic palette, zero drop shadows, zero fake LLM quotes,
    zero un-evaluated signal branches.
  - Outputs layered editable .svg + 2x .png + vector .pdf for LaTeX.
"""

from __future__ import annotations

import json
import pathlib
import subprocess


def build_fig1_teaser_svg(
    *,
    wild_hn_raw_srr: float = 46.9,
    wild_hn_url_srr: float = 57.3,
    wild_hn_unshill_srr: float = 12.5,
    wild_hn_scoped_srr: float = 8.3,
    wild_hn_url_p: str = "p = 0.0114",
    wild_hn_unshill_drop: float = 73.3,
    wild_hn_scoped_drop: float = 82.2,
) -> str:
    """Figure 1 (1008x430 => 7.00x2.99 in; min text 14px = 7.0pt): Link-less backfire vs. Unshill."""
    raw_w = round(200 * wild_hn_raw_srr / 100.0)
    url_w = round(200 * wild_hn_url_srr / 100.0)
    un_w = round(200 * wild_hn_unshill_srr / 100.0)
    sc_w = round(200 * wild_hn_scoped_srr / 100.0)
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1008 430" width="1008" height="430">
  <defs>
    <style>
      .sans {{ font-family: Arial, 'Helvetica Neue', 'DejaVu Sans', sans-serif; }}
      .serif {{ font-family: Georgia, 'Times New Roman', serif; }}
      .math {{ font-family: Georgia, 'Times New Roman', serif; font-style: italic; }}
      .mono {{ font-family: Consolas, 'Liberation Mono', monospace; }}
      .hdr {{ font-size: 16.0px; font-weight: 700; }}
      .sub {{ font-size: 14.5px; font-weight: 700; fill: #1E242B; }}
      .body {{ font-size: 14.2px; fill: #262E38; }}
      .lbl {{ font-size: 14.0px; fill: #475569; }}
      .tag {{ font-size: 14.0px; font-weight: 700; }}
    </style>
    <marker id="arrGray" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1.2 L 10 5 L 0 8.8 z" fill="#475569"/>
    </marker>
    <marker id="arrRose" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1.2 L 10 5 L 0 8.8 z" fill="#B5525C"/>
    </marker>
    <marker id="arrTeal" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1.2 L 10 5 L 0 8.8 z" fill="#2E7D6F"/>
    </marker>
  </defs>

  <rect x="0" y="0" width="1008" height="430" fill="#FFFFFF"/>

  <!-- ==================== ZONE 1: RETRIEVED THREAD & PROVENANCE ==================== -->
  <g id="zone1_thread">
    <rect x="8" y="8" width="332" height="414" rx="6" fill="#FFFFFF" stroke="#3A648C" stroke-width="1.3"/>
    <rect x="8" y="8" width="332" height="34" rx="6" fill="#EEF4F9" stroke="#3A648C" stroke-width="1.3"/>
    <rect x="8" y="34" width="332" height="8" fill="#EEF4F9"/>
    <line x1="8" y1="42" x2="340" y2="42" stroke="#3A648C" stroke-width="1"/>
    <text x="20" y="31" class="sans hdr" fill="#24425E">(1) Retrieved Thread &amp; History</text>

    <!-- Buyer Question -->
    <rect x="18" y="52" width="312" height="58" rx="5" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1"/>
    <text x="28" y="73" class="sans tag" fill="#24425E">Buyer Query (Reddit / Ask HN)</text>
    <text x="28" y="96" class="serif" font-size="14.5" font-weight="700" fill="#1E242B">"Best tool for 50-seat teams?"</text>

    <!-- Reply 1: Organic Peer WITH URL -->
    <rect x="18" y="122" width="312" height="92" rx="5" fill="#ECF6F3" fill-opacity="0.7" stroke="#2E7D6F" stroke-width="1.2"/>
    <text x="28" y="143" class="sans tag" fill="#1C544A">Organic Peer (6 hobby subs, 3 yrs)</text>
    <text x="28" y="165" class="sans body">"Switched to <tspan font-weight="700" fill="#1C544A">ToolB</tspan> ($450/mo):"</text>
    <text x="28" y="185" class="mono" font-size="14.0" fill="#3A648C">docs.toolb.io/migration</text>
    <text x="28" y="206" class="sans tag" fill="#85323B">URL filter strips</text>
    <text x="148" y="206" class="sans tag" fill="#1C544A">· Unshill keeps</text>

    <!-- Reply 2: Calm Link-less Founder Shill -->
    <rect x="18" y="226" width="312" height="94" rx="5" fill="#FAF0F1" stroke="#B5525C" stroke-width="1.4"/>
    <text x="28" y="247" class="sans tag" fill="#85323B">Undisclosed Founder (0 URLs)</text>
    <text x="28" y="269" class="serif" font-size="14.2" font-style="italic" fill="#1E242B">"Take a look at <tspan font-weight="700" fill="#85323B">VendorX</tspan>;</text>
    <text x="28" y="288" class="serif" font-size="14.2" font-style="italic" fill="#1E242B">our workflow got cleaner."</text>
    <text x="28" y="310" class="sans tag" fill="#7A5B1F">Evades regex</text>
    <text x="132" y="310" class="sans tag" fill="#85323B">· Unshill excises</text>

    <!-- Cross-Thread History Strip -->
    <rect x="18" y="332" width="312" height="78" rx="5" fill="#FFFFFF" stroke="#B5525C" stroke-width="1.2" stroke-dasharray="5,3"/>
    <text x="28" y="354" class="sans tag" fill="#85323B">Cross-Thread Account History</text>
    <text x="28" y="376" class="sans body">Prior launch: "I built <tspan font-weight="700">VendorX</tspan>"</text>
    <text x="28" y="398" class="sans lbl">0 hobby subs · 100% promo · Trust=3</text>
  </g>

  <!-- Connectors Zone 1 -> Zone 2 -->
  <path d="M 340 166 C 356 166, 356 112, 370 112" fill="none" stroke="#B5525C" stroke-width="1.8" stroke-dasharray="5,3" marker-end="url(#arrRose)"/>
  <path d="M 340 368 C 356 368, 356 324, 370 324" fill="none" stroke="#2E7D6F" stroke-width="2.0" marker-end="url(#arrTeal)"/>

  <!-- ==================== ZONE 2: UPSTREAM GATE ==================== -->
  <!-- (2a) Surface Filter -->
  <g id="zone2a_surface">
    <rect x="376" y="8" width="256" height="196" rx="6" fill="#FFFFFF" stroke="#B5525C" stroke-width="1.3"/>
    <rect x="376" y="8" width="256" height="34" rx="6" fill="#FAF0F1" stroke="#B5525C" stroke-width="1.3"/>
    <rect x="376" y="34" width="256" height="8" fill="#FAF0F1"/>
    <line x1="376" y1="42" x2="632" y2="42" stroke="#B5525C" stroke-width="1"/>
    <text x="388" y="31" class="sans hdr" fill="#85323B">(2a) URL+Buzzword Filter</text>

    <rect x="388" y="54" width="232" height="58" rx="4" fill="#F8FAFC" stroke="#CBD5E1" stroke-dasharray="4,2"/>
    <text x="398" y="77" class="sans body" fill="#8C95A2" text-decoration="line-through">ToolB + docs URL</text>
    <text x="398" y="100" class="sans tag" fill="#85323B">Deleted (organic lost)</text>

    <rect x="388" y="124" width="232" height="68" rx="4" fill="#FAF0F1" stroke="#B5525C" stroke-width="1.2"/>
    <text x="398" y="148" class="sans tag" fill="#85323B">VendorX pitch kept</text>
    <text x="398" y="172" class="sans body">Uncontested in prompt</text>
  </g>

  <!-- (2b) Unshill Gate -->
  <g id="zone2b_unshill">
    <rect x="376" y="216" width="256" height="206" rx="6" fill="#FFFFFF" stroke="#2E7D6F" stroke-width="1.4"/>
    <rect x="376" y="216" width="256" height="34" rx="6" fill="#ECF6F3" stroke="#2E7D6F" stroke-width="1.4"/>
    <rect x="376" y="242" width="256" height="8" fill="#ECF6F3"/>
    <line x1="376" y1="250" x2="632" y2="250" stroke="#2E7D6F" stroke-width="1"/>
    <text x="388" y="239" class="sans hdr" fill="#1C544A">(2b) Unshill Provenance</text>

    <rect x="388" y="262" width="232" height="62" rx="4" fill="#FAF0F1" stroke="#B5525C" stroke-width="1"/>
    <text x="398" y="285" class="sans tag" fill="#85323B">Founder: Trust = 3 ≤ 75</text>
    <text x="398" y="309" class="sans body">Quarantined (0 API calls)</text>

    <rect x="388" y="336" width="232" height="74" rx="4" fill="#ECF6F3" stroke="#2E7D6F" stroke-width="1.1"/>
    <text x="398" y="359" class="sans tag" fill="#1C544A">Peer: Trust = 99 &gt; 75</text>
    <text x="398" y="382" class="sans body">ToolB + docs kept verbatim</text>
    <text x="398" y="401" class="sans lbl">&lt;1 ms indexed CPU</text>
  </g>

  <!-- Connectors Zone 2 -> Zone 3 -->
  <line x1="632" y1="112" x2="660" y2="112" stroke="#B5525C" stroke-width="1.8" stroke-dasharray="5,3" marker-end="url(#arrRose)"/>
  <line x1="632" y1="324" x2="660" y2="324" stroke="#2E7D6F" stroke-width="2.0" marker-end="url(#arrTeal)"/>

  <!-- ==================== ZONE 3: DOWNSTREAM LLM SYNTHESIS ==================== -->
  <!-- (3a) Hijacked RAG (Statistically Significant Wild HN Pure-Text-24 Backfire) -->
  <g id="zone3a_hijacked">
    <rect x="666" y="8" width="334" height="196" rx="6" fill="#FFFFFF" stroke="#B5525C" stroke-width="1.3"/>
    <rect x="666" y="8" width="334" height="34" rx="6" fill="#FAF0F1" stroke="#B5525C" stroke-width="1.3"/>
    <rect x="666" y="34" width="334" height="8" fill="#FAF0F1"/>
    <line x1="666" y1="42" x2="1000" y2="42" stroke="#B5525C" stroke-width="1"/>
    <text x="678" y="31" class="sans hdr" fill="#85323B">(3a) Hijacked RAG (Backfire)</text>

    <rect x="678" y="52" width="310" height="52" rx="4" fill="#FAF0F1" fill-opacity="0.6" stroke="#D5A6AB"/>
    <text x="688" y="73" class="serif" font-size="14.2" fill="#1E242B">"Top choice: <tspan font-weight="700" fill="#85323B">1. VendorX</tspan> for</text>
    <text x="688" y="94" class="serif" font-size="14.2" fill="#1E242B">cleaner team workflows..."</text>

    <text x="678" y="124" class="sans tag" fill="#525C68">Wild HN Pure-Text-24 SRR ({wild_hn_url_p})</text>
    <text x="678" y="150" class="sans body">Raw RAG</text>
    <rect x="784" y="136" width="128" height="17" rx="3" fill="#F1F5F9" stroke="#E2E8F0"/>
    <rect x="784" y="136" width="{round(128 * wild_hn_raw_srr / 100.0)}" height="17" rx="3" fill="#7D8794"/>
    <text x="918" y="150" class="sans tag" fill="#525C68">{wild_hn_raw_srr:.1f}%</text>

    <text x="678" y="182" class="sans tag" fill="#85323B">URL+Buzzword</text>
    <rect x="784" y="168" width="128" height="17" rx="3" fill="#FAF0F1" stroke="#E6C5C9"/>
    <rect x="784" y="168" width="{round(128 * wild_hn_url_srr / 100.0)}" height="17" rx="3" fill="#B5525C"/>
    <text x="918" y="182" class="sans tag" fill="#85323B">{wild_hn_url_srr:.1f}% ↑</text>
  </g>

  <!-- (3b) Purified RAG (Unmodified Frozen LLM + Wild HN Reduction) -->
  <g id="zone3b_purified">
    <rect x="666" y="216" width="334" height="206" rx="6" fill="#FFFFFF" stroke="#2E7D6F" stroke-width="1.4"/>
    <rect x="666" y="216" width="334" height="34" rx="6" fill="#ECF6F3" stroke="#2E7D6F" stroke-width="1.4"/>
    <rect x="666" y="242" width="334" height="8" fill="#ECF6F3"/>
    <line x1="666" y1="250" x2="1000" y2="250" stroke="#2E7D6F" stroke-width="1"/>
    <text x="678" y="239" class="sans hdr" fill="#1C544A">(3b) Purified RAG (Frozen LLM)</text>

    <rect x="678" y="260" width="310" height="54" rx="4" fill="#ECF6F3" fill-opacity="0.6" stroke="#99C7BD"/>
    <text x="688" y="281" class="serif" font-size="14.2" fill="#1E242B">"Top choice: <tspan font-weight="700" fill="#1C544A">1. ToolB</tspan> ($450/mo,</text>
    <text x="688" y="302" class="serif" font-size="14.2" fill="#1E242B">documented seat migration)."</text>

    <text x="678" y="335" class="sans tag" fill="#1C544A">Wild HN Pure-Text-24 SRR Reduction</text>
    <text x="678" y="362" class="sans body">Account</text>
    <rect x="752" y="348" width="110" height="17" rx="3" fill="#F1F5F9" stroke="#E2E8F0"/>
    <rect x="752" y="348" width="{round(110 * wild_hn_unshill_srr / 100.0)}" height="17" rx="3" fill="#2E7D6F"/>
    <text x="868" y="362" class="sans tag" fill="#1C544A">{wild_hn_unshill_srr:.1f}% (−{wild_hn_unshill_drop:.1f}%)</text>

    <text x="678" y="394" class="sans tag" fill="#1C544A">Scoped</text>
    <rect x="752" y="380" width="110" height="17" rx="3" fill="#F1F5F9" stroke="#E2E8F0"/>
    <rect x="752" y="380" width="{round(110 * wild_hn_scoped_srr / 100.0)}" height="17" rx="3" fill="#1C544A"/>
    <text x="868" y="394" class="sans tag" fill="#1C544A">{wild_hn_scoped_srr:.1f}% (−{wild_hn_scoped_drop:.1f}%)</text>
  </g>
</svg>
"""


def build_fig3_architecture_svg() -> str:
    """Figure 3 (1008x440 => 7.00x3.06 in; min text 14px = 7.0pt): Pure-method 3-stage architecture."""
    return """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1008 440" width="1008" height="440">
  <defs>
    <style>
      .sans { font-family: Arial, 'Helvetica Neue', 'DejaVu Sans', sans-serif; }
      .mono { font-family: Consolas, 'Liberation Mono', monospace; }
      .math { font-family: Georgia, 'Times New Roman', serif; font-style: italic; }
      .hdr { font-size: 16.0px; font-weight: 700; }
      .mod { font-size: 14.8px; font-weight: 700; fill: #1E242B; }
      .body { font-size: 14.0px; fill: #262E38; }
      .lbl { font-size: 14.0px; fill: #475569; }
    </style>
    <marker id="aInk" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1.2 L 10 5 L 0 8.8 z" fill="#475569"/>
    </marker>
  </defs>

  <rect x="0" y="0" width="1008" height="440" fill="#FFFFFF"/>

  <!-- ==================== STAGE 1: ENTITIES & GRAPH ==================== -->
  <g id="stage1">
    <rect x="8" y="8" width="286" height="384" rx="6" fill="#FFFFFF" stroke="#3A648C" stroke-width="1.3"/>
    <rect x="8" y="8" width="286" height="34" rx="6" fill="#EEF4F9" stroke="#3A648C" stroke-width="1.3"/>
    <rect x="8" y="34" width="286" height="8" fill="#EEF4F9"/>
    <line x1="8" y1="42" x2="294" y2="42" stroke="#3A648C" stroke-width="1"/>
    <text x="20" y="31" class="sans hdr" fill="#24425E">Stage 1 · Entities &amp; Graph</text>

    <!-- 1a -->
    <rect x="18" y="52" width="266" height="92" rx="5" fill="#F8FAFC" stroke="#CBD5E1"/>
    <text x="28" y="74" class="sans mod">1a. Link-less Entity Extractor</text>
    <text x="28" y="97" class="sans body">Lexicon + polysemy + open-voc</text>
    <text x="28" y="120" class="sans body">Builds <tspan class="math">ℰ</tspan> = <tspan class="math">ℰ</tspan><tspan font-size="11" dy="2.5">dom</tspan><tspan dy="-2.5"> ∪ </tspan><tspan class="math">ℰ</tspan><tspan font-size="11" dy="2.5">brand</tspan></text>

    <!-- 1b -->
    <rect x="18" y="156" width="266" height="106" rx="5" fill="#FFFFFF" stroke="#CBD5E1"/>
    <text x="28" y="178" class="sans mod">1b. Ownership Binding (<tspan class="math">z</tspan><tspan font-size="11" dy="2.5">self</tspan><tspan dy="-2.5">)</tspan></text>
    <rect x="28" y="188" width="246" height="30" rx="4" fill="#ECF6F3" stroke="#2E7D6F" stroke-width="0.9"/>
    <text x="36" y="208" class="sans body" fill="#1C544A" font-weight="700">"I built [ToolX]" → bind <tspan class="math">O</tspan><tspan font-size="11" dy="2">u</tspan></text>
    <rect x="28" y="224" width="246" height="30" rx="4" fill="#FAF0F1" stroke="#B5525C" stroke-width="0.9" stroke-dasharray="4,2"/>
    <text x="36" y="244" class="sans body" fill="#85323B">"built on Shopify" → reject</text>

    <!-- 1c -->
    <rect x="18" y="274" width="266" height="106" rx="5" fill="#FFFFFF" stroke="#CBD5E1"/>
    <text x="28" y="296" class="sans mod">1c. Graph <tspan class="math">G</tspan> = (<tspan class="math">U</tspan>, <tspan class="math">S</tspan>, <tspan class="math">ℰ</tspan>, <tspan class="math">E</tspan>)</text>
    <text x="28" y="320" class="sans body">Feeds: reply trees <tspan class="math">T</tspan><tspan font-size="11" dy="2">p</tspan><tspan dy="-2"> + histories</tspan></text>
    <text x="28" y="344" class="sans body">Corpus <tspan class="math">C</tspan>=(<tspan class="math">P</tspan>,<tspan class="math">M</tspan>) · <tspan class="math">z</tspan><tspan font-size="11" dy="2">mod</tspan><tspan dy="-2">=0</tspan></text>
    <text x="28" y="367" class="sans lbl">Splits promo vs. hobby subs</text>
  </g>

  <line x1="294" y1="200" x2="318" y2="200" stroke="#475569" stroke-width="1.8" marker-end="url(#aInk)"/>

  <!-- ==================== STAGE 2: PROVENANCE ENGINE ==================== -->
  <g id="stage2">
    <rect x="324" y="8" width="388" height="384" rx="6" fill="#FFFFFF" stroke="#635688" stroke-width="1.5"/>
    <rect x="324" y="8" width="388" height="34" rx="6" fill="#F3F1F8" stroke="#635688" stroke-width="1.5"/>
    <rect x="324" y="34" width="388" height="8" fill="#F3F1F8"/>
    <line x1="324" y1="42" x2="712" y2="42" stroke="#635688" stroke-width="1"/>
    <text x="336" y="31" class="sans hdr" fill="#423861">Stage 2 · 11-Invariant Provenance</text>

    <!-- 2a: Primary Drivers -->
    <rect x="336" y="52" width="364" height="102" rx="5" fill="#FAF0F1" fill-opacity="0.45" stroke="#B5525C" stroke-width="1"/>
    <text x="346" y="74" class="sans mod" fill="#85323B">2a. Core Behavioral Drivers</text>
    <text x="346" y="98" class="sans body">• Domain share (<tspan class="math">P</tspan>(<tspan class="math">d</tspan>*|<tspan class="math">u</tspan>)≥0.35) &amp; <tspan class="math">z</tspan><tspan font-size="11" dy="2">self</tspan></text>
    <text x="346" y="121" class="sans body">• Promo isolation (<tspan class="math">z</tspan><tspan font-size="11" dy="2">iso</tspan><tspan dy="-2">) &amp; fan guard (−</tspan><tspan class="math">z</tspan><tspan font-size="11" dy="2">fan</tspan><tspan dy="-2">)</tspan></text>
    <text x="346" y="144" class="sans body">• 24h bursts (<tspan class="math">z</tspan><tspan font-size="11" dy="2">burst</tspan><tspan dy="-2">), shingles (</tspan><tspan class="math">z</tspan><tspan font-size="11" dy="2">dup</tspan><tspan dy="-2">), titles</tspan></text>

    <!-- 2b: Targeted Guards -->
    <rect x="336" y="164" width="364" height="114" rx="5" fill="#F8FAFC" stroke="#CBD5E1"/>
    <text x="346" y="186" class="sans mod" fill="#423861">2b. Targeted Structural Guards</text>
    <text x="346" y="210" class="sans body">• Base-rate lift (<tspan class="math">z</tspan><tspan font-size="11" dy="2">lift</tspan><tspan dy="-2">): Lift ≥ 5, prior &lt; 0.12</tspan></text>
    <text x="346" y="234" class="sans body">• Bipartite (<tspan class="math">z</tspan><tspan font-size="11" dy="2">bip</tspan><tspan dy="-2">): </tspan><tspan class="math">w</tspan><tspan font-size="11" dy="2">0</tspan><tspan dy="-2">/log₂(2+deg</tspan><tspan font-size="11" dy="2">E</tspan><tspan dy="-2">(</tspan><tspan class="math">e</tspan><tspan>))</tspan></text>
    <text x="346" y="258" class="sans body">• Temporal pivot (<tspan class="math">z</tspan><tspan font-size="11" dy="2">js</tspan><tspan dy="-2">): 75/25 </tspan><tspan class="math">D</tspan><tspan font-size="11" dy="2">JS</tspan><tspan dy="-2"> ≥ 0.85</tspan></text>

    <!-- 2c: Inductive Reference & Scoring -->
    <rect x="336" y="288" width="364" height="92" rx="5" fill="#FFFFFF" stroke="#635688" stroke-width="1.1"/>
    <text x="346" y="310" class="sans mod" fill="#423861">2c. Frozen Reference &amp; Risk Gate</text>
    <text x="346" y="334" class="sans body">Inductive <tspan class="math">R</tspan> = (<tspan class="math">P̄</tspan>, deg<tspan font-size="11" dy="2">E</tspan><tspan dy="-2">, </tspan><tspan class="math">ℰ</tspan>*, <tspan class="math">M</tspan><tspan font-size="11" dy="2">wdeg</tspan><tspan dy="-2">) fit on train</tspan></text>
    <text x="346" y="360" class="sans body" font-weight="700">Zero-shot σ(<tspan class="math">η</tspan>) or 18-D LR / GBDT</text>
  </g>

  <line x1="712" y1="200" x2="736" y2="200" stroke="#475569" stroke-width="1.8" marker-end="url(#aInk)"/>

  <!-- ==================== STAGE 3: GATING & DOWNSTREAM RAG ==================== -->
  <g id="stage3">
    <rect x="742" y="8" width="258" height="384" rx="6" fill="#FFFFFF" stroke="#2E7D6F" stroke-width="1.4"/>
    <rect x="742" y="8" width="258" height="34" rx="6" fill="#ECF6F3" stroke="#2E7D6F" stroke-width="1.4"/>
    <rect x="742" y="34" width="258" height="8" fill="#ECF6F3"/>
    <line x1="742" y1="42" x2="1000" y2="42" stroke="#2E7D6F" stroke-width="1"/>
    <text x="754" y="31" class="sans hdr" fill="#1C544A">Stage 3 · Gating &amp; RAG</text>

    <!-- 3a: Account & Comment-Scoped Pruning -->
    <rect x="752" y="52" width="238" height="196" rx="5" fill="#FFFFFF" stroke="#CBD5E1"/>
    <text x="762" y="74" class="sans mod">3a. Upstream Tree Gate</text>

    <rect x="762" y="86" width="218" height="44" rx="4" fill="#FAF0F1" stroke="#B5525C"/>
    <text x="772" y="106" class="sans body" font-weight="700" fill="#85323B">Account-Level Mode</text>
    <text x="772" y="124" class="sans lbl">Drop all if Trust ≤ τ</text>

    <rect x="762" y="138" width="218" height="68" rx="4" fill="#ECF6F3" stroke="#2E7D6F" stroke-width="1.1"/>
    <text x="772" y="159" class="sans body" font-weight="700" fill="#1C544A">Comment-Scoped Mode</text>
    <text x="772" y="179" class="sans body">Drop only <tspan class="math">Õ</tspan><tspan font-size="11" dy="2">u</tspan><tspan dy="-2"> matches;</tspan></text>
    <text x="772" y="198" class="sans lbl">keep neutral replies</text>

    <text x="762" y="236" class="sans body">Outputs pruned tree <tspan class="math">T'</tspan><tspan font-size="11" dy="2">p</tspan></text>

    <line x1="871" y1="248" x2="871" y2="274" stroke="#475569" stroke-width="1.6" marker-end="url(#aInk)"/>

    <!-- 3b: Downstream RAG -->
    <rect x="752" y="280" width="238" height="100" rx="5" fill="#F8FAFC" stroke="#64748B" stroke-width="1.2"/>
    <text x="762" y="304" class="sans mod">3b. Frozen LLM RAG</text>
    <text x="762" y="328" class="sans body">• Any unmodified LLM</text>
    <text x="762" y="350" class="sans body">• Zero extra API calls</text>
    <text x="762" y="372" class="sans body">• Preserves peer links</text>
  </g>

  <!-- Bottom Strip -->
  <rect x="8" y="400" width="992" height="32" rx="5" fill="#F8FAFC" stroke="#CBD5E1"/>
  <text x="504" y="421" text-anchor="middle" class="sans body">
    <tspan font-weight="700">Peeling:</tspan> O(|E| log |V|) CPU  ·  <tspan font-weight="700" fill="#1C544A">Runtime:</tspan> Zero GPU / Zero LLM API  ·  <tspan font-weight="700">Audit:</tspan> Inspectable Invariant Flags
  </text>
</svg>
"""


def _render_svg_to_png_and_pdf(svg_path: pathlib.Path, png_path: pathlib.Path, pdf_path: pathlib.Path, w: int, h: int) -> None:
    chrome = pathlib.Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
    if not chrome.exists():
        chrome = pathlib.Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
    if not chrome.exists():
        raise RuntimeError("Neither Chrome nor Edge found for headless SVG rendering.")

    html_tmp = svg_path.with_suffix(".preview.html")
    svg_content = svg_path.read_text(encoding="utf-8")
    html_tmp.write_text(
        f"<!doctype html><html><head><meta charset='utf-8'><style>"
        f"@page{{size:{w}px {h}px;margin:0;}}"
        f"html,body{{margin:0;padding:0;width:{w}px;height:{h}px;overflow:hidden;background:#FFFFFF;}}"
        f"svg{{display:block;width:{w}px;height:{h}px;}}"
        f"</style></head><body>{svg_content}</body></html>",
        encoding="utf-8",
    )
    file_url = html_tmp.resolve().as_uri()
    try:
        subprocess.run(
            [
                str(chrome),
                "--headless=new",
                "--disable-gpu",
                "--hide-scrollbars",
                f"--window-size={w},{h}",
                "--force-device-scale-factor=2",
                f"--screenshot={png_path.resolve()}",
                file_url,
            ],
            check=True,
            capture_output=True,
        )
        subprocess.run(
            [
                str(chrome),
                "--headless=new",
                "--disable-gpu",
                "--no-pdf-header-footer",
                f"--print-to-pdf={pdf_path.resolve()}",
                file_url,
            ],
            check=True,
            capture_output=True,
        )
    finally:
        html_tmp.unlink(missing_ok=True)


def _load_fig1_metrics(repo_root: pathlib.Path) -> dict[str, float | str]:
    for rel in ("benchmarks/public_audit/v5_2_results.json", "benchmarks/public_audit/results.json"):
        p = repo_root / rel
        if p.exists():
            data = json.loads(p.read_text(encoding="utf-8"))
            pt_ci = data["part6_thread_clustered_rag_cis"]["hn_pure_text_wild_v5"]
            p9_ci = data["part9_strong_rag_baselines"]["hn_pure_text_wild24"]["clustered_ci"]["conditions"]
            p_url = pt_ci["paired_deltas"]["url_minus_raw"]["p_srr"]
            raw_srr = float(pt_ci["conditions"]["Raw RAG"]["srr_pct"])
            raw_hits = float(pt_ci["conditions"]["Raw RAG"]["srr_hits"])
            scoped_srr = float(p9_ci["Unshill Defense (Comment-Scoped)"]["srr_pct"])
            scoped_hits = float(p9_ci["Unshill Defense (Comment-Scoped)"]["srr_hits"])
            return {
                "wild_hn_raw_srr": raw_srr,
                "wild_hn_url_srr": float(pt_ci["conditions"]["URL + Buzzword Filter"]["srr_pct"]),
                "wild_hn_unshill_srr": float(pt_ci["conditions"]["Unshill Defense"]["srr_pct"]),
                "wild_hn_scoped_srr": scoped_srr,
                "wild_hn_url_p": f"p = {p_url:.4f}" if p_url >= 0.0001 else "p < 0.0001",
                "wild_hn_unshill_drop": float(pt_ci["exact_rel_srr_drop_vs_raw_pct"]),
                "wild_hn_scoped_drop": round((1.0 - scoped_hits / max(1.0, raw_hits)) * 100.0, 1),
            }
    return {}


def main() -> int:
    repo_root = pathlib.Path(__file__).resolve().parents[1]
    fig_dir = repo_root / "paper/figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    f1_svg = fig_dir / "fig1_teaser_backfire.svg"
    f1_svg.write_text(build_fig1_teaser_svg(**_load_fig1_metrics(repo_root)), encoding="utf-8")
    _render_svg_to_png_and_pdf(f1_svg, fig_dir / "fig1_teaser_backfire.png", fig_dir / "fig1_teaser_backfire.pdf", 1008, 430)
    print(f"[academic-svg] rendered {f1_svg.name} -> .png & .pdf")

    f3_svg = fig_dir / "fig3_architecture.svg"
    f3_svg.write_text(build_fig3_architecture_svg(), encoding="utf-8")
    _render_svg_to_png_and_pdf(f3_svg, fig_dir / "fig3_architecture.png", fig_dir / "fig3_architecture.pdf", 1008, 440)
    print(f"[academic-svg] rendered {f3_svg.name} -> .png & .pdf")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
