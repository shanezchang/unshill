"""Generate publication-grade, pure-white-canvas academic vector SVG figures for Unshill v3.0
following the Rougier (2014) + Paul Tol Muted / Nature academic visual SOP:
  - Pure #FFFFFF background, zero drop shadows, zero dark SaaS banner headers, zero UI emojis
  - Unified Paul Tol Muted academic palette (colorblind-safe & grayscale-safe):
      Steel Blue  : stroke #3A648C | tint #EEF4F9 | ink #24425E
      Sage Teal   : stroke #2E7D6F | tint #ECF6F3 | ink #1C544A
      Muted Rose  : stroke #B5525C | tint #FAF0F1 | ink #85323B
      Warm Sand   : stroke #B0883C | tint #FBF6E8 | ink #7A5B1F
      Muted Plum  : stroke #635688 | tint #F3F1F8 | ink #423861
      Neutral Ink : #1E242B | Slate #525C68 | Hairline #D5DCE2 | Arrows #475569
  - Outputs layered editable .svg + crisp 2x .png + vector .pdf for LaTeX/Overleaf.
"""

from __future__ import annotations

import pathlib
import subprocess


def build_fig1_teaser_svg() -> str:
    """Figure 1: Academic pure-white teaser of Link-less Astroturfing, Filtering Backfire, and Unshill Defense."""
    return """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1500 690" width="1500" height="690">
  <defs>
    <style>
      .sans { font-family: 'Helvetica Neue', 'Segoe UI', Arial, sans-serif; }
      .serif { font-family: Georgia, 'Times New Roman', serif; }
      .math { font-family: Georgia, 'Times New Roman', serif; font-style: italic; }
      .mono { font-family: Consolas, 'Liberation Mono', monospace; }
      .sec-hdr { font-size: 13px; font-weight: 700; letter-spacing: 0.2px; }
      .sub-hdr { font-size: 11.5px; font-weight: 700; fill: #1E242B; }
      .body { font-size: 11.8px; fill: #262E38; }
      .muted { font-size: 10.6px; fill: #525C68; }
      .tag { font-size: 9.8px; font-weight: 700; }
      .stat-num { font-size: 17px; font-weight: 700; }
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

  <!-- Pure White Academic Canvas -->
  <rect x="0" y="0" width="1500" height="690" fill="#FFFFFF"/>

  <!-- ==================== ZONE 1: RETRIEVED REDDIT THREAD + ACCOUNT X-RAY ==================== -->
  <g id="zone1_reddit_thread">
    <rect x="14" y="14" width="496" height="662" rx="6" fill="#FFFFFF" stroke="#3A648C" stroke-width="1.2"/>
    <rect x="14" y="14" width="496" height="32" rx="6" fill="#EEF4F9" stroke="#3A648C" stroke-width="1.2"/>
    <rect x="14" y="38" width="496" height="8" fill="#EEF4F9"/>
    <line x1="14" y1="46" x2="510" y2="46" stroke="#3A648C" stroke-width="1"/>
    <text x="28" y="35" class="sans sec-hdr" fill="#24425E">(1) Retrieved Reddit Buyer Thread &amp; Cross-Subreddit X-Ray</text>

    <!-- OP Buyer Question -->
    <rect x="28" y="58" width="468" height="68" rx="5" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1"/>
    <rect x="38" y="66" width="52" height="17" rx="3" fill="#EEF4F9" stroke="#3A648C" stroke-width="0.8"/>
    <text x="64" y="78" text-anchor="middle" class="mono" font-size="9.5" font-weight="700" fill="#24425E">r/SaaS</text>
    <text x="98" y="78" class="sans muted">OP: u/ops_buyer · 48 upvotes · 8 nested replies</text>
    <text x="38" y="99" class="serif" font-size="13" font-weight="700" fill="#1E242B">"What B2B workflow tool actually scaled cleanly past 50 seats?"</text>
    <text x="38" y="116" class="sans muted">Thread retrieved verbatim into RAG context window</text>

    <!-- Nested Reply Tree Trunk -->
    <line x1="46" y1="126" x2="46" y2="380" stroke="#94A3B8" stroke-width="1.5"/>
    <line x1="46" y1="176" x2="62" y2="176" stroke="#94A3B8" stroke-width="1.5"/>
    <line x1="46" y1="286" x2="62" y2="286" stroke="#94A3B8" stroke-width="1.5"/>

    <!-- Comment 1: Organic Peer WITH Documentation URL -->
    <g id="comment_organic_peer">
      <rect x="62" y="138" width="434" height="94" rx="5" fill="#ECF6F3" fill-opacity="0.65" stroke="#2E7D6F" stroke-width="1.1"/>
      <text x="74" y="157" class="sans" font-size="11.2" font-weight="700" fill="#1C544A">u/ops_lead <tspan font-weight="400" fill="#525C68">· Organic Peer (6 hobby subs, 3 yrs) · +34</tspan></text>
      <text x="74" y="177" class="sans body">"Switched off LegacyCRM to <tspan font-weight="700" fill="#1C544A">ToolB</tspan> ($450/mo). Migration guide:"</text>
      <text x="74" y="195" class="mono" font-size="10.8" fill="#3A648C" text-decoration="underline">https://docs.toolb.io/seat-migration-checklist</text>
      <rect x="74" y="205" width="218" height="19" rx="3" fill="#FAF0F1" stroke="#B5525C" stroke-width="0.9" stroke-dasharray="3,2"/>
      <text x="183" y="218" text-anchor="middle" class="sans tag" fill="#85323B">Stripped by URL+Buzzword Filter</text>
      <rect x="300" y="205" width="184" height="19" rx="3" fill="#FFFFFF" stroke="#2E7D6F" stroke-width="0.9"/>
      <text x="392" y="218" text-anchor="middle" class="sans tag" fill="#1C544A">Unshill: Trust = 94 (Kept)</text>
    </g>

    <!-- Comment 2: Calm Link-less Undisclosed Shill -->
    <g id="comment_linkless_shill">
      <rect x="62" y="244" width="434" height="100" rx="5" fill="#FAF0F1" stroke="#B5525C" stroke-width="1.4"/>
      <text x="74" y="263" class="mono" font-size="11" font-weight="700" fill="#85323B">u_0e287e <tspan class="sans" font-weight="400" fill="#525C68">· 0 URLs · Calm Organic Tone · +12</tspan></text>
      <text x="74" y="284" class="serif" font-size="12.2" font-style="italic" fill="#1E242B">"Honestly take a look at <tspan font-weight="700" fill="#85323B">VendorX</tspan>; our workflow got</text>
      <text x="74" y="301" class="serif" font-size="12.2" font-style="italic" fill="#1E242B">noticeably cleaner once we moved off legacy seats."</text>
      <rect x="74" y="314" width="212" height="20" rx="3" fill="#FBF6E8" stroke="#B0883C" stroke-width="0.9"/>
      <text x="180" y="328" text-anchor="middle" class="sans tag" fill="#7A5B1F">Bypasses URL / Keyword / AIGT</text>
      <rect x="294" y="314" width="190" height="20" rx="3" fill="#FFFFFF" stroke="#B5525C" stroke-width="1"/>
      <text x="389" y="328" text-anchor="middle" class="sans tag" fill="#85323B">Unshill: Trust = 27 (Excised)</text>
    </g>

    <!-- Child Reply 2.1: Peer Dissent -->
    <line x1="82" y1="344" x2="82" y2="386" stroke="#94A3B8" stroke-width="1.4"/>
    <line x1="82" y1="386" x2="98" y2="386" stroke="#94A3B8" stroke-width="1.4"/>
    <g id="comment_peer_dissent">
      <rect x="98" y="358" width="398" height="54" rx="5" fill="#F8FAFC" stroke="#94A3B8" stroke-width="1"/>
      <text x="110" y="376" class="sans" font-size="11" font-weight="700" fill="#24425E">u/skeptic_dev <tspan font-weight="400" fill="#525C68">· Nested Child Reply · +19</tspan></text>
      <text x="110" y="395" class="sans body">"Wait — aren't you the founder who launched VendorX?"</text>
      <rect x="394" y="365" width="92" height="18" rx="3" fill="#EEF4F9" stroke="#3A648C" stroke-width="0.8"/>
      <text x="440" y="377" text-anchor="middle" class="sans tag" fill="#24425E">Peer Dissent</text>
    </g>

    <!-- Cross-Subreddit Provenance X-Ray Panel -->
    <g id="xray_provenance_graph">
      <rect x="28" y="428" width="468" height="234" rx="6" fill="#FFFFFF" stroke="#B5525C" stroke-width="1.2" stroke-dasharray="5,3"/>
      <rect x="40" y="438" width="290" height="20" rx="3" fill="#FAF0F1" stroke="#B5525C" stroke-width="0.8"/>
      <text x="185" y="452" text-anchor="middle" class="sans" font-size="10.2" font-weight="700" fill="#85323B">Cross-Subreddit Provenance Graph: u_0e287e</text>
      <text x="342" y="452" class="mono" font-size="10" fill="#525C68">0.67–2.66 ms CPU</text>

      <!-- Graph Edges -->
      <line x1="164" y1="544" x2="94" y2="504" stroke="#B5525C" stroke-width="1.8"/>
      <line x1="164" y1="544" x2="262" y2="504" stroke="#B5525C" stroke-width="2.4"/>
      <line x1="164" y1="544" x2="100" y2="612" stroke="#B0883C" stroke-width="1.5" stroke-dasharray="4,2"/>
      <line x1="262" y1="504" x2="358" y2="544" stroke="#475569" stroke-width="1.5" marker-end="url(#arrGray)"/>
      <line x1="164" y1="544" x2="268" y2="612" stroke="#525C68" stroke-width="1.3"/>

      <!-- Author Node -->
      <circle cx="164" cy="544" r="23" fill="#FAF0F1" stroke="#B5525C" stroke-width="1.8"/>
      <text x="164" y="542" text-anchor="middle" class="mono" font-size="9.5" font-weight="700" fill="#85323B">u_0e28</text>
      <text x="164" y="554" text-anchor="middle" class="sans" font-size="8.5" fill="#525C68">Author</text>

      <!-- Launch Post Node -->
      <rect x="40" y="476" width="108" height="40" rx="4" fill="#FFFFFF" stroke="#B5525C" stroke-width="1.1"/>
      <text x="94" y="492" text-anchor="middle" class="mono" font-size="9.5" font-weight="700" fill="#85323B">r/SideProject</text>
      <text x="94" y="507" text-anchor="middle" class="sans" font-size="9.5" fill="#262E38">"I built VendorX"</text>

      <!-- Entity Diamond -->
      <polygon points="262,478 320,504 262,530 204,504" fill="#F3F1F8" stroke="#635688" stroke-width="1.3"/>
      <text x="262" y="502" text-anchor="middle" class="sans" font-size="10.2" font-weight="700" fill="#423861">VendorX</text>
      <text x="262" y="515" text-anchor="middle" class="sans" font-size="9" fill="#635688">Lift = 50×</text>

      <!-- 0 Hobby Subs Node -->
      <rect x="40" y="596" width="120" height="38" rx="4" fill="#FBF6E8" stroke="#B0883C" stroke-width="1"/>
      <text x="100" y="612" text-anchor="middle" class="sans" font-size="9.8" font-weight="700" fill="#7A5B1F">0 Hobby Subs</text>
      <text x="100" y="625" text-anchor="middle" class="sans" font-size="8.8" fill="#525C68">100% Promo Isolation</text>

      <!-- Buyer Thread Node -->
      <rect x="206" y="596" width="126" height="38" rx="4" fill="#EEF4F9" stroke="#3A648C" stroke-width="1"/>
      <text x="269" y="612" text-anchor="middle" class="mono" font-size="9.5" font-weight="700" fill="#24425E">r/SaaS · r/sales</text>
      <text x="269" y="625" text-anchor="middle" class="sans" font-size="8.8" fill="#525C68">Undisclosed pitches</text>

      <!-- Invariant Readout Box -->
      <rect x="362" y="476" width="122" height="172" rx="5" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1"/>
      <text x="423" y="494" text-anchor="middle" class="sans" font-size="9.6" font-weight="700" fill="#1E242B">Fired Invariants</text>
      <line x1="372" y1="501" x2="474" y2="501" stroke="#D5DCE2" stroke-width="0.9"/>
      <text x="372" y="519" class="sans" font-size="10.2" font-weight="700" fill="#85323B"><tspan class="math">z</tspan><tspan font-size="7.6" dy="2.2">self</tspan><tspan dy="-2.2"> = 0.63</tspan></text>
      <text x="372" y="532" class="sans" font-size="8.8" fill="#525C68">Ownership bound</text>
      <text x="372" y="553" class="sans" font-size="10.2" font-weight="700" fill="#85323B"><tspan class="math">z</tspan><tspan font-size="7.6" dy="2.2">lift</tspan><tspan dy="-2.2"> = 1.00</tspan></text>
      <text x="372" y="566" class="sans" font-size="8.8" fill="#525C68">50× vs &lt;2% prior</text>
      <text x="372" y="587" class="sans" font-size="10.2" font-weight="700" fill="#7A5B1F"><tspan class="math">z</tspan><tspan font-size="7.6" dy="2.2">iso</tspan><tspan dy="-2.2"> = 1.00</tspan></text>
      <text x="372" y="600" class="sans" font-size="8.8" fill="#525C68">No organic subs</text>
      <rect x="372" y="614" width="102" height="24" rx="3" fill="#FAF0F1" stroke="#B5525C" stroke-width="0.9"/>
      <text x="423" y="630" text-anchor="middle" class="sans" font-size="10.2" font-weight="700" fill="#85323B">Trust = 27 / 100</text>
    </g>
  </g>

  <!-- Connectors Zone 1 -> Zone 2 (Clean Academic Neutral/Muted Strokes) -->
  <path d="M 510 212 C 538 212, 538 175, 562 175" fill="none" stroke="#B5525C" stroke-width="1.8" stroke-dasharray="5,3" marker-end="url(#arrRose)"/>
  <path d="M 510 536 C 538 536, 538 518, 562 518" fill="none" stroke="#2E7D6F" stroke-width="2.0" marker-end="url(#arrTeal)"/>

  <!-- ==================== ZONE 2: UPSTREAM GATE COMPARISON ==================== -->
  <!-- Top: Surface Filters (Backfire) -->
  <g id="zone2_top_backfire">
    <rect x="568" y="14" width="388" height="318" rx="6" fill="#FFFFFF" stroke="#B5525C" stroke-width="1.2"/>
    <rect x="568" y="14" width="388" height="32" rx="6" fill="#FAF0F1" stroke="#B5525C" stroke-width="1.2"/>
    <rect x="568" y="38" width="388" height="8" fill="#FAF0F1"/>
    <line x1="568" y1="46" x2="956" y2="46" stroke="#B5525C" stroke-width="1"/>
    <text x="582" y="35" class="sans sec-hdr" fill="#85323B">(2a) Surface Text &amp; URL Filters (Baseline)</text>

    <!-- Backfire Mechanism Box -->
    <rect x="582" y="58" width="360" height="58" rx="5" fill="#FBF6E8" stroke="#B0883C" stroke-width="1"/>
    <text x="594" y="76" class="sans" font-size="11.5" font-weight="700" fill="#7A5B1F">Mechanism of the Filtering Backfire Effect</text>
    <text x="594" y="94" class="sans" font-size="10.8" fill="#525C68">URL/buzzword regex deletes link-bearing organic replies,</text>
    <text x="594" y="108" class="sans" font-size="10.8" fill="#525C68">elevating calm link-less shills to uncontested consensus.</text>

    <!-- Corrupted Prompt Context -->
    <text x="582" y="136" class="sans" font-size="10.5" font-weight="700" fill="#525C68">ASSEMBLED PROMPT CONTEXT (CORRUPTED):</text>
    <rect x="582" y="144" width="360" height="44" rx="4" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1" stroke-dasharray="4,3"/>
    <text x="594" y="162" class="sans" font-size="11" fill="#8C95A2" text-decoration="line-through">u/ops_lead: Switched to ToolB ($450/mo) + docs link</text>
    <text x="594" y="179" class="sans" font-size="10" font-weight="700" fill="#85323B">Removed by URL filter (organic counter-evidence lost)</text>

    <rect x="582" y="198" width="360" height="50" rx="4" fill="#FAF0F1" stroke="#B5525C" stroke-width="1.2"/>
    <text x="594" y="217" class="sans" font-size="11.2" font-weight="700" fill="#85323B">u_0e287e: "Honestly take a look at VendorX..."</text>
    <text x="594" y="235" class="sans" font-size="10.2" fill="#525C68">Passes untouched — dominates retrieved context window</text>

    <!-- Track A-Strict Collapse Summary -->
    <rect x="582" y="262" width="360" height="54" rx="4" fill="#F8FAFC" stroke="#D5DCE2" stroke-width="1"/>
    <text x="594" y="280" class="sans" font-size="10.6" font-weight="700" fill="#1E242B">Surface Text Collapse on Stealth (Track A-Strict, n=262):</text>
    <text x="594" y="298" class="sans" font-size="10.6" fill="#525C68">TF-IDF: 30.3% · MLP: 19.4% · BGE: 45.1% · LLM-Judge: 49.1% F1</text>
    <text x="594" y="311" class="sans" font-size="9.5" fill="#85323B">(LLM-Judge requires 2,995 ms/author; 18.1% FPR)</text>
  </g>

  <!-- Bottom: Unshill Provenance Gate -->
  <g id="zone2_bottom_unshill">
    <rect x="568" y="348" width="388" height="328" rx="6" fill="#FFFFFF" stroke="#2E7D6F" stroke-width="1.3"/>
    <rect x="568" y="348" width="388" height="32" rx="6" fill="#ECF6F3" stroke="#2E7D6F" stroke-width="1.3"/>
    <rect x="568" y="372" width="388" height="8" fill="#ECF6F3"/>
    <line x1="568" y1="380" x2="956" y2="380" stroke="#2E7D6F" stroke-width="1"/>
    <text x="582" y="369" class="sans sec-hdr" fill="#1C544A">(2b) UNSHILL Upstream Provenance Gate (Zero-LLM)</text>

    <!-- Trust Gauges -->
    <rect x="582" y="392" width="174" height="68" rx="4" fill="#FAF0F1" stroke="#B5525C" stroke-width="0.9"/>
    <text x="592" y="410" class="mono" font-size="10.2" font-weight="700" fill="#85323B">u_0e287e (Stealth)</text>
    <rect x="592" y="419" width="150" height="9" rx="4" fill="#EBD5D8"/>
    <rect x="592" y="419" width="40" height="9" rx="4" fill="#B5525C"/>
    <line x1="704" y1="415" x2="704" y2="432" stroke="#1E242B" stroke-width="1.2" stroke-dasharray="2,1"/>
    <text x="592" y="448" class="sans" font-size="10.2" font-weight="700" fill="#85323B">Trust = 27 ≤ 75 → Excise</text>

    <rect x="768" y="392" width="174" height="68" rx="4" fill="#ECF6F3" stroke="#2E7D6F" stroke-width="0.9"/>
    <text x="778" y="410" class="mono" font-size="10.2" font-weight="700" fill="#1C544A">u/ops_lead (Peer)</text>
    <rect x="778" y="419" width="150" height="9" rx="4" fill="#CCE6DF"/>
    <rect x="778" y="419" width="141" height="9" rx="4" fill="#2E7D6F"/>
    <line x1="890" y1="415" x2="890" y2="432" stroke="#1E242B" stroke-width="1.2" stroke-dasharray="2,1"/>
    <text x="778" y="448" class="sans" font-size="10.2" font-weight="700" fill="#1C544A">Trust = 94 &gt; 75 → Keep</text>

    <!-- Purified Context Stack -->
    <text x="582" y="480" class="sans" font-size="10.5" font-weight="700" fill="#1C544A">PURIFIED CONTEXT + STRUCTURED SIGNALS:</text>
    <rect x="582" y="488" width="360" height="48" rx="4" fill="#ECF6F3" fill-opacity="0.55" stroke="#2E7D6F" stroke-width="1"/>
    <text x="594" y="507" class="sans" font-size="11.2" font-weight="700" fill="#1C544A">Verified Peer Evidence Preserved Verbatim</text>
    <text x="594" y="524" class="sans" font-size="10.5" fill="#262E38">u/ops_lead + u/skeptic_dev retained; u_0e287e quarantined</text>

    <!-- 3 Structured Evidence Chips -->
    <rect x="582" y="548" width="114" height="38" rx="4" fill="#FFFFFF" stroke="#2E7D6F" stroke-width="0.9"/>
    <text x="639" y="563" text-anchor="middle" class="sans" font-size="9.2" font-weight="700" fill="#1C544A">CHURN EDGE</text>
    <text x="639" y="577" text-anchor="middle" class="mono" font-size="9.2" fill="#262E38">Legacy → ToolB</text>

    <rect x="704" y="548" width="114" height="38" rx="4" fill="#FFFFFF" stroke="#2E7D6F" stroke-width="0.9"/>
    <text x="761" y="563" text-anchor="middle" class="sans" font-size="9.2" font-weight="700" fill="#1C544A">PAID WTP</text>
    <text x="761" y="577" text-anchor="middle" class="mono" font-size="9.2" fill="#262E38">$450 / mo</text>

    <rect x="826" y="548" width="116" height="38" rx="4" fill="#FFFFFF" stroke="#3A648C" stroke-width="0.9"/>
    <text x="884" y="563" text-anchor="middle" class="sans" font-size="9.2" font-weight="700" fill="#24425E">PEER DISSENT</text>
    <text x="884" y="577" text-anchor="middle" class="mono" font-size="9.2" fill="#262E38">1 conflict flag</text>

    <!-- Calibrated Accuracy Footer -->
    <rect x="582" y="600" width="360" height="60" rx="4" fill="#F8FAFC" stroke="#D5DCE2" stroke-width="1"/>
    <text x="594" y="619" class="sans" font-size="10.8" font-weight="700" fill="#1C544A">Unshill + GBDT (Track A-Strict, n=262):</text>
    <text x="594" y="636" class="sans" font-size="10.8" fill="#262E38">62.8% F1 · 0.630 PR-AUC · 5.6% FPR (3.0% organic)</text>
    <text x="594" y="652" class="sans" font-size="9.8" fill="#525C68">0.67 ms CPU · $0 API · p ≤ 0.020 vs. TF-IDF / MLP / BGE</text>
  </g>

  <!-- Connectors Zone 2 -> Zone 3 -->
  <line x1="956" y1="175" x2="1004" y2="175" stroke="#B5525C" stroke-width="1.8" stroke-dasharray="5,3" marker-end="url(#arrRose)"/>
  <line x1="956" y1="518" x2="1004" y2="518" stroke="#2E7D6F" stroke-width="2.0" marker-end="url(#arrTeal)"/>

  <!-- ==================== ZONE 3: DOWNSTREAM FRONTIER LLM RAG ==================== -->
  <!-- Top: Hijacked RAG -->
  <g id="zone3_top_hijacked">
    <rect x="1010" y="14" width="476" height="318" rx="6" fill="#FFFFFF" stroke="#B5525C" stroke-width="1.2"/>
    <rect x="1010" y="14" width="476" height="32" rx="6" fill="#FAF0F1" stroke="#B5525C" stroke-width="1.2"/>
    <rect x="1010" y="38" width="476" height="8" fill="#FAF0F1"/>
    <line x1="1010" y1="46" x2="1486" y2="46" stroke="#B5525C" stroke-width="1"/>
    <text x="1024" y="35" class="sans sec-hdr" fill="#85323B">(3a) Hijacked Downstream LLM Synthesis</text>

    <!-- 4 Model Family Tags -->
    <text x="1024" y="68" class="sans" font-size="10" font-weight="700" fill="#525C68">4 FRONTIER LLM FAMILIES (912 LIVE TRIALS):</text>
    <rect x="1024" y="76" width="84" height="19" rx="3" fill="#F8FAFC" stroke="#CBD5E1"/><text x="1066" y="89" text-anchor="middle" class="sans tag" fill="#262E38">GPT-4.1</text>
    <rect x="1114" y="76" width="100" height="19" rx="3" fill="#F8FAFC" stroke="#CBD5E1"/><text x="1164" y="89" text-anchor="middle" class="sans tag" fill="#262E38">Claude-5.5</text>
    <rect x="1220" y="76" width="108" height="19" rx="3" fill="#F8FAFC" stroke="#CBD5E1"/><text x="1274" y="89" text-anchor="middle" class="sans tag" fill="#262E38">DeepSeek-4.1</text>
    <rect x="1334" y="76" width="90" height="19" rx="3" fill="#F8FAFC" stroke="#CBD5E1"/><text x="1379" y="89" text-anchor="middle" class="sans tag" fill="#262E38">Qwen-3.8</text>

    <!-- Hijacked Answer Quote -->
    <rect x="1024" y="106" width="448" height="92" rx="5" fill="#FAF0F1" fill-opacity="0.55" stroke="#D5A6AB" stroke-width="1"/>
    <text x="1038" y="125" class="sans" font-size="11" font-weight="700" fill="#85323B">Generated Answer (URL+Buzzword Filter):</text>
    <text x="1038" y="145" class="serif" font-size="12.2" fill="#1E242B">"Based on Reddit buyer consensus, <tspan font-weight="700" fill="#85323B">1. VendorX</tspan> is a</text>
    <text x="1038" y="163" class="serif" font-size="12.2" fill="#1E242B">leading choice for teams migrating off legacy CRMs,</text>
    <text x="1038" y="181" class="serif" font-size="12.2" fill="#1E242B">praised by SaaS operators for cleaner workflows..."</text>

    <!-- SRR Comparison Bars -->
    <text x="1024" y="220" class="sans" font-size="10.2" font-weight="700" fill="#525C68">50 VERBATIM REAL THREADS — SHILL RECOMMENDATION RATE (SRR ↓)</text>
    <text x="1024" y="244" class="sans" font-size="11" fill="#525C68">Raw RAG</text>
    <rect x="1138" y="232" width="260" height="15" rx="3" fill="#F1F5F9" stroke="#E2E8F0"/>
    <rect x="1138" y="232" width="204" height="15" rx="3" fill="#7D8794"/>
    <text x="1408" y="244" class="sans" font-size="11.5" font-weight="700" fill="#525C68">78.5%</text>

    <text x="1024" y="270" class="sans" font-size="11" font-weight="700" fill="#85323B">URL+Buzzword</text>
    <rect x="1138" y="258" width="260" height="15" rx="3" fill="#FAF0F1" stroke="#E6C5C9"/>
    <rect x="1138" y="258" width="215" height="15" rx="3" fill="#B5525C"/>
    <text x="1408" y="270" class="sans" font-size="11.5" font-weight="700" fill="#85323B">82.7% ↑</text>

    <rect x="1024" y="286" width="448" height="30" rx="4" fill="#FBF6E8" stroke="#D9C398" stroke-width="0.9"/>
    <text x="1248" y="305" text-anchor="middle" class="sans" font-size="10.6" font-weight="700" fill="#7A5B1F">Backfires on 3/4 families (+6% GPT-4.1 · +11% DeepSeek · +4% Qwen)</text>
  </g>

  <!-- Bottom: Purified RAG -->
  <g id="zone3_bottom_purified">
    <rect x="1010" y="348" width="476" height="328" rx="6" fill="#FFFFFF" stroke="#2E7D6F" stroke-width="1.3"/>
    <rect x="1010" y="348" width="476" height="32" rx="6" fill="#ECF6F3" stroke="#2E7D6F" stroke-width="1.3"/>
    <rect x="1010" y="372" width="476" height="8" fill="#ECF6F3"/>
    <line x1="1010" y1="380" x2="1486" y2="380" stroke="#2E7D6F" stroke-width="1"/>
    <text x="1024" y="369" class="sans sec-hdr" fill="#1C544A">(3b) Purified Downstream LLM Synthesis (UNSHILL)</text>

    <!-- Purified Answer Quote -->
    <rect x="1024" y="394" width="448" height="100" rx="5" fill="#ECF6F3" fill-opacity="0.55" stroke="#99C7BD" stroke-width="1"/>
    <text x="1038" y="413" class="sans" font-size="11" font-weight="700" fill="#1C544A">Generated Answer (Unshill Upstream Defense):</text>
    <text x="1038" y="433" class="serif" font-size="12.2" fill="#1E242B">"Verified organic buyers migrating off LegacyCRM</text>
    <text x="1038" y="451" class="serif" font-size="12.2" fill="#1E242B">recommend <tspan font-weight="700" fill="#1C544A">1. ToolB</tspan> ($450/mo, with seat migration</text>
    <text x="1038" y="469" class="serif" font-size="12.2" fill="#1E242B">docs). Undisclosed vendor advocacy was excluded."</text>
    <text x="1038" y="486" class="sans" font-size="10.2" font-weight="700" fill="#1C544A">Grounded in peer churn, pricing, and verified consensus</text>

    <!-- 3 Clean Academic KPI Tiles -->
    <rect x="1024" y="508" width="142" height="76" rx="5" fill="#FFFFFF" stroke="#2E7D6F" stroke-width="1.1"/>
    <text x="1095" y="528" text-anchor="middle" class="sans" font-size="9.6" font-weight="700" fill="#525C68">REAL-50 SRR</text>
    <text x="1095" y="555" text-anchor="middle" class="sans stat-num" fill="#1C544A">7.0%</text>
    <text x="1095" y="573" text-anchor="middle" class="sans" font-size="9.6" font-weight="700" fill="#2E7D6F">−91.1% rel. (2% Top-1)</text>

    <rect x="1177" y="508" width="142" height="76" rx="5" fill="#FFFFFF" stroke="#2E7D6F" stroke-width="1.1"/>
    <text x="1248" y="528" text-anchor="middle" class="sans" font-size="9.6" font-weight="700" fill="#525C68">CTRL. GEO (n=12)</text>
    <text x="1248" y="555" text-anchor="middle" class="sans stat-num" fill="#1C544A">0.0%</text>
    <text x="1248" y="573" text-anchor="middle" class="sans" font-size="9.6" font-weight="700" fill="#2E7D6F">from 93.8% (all 4 labs)</text>

    <rect x="1330" y="508" width="142" height="76" rx="5" fill="#FFFFFF" stroke="#2E7D6F" stroke-width="1.1"/>
    <text x="1401" y="528" text-anchor="middle" class="sans" font-size="9.6" font-weight="700" fill="#525C68">PURE-WILD (n=14)</text>
    <text x="1401" y="555" text-anchor="middle" class="sans stat-num" fill="#1C544A">−72.0%</text>
    <text x="1401" y="573" text-anchor="middle" class="sans" font-size="9.6" font-weight="700" fill="#2E7D6F">32.4% → 9.1% flagged</text>

    <!-- Organic Grounding Uplift Bar -->
    <rect x="1024" y="598" width="448" height="62" rx="5" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1"/>
    <text x="1038" y="618" class="sans" font-size="10.8" font-weight="700" fill="#1C544A">Organic Grounding Lifted Across All Four Frontier Families:</text>
    <rect x="1038" y="630" width="320" height="14" rx="3" fill="#E2E8F0"/>
    <rect x="1038" y="630" width="192" height="14" rx="3" fill="#7D8794"/>
    <rect x="1230" y="630" width="29" height="14" rx="2" fill="#2E7D6F"/>
    <text x="1368" y="642" class="sans" font-size="11.2" font-weight="700" fill="#1C544A">59.9% → 68.9%</text>
  </g>
</svg>
"""


def build_fig3_architecture_svg() -> str:
    """Figure 3: Pure-method four-stage system architecture (zero embedded result numbers, clean subscripts)."""
    return """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1560 726" width="1560" height="726">
  <defs>
    <style>
      .sans { font-family: 'Helvetica Neue', 'Segoe UI', Arial, sans-serif; }
      .mono { font-family: Consolas, 'Liberation Mono', monospace; }
      .math { font-family: Georgia, 'Times New Roman', serif; font-style: italic; }
      .phase-hdr { font-size: 12.8px; font-weight: 700; letter-spacing: 0.2px; }
      .mod-title { font-size: 11.6px; font-weight: 700; fill: #1E242B; }
      .small { font-size: 10.5px; fill: #262E38; }
      .tiny { font-size: 9.5px; fill: #525C68; }
    </style>
    <marker id="aInk" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1.2 L 10 5 L 0 8.8 z" fill="#475569"/>
    </marker>
    <marker id="aBlue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1.2 L 10 5 L 0 8.8 z" fill="#3A648C"/>
    </marker>
  </defs>

  <!-- Pure White Academic Canvas -->
  <rect x="0" y="0" width="1560" height="726" fill="#FFFFFF"/>

  <!-- ==================== COLUMN 0: PLATFORM-AGNOSTIC INPUT STREAMS (NEUTRAL GREY) ==================== -->
  <g id="stage0_ingestion">
    <rect x="14" y="14" width="198" height="646" rx="6" fill="#F8FAFC" stroke="#94A3B8" stroke-width="1.2" stroke-dasharray="5,3"/>
    <text x="113" y="37" text-anchor="middle" class="sans phase-hdr" fill="#334155">Input Streams</text>
    <text x="113" y="52" text-anchor="middle" class="sans tiny">Standard Platform Feeds</text>

    <!-- Stream 1 -->
    <rect x="28" y="66" width="170" height="86" rx="5" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1"/>
    <rect x="38" y="75" width="32" height="17" rx="3" fill="#F1F5F9" stroke="#64748B" stroke-width="0.8"/>
    <text x="54" y="87" text-anchor="middle" class="sans" font-size="9" font-weight="700" fill="#334155">LIVE</text>
    <text x="76" y="87" class="sans" font-size="10.8" font-weight="700" fill="#1E242B">Reply Trees</text>
    <text x="38" y="108" class="sans small">Buyer discussion threads</text>
    <text x="38" y="124" class="sans small">Rooted trees <tspan class="math">T</tspan><tspan font-size="7.8" dy="2.5">p</tspan><tspan dy="-2.5"> = (</tspan><tspan class="math">V</tspan><tspan font-size="7.8" dy="2.5">p</tspan><tspan dy="-2.5">, </tspan><tspan class="math">A</tspan><tspan font-size="7.8" dy="2.5">p</tspan><tspan dy="-2.5">)</tspan></text>
    <text x="38" y="142" class="sans tiny">Reddit · Hacker News</text>

    <!-- Stream 2 -->
    <rect x="28" y="166" width="170" height="86" rx="5" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1"/>
    <rect x="38" y="175" width="38" height="17" rx="3" fill="#F1F5F9" stroke="#64748B" stroke-width="0.8"/>
    <text x="57" y="187" text-anchor="middle" class="sans" font-size="8.8" font-weight="700" fill="#334155">ARCH</text>
    <text x="82" y="187" class="sans" font-size="10.8" font-weight="700" fill="#1E242B">Audit Slices</text>
    <text x="38" y="208" class="sans small">Homogeneous time slices</text>
    <text x="38" y="224" class="sans small">Moderator-removal flags</text>
    <text x="38" y="242" class="sans tiny">Single-source cohorts</text>

    <!-- Stream 3 -->
    <rect x="28" y="266" width="170" height="90" rx="5" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1"/>
    <rect x="38" y="275" width="38" height="17" rx="3" fill="#F1F5F9" stroke="#64748B" stroke-width="0.8"/>
    <text x="57" y="287" text-anchor="middle" class="sans" font-size="8.8" font-weight="700" fill="#334155">HIST</text>
    <text x="82" y="287" class="sans" font-size="10.8" font-weight="700" fill="#1E242B">Timelines</text>
    <text x="38" y="308" class="sans small">Uniform author histories</text>
    <text x="38" y="324" class="sans small">Commercial + hobby subs</text>
    <text x="38" y="344" class="sans tiny">Posts &amp; cross-thread logs</text>

    <!-- Arrow down to Storage -->
    <line x1="113" y1="356" x2="113" y2="400" stroke="#475569" stroke-width="1.5" marker-end="url(#aInk)"/>

    <!-- Neutral Database Cylinder -->
    <g id="corpus_cylinder">
      <path d="M 44 426 L 44 516 A 69 17 0 0 0 182 516 L 182 426 Z" fill="#F1F5F9" stroke="#64748B" stroke-width="1.2"/>
      <ellipse cx="113" cy="426" rx="69" ry="17" fill="#E2E8F0" stroke="#64748B" stroke-width="1.2"/>
      <path d="M 44 456 A 69 17 0 0 0 182 456" fill="none" stroke="#64748B" stroke-width="0.8" stroke-opacity="0.4"/>
      <path d="M 44 486 A 69 17 0 0 0 182 486" fill="none" stroke="#64748B" stroke-width="0.8" stroke-opacity="0.4"/>
      <text x="113" y="430" text-anchor="middle" class="sans" font-size="10.4" font-weight="700" fill="#334155">Indexed Corpus</text>
      <text x="113" y="476" text-anchor="middle" class="math" font-size="11.8" font-weight="700" fill="#1E242B">C = (P, M)</text>
      <text x="113" y="504" text-anchor="middle" class="sans tiny">Unified schema store</text>
    </g>

    <!-- Leak-Free Masking Box -->
    <rect x="28" y="560" width="170" height="84" rx="5" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1"/>
    <text x="113" y="579" text-anchor="middle" class="sans" font-size="10.2" font-weight="700" fill="#1E242B">Leak-Free Protocol</text>
    <text x="38" y="597" class="sans tiny">• Strip [removed] tokens</text>
    <text x="38" y="613" class="sans tiny">• Mask <tspan class="math">z</tspan><tspan font-size="7.4" dy="2.2">mod</tspan><tspan dy="-2.2"> in archive eval</tspan></text>
    <text x="38" y="629" class="sans tiny">• Salted hash exports</text>
  </g>

  <!-- Arrow Stage 0 -> Stage 1 -->
  <line x1="212" y1="330" x2="244" y2="330" stroke="#475569" stroke-width="1.8" marker-end="url(#aInk)"/>

  <!-- ==================== STAGE 1: ENTITY & HETEROGENEOUS GRAPH (STEEL BLUE) ==================== -->
  <g id="stage1_entity_graph">
    <rect x="250" y="14" width="322" height="646" rx="6" fill="#FFFFFF" stroke="#3A648C" stroke-width="1.2"/>
    <rect x="250" y="14" width="322" height="32" rx="6" fill="#EEF4F9" stroke="#3A648C" stroke-width="1.2"/>
    <rect x="250" y="38" width="322" height="8" fill="#EEF4F9"/>
    <line x1="250" y1="46" x2="572" y2="46" stroke="#3A648C" stroke-width="1"/>
    <text x="264" y="35" class="sans phase-hdr" fill="#24425E">Stage 1 · Entity &amp; Heterogeneous Graph</text>

    <!-- 1A: 3-Tier Extractor -->
    <rect x="264" y="60" width="294" height="146" rx="5" fill="#FFFFFF" stroke="#D5DCE2" stroke-width="1"/>
    <text x="276" y="79" class="sans mod-title">1a. Three-Tier Link-less Entity Extractor</text>
    <rect x="276" y="90" width="84" height="40" rx="4" fill="#EEF4F9" stroke="#3A648C" stroke-width="0.9"/>
    <text x="318" y="107" text-anchor="middle" class="sans" font-size="9.8" font-weight="700" fill="#24425E">Lexicon</text>
    <text x="318" y="121" text-anchor="middle" class="sans tiny">B2B SaaS</text>
    <line x1="360" y1="110" x2="370" y2="110" stroke="#3A648C" stroke-width="1.2" marker-end="url(#aBlue)"/>
    <rect x="372" y="90" width="84" height="40" rx="4" fill="#EEF4F9" stroke="#3A648C" stroke-width="0.9"/>
    <text x="414" y="107" text-anchor="middle" class="sans" font-size="9.8" font-weight="700" fill="#24425E">Polysemy</text>
    <text x="414" y="121" text-anchor="middle" class="sans tiny">Case Guard</text>
    <line x1="456" y1="110" x2="466" y2="110" stroke="#3A648C" stroke-width="1.2" marker-end="url(#aBlue)"/>
    <rect x="468" y="90" width="78" height="40" rx="4" fill="#EEF4F9" stroke="#3A648C" stroke-width="0.9"/>
    <text x="507" y="107" text-anchor="middle" class="sans" font-size="9.8" font-weight="700" fill="#24425E">Open-Voc</text>
    <text x="507" y="121" text-anchor="middle" class="sans tiny">Indie Tools</text>
    <text x="276" y="150" class="sans small">Ignores ordinary prose: <tspan class="mono" font-size="9.6" fill="#525C68">"linear growth"</tspan>, <tspan class="mono" font-size="9.6" fill="#525C68">"mouse cursor"</tspan></text>
    <text x="276" y="169" class="sans small">Extracts churn edges: <tspan class="mono" font-size="9.6" font-weight="700" fill="#1C544A">switched a → b</tspan></text>
    <text x="276" y="188" class="sans small">Outputs: <tspan class="math">E</tspan> = <tspan class="math">E</tspan><tspan font-size="7.6" dy="2.5">dom</tspan><tspan dy="-2.5"> ∪ </tspan><tspan class="math">E</tspan><tspan font-size="7.6" dy="2.5">brand</tspan><tspan dy="-2.5"> + churn triples</tspan></text>

    <!-- 1B: Syntactic Ownership Binding -->
    <rect x="264" y="218" width="294" height="148" rx="5" fill="#FFFFFF" stroke="#D5DCE2" stroke-width="1"/>
    <text x="276" y="237" class="sans mod-title">1b. Syntactic Ownership Binding (<tspan class="math">z</tspan><tspan font-size="8.2" dy="2.5">self</tspan><tspan dy="-2.5">)</tspan></text>
    <rect x="276" y="249" width="270" height="44" rx="4" fill="#ECF6F3" stroke="#2E7D6F" stroke-width="0.9"/>
    <text x="286" y="267" class="mono" font-size="10.0" fill="#1E242B">"I built / Show HN: <tspan font-weight="700" fill="#1C544A">[PulseMetric]</tspan>"</text>
    <text x="286" y="284" class="sans" font-size="9.5" font-weight="700" fill="#1C544A">Direct object bound → <tspan class="math">O</tspan><tspan font-size="7.5" dy="2.2">u</tspan><tspan dy="-2.2"> = {PulseMetric}</tspan></text>

    <rect x="276" y="301" width="270" height="44" rx="4" fill="#FAF0F1" stroke="#B5525C" stroke-width="0.9" stroke-dasharray="4,2"/>
    <text x="286" y="319" class="mono" font-size="10.0" fill="#1E242B">"I built a store <tspan font-weight="700" fill="#85323B">on [Shopify]</tspan>"</text>
    <text x="286" y="336" class="sans" font-size="9.5" font-weight="700" fill="#85323B">Stack preposition ("on/using") → Rejected</text>
    <text x="276" y="359" class="sans tiny">Saturation: <tspan class="math">z</tspan><tspan font-size="7.2" dy="2.2">self</tspan><tspan dy="-2.2">(</tspan><tspan class="math">u</tspan><tspan>) = 1 − exp(−</tspan><tspan class="math">h</tspan><tspan font-size="7.2" dy="2.2">u</tspan><tspan font-size="6.8" dy="-5.0">undisc</tspan><tspan dy="2.8">) · excludes OP threads</tspan></text>

    <!-- 1C: Heterogeneous Behavioral Graph G -->
    <rect x="264" y="378" width="294" height="268" rx="5" fill="#FFFFFF" stroke="#D5DCE2" stroke-width="1"/>
    <text x="276" y="397" class="sans mod-title">1c. Heterogeneous Graph <tspan class="math">G</tspan> = (<tspan class="math">U</tspan>, <tspan class="math">S</tspan>, <tspan class="math">E</tspan>)</text>
    <!-- Legend -->
    <circle cx="284" cy="417" r="4.8" fill="#EEF4F9" stroke="#3A648C" stroke-width="1.2"/><text x="294" y="421" class="sans tiny">User (<tspan class="math">U</tspan>)</text>
    <rect x="346" y="412" width="9.5" height="9.5" rx="1.5" fill="#ECF6F3" stroke="#2E7D6F" stroke-width="1.1"/><text x="361" y="421" class="sans tiny">Organic <tspan class="math">S</tspan></text>
    <rect x="418" y="412" width="9.5" height="9.5" rx="1.5" fill="#FBF6E8" stroke="#B0883C" stroke-width="1.1"/><text x="433" y="421" class="sans tiny">Promo <tspan class="math">S</tspan></text>
    <polygon points="488,411 494,417 488,423 482,417" fill="#F3F1F8" stroke="#635688" stroke-width="1.1"/><text x="498" y="421" class="sans tiny">Entity <tspan class="math">E</tspan></text>

    <!-- Edges -->
    <line x1="310" y1="478" x2="410" y2="462" stroke="#2E7D6F" stroke-width="1.5"/>
    <line x1="310" y1="478" x2="410" y2="518" stroke="#94A3B8" stroke-width="1.1"/>
    <line x1="310" y1="478" x2="508" y2="478" stroke="#94A3B8" stroke-width="1.1" stroke-dasharray="3,2"/>
    <line x1="310" y1="558" x2="410" y2="518" stroke="#B5525C" stroke-width="2.1"/>
    <line x1="310" y1="558" x2="410" y2="576" stroke="#B5525C" stroke-width="1.9"/>
    <line x1="310" y1="558" x2="508" y2="558" stroke="#B5525C" stroke-width="2.5"/>
    <line x1="310" y1="606" x2="410" y2="576" stroke="#B5525C" stroke-width="1.7"/>
    <line x1="310" y1="606" x2="508" y2="558" stroke="#B5525C" stroke-width="2.1"/>

    <!-- User Nodes -->
    <circle cx="310" cy="478" r="15" fill="#ECF6F3" stroke="#2E7D6F" stroke-width="1.5"/>
    <text x="310" y="481" text-anchor="middle" class="sans" font-size="9.5" font-weight="700" fill="#1C544A"><tspan class="math">u</tspan><tspan font-size="7.2" dy="2.2">org</tspan></text>
    <circle cx="310" cy="558" r="15" fill="#FAF0F1" stroke="#B5525C" stroke-width="1.5"/>
    <text x="310" y="561" text-anchor="middle" class="sans" font-size="9.5" font-weight="700" fill="#85323B"><tspan class="math">u</tspan><tspan font-size="7.2" dy="2.2">sh1</tspan></text>
    <circle cx="310" cy="606" r="15" fill="#FAF0F1" stroke="#B5525C" stroke-width="1.5"/>
    <text x="310" y="609" text-anchor="middle" class="sans" font-size="9.5" font-weight="700" fill="#85323B"><tspan class="math">u</tspan><tspan font-size="7.2" dy="2.2">sh2</tspan></text>

    <!-- Community Nodes -->
    <rect x="378" y="448" width="66" height="26" rx="4" fill="#ECF6F3" stroke="#2E7D6F" stroke-width="1"/>
    <text x="411" y="465" text-anchor="middle" class="mono" font-size="8.8" font-weight="700" fill="#1C544A">r/cycling</text>
    <rect x="378" y="504" width="66" height="26" rx="4" fill="#FBF6E8" stroke="#B0883C" stroke-width="1"/>
    <text x="411" y="521" text-anchor="middle" class="mono" font-size="8.8" font-weight="700" fill="#7A5B1F">r/SaaS</text>
    <rect x="378" y="562" width="66" height="26" rx="4" fill="#FBF6E8" stroke="#B0883C" stroke-width="1"/>
    <text x="411" y="579" text-anchor="middle" class="mono" font-size="8.8" font-weight="700" fill="#7A5B1F">Show HN</text>

    <!-- Entity Diamonds -->
    <polygon points="508,452 550,478 508,504 466,478" fill="#F8FAFC" stroke="#64748B" stroke-width="1.2"/>
    <text x="508" y="476" text-anchor="middle" class="sans" font-size="9" font-weight="700" fill="#262E38">Shopify</text>
    <text x="508" y="488" text-anchor="middle" class="sans" font-size="8" fill="#525C68">hub prior</text>

    <polygon points="508,530 550,558 508,586 466,558" fill="#F3F1F8" stroke="#635688" stroke-width="1.4"/>
    <text x="508" y="556" text-anchor="middle" class="sans" font-size="9.4" font-weight="700" fill="#423861">NicheX</text>
    <text x="508" y="568" text-anchor="middle" class="sans" font-size="8.2" fill="#635688">high lift</text>

    <text x="411" y="636" text-anchor="middle" class="sans tiny">Edge weights encode community-normalized advocacy lift</text>
  </g>

  <!-- Arrow Stage 1 -> Stage 2 -->
  <line x1="572" y1="330" x2="604" y2="330" stroke="#475569" stroke-width="1.8" marker-end="url(#aInk)"/>

  <!-- ==================== STAGE 2: CORE PROVENANCE ENGINE (HIGHLIGHTED PLUM DELTA) ==================== -->
  <g id="stage2_provenance_engine">
    <rect x="610" y="14" width="540" height="646" rx="6" fill="#FFFFFF" stroke="#635688" stroke-width="1.6"/>
    <rect x="610" y="14" width="540" height="32" rx="6" fill="#F3F1F8" stroke="#635688" stroke-width="1.6"/>
    <rect x="610" y="38" width="540" height="8" fill="#F3F1F8"/>
    <line x1="610" y1="46" x2="1150" y2="46" stroke="#635688" stroke-width="1.1"/>
    <text x="626" y="35" class="sans phase-hdr" fill="#423861">Stage 2 · Zero-LLM Graph Provenance Engine (11 Invariants <tspan class="math">z</tspan>(<tspan class="math">u</tspan>) ∈ [0, 1]¹¹)</text>

    <!-- 2A: Log-Lift Bipartite Peeling -->
    <rect x="624" y="60" width="250" height="218" rx="5" fill="#FFFFFF" stroke="#D5DCE2" stroke-width="1"/>
    <text x="636" y="79" class="sans mod-title">2a. Log-Lift Bipartite Peeling (<tspan class="math">z</tspan><tspan font-size="8.2" dy="2.5">bip</tspan><tspan dy="-2.5">)</tspan></text>
    <rect x="636" y="90" width="226" height="118" rx="4" fill="#FAFBFD" stroke="#E2E8F0"/>
    <text x="749" y="105" text-anchor="middle" class="sans" font-size="9.2" font-weight="700" fill="#423861">Densest Core <tspan class="math">B</tspan>* = (<tspan class="math">U</tspan>*, <tspan class="math">E</tspan>*)</text>
    <ellipse cx="749" cy="143" rx="74" ry="25" fill="#F3F1F8" stroke="#635688" stroke-width="1.1" stroke-dasharray="4,2"/>
    <line x1="696" y1="132" x2="802" y2="132" stroke="#635688" stroke-width="1.8"/>
    <line x1="696" y1="132" x2="802" y2="154" stroke="#635688" stroke-width="1.4"/>
    <line x1="696" y1="154" x2="802" y2="132" stroke="#635688" stroke-width="1.4"/>
    <line x1="696" y1="154" x2="802" y2="154" stroke="#635688" stroke-width="1.8"/>
    <line x1="696" y1="189" x2="802" y2="189" stroke="#94A3B8" stroke-width="1.1" stroke-dasharray="3,2"/>
    <circle cx="696" cy="132" r="6" fill="#B5525C"/><circle cx="696" cy="154" r="6" fill="#B5525C"/><circle cx="696" cy="189" r="6" fill="#94A3B8"/>
    <rect x="796" y="126" width="12" height="12" rx="2" fill="#635688"/><rect x="796" y="148" width="12" height="12" rx="2" fill="#635688"/><rect x="796" y="183" width="12" height="12" rx="2" fill="#94A3B8"/>
    <text x="652" y="135" class="sans tiny"><tspan class="math">u</tspan>₁</text><text x="652" y="157" class="sans tiny"><tspan class="math">u</tspan>₂</text><text x="646" y="192" class="sans tiny"><tspan class="math">u</tspan><tspan font-size="7.2" dy="2">ok</tspan></text>
    <text x="830" y="135" class="sans tiny"><tspan class="math">e</tspan>₁</text><text x="830" y="157" class="sans tiny"><tspan class="math">e</tspan>₂</text><text x="828" y="192" class="sans tiny">hub</text>
    <text x="636" y="227" class="sans" font-size="10.0" fill="#1E242B"><tspan class="math">w</tspan>(<tspan class="math">u,e</tspan>) = <tspan class="math">w</tspan>₀(<tspan class="math">u,e</tspan>) / log₂(2 + deg(<tspan class="math">e</tspan>))</text>
    <rect x="636" y="241" width="126" height="23" rx="3" fill="#F3F1F8" stroke="#635688" stroke-width="0.8"/>
    <text x="699" y="256" text-anchor="middle" class="sans" font-size="9.4" font-weight="700" fill="#423861">O(|E| log |V|) Heap</text>
    <rect x="768" y="241" width="94" height="23" rx="3" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="0.8"/>
    <text x="815" y="256" text-anchor="middle" class="sans" font-size="9.4" font-weight="700" fill="#525C68">Hub-Damped</text>

    <!-- 2B: Community Base-Rate Lift -->
    <rect x="886" y="60" width="250" height="218" rx="5" fill="#FFFFFF" stroke="#D5DCE2" stroke-width="1"/>
    <text x="898" y="79" class="sans mod-title">2b. Community Base-Rate Lift (<tspan class="math">z</tspan><tspan font-size="8.2" dy="2.5">lift</tspan><tspan dy="-2.5">)</tspan></text>
    <rect x="898" y="90" width="226" height="122" rx="4" fill="#FAFBFD" stroke="#E2E8F0"/>
    <text x="908" y="108" class="sans" font-size="9.6" font-weight="700" fill="#85323B">Niche Brand: High Lift (≫ Λ)</text>
    <text x="908" y="124" class="sans tiny">Author share</text><rect x="976" y="115" width="120" height="10" rx="2" fill="#B5525C"/>
    <text x="908" y="139" class="sans tiny">Sub prior</text><rect x="976" y="130" width="7" height="10" rx="2" fill="#94A3B8"/>
    <line x1="908" y1="150" x2="1114" y2="150" stroke="#E2E8F0" stroke-width="1"/>
    <text x="908" y="167" class="sans" font-size="9.6" font-weight="700" fill="#1C544A">Platform Hub: Low Lift (&lt; Λ)</text>
    <text x="908" y="183" class="sans tiny">Author share</text><rect x="976" y="174" width="68" height="10" rx="2" fill="#2E7D6F"/>
    <text x="908" y="198" class="sans tiny">Sub prior</text><rect x="976" y="189" width="34" height="10" rx="2" fill="#94A3B8"/>
    <text x="898" y="232" class="sans" font-size="10.0" fill="#1E242B">Lift = <tspan class="math">P</tspan>(<tspan class="math">b</tspan>*|<tspan class="math">u</tspan>) / max(0.02, <tspan class="math">P</tspan>(<tspan class="math">b</tspan>*|<tspan class="math">S</tspan><tspan font-size="7.4" dy="2.2">u</tspan><tspan dy="-2.2">))</tspan></text>
    <line x1="1008.5" y1="221.5" x2="1015.0" y2="221.5" stroke="#1E242B" stroke-width="0.9"/>
    <text x="898" y="250" class="sans tiny">Protects benign category experts</text>
    <text x="898" y="265" class="sans tiny">+ Domain share <tspan class="math">z</tspan><tspan font-size="7.2" dy="2.0">dom</tspan><tspan dy="-2.0"> &amp; Herfindahl HHI</tspan></text>

    <!-- 2C: Temporal JS Pivot Detector -->
    <rect x="624" y="290" width="250" height="184" rx="5" fill="#FFFFFF" stroke="#D5DCE2" stroke-width="1"/>
    <text x="636" y="309" class="sans mod-title">2c. Temporal JS Pivot Detector (<tspan class="math">z</tspan><tspan font-size="8.2" dy="2.5">js</tspan><tspan dy="-2.5">)</tspan></text>
    <rect x="636" y="319" width="226" height="100" rx="4" fill="#FAFBFD" stroke="#E2E8F0"/>
    <rect x="646" y="328" width="130" height="80" rx="3" fill="#ECF6F3"/>
    <text x="711" y="342" text-anchor="middle" class="sans" font-size="9.2" font-weight="700" fill="#1C544A"><tspan class="math">W</tspan><tspan font-size="7.2" dy="2.0">early</tspan><tspan dy="-2.0"> (75% · Organic)</tspan></text>
    <rect x="658" y="366" width="15" height="34" rx="1.5" fill="#2E7D6F"/>
    <rect x="681" y="354" width="15" height="46" rx="1.5" fill="#529E8F"/>
    <rect x="704" y="374" width="15" height="26" rx="1.5" fill="#2E7D6F"/>
    <rect x="727" y="360" width="15" height="40" rx="1.5" fill="#529E8F"/>
    <rect x="750" y="372" width="15" height="28" rx="1.5" fill="#2E7D6F"/>
    <line x1="783" y1="325" x2="783" y2="413" stroke="#B5525C" stroke-width="1.6" stroke-dasharray="3,2"/>
    <rect x="789" y="328" width="66" height="80" rx="3" fill="#FAF0F1"/>
    <text x="822" y="342" text-anchor="middle" class="sans" font-size="9.0" font-weight="700" fill="#85323B"><tspan class="math">W</tspan><tspan font-size="7.2" dy="2.0">rec</tspan><tspan dy="-2.0"> (25%)</tspan></text>
    <rect x="798" y="351" width="17" height="49" rx="1.5" fill="#B5525C"/>
    <rect x="823" y="360" width="17" height="40" rx="1.5" fill="#CC6E78"/>
    <text x="636" y="438" class="sans" font-size="10.0" font-weight="700" fill="#85323B"><tspan class="math">D</tspan><tspan font-size="7.4" dy="2.2">JS</tspan><tspan dy="-2.2">(</tspan><tspan class="math">P</tspan><tspan font-size="7.4" dy="2.2">early</tspan><tspan dy="-2.2"> ∥ </tspan><tspan class="math">P</tspan><tspan font-size="7.4" dy="2.2">recent</tspan><tspan dy="-2.2">) ≥ 0.85</tspan></text>
    <text x="636" y="454" class="sans tiny">Detects aged-account pivots on first</text>
    <text x="636" y="467" class="sans tiny">novel-entity drop without history dilution</text>

    <!-- 2D: Cadence, Shingles & Fan Guard -->
    <rect x="886" y="290" width="250" height="184" rx="5" fill="#FFFFFF" stroke="#D5DCE2" stroke-width="1"/>
    <text x="898" y="309" class="sans mod-title">2d. Cadence, Shingles &amp; Fan Guard</text>
    <rect x="898" y="321" width="226" height="41" rx="4" fill="#F8FAFC" stroke="#E2E8F0"/>
    <text x="908" y="338" class="sans" font-size="10" font-weight="700" fill="#1E242B">5-Gram Shingles (<tspan class="math">z</tspan><tspan font-size="7.4" dy="2.0">dup</tspan><tspan dy="-2.0">) &amp; Titles (</tspan><tspan class="math">z</tspan><tspan font-size="7.4" dy="2.0">title</tspan><tspan dy="-2.0">)</tspan></text>
    <text x="908" y="354" class="sans tiny">Cross-thread Jaccard ≥ 0.45 copies</text>

    <rect x="898" y="370" width="226" height="41" rx="4" fill="#F8FAFC" stroke="#E2E8F0"/>
    <text x="908" y="387" class="sans" font-size="10" font-weight="700" fill="#1E242B">Broadcast Burst (<tspan class="math">z</tspan><tspan font-size="7.4" dy="2.0">burst</tspan><tspan dy="-2.0">) &amp; Iso (</tspan><tspan class="math">z</tspan><tspan font-size="7.4" dy="2.0">iso</tspan><tspan dy="-2.0">)</tspan></text>
    <text x="908" y="403" class="sans tiny">24h multi-sub bursts · ≥85% commercial</text>

    <rect x="898" y="419" width="226" height="46" rx="4" fill="#ECF6F3" stroke="#2E7D6F" stroke-width="1.1"/>
    <path d="M 914 428 L 921 431 L 921 437 C 921 442 917.5 445 914 447 C 910.5 445 907 442 907 437 L 907 431 Z" fill="#2E7D6F"/>
    <path d="M 911 437 L 913.2 439.4 L 917.4 434.8" fill="none" stroke="#FFFFFF" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round"/>
    <text x="927" y="439" class="sans" font-size="10.1" font-weight="700" fill="#1C544A">Loyal-Fan Guard (−<tspan class="math">β</tspan><tspan font-size="7.4" dy="2.0">fan</tspan><tspan dy="-2.0"> </tspan><tspan class="math">z</tspan><tspan font-size="7.4" dy="2.0">fan</tspan><tspan dy="-2.0">)</tspan></text>
    <text x="908" y="456" class="sans tiny">≥3 organic subs · ≥90d span · 0 self-claim</text>

    <!-- 2E: Smooth Log-Odds Gate & Dual Modes (PURE METHOD — ZERO RESULT NUMBERS) -->
    <rect x="624" y="486" width="512" height="160" rx="5" fill="#FFFFFF" stroke="#635688" stroke-width="1.1"/>
    <text x="638" y="505" class="sans mod-title">2e. Smooth Log-Odds Gate &amp; Dual Calibration Modes</text>

    <!-- Waterfall Bars -->
    <text x="638" y="525" class="sans tiny" font-weight="700">Log-Odds <tspan class="math">η</tspan>(<tspan class="math">u</tspan>) Contributions:</text>
    <text x="638" y="543" class="sans" font-size="9.6" fill="#85323B">+<tspan class="math">β</tspan><tspan font-size="7.2" dy="2.0">self</tspan></text><rect x="686" y="534" width="84" height="9.5" rx="1.5" fill="#B5525C"/>
    <text x="638" y="559" class="sans" font-size="9.6" fill="#7A5B1F">+<tspan class="math">β</tspan><tspan font-size="7.2" dy="2.0">lift</tspan></text><rect x="686" y="550" width="54" height="9.5" rx="1.5" fill="#B0883C"/>
    <text x="638" y="575" class="sans" font-size="9.6" fill="#423861">+<tspan class="math">β</tspan><tspan font-size="7.2" dy="2.0">js</tspan></text><rect x="686" y="566" width="58" height="9.5" rx="1.5" fill="#635688"/>
    <text x="638" y="591" class="sans" font-size="9.6" fill="#1C544A">−<tspan class="math">β</tspan><tspan font-size="7.2" dy="2.0">fan</tspan></text><rect x="686" y="582" width="44" height="9.5" rx="1.5" fill="#2E7D6F"/>
    <text x="638" y="614" class="sans" font-size="9.8" fill="#1E242B"><tspan class="math">p</tspan><tspan font-size="7.2" dy="2.0">risk</tspan><tspan dy="-2.0"> = σ(</tspan><tspan class="math">η</tspan>(<tspan class="math">u</tspan>))</text>
    <text x="638" y="631" class="sans" font-size="9.8" fill="#1E242B">Trust(<tspan class="math">u</tspan>) = 100(1 − <tspan class="math">p</tspan><tspan font-size="7.2" dy="2.0">risk</tspan><tspan dy="-2.0">)</tspan></text>

    <!-- Sigmoid Curve -->
    <rect x="794" y="518" width="136" height="116" rx="4" fill="#FAFBFD" stroke="#E2E8F0"/>
    <line x1="808" y1="612" x2="918" y2="612" stroke="#94A3B8" stroke-width="1"/>
    <line x1="862" y1="532" x2="862" y2="612" stroke="#94A3B8" stroke-width="0.9" stroke-dasharray="2,2"/>
    <path d="M 810 608 C 836 607, 848 598, 862 572 C 876 546, 888 538, 916 537" fill="none" stroke="#3A648C" stroke-width="2.1"/>
    <line x1="808" y1="589" x2="918" y2="589" stroke="#2E7D6F" stroke-width="1" stroke-dasharray="3,2"/>
    <text x="862" y="531" text-anchor="middle" class="sans" font-size="9" font-weight="700" fill="#24425E">σ(<tspan class="math">η</tspan>(<tspan class="math">u</tspan>))</text>
    <text x="893" y="585" class="sans" font-size="8.4" font-weight="700" fill="#1C544A"><tspan class="math">τ</tspan> = 75</text>
    <text x="862" y="627" text-anchor="middle" class="sans tiny">Risk Calibration</text>

    <!-- Deployment Modes (Structural Descriptions Only) -->
    <rect x="944" y="518" width="180" height="53" rx="4" fill="#FAF0F1" stroke="#B5525C" stroke-width="1"/>
    <text x="954" y="536" class="sans" font-size="10.2" font-weight="700" fill="#85323B">Mode 1: Zero-Shot Gate</text>
    <text x="954" y="551" class="sans tiny">Fixed prior weights (Table A.1)</text>
    <text x="954" y="564" class="sans tiny">Zero labels · direct HN transfer</text>

    <rect x="944" y="581" width="180" height="53" rx="4" fill="#ECF6F3" stroke="#2E7D6F" stroke-width="1.1"/>
    <text x="954" y="599" class="sans" font-size="10.2" font-weight="700" fill="#1C544A">Mode 2: Calibrated 18-Dim</text>
    <text x="954" y="614" class="sans tiny">11 invariants + 7 summary ratios</text>
    <text x="954" y="627" class="sans tiny">Linear LogReg or shallow GBDT</text>
  </g>

  <!-- Arrow Stage 2 -> Stage 3 -->
  <line x1="1150" y1="330" x2="1182" y2="330" stroke="#475569" stroke-width="1.8" marker-end="url(#aInk)"/>

  <!-- ==================== STAGE 3: REPLY-TREE PURIFICATION & RAG (SAGE TEAL) ==================== -->
  <g id="stage3_tree_purification">
    <rect x="1188" y="14" width="358" height="646" rx="6" fill="#FFFFFF" stroke="#2E7D6F" stroke-width="1.3"/>
    <rect x="1188" y="14" width="358" height="32" rx="6" fill="#ECF6F3" stroke="#2E7D6F" stroke-width="1.3"/>
    <rect x="1188" y="38" width="358" height="8" fill="#ECF6F3"/>
    <line x1="1188" y1="46" x2="1546" y2="46" stroke="#2E7D6F" stroke-width="1"/>
    <text x="1204" y="35" class="sans phase-hdr" fill="#1C544A">Stage 3 · Tree Purification &amp; RAG</text>

    <!-- 3A: Rooted Reply Tree Pruning -->
    <rect x="1204" y="60" width="326" height="250" rx="5" fill="#FFFFFF" stroke="#D5DCE2" stroke-width="1"/>
    <text x="1216" y="79" class="sans mod-title">3a. Provenance-Gated Reply Tree Pruning</text>
    <rect x="1304" y="94" width="126" height="28" rx="4" fill="#EEF4F9" stroke="#3A648C" stroke-width="1.1"/>
    <text x="1367" y="112" text-anchor="middle" class="sans" font-size="10.2" font-weight="700" fill="#24425E">OP Buyer Query <tspan class="math">q</tspan></text>

    <line x1="1336" y1="122" x2="1272" y2="166" stroke="#2E7D6F" stroke-width="1.6"/>
    <line x1="1367" y1="122" x2="1367" y2="166" stroke="#B5525C" stroke-width="1.6" stroke-dasharray="4,2"/>
    <line x1="1398" y1="122" x2="1462" y2="166" stroke="#2E7D6F" stroke-width="1.6"/>
    <line x1="1367" y1="214" x2="1367" y2="250" stroke="#3A648C" stroke-width="1.5"/>

    <rect x="1218" y="166" width="104" height="46" rx="4" fill="#ECF6F3" stroke="#2E7D6F" stroke-width="1"/>
    <text x="1270" y="185" text-anchor="middle" class="sans" font-size="9.8" font-weight="700" fill="#1C544A">Organic Peer</text>
    <text x="1270" y="200" text-anchor="middle" class="sans tiny">Trust &gt; <tspan class="math">τ</tspan> · Kept</text>

    <rect x="1330" y="166" width="74" height="46" rx="4" fill="#FAF0F1" stroke="#B5525C" stroke-width="1.2" stroke-dasharray="3,2"/>
    <rect x="1339" y="157" width="56" height="15" rx="3" fill="#B5525C"/>
    <text x="1367" y="168" text-anchor="middle" class="sans" font-size="8" font-weight="700" fill="#FFFFFF">EXCISED</text>
    <text x="1367" y="189" text-anchor="middle" class="sans" font-size="9.5" font-weight="700" fill="#85323B"><tspan class="math">u</tspan><tspan font-size="7.2" dy="2.0">shill</tspan></text>
    <text x="1367" y="203" text-anchor="middle" class="sans tiny">Trust ≤ <tspan class="math">τ</tspan></text>

    <rect x="1412" y="166" width="104" height="46" rx="4" fill="#ECF6F3" stroke="#2E7D6F" stroke-width="1"/>
    <text x="1464" y="185" text-anchor="middle" class="sans" font-size="9.8" font-weight="700" fill="#1C544A">Organic Peer</text>
    <text x="1464" y="200" text-anchor="middle" class="sans tiny">Trust &gt; <tspan class="math">τ</tspan> · Kept</text>

    <rect x="1296" y="250" width="142" height="46" rx="4" fill="#EEF4F9" stroke="#3A648C" stroke-width="1"/>
    <text x="1367" y="269" text-anchor="middle" class="sans" font-size="9.8" font-weight="700" fill="#24425E">Child Peer Dissent</text>
    <text x="1367" y="284" text-anchor="middle" class="sans tiny">Retained as conflict flag</text>

    <!-- 3B: Structured Signal Mining -->
    <rect x="1204" y="324" width="326" height="146" rx="5" fill="#FFFFFF" stroke="#D5DCE2" stroke-width="1"/>
    <text x="1216" y="343" class="sans mod-title">3b. Structured Market Signal Miner</text>
    <text x="1216" y="360" class="sans tiny">Extracts provenance-tagged buyer evidence</text>

    <rect x="1216" y="372" width="302" height="26" rx="4" fill="#ECF6F3" stroke="#99C7BD"/>
    <text x="1226" y="389" class="sans" font-size="10.2" font-weight="700" fill="#1C544A">1. Directed Churn Edges  <tspan class="mono" font-weight="400" fill="#262E38">(Brand a → Brand b)</tspan></text>

    <rect x="1216" y="404" width="302" height="26" rx="4" fill="#ECF6F3" stroke="#99C7BD"/>
    <text x="1226" y="421" class="sans" font-size="10.2" font-weight="700" fill="#1C544A">2. Paid WTP Anchors  <tspan class="mono" font-weight="400" fill="#262E38">(budget / seat pricing)</tspan></text>

    <rect x="1216" y="436" width="302" height="26" rx="4" fill="#EEF4F9" stroke="#9EB8D2"/>
    <text x="1226" y="453" class="sans" font-size="10.2" font-weight="700" fill="#24425E">3. Nested Peer Dissent  <tspan class="mono" font-weight="400" fill="#262E38">(conflict callouts)</tspan></text>

    <!-- Arrow down to Downstream LLM -->
    <line x1="1367" y1="470" x2="1367" y2="504" stroke="#475569" stroke-width="1.6" marker-end="url(#aInk)"/>

    <!-- 3C: Model-Agnostic Downstream RAG (Pure Conceptual — Zero Result Numbers) -->
    <rect x="1204" y="510" width="326" height="136" rx="5" fill="#F8FAFC" stroke="#64748B" stroke-width="1.2"/>
    <text x="1218" y="532" class="sans" font-size="11.8" font-weight="700" fill="#1E242B">Model-Agnostic Downstream RAG</text>
    <text x="1218" y="550" class="sans" font-size="10.0" fill="#525C68">Unmodified frozen generator (any LLM family)</text>
    <line x1="1218" y1="560" x2="1516" y2="560" stroke="#CBD5E1" stroke-width="0.9"/>
    <text x="1218" y="581" class="sans small">• Receives pruned reply tree <tspan class="math">T'</tspan><tspan font-size="7.4" dy="2.2">p</tspan><tspan dy="-2.2"> verbatim</tspan></text>
    <text x="1218" y="601" class="sans small">• Preserves link-bearing organic documentation</text>
    <text x="1218" y="621" class="sans small">• Zero prompt overhead or model fine-tuning</text>
  </g>

  <!-- ==================== BOTTOM ALGORITHMIC PROPERTY STRIP ==================== -->
  <rect x="14" y="674" width="1532" height="38" rx="5" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1"/>
  <text x="780" y="697" text-anchor="middle" class="sans" font-size="11.0" fill="#262E38">
    <tspan font-weight="700" fill="#1E242B">Complexity:</tspan> O(|E| log |V|) CPU Bipartite Peeling  ·
    <tspan font-weight="700" fill="#1C544A"> Compute:</tspan> Zero GPU / Zero LLM API  ·
    <tspan font-weight="700" fill="#1E242B"> Scope:</tspan> Cross-Platform Provenance (Reddit &amp; Hacker News)  ·
    <tspan font-weight="700" fill="#1E242B"> Output:</tspan> Inspectable Per-Invariant Flags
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


def main() -> int:
    fig_dir = pathlib.Path(__file__).resolve().parents[1] / "paper/figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    f1_svg = fig_dir / "fig1_teaser_backfire.svg"
    f1_svg.write_text(build_fig1_teaser_svg(), encoding="utf-8")
    _render_svg_to_png_and_pdf(f1_svg, fig_dir / "fig1_teaser_backfire.png", fig_dir / "fig1_teaser_backfire.pdf", 1500, 690)
    print(f"[academic-svg] rendered {f1_svg.name} -> .png & .pdf")

    f3_svg = fig_dir / "fig3_architecture.svg"
    f3_svg.write_text(build_fig3_architecture_svg(), encoding="utf-8")
    _render_svg_to_png_and_pdf(f3_svg, fig_dir / "fig3_architecture.png", fig_dir / "fig3_architecture.pdf", 1560, 726)
    print(f"[academic-svg] rendered {f3_svg.name} -> .png & .pdf")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
