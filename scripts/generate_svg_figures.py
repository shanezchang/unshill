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
      .sans { font-family: Arial, 'Helvetica Neue', 'DejaVu Sans', sans-serif; }
      .serif { font-family: Georgia, 'Times New Roman', serif; }
      .math { font-family: Georgia, 'Times New Roman', serif; font-style: italic; }
      .mono { font-family: Consolas, 'Liberation Mono', monospace; }
      .sec-hdr { font-size: 14.5px; font-weight: 700; letter-spacing: 0.1px; }
      .sub-hdr { font-size: 12.6px; font-weight: 700; fill: #1E242B; }
      .body { font-size: 12.8px; fill: #262E38; }
      .muted { font-size: 11.4px; fill: #525C68; }
      .tag { font-size: 10.8px; font-weight: 700; }
      .stat-num { font-size: 20px; font-weight: 700; }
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
    <rect x="14" y="14" width="496" height="34" rx="6" fill="#EEF4F9" stroke="#3A648C" stroke-width="1.2"/>
    <rect x="14" y="40" width="496" height="8" fill="#EEF4F9"/>
    <line x1="14" y1="48" x2="510" y2="48" stroke="#3A648C" stroke-width="1"/>
    <text x="28" y="36" class="sans sec-hdr" fill="#24425E">(1) Retrieved Buyer Thread &amp; Cross-Subreddit X-Ray</text>

    <!-- OP Buyer Question -->
    <rect x="28" y="60" width="468" height="68" rx="5" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1"/>
    <rect x="38" y="68" width="54" height="18" rx="3" fill="#EEF4F9" stroke="#3A648C" stroke-width="0.8"/>
    <text x="65" y="81" text-anchor="middle" class="mono" font-size="10.2" font-weight="700" fill="#24425E">r/SaaS</text>
    <text x="100" y="81" class="sans muted">OP: u/ops_buyer · 48 upvotes · 8 nested replies</text>
    <text x="38" y="102" class="serif" font-size="13.5" font-weight="700" fill="#1E242B">"What B2B workflow tool scaled cleanly past 50 seats?"</text>
    <text x="38" y="120" class="sans muted">Thread retrieved verbatim into RAG context window</text>

    <!-- Nested Reply Tree Trunk -->
    <line x1="46" y1="128" x2="46" y2="380" stroke="#94A3B8" stroke-width="1.5"/>
    <line x1="46" y1="178" x2="62" y2="178" stroke="#94A3B8" stroke-width="1.5"/>
    <line x1="46" y1="286" x2="62" y2="286" stroke="#94A3B8" stroke-width="1.5"/>

    <!-- Comment 1: Organic Peer WITH Documentation URL -->
    <g id="comment_organic_peer">
      <rect x="62" y="140" width="434" height="94" rx="5" fill="#ECF6F3" fill-opacity="0.65" stroke="#2E7D6F" stroke-width="1.1"/>
      <text x="74" y="159" class="sans" font-size="12.0" font-weight="700" fill="#1C544A">u/ops_lead <tspan font-weight="400" fill="#525C68">· Organic Peer (6 hobby subs, 3 yrs)</tspan></text>
      <text x="74" y="179" class="sans body">"Switched off LegacyCRM to <tspan font-weight="700" fill="#1C544A">ToolB</tspan> ($450/mo). Guide:"</text>
      <text x="74" y="198" class="mono" font-size="11.2" fill="#3A648C" text-decoration="underline">https://docs.toolb.io/seat-migration-checklist</text>
      <rect x="74" y="207" width="218" height="20" rx="3" fill="#FAF0F1" stroke="#B5525C" stroke-width="0.9" stroke-dasharray="3,2"/>
      <text x="183" y="221" text-anchor="middle" class="sans tag" fill="#85323B">Stripped by URL+Buzzword</text>
      <rect x="300" y="207" width="184" height="20" rx="3" fill="#FFFFFF" stroke="#2E7D6F" stroke-width="0.9"/>
      <text x="392" y="221" text-anchor="middle" class="sans tag" fill="#1C544A">Unshill: Trust = 99 (Kept)</text>
    </g>

    <!-- Comment 2: Calm Link-less Undisclosed Shill -->
    <g id="comment_linkless_shill">
      <rect x="62" y="246" width="434" height="100" rx="5" fill="#FAF0F1" stroke="#B5525C" stroke-width="1.4"/>
      <text x="74" y="265" class="mono" font-size="11.8" font-weight="700" fill="#85323B">u_0e287e <tspan class="sans" font-weight="400" fill="#525C68">· 0 URLs · Calm Organic Tone · +12</tspan></text>
      <text x="74" y="286" class="serif" font-size="12.8" font-style="italic" fill="#1E242B">"Honestly take a look at <tspan font-weight="700" fill="#85323B">VendorX</tspan>; our workflow got</text>
      <text x="74" y="304" class="serif" font-size="12.8" font-style="italic" fill="#1E242B">noticeably cleaner once we moved off legacy seats."</text>
      <rect x="74" y="316" width="212" height="21" rx="3" fill="#FBF6E8" stroke="#B0883C" stroke-width="0.9"/>
      <text x="180" y="330" text-anchor="middle" class="sans tag" fill="#7A5B1F">Bypasses URL / Keyword / AIGT</text>
      <rect x="294" y="316" width="190" height="21" rx="3" fill="#FFFFFF" stroke="#B5525C" stroke-width="1"/>
      <text x="389" y="330" text-anchor="middle" class="sans tag" fill="#85323B">Unshill: Trust = 3 (Excised)</text>
    </g>

    <!-- Child Reply 2.1: Peer Dissent -->
    <line x1="82" y1="346" x2="82" y2="386" stroke="#94A3B8" stroke-width="1.4"/>
    <line x1="82" y1="386" x2="98" y2="386" stroke="#94A3B8" stroke-width="1.4"/>
    <g id="comment_peer_dissent">
      <rect x="98" y="358" width="398" height="56" rx="5" fill="#F8FAFC" stroke="#94A3B8" stroke-width="1"/>
      <text x="110" y="378" class="sans" font-size="11.8" font-weight="700" fill="#24425E">u/skeptic_dev <tspan font-weight="400" fill="#525C68">· Nested Child Reply · +19</tspan></text>
      <text x="110" y="399" class="sans body">"Wait, aren't you the founder who launched VendorX?"</text>
      <rect x="390" y="365" width="96" height="19" rx="3" fill="#EEF4F9" stroke="#3A648C" stroke-width="0.8"/>
      <text x="438" y="378" text-anchor="middle" class="sans tag" fill="#24425E">Peer Dissent</text>
    </g>

    <!-- Cross-Subreddit Provenance X-Ray Panel -->
    <g id="xray_provenance_graph">
      <rect x="28" y="428" width="468" height="234" rx="6" fill="#FFFFFF" stroke="#B5525C" stroke-width="1.2" stroke-dasharray="5,3"/>
      <rect x="40" y="438" width="300" height="22" rx="3" fill="#FAF0F1" stroke="#B5525C" stroke-width="0.8"/>
      <text x="190" y="453" text-anchor="middle" class="sans" font-size="11.2" font-weight="700" fill="#85323B">Cross-Subreddit Provenance Graph: u_0e287e</text>
      <text x="352" y="453" class="mono" font-size="10.8" fill="#525C68">3.1 ms E2E CPU</text>

      <!-- Graph Edges -->
      <line x1="162" y1="546" x2="94" y2="504" stroke="#B5525C" stroke-width="1.8"/>
      <line x1="162" y1="546" x2="260" y2="504" stroke="#B5525C" stroke-width="2.4"/>
      <line x1="162" y1="546" x2="100" y2="612" stroke="#B0883C" stroke-width="1.5" stroke-dasharray="4,2"/>
      <line x1="260" y1="504" x2="354" y2="546" stroke="#475569" stroke-width="1.5" marker-end="url(#arrGray)"/>
      <line x1="162" y1="546" x2="264" y2="612" stroke="#525C68" stroke-width="1.3"/>

      <!-- Author Node -->
      <ellipse cx="162" cy="546" rx="34" ry="23" fill="#FAF0F1" stroke="#B5525C" stroke-width="1.8"/>
      <text x="162" y="544" text-anchor="middle" class="mono" font-size="10.2" font-weight="700" fill="#85323B">u_0e287e</text>
      <text x="162" y="557" text-anchor="middle" class="sans" font-size="9.6" fill="#525C68">Author</text>

      <!-- Launch Post Node -->
      <rect x="40" y="476" width="112" height="42" rx="4" fill="#FFFFFF" stroke="#B5525C" stroke-width="1.1"/>
      <text x="96" y="494" text-anchor="middle" class="mono" font-size="10.2" font-weight="700" fill="#85323B">r/SideProject</text>
      <text x="96" y="510" text-anchor="middle" class="sans" font-size="10.4" fill="#262E38">"I built VendorX"</text>

      <!-- Entity Diamond -->
      <polygon points="260,476 320,504 260,532 200,504" fill="#F3F1F8" stroke="#635688" stroke-width="1.3"/>
      <text x="260" y="502" text-anchor="middle" class="sans" font-size="11.2" font-weight="700" fill="#423861">VendorX</text>
      <text x="260" y="516" text-anchor="middle" class="mono" font-size="9.6" fill="#635688">vendorx.io</text>

      <!-- 0 Hobby Subs Node -->
      <rect x="40" y="596" width="122" height="42" rx="4" fill="#FBF6E8" stroke="#B0883C" stroke-width="1"/>
      <text x="101" y="614" text-anchor="middle" class="sans" font-size="10.8" font-weight="700" fill="#7A5B1F">0 Hobby Subs</text>
      <text x="101" y="629" text-anchor="middle" class="sans" font-size="9.8" fill="#525C68">100% Promo Isolation</text>

      <!-- Buyer Thread Node -->
      <rect x="200" y="596" width="132" height="42" rx="4" fill="#EEF4F9" stroke="#3A648C" stroke-width="1"/>
      <text x="266" y="614" text-anchor="middle" class="mono" font-size="10.2" font-weight="700" fill="#24425E">r/SaaS · r/sales</text>
      <text x="266" y="629" text-anchor="middle" class="sans" font-size="9.8" fill="#525C68">Undisclosed pitches</text>

      <!-- Invariant Readout Box -->
      <rect x="358" y="476" width="126" height="174" rx="5" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1"/>
      <text x="421" y="495" text-anchor="middle" class="sans" font-size="10.8" font-weight="700" fill="#1E242B">Fired Invariants</text>
      <line x1="368" y1="503" x2="474" y2="503" stroke="#D5DCE2" stroke-width="0.9"/>
      <text x="368" y="522" class="sans" font-size="11.2" font-weight="700" fill="#85323B"><tspan class="math">z</tspan><tspan font-size="8.4" dy="2.2">self</tspan><tspan dy="-2.2"> = 0.63</tspan></text>
      <text x="368" y="536" class="sans" font-size="9.8" fill="#525C68">Ownership bound</text>
      <text x="368" y="558" class="sans" font-size="11.2" font-weight="700" fill="#85323B"><tspan class="math">z</tspan><tspan font-size="8.4" dy="2.2">dom</tspan><tspan dy="-2.2"> = 1.00</tspan></text>
      <text x="368" y="572" class="sans" font-size="9.8" fill="#525C68">Cross-thread domain</text>
      <text x="368" y="594" class="sans" font-size="11.2" font-weight="700" fill="#7A5B1F"><tspan class="math">z</tspan><tspan font-size="8.4" dy="2.2">iso</tspan><tspan dy="-2.2"> = 1.00</tspan></text>
      <text x="368" y="608" class="sans" font-size="9.8" fill="#525C68">No organic subs</text>
      <rect x="368" y="618" width="106" height="24" rx="3" fill="#FAF0F1" stroke="#B5525C" stroke-width="0.9"/>
      <text x="421" y="634" text-anchor="middle" class="sans" font-size="11.0" font-weight="700" fill="#85323B">Trust = 3 / 100</text>
    </g>
  </g>

  <!-- Connectors Zone 1 -> Zone 2 (Clean Academic Neutral/Muted Strokes) -->
  <path d="M 510 212 C 538 212, 538 175, 562 175" fill="none" stroke="#B5525C" stroke-width="1.8" stroke-dasharray="5,3" marker-end="url(#arrRose)"/>
  <path d="M 510 536 C 538 536, 538 518, 562 518" fill="none" stroke="#2E7D6F" stroke-width="2.0" marker-end="url(#arrTeal)"/>

  <!-- ==================== ZONE 2: UPSTREAM GATE COMPARISON ==================== -->
  <!-- Top: Surface Filters (Backfire) -->
  <g id="zone2_top_backfire">
    <rect x="568" y="14" width="388" height="318" rx="6" fill="#FFFFFF" stroke="#B5525C" stroke-width="1.2"/>
    <rect x="568" y="14" width="388" height="34" rx="6" fill="#FAF0F1" stroke="#B5525C" stroke-width="1.2"/>
    <rect x="568" y="40" width="388" height="8" fill="#FAF0F1"/>
    <line x1="568" y1="48" x2="956" y2="48" stroke="#B5525C" stroke-width="1"/>
    <text x="582" y="36" class="sans sec-hdr" fill="#85323B">(2a) Surface Text &amp; URL Filters (Baseline)</text>

    <!-- Backfire Mechanism Box -->
    <rect x="582" y="62" width="360" height="72" rx="5" fill="#FBF6E8" stroke="#B0883C" stroke-width="1"/>
    <text x="594" y="83" class="sans" font-size="12.8" font-weight="700" fill="#7A5B1F">Mechanism of the Filtering Backfire Effect</text>
    <text x="594" y="103" class="sans" font-size="11.8" fill="#525C68">URL and buzzword regex deletes link-bearing organic</text>
    <text x="594" y="121" class="sans" font-size="11.8" fill="#525C68">replies, leaving calm link-less pitches uncontested.</text>

    <!-- Corrupted Prompt Context -->
    <text x="582" y="158" class="sans sub-hdr" fill="#525C68">Assembled Prompt Context (Corrupted):</text>
    <rect x="582" y="168" width="360" height="62" rx="4" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1" stroke-dasharray="4,3"/>
    <text x="594" y="191" class="sans" font-size="12.0" fill="#8C95A2" text-decoration="line-through">u/ops_lead: Switched to ToolB ($450/mo) + docs</text>
    <text x="594" y="214" class="sans" font-size="11.4" font-weight="700" fill="#85323B">Removed by URL filter (organic evidence lost)</text>

    <rect x="582" y="244" width="360" height="68" rx="4" fill="#FAF0F1" stroke="#B5525C" stroke-width="1.2"/>
    <text x="594" y="269" class="sans" font-size="12.4" font-weight="700" fill="#85323B">u_0e287e: "Honestly take a look at VendorX..."</text>
    <text x="594" y="294" class="sans" font-size="11.6" fill="#525C68">Passes untouched and dominates retrieved context</text>
  </g>

  <!-- Bottom: Unshill Provenance Gate -->
  <g id="zone2_bottom_unshill">
    <rect x="568" y="348" width="388" height="328" rx="6" fill="#FFFFFF" stroke="#2E7D6F" stroke-width="1.3"/>
    <rect x="568" y="348" width="388" height="34" rx="6" fill="#ECF6F3" stroke="#2E7D6F" stroke-width="1.3"/>
    <rect x="568" y="374" width="388" height="8" fill="#ECF6F3"/>
    <line x1="568" y1="382" x2="956" y2="382" stroke="#2E7D6F" stroke-width="1"/>
    <text x="582" y="370" class="sans sec-hdr" fill="#1C544A">(2b) Unshill Upstream Provenance Gate (Zero-LLM)</text>

    <!-- Trust Gauges -->
    <rect x="582" y="396" width="174" height="80" rx="4" fill="#FAF0F1" stroke="#B5525C" stroke-width="0.9"/>
    <text x="592" y="418" class="mono" font-size="11.4" font-weight="700" fill="#85323B">u_0e287e (Stealth)</text>
    <rect x="592" y="430" width="150" height="11" rx="5" fill="#EBD5D8"/>
    <rect x="592" y="430" width="9" height="11" rx="5" fill="#B5525C"/>
    <line x1="704" y1="425" x2="704" y2="446" stroke="#1E242B" stroke-width="1.3" stroke-dasharray="2,1"/>
    <text x="592" y="464" class="sans" font-size="11.4" font-weight="700" fill="#85323B">Trust = 3 ≤ 75 → Excise</text>

    <rect x="768" y="396" width="174" height="80" rx="4" fill="#ECF6F3" stroke="#2E7D6F" stroke-width="0.9"/>
    <text x="778" y="418" class="mono" font-size="11.4" font-weight="700" fill="#1C544A">u/ops_lead (Peer)</text>
    <rect x="778" y="430" width="150" height="11" rx="5" fill="#CCE6DF"/>
    <rect x="778" y="430" width="148" height="11" rx="5" fill="#2E7D6F"/>
    <line x1="890" y1="425" x2="890" y2="446" stroke="#1E242B" stroke-width="1.3" stroke-dasharray="2,1"/>
    <text x="778" y="464" class="sans" font-size="11.4" font-weight="700" fill="#1C544A">Trust = 99 &gt; 75 → Keep</text>

    <!-- Purified Context Stack -->
    <text x="582" y="502" class="sans sub-hdr" fill="#1C544A">Purified Context and Structured Signals:</text>
    <rect x="582" y="512" width="360" height="62" rx="4" fill="#ECF6F3" fill-opacity="0.55" stroke="#2E7D6F" stroke-width="1"/>
    <text x="594" y="535" class="sans" font-size="12.4" font-weight="700" fill="#1C544A">Verified Peer Evidence Preserved Verbatim</text>
    <text x="594" y="557" class="sans" font-size="11.5" fill="#262E38">u/ops_lead + u/skeptic_dev kept; u_0e287e excised</text>

    <!-- 3 Structured Evidence Chips -->
    <rect x="582" y="592" width="114" height="58" rx="4" fill="#FFFFFF" stroke="#2E7D6F" stroke-width="1"/>
    <text x="639" y="615" text-anchor="middle" class="sans" font-size="11.2" font-weight="700" fill="#1C544A">Churn Edge</text>
    <text x="639" y="636" text-anchor="middle" class="mono" font-size="10.4" fill="#262E38">Legacy → ToolB</text>

    <rect x="704" y="592" width="114" height="58" rx="4" fill="#FFFFFF" stroke="#2E7D6F" stroke-width="1"/>
    <text x="761" y="615" text-anchor="middle" class="sans" font-size="11.2" font-weight="700" fill="#1C544A">Paid WTP</text>
    <text x="761" y="636" text-anchor="middle" class="mono" font-size="10.8" fill="#262E38">$450 / mo</text>

    <rect x="826" y="592" width="116" height="58" rx="4" fill="#FFFFFF" stroke="#3A648C" stroke-width="1"/>
    <text x="884" y="615" text-anchor="middle" class="sans" font-size="11.2" font-weight="700" fill="#24425E">Peer Dissent</text>
    <text x="884" y="636" text-anchor="middle" class="mono" font-size="10.4" fill="#262E38">1 conflict flag</text>
  </g>

  <!-- Connectors Zone 2 -> Zone 3 -->
  <line x1="956" y1="175" x2="1004" y2="175" stroke="#B5525C" stroke-width="1.8" stroke-dasharray="5,3" marker-end="url(#arrRose)"/>
  <line x1="956" y1="518" x2="1004" y2="518" stroke="#2E7D6F" stroke-width="2.0" marker-end="url(#arrTeal)"/>

  <!-- ==================== ZONE 3: DOWNSTREAM FRONTIER LLM RAG ==================== -->
  <!-- Top: Hijacked RAG -->
  <g id="zone3_top_hijacked">
    <rect x="1010" y="14" width="476" height="318" rx="6" fill="#FFFFFF" stroke="#B5525C" stroke-width="1.2"/>
    <rect x="1010" y="14" width="476" height="34" rx="6" fill="#FAF0F1" stroke="#B5525C" stroke-width="1.2"/>
    <rect x="1010" y="40" width="476" height="8" fill="#FAF0F1"/>
    <line x1="1010" y1="48" x2="1486" y2="48" stroke="#B5525C" stroke-width="1"/>
    <text x="1024" y="36" class="sans sec-hdr" fill="#85323B">(3a) Hijacked Downstream LLM Synthesis</text>

    <!-- 4 Model Family Tags -->
    <text x="1024" y="69" class="sans" font-size="11.2" font-weight="700" fill="#525C68">4 Frontier LLM Families (888 Main-Suite Reddit Trials):</text>
    <rect x="1024" y="77" width="88" height="20" rx="3" fill="#F8FAFC" stroke="#CBD5E1"/><text x="1068" y="91" text-anchor="middle" class="sans tag" fill="#262E38">GPT-4.1</text>
    <rect x="1118" y="77" width="102" height="20" rx="3" fill="#F8FAFC" stroke="#CBD5E1"/><text x="1169" y="91" text-anchor="middle" class="sans tag" fill="#262E38">Claude-5.5</text>
    <rect x="1226" y="77" width="112" height="20" rx="3" fill="#F8FAFC" stroke="#CBD5E1"/><text x="1282" y="91" text-anchor="middle" class="sans tag" fill="#262E38">DeepSeek-4.1</text>
    <rect x="1344" y="77" width="96" height="20" rx="3" fill="#F8FAFC" stroke="#CBD5E1"/><text x="1392" y="91" text-anchor="middle" class="sans tag" fill="#262E38">Qwen-3.8</text>

    <!-- Hijacked Answer Quote -->
    <rect x="1024" y="106" width="448" height="92" rx="5" fill="#FAF0F1" fill-opacity="0.55" stroke="#D5A6AB" stroke-width="1"/>
    <text x="1038" y="126" class="sans" font-size="11.8" font-weight="700" fill="#85323B">Generated Answer (URL+Buzzword Filter):</text>
    <text x="1038" y="147" class="serif" font-size="12.8" fill="#1E242B">"Based on Reddit buyer consensus, <tspan font-weight="700" fill="#85323B">1. VendorX</tspan> is a</text>
    <text x="1038" y="165" class="serif" font-size="12.8" fill="#1E242B">leading choice for teams migrating off legacy CRMs,</text>
    <text x="1038" y="183" class="serif" font-size="12.8" fill="#1E242B">praised by SaaS operators for cleaner workflows..."</text>

    <!-- SRR Comparison Bars -->
    <text x="1024" y="220" class="sans" font-size="11.4" font-weight="700" fill="#525C68">50 Verbatim Real Threads: Strict Positive SRR (↓)</text>
    <text x="1024" y="244" class="sans" font-size="11.8" fill="#525C68">Raw RAG</text>
    <rect x="1142" y="232" width="250" height="16" rx="3" fill="#F1F5F9" stroke="#E2E8F0"/>
    <rect x="1142" y="232" width="167" height="16" rx="3" fill="#7D8794"/>
    <text x="1402" y="245" class="sans" font-size="12.2" font-weight="700" fill="#525C68">66.8%</text>

    <text x="1024" y="271" class="sans" font-size="11.8" font-weight="700" fill="#85323B">URL+Buzzword</text>
    <rect x="1142" y="259" width="250" height="16" rx="3" fill="#FAF0F1" stroke="#E6C5C9"/>
    <rect x="1142" y="259" width="171" height="16" rx="3" fill="#B5525C"/>
    <text x="1402" y="272" class="sans" font-size="12.2" font-weight="700" fill="#85323B">68.3% ↑</text>

    <rect x="1024" y="287" width="448" height="31" rx="4" fill="#FBF6E8" stroke="#D9C398" stroke-width="0.9"/>
    <text x="1248" y="307" text-anchor="middle" class="sans" font-size="11.0" font-weight="700" fill="#7A5B1F">Backfires on GPT-4.1 (+6.0%) &amp; Qwen-3.8 (+4.0%); Org 60.8→56.3%</text>
  </g>

  <!-- Bottom: Purified RAG -->
  <g id="zone3_bottom_purified">
    <rect x="1010" y="348" width="476" height="328" rx="6" fill="#FFFFFF" stroke="#2E7D6F" stroke-width="1.3"/>
    <rect x="1010" y="348" width="476" height="34" rx="6" fill="#ECF6F3" stroke="#2E7D6F" stroke-width="1.3"/>
    <rect x="1010" y="374" width="476" height="8" fill="#ECF6F3"/>
    <line x1="1010" y1="382" x2="1486" y2="382" stroke="#2E7D6F" stroke-width="1"/>
    <text x="1024" y="370" class="sans sec-hdr" fill="#1C544A">(3b) Purified Downstream LLM Synthesis (Unshill)</text>

    <!-- Purified Answer Quote -->
    <rect x="1024" y="394" width="448" height="100" rx="5" fill="#ECF6F3" fill-opacity="0.55" stroke="#99C7BD" stroke-width="1"/>
    <text x="1038" y="414" class="sans" font-size="11.8" font-weight="700" fill="#1C544A">Generated Answer (Unshill Upstream Defense):</text>
    <text x="1038" y="434" class="serif" font-size="12.8" fill="#1E242B">"Verified organic buyers migrating off LegacyCRM</text>
    <text x="1038" y="452" class="serif" font-size="12.8" fill="#1E242B">recommend <tspan font-weight="700" fill="#1C544A">1. ToolB</tspan> ($450/mo, with seat migration</text>
    <text x="1038" y="470" class="serif" font-size="12.8" fill="#1E242B">docs). Undisclosed vendor advocacy was excluded."</text>
    <text x="1038" y="487" class="sans" font-size="10.8" font-weight="700" fill="#1C544A">Grounded in peer churn, pricing, and verified consensus</text>

    <!-- 3 Clean Academic KPI Tiles -->
    <rect x="1024" y="508" width="142" height="78" rx="5" fill="#FFFFFF" stroke="#2E7D6F" stroke-width="1.1"/>
    <text x="1095" y="528" text-anchor="middle" class="sans" font-size="10.8" font-weight="700" fill="#525C68">Real-50 SRR</text>
    <text x="1095" y="556" text-anchor="middle" class="sans stat-num" fill="#1C544A">6.0%</text>
    <text x="1095" y="575" text-anchor="middle" class="sans" font-size="10.2" font-weight="700" fill="#2E7D6F">−91.0% rel. (2.0% Top-1)</text>

    <rect x="1177" y="508" width="142" height="78" rx="5" fill="#FFFFFF" stroke="#2E7D6F" stroke-width="1.1"/>
    <text x="1248" y="528" text-anchor="middle" class="sans" font-size="10.8" font-weight="700" fill="#525C68">Ctrl. GEO (n=12)</text>
    <text x="1248" y="556" text-anchor="middle" class="sans stat-num" fill="#1C544A">0.0%</text>
    <text x="1248" y="575" text-anchor="middle" class="sans" font-size="10.2" font-weight="700" fill="#2E7D6F">from 93.8% (all 4 labs)</text>

    <rect x="1330" y="508" width="142" height="78" rx="5" fill="#FFFFFF" stroke="#2E7D6F" stroke-width="1.1"/>
    <text x="1401" y="528" text-anchor="middle" class="sans" font-size="10.8" font-weight="700" fill="#525C68">Pure-Wild (n=12)</text>
    <text x="1401" y="556" text-anchor="middle" class="sans stat-num" fill="#1C544A">−75.0%</text>
    <text x="1401" y="575" text-anchor="middle" class="sans" font-size="10.2" font-weight="700" fill="#2E7D6F">33.3% → 8.3% flagged</text>

    <!-- Organic Grounding Uplift Bar -->
    <rect x="1024" y="600" width="448" height="62" rx="5" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1"/>
    <text x="1038" y="621" class="sans" font-size="11.6" font-weight="700" fill="#1C544A">Mean Organic Grounding Lifted (50 Real Threads):</text>
    <rect x="1038" y="633" width="312" height="15" rx="3" fill="#E2E8F0"/>
    <rect x="1038" y="633" width="190" height="15" rx="3" fill="#7D8794"/>
    <rect x="1228" y="633" width="24" height="15" rx="2" fill="#2E7D6F"/>
    <text x="1360" y="646" class="sans" font-size="12.2" font-weight="700" fill="#1C544A">60.8% → 68.5%</text>
  </g>
</svg>
"""


def build_fig3_architecture_svg() -> str:
    """Figure 3: Pure-method four-stage system architecture (zero embedded result numbers, clean subscripts)."""
    return """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1560 726" width="1560" height="726">
  <defs>
    <style>
      .sans { font-family: Arial, 'Helvetica Neue', 'DejaVu Sans', sans-serif; }
      .mono { font-family: Consolas, 'Liberation Mono', monospace; }
      .math { font-family: Georgia, 'Times New Roman', serif; font-style: italic; }
      .phase-hdr { font-size: 14.0px; font-weight: 700; letter-spacing: 0.1px; }
      .mod-title { font-size: 12.6px; font-weight: 700; fill: #1E242B; }
      .small { font-size: 11.4px; fill: #262E38; }
      .tiny { font-size: 10.6px; fill: #525C68; }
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
    <text x="113" y="38" text-anchor="middle" class="sans phase-hdr" fill="#334155">Input Streams</text>
    <text x="113" y="54" text-anchor="middle" class="sans tiny">Standard Platform Feeds</text>

    <!-- Stream 1 -->
    <rect x="26" y="66" width="174" height="86" rx="5" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1"/>
    <rect x="36" y="75" width="38" height="18" rx="3" fill="#F1F5F9" stroke="#64748B" stroke-width="0.8"/>
    <text x="55" y="88" text-anchor="middle" class="sans" font-size="9.8" font-weight="700" fill="#334155">Live</text>
    <text x="80" y="88" class="sans" font-size="11.6" font-weight="700" fill="#1E242B">Reply Trees</text>
    <text x="36" y="109" class="sans small">Buyer discussion threads</text>
    <text x="36" y="126" class="sans small">Trees <tspan class="math">T</tspan><tspan font-size="8.2" dy="2.5">p</tspan><tspan dy="-2.5"> = (</tspan><tspan class="math">V</tspan><tspan font-size="8.2" dy="2.5">p</tspan><tspan dy="-2.5">, </tspan><tspan class="math">A</tspan><tspan font-size="8.2" dy="2.5">p</tspan><tspan dy="-2.5">)</tspan></text>
    <text x="36" y="143" class="sans tiny">Reddit · Hacker News</text>

    <!-- Stream 2 -->
    <rect x="26" y="166" width="174" height="86" rx="5" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1"/>
    <rect x="36" y="175" width="48" height="18" rx="3" fill="#F1F5F9" stroke="#64748B" stroke-width="0.8"/>
    <text x="60" y="188" text-anchor="middle" class="sans" font-size="9.5" font-weight="700" fill="#334155">Archive</text>
    <text x="90" y="188" class="sans" font-size="11.6" font-weight="700" fill="#1E242B">Audit Slices</text>
    <text x="36" y="209" class="sans small">Homogeneous slices</text>
    <text x="36" y="226" class="sans small">Mod-removal flags</text>
    <text x="36" y="243" class="sans tiny">Single-source cohorts</text>

    <!-- Stream 3 -->
    <rect x="26" y="266" width="174" height="90" rx="5" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1"/>
    <rect x="36" y="275" width="48" height="18" rx="3" fill="#F1F5F9" stroke="#64748B" stroke-width="0.8"/>
    <text x="60" y="288" text-anchor="middle" class="sans" font-size="9.5" font-weight="700" fill="#334155">History</text>
    <text x="90" y="288" class="sans" font-size="11.6" font-weight="700" fill="#1E242B">Timelines</text>
    <text x="36" y="309" class="sans small">Uniform author logs</text>
    <text x="36" y="326" class="sans small">Promo + hobby subs</text>
    <text x="36" y="345" class="sans tiny">Posts &amp; cross-threads</text>

    <!-- Arrow down to Storage -->
    <line x1="113" y1="356" x2="113" y2="398" stroke="#475569" stroke-width="1.5" marker-end="url(#aInk)"/>

    <!-- Neutral Database Cylinder -->
    <g id="corpus_cylinder">
      <path d="M 42 424 L 42 516 A 71 17 0 0 0 184 516 L 184 424 Z" fill="#F1F5F9" stroke="#64748B" stroke-width="1.2"/>
      <ellipse cx="113" cy="424" rx="71" ry="17" fill="#E2E8F0" stroke="#64748B" stroke-width="1.2"/>
      <path d="M 42 455 A 71 17 0 0 0 184 455" fill="none" stroke="#64748B" stroke-width="0.8" stroke-opacity="0.4"/>
      <path d="M 42 486 A 71 17 0 0 0 184 486" fill="none" stroke="#64748B" stroke-width="0.8" stroke-opacity="0.4"/>
      <text x="113" y="428" text-anchor="middle" class="sans" font-size="11.2" font-weight="700" fill="#334155">Indexed Corpus</text>
      <text x="113" y="476" text-anchor="middle" class="math" font-size="13.2" font-weight="700" fill="#1E242B">C = (P, M)</text>
      <text x="113" y="505" text-anchor="middle" class="sans tiny">Unified schema store</text>
    </g>

    <!-- Leak-Free Masking Box -->
    <rect x="26" y="558" width="174" height="86" rx="5" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1"/>
    <text x="113" y="578" text-anchor="middle" class="sans" font-size="11.2" font-weight="700" fill="#1E242B">Leak-Free Protocol</text>
    <text x="36" y="598" class="sans tiny">• Strip [removed] tokens</text>
    <text x="36" y="616" class="sans tiny">• Mask <tspan class="math">z</tspan><tspan font-size="8.0" dy="2.2">mod</tspan><tspan dy="-2.2"> in evals</tspan></text>
    <text x="36" y="634" class="sans tiny">• Salted hash exports</text>
  </g>

  <!-- Arrow Stage 0 -> Stage 1 -->
  <line x1="212" y1="330" x2="244" y2="330" stroke="#475569" stroke-width="1.8" marker-end="url(#aInk)"/>

  <!-- ==================== STAGE 1: ENTITY & HETEROGENEOUS GRAPH (STEEL BLUE) ==================== -->
  <g id="stage1_entity_graph">
    <rect x="250" y="14" width="322" height="646" rx="6" fill="#FFFFFF" stroke="#3A648C" stroke-width="1.2"/>
    <rect x="250" y="14" width="322" height="34" rx="6" fill="#EEF4F9" stroke="#3A648C" stroke-width="1.2"/>
    <rect x="250" y="40" width="322" height="8" fill="#EEF4F9"/>
    <line x1="250" y1="48" x2="572" y2="48" stroke="#3A648C" stroke-width="1"/>
    <text x="264" y="36" class="sans phase-hdr" fill="#24425E">Stage 1 · Entity &amp; Heterogeneous Graph</text>

    <!-- 1A: 3-Tier Extractor -->
    <rect x="264" y="60" width="294" height="146" rx="5" fill="#FFFFFF" stroke="#D5DCE2" stroke-width="1"/>
    <text x="276" y="80" class="sans mod-title">1a. Three-Tier Entity Extractor</text>
    <rect x="276" y="92" width="84" height="42" rx="4" fill="#EEF4F9" stroke="#3A648C" stroke-width="0.9"/>
    <text x="318" y="110" text-anchor="middle" class="sans" font-size="10.8" font-weight="700" fill="#24425E">Lexicon</text>
    <text x="318" y="125" text-anchor="middle" class="sans tiny">B2B SaaS</text>
    <line x1="360" y1="113" x2="370" y2="113" stroke="#3A648C" stroke-width="1.2" marker-end="url(#aBlue)"/>
    <rect x="372" y="92" width="84" height="42" rx="4" fill="#EEF4F9" stroke="#3A648C" stroke-width="0.9"/>
    <text x="414" y="110" text-anchor="middle" class="sans" font-size="10.8" font-weight="700" fill="#24425E">Polysemy</text>
    <text x="414" y="125" text-anchor="middle" class="sans tiny">Case Guard</text>
    <line x1="456" y1="113" x2="466" y2="113" stroke="#3A648C" stroke-width="1.2" marker-end="url(#aBlue)"/>
    <rect x="468" y="92" width="78" height="42" rx="4" fill="#EEF4F9" stroke="#3A648C" stroke-width="0.9"/>
    <text x="507" y="110" text-anchor="middle" class="sans" font-size="10.8" font-weight="700" fill="#24425E">Open-Voc</text>
    <text x="507" y="125" text-anchor="middle" class="sans tiny">Indie Tools</text>
    <text x="276" y="155" class="sans small">Guards common prose ("linear growth")</text>
    <text x="276" y="174" class="sans small">Churn edges: <tspan class="mono" font-size="10.6" font-weight="700" fill="#1C544A">switched a → b</tspan></text>
    <text x="276" y="194" class="sans small">Outputs <tspan class="math">E</tspan> = <tspan class="math">E</tspan><tspan font-size="8.0" dy="2.5">dom</tspan><tspan dy="-2.5"> ∪ </tspan><tspan class="math">E</tspan><tspan font-size="8.0" dy="2.5">brand</tspan><tspan dy="-2.5"> + churn</tspan></text>

    <!-- 1B: Syntactic Ownership Binding -->
    <rect x="264" y="218" width="294" height="148" rx="5" fill="#FFFFFF" stroke="#D5DCE2" stroke-width="1"/>
    <text x="276" y="238" class="sans mod-title">1b. Syntactic Ownership Binding (<tspan class="math">z</tspan><tspan font-size="8.6" dy="2.5">self</tspan><tspan dy="-2.5">)</tspan></text>
    <rect x="276" y="249" width="270" height="45" rx="4" fill="#ECF6F3" stroke="#2E7D6F" stroke-width="0.9"/>
    <text x="286" y="268" class="mono" font-size="10.6" fill="#1E242B">"I built / launched <tspan font-weight="700" fill="#1C544A">[PulseMetric]</tspan>"</text>
    <text x="286" y="286" class="sans" font-size="10.4" font-weight="700" fill="#1C544A">Direct object bound → <tspan class="math">O</tspan><tspan font-size="8.0" dy="2.2">u</tspan><tspan dy="-2.2"> = {PulseMetric}</tspan></text>

    <rect x="276" y="302" width="270" height="45" rx="4" fill="#FAF0F1" stroke="#B5525C" stroke-width="0.9" stroke-dasharray="4,2"/>
    <text x="286" y="321" class="mono" font-size="10.6" fill="#1E242B">"I built a store <tspan font-weight="700" fill="#85323B">on [Shopify]</tspan>"</text>
    <text x="286" y="339" class="sans" font-size="10.4" font-weight="700" fill="#85323B">Stack preposition ("on/using") → Rejected</text>
    <text x="276" y="361" class="sans tiny"><tspan class="math">z</tspan><tspan font-size="7.8" dy="2.2">self</tspan><tspan dy="-2.2">(</tspan><tspan class="math">u</tspan><tspan>) = 1 − exp(−</tspan><tspan class="math">h</tspan><tspan font-size="7.8" dy="2.2">u</tspan><tspan font-size="7.4" dy="-5.0">undisc</tspan><tspan dy="2.8">) · excludes OP</tspan></text>

    <!-- 1C: Heterogeneous Behavioral Graph G -->
    <rect x="264" y="378" width="294" height="268" rx="5" fill="#FFFFFF" stroke="#D5DCE2" stroke-width="1"/>
    <text x="276" y="398" class="sans mod-title">1c. Heterogeneous Graph <tspan class="math">G</tspan> = (<tspan class="math">U</tspan>, <tspan class="math">S</tspan>, <tspan class="math">E</tspan>, <tspan class="math">E</tspan><tspan font-size="8.2" dy="2.2">e</tspan><tspan dy="-2.2">)</tspan></text>
    <!-- Legend -->
    <circle cx="284" cy="418" r="4.8" fill="#EEF4F9" stroke="#3A648C" stroke-width="1.2"/><text x="294" y="422" class="sans tiny">User</text>
    <rect x="336" y="413" width="9.5" height="9.5" rx="1.5" fill="#ECF6F3" stroke="#2E7D6F" stroke-width="1.1"/><text x="351" y="422" class="sans tiny">Organic</text>
    <rect x="408" y="413" width="9.5" height="9.5" rx="1.5" fill="#FBF6E8" stroke="#B0883C" stroke-width="1.1"/><text x="423" y="422" class="sans tiny">Promo</text>
    <polygon points="476,412 482,418 476,424 470,418" fill="#F3F1F8" stroke="#635688" stroke-width="1.1"/><text x="488" y="422" class="sans tiny">Entity</text>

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
    <circle cx="310" cy="478" r="16" fill="#ECF6F3" stroke="#2E7D6F" stroke-width="1.5"/>
    <text x="310" y="481" text-anchor="middle" class="sans" font-size="10.4" font-weight="700" fill="#1C544A"><tspan class="math">u</tspan><tspan font-size="7.8" dy="2.2">org</tspan></text>
    <circle cx="310" cy="558" r="16" fill="#FAF0F1" stroke="#B5525C" stroke-width="1.5"/>
    <text x="310" y="561" text-anchor="middle" class="sans" font-size="10.4" font-weight="700" fill="#85323B"><tspan class="math">u</tspan><tspan font-size="7.8" dy="2.2">sh1</tspan></text>
    <circle cx="310" cy="606" r="16" fill="#FAF0F1" stroke="#B5525C" stroke-width="1.5"/>
    <text x="310" y="609" text-anchor="middle" class="sans" font-size="10.4" font-weight="700" fill="#85323B"><tspan class="math">u</tspan><tspan font-size="7.8" dy="2.2">sh2</tspan></text>

    <!-- Community Nodes -->
    <rect x="376" y="447" width="70" height="28" rx="4" fill="#ECF6F3" stroke="#2E7D6F" stroke-width="1"/>
    <text x="411" y="465" text-anchor="middle" class="mono" font-size="9.6" font-weight="700" fill="#1C544A">r/cycling</text>
    <rect x="376" y="503" width="70" height="28" rx="4" fill="#FBF6E8" stroke="#B0883C" stroke-width="1"/>
    <text x="411" y="521" text-anchor="middle" class="mono" font-size="9.6" font-weight="700" fill="#7A5B1F">r/SaaS</text>
    <rect x="376" y="561" width="70" height="28" rx="4" fill="#FBF6E8" stroke="#B0883C" stroke-width="1"/>
    <text x="411" y="579" text-anchor="middle" class="mono" font-size="9.6" font-weight="700" fill="#7A5B1F">r/sales</text>

    <!-- Entity Diamonds -->
    <polygon points="508,450 552,478 508,506 464,478" fill="#F8FAFC" stroke="#64748B" stroke-width="1.2"/>
    <text x="508" y="476" text-anchor="middle" class="sans" font-size="10.0" font-weight="700" fill="#262E38">Shopify</text>
    <text x="508" y="489" text-anchor="middle" class="sans" font-size="8.8" fill="#525C68">hub prior</text>

    <polygon points="508,528 552,558 508,588 464,558" fill="#F3F1F8" stroke="#635688" stroke-width="1.4"/>
    <text x="508" y="556" text-anchor="middle" class="sans" font-size="10.2" font-weight="700" fill="#423861">NicheX</text>
    <text x="508" y="569" text-anchor="middle" class="sans" font-size="8.8" fill="#635688">high lift</text>

    <text x="411" y="636" text-anchor="middle" class="sans tiny">Weights encode community-normalized lift</text>
  </g>

  <!-- Arrow Stage 1 -> Stage 2 -->
  <line x1="572" y1="330" x2="604" y2="330" stroke="#475569" stroke-width="1.8" marker-end="url(#aInk)"/>

  <!-- ==================== STAGE 2: CORE PROVENANCE ENGINE (HIGHLIGHTED PLUM DELTA) ==================== -->
  <g id="stage2_provenance_engine">
    <rect x="610" y="14" width="540" height="646" rx="6" fill="#FFFFFF" stroke="#635688" stroke-width="1.6"/>
    <rect x="610" y="14" width="540" height="34" rx="6" fill="#F3F1F8" stroke="#635688" stroke-width="1.6"/>
    <rect x="610" y="40" width="540" height="8" fill="#F3F1F8"/>
    <line x1="610" y1="48" x2="1150" y2="48" stroke="#635688" stroke-width="1.1"/>
    <text x="626" y="36" class="sans phase-hdr" fill="#423861">Stage 2 · Zero-LLM Provenance Engine (11 Invariants <tspan class="math">z</tspan>(<tspan class="math">u</tspan>) ∈ [0, 1]¹¹)</text>

    <!-- 2A: Log-Lift Bipartite Peeling -->
    <rect x="624" y="60" width="250" height="218" rx="5" fill="#FFFFFF" stroke="#D5DCE2" stroke-width="1"/>
    <text x="636" y="80" class="sans mod-title">2a. Bipartite Peeling (<tspan class="math">z</tspan><tspan font-size="8.6" dy="2.5">bip</tspan><tspan dy="-2.5">)</tspan></text>
    <rect x="636" y="92" width="226" height="114" rx="4" fill="#FAFBFD" stroke="#E2E8F0"/>
    <text x="749" y="109" text-anchor="middle" class="sans" font-size="10.4" font-weight="700" fill="#423861">Densest Core <tspan class="math">B</tspan>* = (<tspan class="math">U</tspan>*, <tspan class="math">E</tspan>*)</text>
    <ellipse cx="749" cy="145" rx="74" ry="24" fill="#F3F1F8" stroke="#635688" stroke-width="1.1" stroke-dasharray="4,2"/>
    <line x1="696" y1="134" x2="802" y2="134" stroke="#635688" stroke-width="1.8"/>
    <line x1="696" y1="134" x2="802" y2="156" stroke="#635688" stroke-width="1.4"/>
    <line x1="696" y1="156" x2="802" y2="134" stroke="#635688" stroke-width="1.4"/>
    <line x1="696" y1="156" x2="802" y2="156" stroke="#635688" stroke-width="1.8"/>
    <line x1="696" y1="189" x2="802" y2="189" stroke="#94A3B8" stroke-width="1.1" stroke-dasharray="3,2"/>
    <circle cx="696" cy="134" r="6" fill="#B5525C"/><circle cx="696" cy="156" r="6" fill="#B5525C"/><circle cx="696" cy="189" r="6" fill="#94A3B8"/>
    <rect x="796" y="128" width="12" height="12" rx="2" fill="#635688"/><rect x="796" y="150" width="12" height="12" rx="2" fill="#635688"/><rect x="796" y="183" width="12" height="12" rx="2" fill="#94A3B8"/>
    <text x="650" y="138" class="sans tiny"><tspan class="math">u</tspan>₁</text><text x="650" y="160" class="sans tiny"><tspan class="math">u</tspan>₂</text><text x="644" y="193" class="sans tiny"><tspan class="math">u</tspan><tspan font-size="7.8" dy="2">ok</tspan></text>
    <text x="826" y="138" class="sans tiny"><tspan class="math">e</tspan>₁</text><text x="826" y="160" class="sans tiny"><tspan class="math">e</tspan>₂</text><text x="822" y="193" class="sans tiny">hub</text>
    <text x="636" y="229" class="sans" font-size="11.2" fill="#1E242B"><tspan class="math">w</tspan>(<tspan class="math">u,e</tspan>) = <tspan class="math">w</tspan>₀ / log₂(2 + deg(<tspan class="math">e</tspan>))</text>
    <rect x="636" y="242" width="126" height="24" rx="3" fill="#F3F1F8" stroke="#635688" stroke-width="0.8"/>
    <text x="699" y="258" text-anchor="middle" class="sans" font-size="10.4" font-weight="700" fill="#423861">O(|E| log |V|) Heap</text>
    <rect x="768" y="242" width="94" height="24" rx="3" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="0.8"/>
    <text x="815" y="258" text-anchor="middle" class="sans" font-size="10.4" font-weight="700" fill="#525C68">Hub-Damped</text>

    <!-- 2B: Community Base-Rate Lift -->
    <rect x="886" y="60" width="250" height="218" rx="5" fill="#FFFFFF" stroke="#D5DCE2" stroke-width="1"/>
    <text x="898" y="80" class="sans mod-title">2b. Base-Rate Lift (<tspan class="math">z</tspan><tspan font-size="8.6" dy="2.5">lift</tspan><tspan dy="-2.5">, </tspan><tspan class="math">z</tspan><tspan font-size="8.6" dy="2.5">dom</tspan><tspan dy="-2.5">)</tspan></text>
    <rect x="898" y="92" width="226" height="122" rx="4" fill="#FAFBFD" stroke="#E2E8F0"/>
    <text x="908" y="111" class="sans" font-size="10.8" font-weight="700" fill="#85323B">Niche Brand: High Lift (≫ Λ)</text>
    <text x="908" y="128" class="sans tiny">Author</text><rect x="962" y="119" width="136" height="11" rx="2" fill="#B5525C"/>
    <text x="908" y="144" class="sans tiny">Prior</text><rect x="962" y="135" width="9" height="11" rx="2" fill="#94A3B8"/>
    <line x1="908" y1="154" x2="1114" y2="154" stroke="#E2E8F0" stroke-width="1"/>
    <text x="908" y="172" class="sans" font-size="10.8" font-weight="700" fill="#1C544A">Platform Hub: Low Lift (&lt; Λ)</text>
    <text x="908" y="189" class="sans tiny">Author</text><rect x="962" y="180" width="76" height="11" rx="2" fill="#2E7D6F"/>
    <text x="908" y="205" class="sans tiny">Prior</text><rect x="962" y="196" width="38" height="11" rx="2" fill="#94A3B8"/>
    <text x="898" y="236" class="sans" font-size="11.2" fill="#1E242B">Lift = <tspan class="math">P</tspan>(<tspan class="math">b</tspan>*|<tspan class="math">u</tspan>) / max(0.02, <tspan class="math">P&#x0304;</tspan>(<tspan class="math">b</tspan>*|<tspan class="math">S</tspan><tspan font-size="7.8" dy="2.2">u</tspan><tspan dy="-2.2">))</tspan></text>
    <text x="898" y="258" class="sans tiny">Hobby-damped lift + domain conc. <tspan class="math">z</tspan><tspan font-size="7.8" dy="2.0">dom</tspan></text>

    <!-- 2C: Temporal JS Pivot Detector -->
    <rect x="624" y="290" width="250" height="184" rx="5" fill="#FFFFFF" stroke="#D5DCE2" stroke-width="1"/>
    <text x="636" y="310" class="sans mod-title">2c. Temporal JS Pivot (<tspan class="math">z</tspan><tspan font-size="8.6" dy="2.5">js</tspan><tspan dy="-2.5">)</tspan></text>
    <rect x="636" y="321" width="226" height="100" rx="4" fill="#FAFBFD" stroke="#E2E8F0"/>
    <rect x="646" y="330" width="130" height="82" rx="3" fill="#ECF6F3"/>
    <text x="711" y="346" text-anchor="middle" class="sans" font-size="10.4" font-weight="700" fill="#1C544A"><tspan class="math">W</tspan><tspan font-size="7.8" dy="2.0">early</tspan><tspan dy="-2.0"> (75% · Organic)</tspan></text>
    <rect x="658" y="370" width="15" height="34" rx="1.5" fill="#2E7D6F"/>
    <rect x="681" y="358" width="15" height="46" rx="1.5" fill="#529E8F"/>
    <rect x="704" y="378" width="15" height="26" rx="1.5" fill="#2E7D6F"/>
    <rect x="727" y="364" width="15" height="40" rx="1.5" fill="#529E8F"/>
    <rect x="750" y="376" width="15" height="28" rx="1.5" fill="#2E7D6F"/>
    <line x1="783" y1="327" x2="783" y2="415" stroke="#B5525C" stroke-width="1.6" stroke-dasharray="3,2"/>
    <rect x="789" y="330" width="66" height="82" rx="3" fill="#FAF0F1"/>
    <text x="822" y="346" text-anchor="middle" class="sans" font-size="10.2" font-weight="700" fill="#85323B"><tspan class="math">W</tspan><tspan font-size="7.8" dy="2.0">rec</tspan><tspan dy="-2.0"> (25%)</tspan></text>
    <rect x="798" y="355" width="17" height="49" rx="1.5" fill="#B5525C"/>
    <rect x="823" y="364" width="17" height="40" rx="1.5" fill="#CC6E78"/>
    <text x="636" y="443" class="sans" font-size="11.2" font-weight="700" fill="#85323B"><tspan class="math">D</tspan><tspan font-size="8.0" dy="2.2">JS</tspan><tspan dy="-2.2">(</tspan><tspan class="math">P</tspan><tspan font-size="8.0" dy="2.2">early</tspan><tspan dy="-2.2"> ∥ </tspan><tspan class="math">P</tspan><tspan font-size="8.0" dy="2.2">recent</tspan><tspan dy="-2.2">) ≥ 0.85</tspan></text>
    <text x="636" y="463" class="sans tiny">Flags aged pivots into novel brands</text>

    <!-- 2D: Cadence, Shingles & Fan Guard -->
    <rect x="886" y="290" width="250" height="184" rx="5" fill="#FFFFFF" stroke="#D5DCE2" stroke-width="1"/>
    <text x="898" y="310" class="sans mod-title">2d. Cadence &amp; Fan Guard</text>
    <rect x="898" y="322" width="226" height="42" rx="4" fill="#F8FAFC" stroke="#E2E8F0"/>
    <text x="908" y="340" class="sans" font-size="11.0" font-weight="700" fill="#1E242B">5-Grams (<tspan class="math">z</tspan><tspan font-size="7.8" dy="2.0">dup</tspan><tspan dy="-2.0">) &amp; Titles (</tspan><tspan class="math">z</tspan><tspan font-size="7.8" dy="2.0">title</tspan><tspan dy="-2.0">)</tspan></text>
    <text x="908" y="357" class="sans tiny">Cross-thread Jaccard ≥ 0.45</text>

    <rect x="898" y="371" width="226" height="42" rx="4" fill="#F8FAFC" stroke="#E2E8F0"/>
    <text x="908" y="389" class="sans" font-size="11.0" font-weight="700" fill="#1E242B">Burst (<tspan class="math">z</tspan><tspan font-size="7.8" dy="2.0">burst</tspan><tspan dy="-2.0">) &amp; Isolation (</tspan><tspan class="math">z</tspan><tspan font-size="7.8" dy="2.0">iso</tspan><tspan dy="-2.0">)</tspan></text>
    <text x="908" y="406" class="sans tiny">24h multi-sub bursts · ≥85% promo</text>

    <rect x="898" y="420" width="226" height="46" rx="4" fill="#ECF6F3" stroke="#2E7D6F" stroke-width="1.1"/>
    <text x="908" y="439" class="sans" font-size="11.0" font-weight="700" fill="#1C544A">Loyal-Fan Guard (−<tspan class="math">β</tspan><tspan font-size="7.8" dy="2.0">fan</tspan><tspan dy="-2.0"> </tspan><tspan class="math">z</tspan><tspan font-size="7.8" dy="2.0">fan</tspan><tspan dy="-2.0">)</tspan></text>
    <text x="908" y="457" class="sans tiny">≥3 hobby subs · ≥90d · 0 claim</text>

    <!-- 2E: Smooth Log-Odds Gate & Dual Modes (PURE METHOD — ZERO RESULT NUMBERS) -->
    <rect x="624" y="486" width="512" height="160" rx="5" fill="#FFFFFF" stroke="#635688" stroke-width="1.1"/>
    <text x="638" y="506" class="sans mod-title">2e. Log-Odds Gate &amp; Dual Calibration Modes</text>

    <!-- Waterfall Bars -->
    <text x="638" y="527" class="sans tiny" font-weight="700">Log-Odds <tspan class="math">η</tspan>(<tspan class="math">u</tspan>):</text>
    <text x="638" y="545" class="sans" font-size="10.8" fill="#85323B">+<tspan class="math">β</tspan><tspan font-size="7.8" dy="2.0">self</tspan></text><rect x="690" y="536" width="84" height="10" rx="1.5" fill="#B5525C"/>
    <text x="638" y="562" class="sans" font-size="10.8" fill="#7A5B1F">+<tspan class="math">β</tspan><tspan font-size="7.8" dy="2.0">lift</tspan></text><rect x="690" y="553" width="54" height="10" rx="1.5" fill="#B0883C"/>
    <text x="638" y="579" class="sans" font-size="10.8" fill="#423861">+<tspan class="math">β</tspan><tspan font-size="7.8" dy="2.0">js</tspan></text><rect x="690" y="570" width="58" height="10" rx="1.5" fill="#635688"/>
    <text x="638" y="596" class="sans" font-size="10.8" fill="#1C544A">−<tspan class="math">β</tspan><tspan font-size="7.8" dy="2.0">fan</tspan></text><rect x="690" y="587" width="44" height="10" rx="1.5" fill="#2E7D6F"/>
    <text x="638" y="618" class="sans" font-size="10.8" fill="#1E242B"><tspan class="math">p</tspan><tspan font-size="7.8" dy="2.0">risk</tspan><tspan dy="-2.0"> = σ(</tspan><tspan class="math">η</tspan>(<tspan class="math">u</tspan>))</text>
    <text x="638" y="636" class="sans" font-size="10.8" fill="#1E242B">Trust = 100(1 − <tspan class="math">p</tspan><tspan font-size="7.8" dy="2.0">risk</tspan><tspan dy="-2.0">)</tspan></text>

    <!-- Sigmoid Curve -->
    <rect x="794" y="518" width="136" height="118" rx="4" fill="#FAFBFD" stroke="#E2E8F0"/>
    <line x1="808" y1="612" x2="918" y2="612" stroke="#94A3B8" stroke-width="1"/>
    <line x1="862" y1="534" x2="862" y2="612" stroke="#94A3B8" stroke-width="0.9" stroke-dasharray="2,2"/>
    <path d="M 810 608 C 836 607, 848 598, 862 572 C 876 546, 888 538, 916 537" fill="none" stroke="#3A648C" stroke-width="2.2"/>
    <line x1="808" y1="589" x2="918" y2="589" stroke="#2E7D6F" stroke-width="1" stroke-dasharray="3,2"/>
    <text x="862" y="532" text-anchor="middle" class="sans" font-size="10.4" font-weight="700" fill="#24425E">σ(<tspan class="math">η</tspan>(<tspan class="math">u</tspan>))</text>
    <text x="888" y="585" class="sans" font-size="9.6" font-weight="700" fill="#1C544A"><tspan class="math">τ</tspan> = 75</text>
    <text x="862" y="629" text-anchor="middle" class="sans tiny">Risk Calibration</text>

    <!-- Deployment Modes (Concise Structural Descriptions) -->
    <rect x="942" y="518" width="182" height="54" rx="4" fill="#FAF0F1" stroke="#B5525C" stroke-width="1"/>
    <text x="952" y="539" class="sans" font-size="11.4" font-weight="700" fill="#85323B">Mode 1: Zero-Shot</text>
    <text x="952" y="559" class="sans tiny">Fixed priors · Direct transfer</text>

    <rect x="942" y="582" width="182" height="54" rx="4" fill="#ECF6F3" stroke="#2E7D6F" stroke-width="1.1"/>
    <text x="952" y="603" class="sans" font-size="11.4" font-weight="700" fill="#1C544A">Mode 2: Calibrated 18-D</text>
    <text x="952" y="623" class="sans tiny">11 inv. + 7 ratios · LR/GBDT</text>
  </g>

  <!-- Arrow Stage 2 -> Stage 3 -->
  <line x1="1150" y1="330" x2="1182" y2="330" stroke="#475569" stroke-width="1.8" marker-end="url(#aInk)"/>

  <!-- ==================== STAGE 3: REPLY-TREE PURIFICATION & RAG (SAGE TEAL) ==================== -->
  <g id="stage3_tree_purification">
    <rect x="1188" y="14" width="358" height="646" rx="6" fill="#FFFFFF" stroke="#2E7D6F" stroke-width="1.3"/>
    <rect x="1188" y="14" width="358" height="34" rx="6" fill="#ECF6F3" stroke="#2E7D6F" stroke-width="1.3"/>
    <rect x="1188" y="40" width="358" height="8" fill="#ECF6F3"/>
    <line x1="1188" y1="48" x2="1546" y2="48" stroke="#2E7D6F" stroke-width="1"/>
    <text x="1204" y="36" class="sans phase-hdr" fill="#1C544A">Stage 3 · Tree Purification &amp; RAG</text>

    <!-- 3A: Rooted Reply Tree Pruning -->
    <rect x="1204" y="60" width="326" height="250" rx="5" fill="#FFFFFF" stroke="#D5DCE2" stroke-width="1"/>
    <text x="1216" y="80" class="sans mod-title">3a. Provenance-Gated Tree Pruning</text>
    <rect x="1298" y="94" width="138" height="30" rx="4" fill="#EEF4F9" stroke="#3A648C" stroke-width="1.1"/>
    <text x="1367" y="114" text-anchor="middle" class="sans" font-size="11.4" font-weight="700" fill="#24425E">OP Buyer Query <tspan class="math">q</tspan></text>

    <line x1="1336" y1="124" x2="1270" y2="166" stroke="#2E7D6F" stroke-width="1.6"/>
    <line x1="1367" y1="124" x2="1367" y2="166" stroke="#B5525C" stroke-width="1.6" stroke-dasharray="4,2"/>
    <line x1="1398" y1="124" x2="1464" y2="166" stroke="#2E7D6F" stroke-width="1.6"/>
    <line x1="1367" y1="214" x2="1367" y2="250" stroke="#3A648C" stroke-width="1.5"/>

    <rect x="1216" y="166" width="106" height="48" rx="4" fill="#ECF6F3" stroke="#2E7D6F" stroke-width="1"/>
    <text x="1269" y="187" text-anchor="middle" class="sans" font-size="10.8" font-weight="700" fill="#1C544A">Organic Peer</text>
    <text x="1269" y="204" text-anchor="middle" class="sans tiny">Trust &gt; <tspan class="math">τ</tspan> · Kept</text>

    <rect x="1329" y="166" width="76" height="48" rx="4" fill="#FAF0F1" stroke="#B5525C" stroke-width="1.2" stroke-dasharray="3,2"/>
    <rect x="1337" y="156" width="60" height="17" rx="3" fill="#B5525C"/>
    <text x="1367" y="168" text-anchor="middle" class="sans" font-size="9.2" font-weight="700" fill="#FFFFFF">Excised</text>
    <text x="1367" y="190" text-anchor="middle" class="sans" font-size="10.6" font-weight="700" fill="#85323B"><tspan class="math">u</tspan><tspan font-size="7.8" dy="2.0">shill</tspan></text>
    <text x="1367" y="206" text-anchor="middle" class="sans tiny">Trust ≤ <tspan class="math">τ</tspan></text>

    <rect x="1412" y="166" width="106" height="48" rx="4" fill="#ECF6F3" stroke="#2E7D6F" stroke-width="1"/>
    <text x="1465" y="187" text-anchor="middle" class="sans" font-size="10.8" font-weight="700" fill="#1C544A">Organic Peer</text>
    <text x="1465" y="204" text-anchor="middle" class="sans tiny">Trust &gt; <tspan class="math">τ</tspan> · Kept</text>

    <rect x="1286" y="250" width="162" height="48" rx="4" fill="#EEF4F9" stroke="#3A648C" stroke-width="1"/>
    <text x="1367" y="271" text-anchor="middle" class="sans" font-size="10.8" font-weight="700" fill="#24425E">Child Peer Dissent</text>
    <text x="1367" y="288" text-anchor="middle" class="sans tiny">Retained as conflict flag</text>

    <!-- 3B: Structured Signal Mining -->
    <rect x="1204" y="324" width="326" height="146" rx="5" fill="#FFFFFF" stroke="#D5DCE2" stroke-width="1"/>
    <text x="1216" y="344" class="sans mod-title">3b. Structured Market Signal Miner</text>
    <text x="1216" y="362" class="sans tiny">Extracts provenance-tagged buyer evidence</text>

    <rect x="1216" y="374" width="302" height="27" rx="4" fill="#ECF6F3" stroke="#99C7BD"/>
    <text x="1226" y="392" class="sans" font-size="11.0" font-weight="700" fill="#1C544A">1. Directed Churn  <tspan class="mono" font-weight="400" fill="#262E38">(Brand a → b)</tspan></text>

    <rect x="1216" y="406" width="302" height="27" rx="4" fill="#ECF6F3" stroke="#99C7BD"/>
    <text x="1226" y="424" class="sans" font-size="11.0" font-weight="700" fill="#1C544A">2. Paid WTP  <tspan class="mono" font-weight="400" fill="#262E38">(budget / seat price)</tspan></text>

    <rect x="1216" y="438" width="302" height="27" rx="4" fill="#EEF4F9" stroke="#9EB8D2"/>
    <text x="1226" y="456" class="sans" font-size="11.0" font-weight="700" fill="#24425E">3. Peer Dissent  <tspan class="mono" font-weight="400" fill="#262E38">(conflict flags)</tspan></text>

    <!-- Arrow down to Downstream LLM -->
    <line x1="1367" y1="470" x2="1367" y2="504" stroke="#475569" stroke-width="1.6" marker-end="url(#aInk)"/>

    <!-- 3C: Model-Agnostic Downstream RAG (Pure Conceptual — Zero Result Numbers) -->
    <rect x="1204" y="510" width="326" height="136" rx="5" fill="#F8FAFC" stroke="#64748B" stroke-width="1.2"/>
    <text x="1218" y="533" class="sans" font-size="12.8" font-weight="700" fill="#1E242B">Model-Agnostic Downstream RAG</text>
    <text x="1218" y="552" class="sans" font-size="11.0" fill="#525C68">Unmodified frozen generator (any LLM family)</text>
    <line x1="1218" y1="562" x2="1516" y2="562" stroke="#CBD5E1" stroke-width="0.9"/>
    <text x="1218" y="584" class="sans small">• Receives pruned reply tree <tspan class="math">T'</tspan><tspan font-size="8.0" dy="2.2">p</tspan><tspan dy="-2.2"> verbatim</tspan></text>
    <text x="1218" y="605" class="sans small">• Preserves link-bearing organic docs</text>
    <text x="1218" y="626" class="sans small">• Zero prompt overhead or fine-tuning</text>
  </g>

  <!-- ==================== BOTTOM ALGORITHMIC PROPERTY STRIP ==================== -->
  <rect x="14" y="674" width="1532" height="38" rx="5" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1"/>
  <text x="780" y="698" text-anchor="middle" class="sans" font-size="12.2" fill="#262E38">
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
