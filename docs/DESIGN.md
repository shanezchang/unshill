# Unshill Workbench Design Specification

## Visual Archetype
**Swiss Precision Sheet + High-Density Craft Workbench.**
Designed as an editorial research instrument for inspecting astroturfing risk, link-less brand surfaces, competitor churn flows, and provenance diagnostics without marketing fluff.

## Color Tokens

### Light Theme (Default)
| Token | Value | Role |
|---|---|---|
| `--bg-canvas` | `#F5F4F0` | Warm paper canvas |
| `--bg-surface` | `#FFFFFF` | Primary data sheet & cards |
| `--bg-subtle` | `#ECEAE4` | Inset controls, table headers, code wells |
| `--border` | `#DEDBD2` | 1px structural hairlines |
| `--border-strong` | `#C7C3B6` | Hover & focus separators |
| `--ink-primary` | `#14161A` | Primary typography & figures (>15:1 on white) |
| `--ink-secondary` | `#505664` | Secondary labels & prose (>6.8:1 on white) |
| `--ink-tertiary` | `#69707F` | Metadata & subtle captions (>4.8:1 on white) |
| `--accent` | `#C93B25` | Surgical vermilion — stealth risk, flagged entities, active indicators |
| `--accent-soft` | `rgba(201, 59, 37, 0.09)` | Flagged badges & risk bars |
| `--verified` | `#0F766E` | Verified organic signals & high-trust badges |
| `--verified-soft` | `rgba(15, 118, 110, 0.10)` | Verified signal fills |
| `--caution` | `#B45309` | Mixed-trust & caution markers |
| `--caution-soft` | `rgba(180, 83, 9, 0.10)` | Caution pills |

### Dark Theme (`[data-theme="dark"]`)
| Token | Value | Role |
|---|---|---|
| `--bg-canvas` | `#0F1115` | Deep matte slate canvas |
| `--bg-surface` | `#15181F` | Primary sheet & cards |
| `--bg-subtle` | `#1C2029` | Table headers & inputs |
| `--border` | `#262B36` | 1px dark hairlines |
| `--border-strong` | `#373E4E` | Interactive hover hairlines |
| `--ink-primary` | `#F1F2F6` | Primary text & figures |
| `--ink-secondary` | `#9CA3B2` | Secondary copy |
| `--ink-tertiary` | `#7E8698` | Metadata |
| `--accent` | `#E14B32` | Vermilion risk & primary accent |
| `--accent-soft` | `rgba(225, 75, 50, 0.15)` | Flagged highlights |
| `--verified` | `#2DD4BF` | Verified organic signal teal |
| `--verified-soft` | `rgba(45, 212, 191, 0.14)` | Verified fills |
| `--caution` | `#F59E0B` | Caution indicators |
| `--caution-soft` | `rgba(245, 158, 11, 0.15)` | Caution pills |

## Typography & Numeric Precision
- **Sans**: Self-hosted `Geist` (`src/unshill/web/fonts/geist-latin.woff2`), weights 400–700. Zero external font CDN requests.
- **Mono**: Self-hosted `Geist Mono` (`src/unshill/web/fonts/geist-mono-latin.woff2`), weights 400–600, used for all metrics, hashes, scores, percentages, subreddit identifiers, and code snippets.
- **Tabular Figures**: `font-variant-numeric: tabular-nums` mandatory on every metric card, table column, bar annotation, and diagnostic score.

## Layout & Spacing Rules
- Centered container `max-width: 1280px`, `24px` horizontal padding (`16px` on `<768px` mobile).
- Sticky `56px` utility bar with Unshill geometric sieve mark, storage backend indicator, and Light/Dark toggle.
- Hash-synced horizontal tab navigation (`#overview`, `#subreddits`, `#brands`, `#provenance`, `#diagnose`).
- 4px / 8px base rhythm; crisp `1px solid var(--border)` borders; `8px` card radius, `6px` button/input radius.
- Responsive breakdown: 4-col KPI strip -> 2-col on tablet -> 1-col on `390px` mobile; horizontal scroll wrappers for wide data tables.

## Interaction & Motion Physics
- Tab switches and filter updates are zero-latency (instant DOM state update, no synthetic delays).
- Hover and active micro-interactions use `150ms cubic-bezier(0.23, 1, 0.32, 1)` (`ease-out`), buttons apply `transform: scale(0.98)` on `:active`.
- Full keyboard accessibility (`:focus-visible` vermilion ring, native `<button>` and `<input>` semantics, `aria-selected` tabs).
- Respects `@media (prefers-reduced-motion: reduce)` by disabling transforms and transitions.

## What This System Refuses
- No neon cyber-purple gradients, glowing orbs, or glassmorphic blur cards.
- No fake live telemetry, animated counters, or decorative progress rings.
- No un-anonymized ordinary usernames in public snapshots.
- No external CDN fonts or tracking scripts.
