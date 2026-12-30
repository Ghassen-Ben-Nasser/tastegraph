# Phase 3 exploratory QA: notes

**Date:** 2026-12-30 · **Build:** ff63ba3, clean clone, `make up && make seed` (full catalog, 4,664 items), compose project `tg-p3exp`
**Browsers:** Claude in Chrome at 1440×900 (desktop). Playwright Chromium with the iPhone 13 profile (390×844, DPR 3) for the phone pass; Chrome would not resize below 500 px.
**Sessions:** desktop `bc3024a2…` (10 swipes, 12 pairs, 1 grid, recommendations, why, profile edits, Lab switch hybrid → B, Evaluation). Mobile: a fresh session with the same journey, plus API-down, unknown-session and 404 states.

## Measured (PerformanceObserver in the page)
| Check | Result |
|---|---|
| Long tasks, whole desktop journey (landing → recommendations → profile edits) | 1 task of 76 ms, on landing; none after that |
| Long tasks, Evaluation page load | 1 task of 61 ms |
| Layout shift (no recent input), journey pages | 0 on desktop and mobile; landing on a repeat visit 0.0138 |
| Layout shift, `/evaluation` | **0.0909** (footer `bg-shelf` pushed down when the report renders) |
| Evaluation load (local) | TTFB 26 ms, DCL 100 ms, LCP 240 ms, 41 KB transferred |
| Horizontal overflow at 390 px | none at page level. Profile look cards are an intended carousel; Lab latency table is wider than its card |
| Console errors | none on desktop. Mobile: only the expected failed requests during the API-down test and the 404 test |
| Rapid key input on Browse | 12 keys pressed in bursts, 10 reactions recorded (2 dropped while the exit animation ran) |
| Image sharpness | OK. srcset serves 512/1024 px; `naturalWidth` is density-corrected, and the files on disk are 1024×1024 |
| `make seed` on a clean clone | 463.3 s. The `hires` stage re-encoded every image (307.9 s) even though the cached originals were present, and the 1-min load average reached 58 |

## Findings
See the structured list returned to the orchestrator. Each finding is filed as `[severity] [owner] problem — repro — fix`. The headline findings:
1. Off-brief catalog items show up in every stage and on the landing page: wall clock, jewellery box, shower caddy, bath rug, blank canvas, branded photo frame, plastic drawer cart.
2. Visible duplicates in recommendations: the same title twice ("Andrews Contemporary Top-Grain Leather Chair"), and colour variants side by side (Decatur ×2/×3, Kaden ×2).
3. The Profile's "Recommendations, updated live" and `/recommendations` show different lists for the same session.
4. After a Lab strategy switch, the Profile keeps its stale facet and recommendations until a full reload. After the reload, the facet has a new name, and the ×2 boost is silently gone.
5. With a single facet, ×1.5/×2 do nothing visible and Mute empties all recommendations. "Holds most of your likes" disagrees with the map.
6. The Lab copy says Hybrid "uses each method where it is strongest", but the Evaluation page shows B ahead of Hybrid.
7. Evaluation opens on G1 / P@10 rather than the G2 / NDCG@24 headline. It shows the Phase 1 git SHA without saying the tree was dirty, plus raw metric keys and "planned for Phase 3" text.

## Artifacts
- GIFs: `tastegraph-journey-browse-compare-pick-recs.gif`, `tastegraph-profile-edits-boost-mute-undo-exploration.gif`, `tastegraph-lab-strategy-switch-stale-profile.gif`
- Desktop: `desktop-03` … `desktop-13`. Mobile: `mobile-01` … `mobile-18` (`mobile-16` is API down, `mobile-17` an unknown session, `mobile-18` a 404).
