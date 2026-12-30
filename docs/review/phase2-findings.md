# Phase 2 review findings

Every finding from the Phase 2 review (correctness, security, ML method, UX), who owned it, what
happened to it, and the regression test that pins the fix. Unless noted, each test was
mutation-checked by its fixer: putting the reviewed behaviour back makes it fail. The
integration gate (2026-12-30) applied the cross-area follow-ups the fixers listed and recorded
them in the "gate" notes below.

Test locations used below:

- API: `services/api/tests/test_phase2_fixes.py`, `services/api/tests/test_label_vocabulary.py`
- ML: `packages/ml/tests/` (`test_posterior.py`, `test_multi_facet.py`, `test_bayes_bt.py`,
  `test_ledger_replay.py`, `test_labels.py`, `test_bench_eig.py`)
- Eval: `packages/eval/tests/` (`test_review_fixes.py`, `test_end_to_end.py`, `test_bundle.py`)
- Pipeline: `services/pipeline/tests/test_phase2_review_fixes.py`, `test_labels.py`,
  `test_seed_script.py`
- Web (vitest): `apps/web/src/**/__tests__/`; web (Playwright, real stack): `apps/web/e2e/layout.spec.ts`

Interface notes. No change to the Strategy protocol, the event kinds or migration `0001`; no new
migration. OpenAPI: one additive response (`503` on `compareStrategies` / `setStrategy`) and
description-only changes. Additive, non-frozen: eval bundle format 2 (per-space geometry),
report schema 2, `label_vocabulary` inside the SigLIP 2 `kmedoids` projection artifact (JSONB),
new API settings `TASTEGRAPH_LAB_RATE_PER_S` / `_BURST` / `LAB_WORKERS`. Details in the ADR
amendments (ADR-0001, -0002, -0004, -0005, -0007, -0008) and `docs/DECISIONS_LOG.md`.

| id | severity | owner | problem | status | regression test / deferral reason |
|---|---|---|---|---|---|
| P2-COR-01 | minor | api | Lab compare read the state cache twice; an eviction between the reads made `_compute` replay from a partial log and return 503 | fixed: one cache snapshot per request; a strategy with no cached state is replayed from seq 1, and a fetched range that does not start there raises | `test_phase2_fixes.py` (P2-COR-01 section) |
| P2-COR-02 | minor | api | The log tail had no upper bound, so a concurrent event could make non-active strategies rank on more events than the active one, and the result was cached under the wrong key | fixed: tail bounded by `seq <= :count` in the query and the catch-up; a count mismatch is 503 | `test_phase2_fixes.py` (P2-COR-02 section) |
| P2-COR-03 | minor | api | With `next_mode`, evidence landing exactly on the cap was rolled back with 422, because the extra `served` row did not fit | fixed: the evidence is accepted (201) with `next: null` | `test_evidence_on_the_cap_with_next_mode_is_accepted` |
| P2-COR-04 | minor | ml-eval | Undo rebuilt the whole ledger (O(h²) per undo, about O(n³) per replay); a 2,000-event log took about 5 s per strategy | fixed: undo is linear in the history. Gate: the OpenAPI `compareStrategies` text and ADR-0005 now say so instead of "the cap bounds the replay cost" | `packages/ml/tests/test_ledger_replay.py` |
| P2-COR-05 | minor | api | `Explanation.score_parts` is documented but no strategy defines `Scored.reasons`, so it is always null | deferred (documented): OpenAPI, `schemas.py` and ADR-0005 state it is null for every Phase 2 strategy. The API pass-through stays tested with a strategy double | Real score parts need an optional additive `Scored.reasons` in the frozen `tastegraph_ml` types plus strategies that fill it: Phase 3 |
| P2-COR-06 | minor | ml-eval | The eval schedule runs 4 grids while the product's Stage 3 shows 1, so budgets inside Stage 3 do not match the product | fixed (documented, schedule kept as pre-registered): `session.py` no longer claims it mirrors the product; gate: the Evaluation page states the 4-grids-vs-1 caveat from `config.schedule` | `test_review_fixes.py` (P2-COR-06); vitest `states the 4-grid schedule caveat …`, `omits the schedule caveat when the simulation shows one grid …` |
| SEC-P2-01 | major | api | `POST …/lab` cost one rate token but replayed up to 2,000 rows into 6 strategies; the cache key used the raw float diversity; no concurrency bound, and switches queued behind comparisons | fixed: diversity rounded to 0.01; extra per-client Lab bucket (1/s, burst 5, 429) on `POST …/lab` and `PUT …/strategy`; dedicated Lab pool (2 threads, 2x slots), overflow shed with 503 + `Retry-After: 1`; switches stay on the default executor. Gate: the web waits out 429 / 503 on the Lab comparison and names a busy Lab on a refused switch | `test_phase2_fixes.py` (SEC-P2-01 section, incl. saturation); vitest `lab-busy.test.ts`, `lab.test.tsx` `waits out a busy Lab …`, `names the busy Lab when a switch is rate-limited` |
| SEC-P2-02 | minor | web | `served` rows count toward the cap, so a full session could not get recommendations at all, and the web showed a generic failure | fixed: the `session-event-limit` problem maps to a terminal `session-full` state (deck, pairs, grid, recommendations) with "Start a new session"; reactions and edits get a toast. Gate (API half): `GET …/recommendations` on a full session is served read-only (nothing appended or saved, same page on repeat) | vitest `session-full.test.tsx`; `test_full_session_still_reads_recommendations` |
| SEC-P2-03 | minor | pipeline | `images.csv.gz` and each original were checked by size only; a reused file of the right size was never content-checked | fixed: `images.csv.gz` pinned by SHA-256 (checked before the move and on reuse); each single-part original checked against its HEAD ETag MD5 on fetch and reuse; ETag stored in `manifest.jsonl`. Residual: `hires.run` does not re-hash `images.csv.gz` (paths are already pattern-validated) | `test_phase2_review_fixes.py` (SEC-P2-03 section, incl. `test_images_csv_download_rejects_same_size_other_content`) |
| SEC-P2-04 | minor | web | CSP had no `default-src`, `connect-src`, `img-src` or `form-action` | fixed: `buildCsp` from the build-time API / media origins. Gate: compose documents that S3 media mode needs `NEXT_PUBLIC_MEDIA_URL` at build time | vitest `next-config.test.ts`; Playwright `SEC-P2-04: the CSP is sent and the app runs under it without violations` (passed on the composed stack) |
| SEC-P2-05 | minor | pipeline | A tracked survey script downloaded models without a pinned revision or `use_safetensors` | fixed: script deleted (unreferenced); a test fails on any unpinned `from_pretrained` or weights call without `use_safetensors=True` | `test_phase2_review_fixes.py` (SEC-P2-05) |
| MLR-01 | major | pipeline | The space ablation ran DINOv2 / SigLIP 2 posteriors on the hybrid space's clusters, medoids and map | fixed: the bundle carries `cluster_<s>` / `medoid_indices_<s>` / `umap_xy_<s>` per served space (pipeline); gate: `EvalBundle.catalog_view(space)` reads them (bundle format 2; format 1 falls back with a "confounded" warning), and the tuning study (incl. `space_siglip2` / `space_dinov2`) was re-run on the format-2 bundle | `test_phase2_review_fixes.py` (MLR-01); `test_bundle.py::test_catalog_view_uses_per_space_geometry`, `test_format_1_bundle_falls_back_with_a_warning`, `test_per_space_geometry_validation` |
| MLR-02 | major | ml-eval | No tuning-split run existed; defaults were chosen on evaluation users | fixed: ablations moved to `configs/tuning.toml` (tuning split); `full.toml` keeps the main run; runs accept parameter overrides and a reference run. Gate: `make eval-tuning` target added | `test_review_fixes.py` (MLR-02) |
| MLR-03 | major | ml-eval | Many published numbers came from uncommitted scratch scripts | fixed: `tastegraph-eval analyze` produces the session-level numbers; the EIG table comes from committed `bench_eig.py`; ANALYSIS.md rewritten from these outputs | `test_review_fixes.py`, `test_end_to_end.py` (MLR-03), `packages/ml/tests/test_bench_eig.py` |
| MLR-04 | major | ml-eval | C's facet count did not track hidden modes (no merge / prune), over-segmenting noisy users | partly fixed: centroid merge (`merge_quantile` 0.95) and a minimum facet mass of 2 likes, chosen on tuning users only. Not met: "at most 2 facets for an epsilon=0.2 unimodal user" holds in the toy test only with `min_like_share=0.5`; C now under-segments some multimodal users | `test_multi_facet.py` (MLR-04, mutation-checked merge / mass / like-share thresholds). The remaining gap needs a penalised criterion: Phase 3. Second fixer pass: the residual under-segmentation stays a Phase 3 item (penalised / DP-means criterion on tuning users); the Evaluation page now states the caveat whenever C is in the report (vitest `MLR-04: states that C under-segments …`, `… omits the facet-count caveat …`) and ANALYSIS.md keeps it |
| MLR-05 | minor | ml-eval | Grid pairwise evidence was unnormalized: one 4-pick grid added 5.0 of implicit mass | fixed: each unpicked cell's total weight is 0.25, split over the picks | `test_bayes_bt.py` (MLR-05) |
| MLR-06 | minor | ml-eval | report.json had no dirty flag, code hash, run key or split hashes | fixed: all four recorded in report.json and RESULTS.md | `test_end_to_end.py` (MLR-06) |
| MLR-07 | minor | ml-eval | Same-seed reruns differed in the last ulp of facet confidences | fixed: confidences rounded; a fresh-process test checks byte-identical rows | `test_review_fixes.py`, `test_posterior.py` (MLR-07) |
| MLR-08 | minor | ml-eval | The bootstrap treated users sharing hidden tastes as independent | fixed: taste-group cluster bootstrap reported next to the user bootstrap. Gate: the Evaluation page shows the taste-group interval on each gate | `test_review_fixes.py`, `test_end_to_end.py` (MLR-08); vitest `… taste-group intervals` |
| MLR-09 | minor | ml-eval | No family-wise correction; p printed as `0.0000` | fixed: Holm p-values, `<1e-4` formatting. Gate: the page shows Holm p per gate | `test_review_fixes.py`, `test_end_to_end.py` (MLR-09); vitest (same test) |
| MLR-10 | minor | ml-eval | Wildcard recommendations counted as an extra facet | fixed | `test_review_fixes.py` (MLR-10) |
| MLR-11 | minor | ml-eval | Strategies were scored on different held-out pairs; ties dominated "AUC" | fixed: shared held-out pairs, tie fraction and ranked-only accuracy reported, column renamed | `test_review_fixes.py`, `test_end_to_end.py` (MLR-11) |
| MLR-12 | minor | ml-eval | ECE compared incommensurable quantities; predictive calibration was not implemented | fixed: predictive calibration of P(like) / P(a≻b) reported; ECE no longer part of the serve argument | `test_review_fixes.py` (MLR-12) |
| MLR-13 | minor | ml-eval | Four mutations survived (M7 no MacKay moderation, M8 weight without confidence, M13 no line search, M14 all comparisons to facet 0) | fixed: strict tests for all four | `test_posterior.py` (M7, M13), `test_multi_facet.py` (M8, M14) |
| MLR-14 | minor | ml-eval | Facet-recovery numbers disagreed across documents (multimodal-only vs all multi-mode users) | fixed: every number names its population. Gate: the Evaluation page says the chart covers every user with two or more hidden tastes, with n | vitest `… the facet-recovery population …` |
| MLR-15 | minor | ml-eval | Pre-registered configs were untracked; the smoke report was stale | fixed in the tree: smoke report regenerated; configs await the orchestrator's commit (`packages/eval/configs/` is untracked until then) | `test_review_fixes.py` (MLR-15). Commit `packages/eval/configs/` with `docs/eval` |
| UX2-01 | major | web | The mobile profile scrolled sideways (layout viewport 981-1294 px) | fixed: positioned carousel and `minmax(0,1fr)` column | Playwright `UX2-01 / UX2-14 …` (passed on the composed stack) |
| UX2-02 | major | web | Desktop facet column was a hidden scroll box | fixed: cards in page flow, sticky map | Playwright `UX2-02 …` (passed on the composed stack) |
| UX2-03 | major | ml-eval | Facet labels were category names | fixed: `tastegraph_ml.labels` names facets from 98 aesthetic phrases scored with the SigLIP 2 text tower (never ranks). Gate: pipeline embeds the prompts (cached `labels` stage) and stores them in the SigLIP 2 `kmedoids` artifact; the API builds the vocabulary over the SigLIP 2 image vectors and passes it to B, C and hybrid | `packages/ml/tests/test_labels.py`; `services/pipeline/tests/test_labels.py`; `services/api/tests/test_label_vocabulary.py` (mutation-checked: dropping the vocabulary fails both profile tests) |
| UX2-04 | major | web | The 3x3 grid did not fit a 1440x900 laptop | fixed | Playwright `UX2-04 …` (passed on the composed stack, real titles and images) |
| UX2-05 | major | web | Lab was only a page: no drawer, no backtick key | fixed: non-modal Lab drawer (backtick or header button), live refetch, "Lab on" pill | vitest `lab-drawer.test.tsx`; Playwright `UX2-05 …` (both passed on the composed stack) |
| UX2-06 | major | pipeline | Every image came from a 256 px source at 2-3x device scale | fixed: `seed` auto originals mode. Gate: `make seed` passes no flag by default (auto), `SEED_ORIGINALS=1/0` force it; the web already builds `srcset` from every variant. Clean-clone `make seed`: 4,819 of 4,819 items with hi-res variants | `test_phase2_review_fixes.py` (UX2-06); `test_seed_script.py` |
| UX2-07 | major | pipeline | Onboarding showed non-furniture and off-style photos | fixed (second fixer pass): ingest curation excludes bulbs, string / security / night lights, bedding, cushions / covers, sleeping pillows (`bed_pillow`) and phone / monitor stands and holders (`device_holder`); the images stage serves a studio `other_image_id` alternate for room-scene / tinted mains (zero-shot product check); dedupe removes the room scenes left. Full catalog: 1,014 mains swapped, 164 room scenes removed, served catalog 4,664 = studio_white 4,030 + studio_tinted 634, lifestyle 0. No interface change | `test_phase2_review_fixes.py::test_exclusion_rules` / `test_exclusion_keeps_real_pieces` (pillow / stand cases added); `test_second_fixer_pass.py` (photo kind, alternate selection, stage integration, safe ids). See "Second fixer pass" below |
| UX2-08 | major | web | The refresh banner pushed the grid under the pointer | fixed: floating pill, no layout shift | vitest `recommendation-grid.test.tsx`; Playwright `UX2-08 / UX2-09 …` (passed) |
| UX2-09 | major | web | "Not for me" chip failed contrast (2.83:1) | fixed: only the photo dims | vitest `UX2-09: 'Not for me' dims the photo only …`; Playwright axe (passed) |
| UX2-10 | major | web | Confidence words ignored the evidence count | fixed: capped by picks (< 3 "Early guess", < 8 at most "Fairly sure") | vitest `phase2-lib.test.ts` (UX2-10) |
| UX2-11 | minor | web | Interstitial sentence garbled " · " labels | fixed | vitest `journey.test.tsx` (UX2-11) |
| UX2-12 | minor | web | Action label truncated to "Not for …" | fixed: "Pass", accessible name "Pass: not for me" | vitest `UX2-12: action labels never ellipsize` |
| UX2-13 | minor | web | "Why this?" popover clipped at the viewport edge | fixed: end-aligned, collision padding | vitest `recommendation-card.test.tsx` ("Why this?" cases) |
| UX2-14 | minor | web | Lab page 527 px wide on a 390 px phone | fixed: `minmax` columns, wrapping | Playwright `UX2-01 / UX2-14 …` (passed) |
| UX2-15 | minor | web | Mobile pair stacked vertically with small plinths | fixed: side by side at every width | vitest `pair-chooser.test.tsx` (UX2-15) |
| UX2-16 | minor | web | Facet map regions had sizes unrelated to the facet | partly fixed: regions around each facet's own pieces, capped at 10% of the map extent | vitest `taste-map.test.tsx` (UX2-16). Hull / KDE outlines and label collision avoidance: Phase 3 canvas work |
| UX2-17 | minor | ml-eval / pipeline | Visible lists dominated by near-identical products | partly fixed (second fixer pass): titles lose leading punctuation and unbalanced closing brackets ("] Eono Smartphone Stand Holder" → "Eono …"); the three Eono listings are now excluded by `device_holder`. The near-duplicate threshold itself is not changed | `test_second_fixer_pass.py::test_titles_drop_stray_punctuation`. Dedupe threshold: must first be measured on the real catalog (ML-4), Phase 3 |
| UX2-18 | minor | web | Evaluation page: gates first, no findings, inconsistent precision, no embedding ablation | partly fixed: hero chart first, gates collapsed, 3 decimals, derived Findings block, embedding charts from the `space_*` runs. No hand-written "what surprised" narrative on the page (it is in ANALYSIS.md) | vitest `UX2-18: …` |
| UX2-19 | minor | web | Two `<main id="main">` in the DOM | fixed: only the root layout owns `id="main"` | vitest `body-flag.test.tsx` (UX2-19) |
| UX2-20 | minor | web | Unused image preloads on mobile | fixed: cache warming with the card's srcset and sizes | vitest `swipe-deck.test.tsx`, `phase2-lib.test.ts` (UX2-20) |
| UX2-21 | minor | web | Grid copy contradicted itself | fixed | vitest `pick-grid.test.tsx` (UX2-21) |
| UX2-22 | minor | web | Pair focus ring looked like "both selected" | fixed: focus on the prompt | vitest `pair-chooser.test.tsx` (UX2-22) |
| UX2-23 | minor | web | No `?` shortcut sheet; no way back from /evaluation | fixed | vitest `shortcut-sheet.test.tsx` |
| UX2-24 | minor | pipeline | Wrong wall-label categories ("Teak Bar Stool" as Ottoman) | fixed: head-noun override within the super-category | `test_phase2_review_fixes.py` (UX2-24) |

Counts: 51 findings (15 major, 36 minor; FLAKY-PROP-TEST added in the second fixer pass).
Fixed: 46 (MLR-15 needs the commit of `packages/eval/configs/`). Partly fixed: 4 (MLR-04,
UX2-16, UX2-17, UX2-18). Deferred: 1 (P2-COR-05, documented as null). Residuals inside fixed
rows: SEC-P2-03 (`hires.run` does not re-hash `images.csv.gz`).

## Second fixer pass (2026-12-30)

The second review left four items. MLR-04-residual and UX2-17-dup-visible continue the MLR-04
and UX2-17 rows above and are not counted again; FLAKY-PROP-TEST is new. Each regression test
was mutation-checked: putting the old behaviour back makes it fail (pipeline: 11 of 11 mutants
killed by `test_second_fixer_pass.py` / `test_phase2_review_fixes.py`).

| id | severity | owner | problem | status | regression test / deferral reason |
|---|---|---|---|---|---|
| UX2-07 | major | pipeline | Room-scene and tinted photos, bed / therapy pillows and phone / tablet stands still reached the pools | fixed: `bed_pillow` and `device_holder` curation rules (36 and 9 listings on the real data); studio `other_image_id` alternates chosen by a zero-shot product check (1,014 swapped); remaining room scenes removed in dedupe (164). Catalog 4,664 = studio_white 4,030 + studio_tinted 634. `make seed` and `make eval` re-run; the clean-clone grid and pair screenshots show only studio product photos | `test_phase2_review_fixes.py` (16 exclusion and 13 keep cases); `test_second_fixer_pass.py` (`test_photo_kind_room_shots`, `test_select_alternates_swaps_room_and_tinted_mains`, `test_safe_alternate_ids`, `test_pipeline_serves_the_studio_alternate_and_drops_room_scenes`); `test_phase2.py` (dedupe drops the lifestyle fixture) |
| MLR-04-residual | minor | ml-eval / web | C under-segments multi-modal users | Phase 3 (penalised split / merge criterion on tuning users). The caveat stays: Evaluation page (whenever `multifacet` is in the report) and ANALYSIS.md, with the fourth run's counts (388 of 500 G2 multimodal sessions end with fewer facets than modes) | vitest `eval-view.test.tsx` (`MLR-04: states that C under-segments …`, `… omits the facet-count caveat …`) |
| FLAKY-PROP-TEST | minor | ml-eval | `smooth_round_robin` property test failed on rare Hypothesis draws (bound of 1 slot too tight) | fixed: bound `min(2, max(1, active − 1))` slots, the proven limit for smooth weighted round robin, with `@example(weights=[1,1,1,5,5,5], total=39)` pinned | `packages/ml/tests/test_multi_facet.py` (with the old bound the pinned example fails) |
| UX2-17-dup-visible | minor | pipeline | Visible titles started with stray punctuation ("] Eono …"); near-identical items visible | partly fixed: leading punctuation and unbalanced closing brackets stripped in title normalisation. The dedupe threshold is Phase 3 (measure on the real catalog first) | `test_second_fixer_pass.py::test_titles_drop_stray_punctuation` |

Gate (clean clone, `COMPOSE_PROJECT_NAME=tg-p2r`): `make up` RC 0; `make seed` RC 0
(`[seed] done in 404.7s`; 4,664 items, 27,678 media objects, 4,664 with hi-res variants). In the
database: 4,664 active items, photo kinds studio_white 4,030 / studio_tinted 634, image source
main 3,947 / alternate 717, and no title matching smartphone, bed / therapy pillow, pillow set,
monitor / phone stand or holder, or starting with punctuation. The first Playwright run
(`--workers=1`) had 18 passed, 7 skipped, 1 failed: the mobile `UX2-01 / UX2-14` check found
the Lab page 3 px wider than the 412 px viewport in 2 of 6 seeded sessions (a 7-character number
in a nested diagnostics table). Fixed in `state-summary.tsx` (numbers wrap anywhere; vitest
`state-summary.test.tsx`, mutation-checked). After rebuilding the web image: 10 of 10 probe
sessions without overflow, then the full suite 19 passed, 7 skipped (each test runs on one of
the two device projects). `make eval-smoke` in the clone reproduced the committed smoke tables
(only latency, timing and provenance lines differ). `make eval` RC 0 (26 m 59 s, 9 of 9 gates)
and `make eval-tuning` RC 0 (5 m 56 s) in the main tree.
