# Phase 3 review findings

Every finding from the Phase 3 reviews (code review `RV3-*`, method / integrity review
`P3-INT-*`), the exploratory QA pass (`QA3-X*`, from `docs/qa/phase3/explore/`) and the open
issues the builders reported, with what the Phase 3 gate fixer did about each. Unless noted, each
regression test was mutation-checked: putting the reviewed behaviour back makes it fail.

Test locations used below:

- API: `services/api/tests/test_phase3_fixes.py`, `test_perf.py`, `test_units.py`,
  `test_sessions_flow.py`, `test_phase2.py`
- ML: `packages/ml/tests/test_hybrid_v2.py`, `test_facet_penalty.py`, `test_labels.py`
- Eval: `packages/eval/tests/test_checkpoint.py`, `test_review_fixes.py`
- Pipeline: `services/pipeline/tests/test_phase3_gate.py`
- Web (vitest): `apps/web/src/components/__tests__/phase3-gate.test.tsx`,
  `apps/web/src/components/eval/__tests__/findings.test.ts`, `eval-view.test.tsx`,
  `apps/web/src/lib/__tests__/lib.test.ts`, `apps/web/src/components/lab/__tests__/lab.test.tsx`
- Web (Playwright, real stack): `apps/web/e2e/layout.spec.ts`, `lab.spec.ts`

Interface notes. No change to the Strategy protocol, the event kinds or the migrations. OpenAPI:
description-only changes (`Explanation.score_parts`, `getRecommendations`,
`compareStrategies`); the TS client was regenerated. Additive, non-frozen: `report.json` fields
`code_changed_during_run` / `code_hash_end`; env `TASTEGRAPH_PIPELINE_WORKERS`; the gzip variant's
ETag suffix `-gz`. Behaviour notes are in `docs/DECISIONS_LOG.md` ("Phase 3 QA gate").

## Code review

| id | severity | owner | problem | status | regression test / deferral reason |
|---|---|---|---|---|---|
| RV3-01 | major | api | `Explanation.score_parts` was always null: the API read a `reasons` attribute no strategy has, not the `score_part:` tags | fixed: `service.score_parts` falls back to `tastegraph_ml.score_parts(scored)`; OpenAPI / schema text updated | `test_phase3_fixes.py::test_explanation_score_parts_come_from_a_real_strategy[bayes_bt, hybrid, multifacet]` (parts = {taste_match, uncertainty}, sum = score to 1e-5), `test_rocchio_score_parts_reach_the_explanation` |
| RV3-02 | major | api | `test_settings_parse_env` still expected `hybrid`; docstring and README named `hybrid` as the default | fixed: test expects `bayes_bt`; docstring and `services/api/README.md` updated | `test_units.py::test_settings_parse_env`, `::test_compose_default_strategy_matches_settings` (parses `infra/docker-compose.yml`; mutation: compose fallback `hybrid` fails it) |
| RV3-03 | major | ml | hybrid v2 `recommend` returned fewer than `min(n, candidates)` items when active facets' regions could not fill the exploit slots (muted large facets, large `n`) | fixed: the shortfall is topped up with Thompson wildcards (`n_wild = total - len(chosen)`); unchanged lists and RNG draws when there is no shortfall. Changed hybrid's held-out pairwise accuracy in the evaluation, so `make eval` was re-run (sixth run, below) | `test_hybrid_v2.py::test_muted_facet_list_is_never_short[20, 60, 100]`, length assertion added to `test_muted_facet_gets_no_slots_and_lends_its_region_to_nobody` |
| RV3-04 | minor | ml | penalised split / merge could drop an older facet id: merges kept `out[i]`'s founder by list position, which is not founding order after a split; the property check was tautological | fixed: merges keep an input founder first, then the older one; a split part holding an input founder is founded by it | `test_facet_penalty.py::test_merge_after_split_keeps_the_older_input_founder` (the review's repro), `::test_founders_are_stable_with_interleaved_history` (hypothesis, unique history orders); the tautology replaced by `_assert_founders_stable` |
| RV3-05 | minor | ml / api | schema-3 bump rebuilds stored `multifacet` / `hybrid` sessions from their logs, which then start from the new 0.3 exploration default | documented, not migrated: the demo has no deployed data; local DBs are reset (`docs/DECISIONS_LOG.md`, "Stored sessions") | no code change; a migration of pre-Phase-3 local sessions is not worth its risk |
| RV3-06 | minor | web | (a) `lab.spec` claimed a determinism it never asserted; (b) the layout-shift guard only checked a class name | (a) comment corrected: the page appends served rows, so picks are not comparable there; bit-for-bit replay is pinned by the API suite (`assert_state_is_replay`). (b) behaviour check added | (b) `e2e/layout.spec.ts` "Evaluation: the footer stays below the fold before and after the report renders" (report request held, then released). The `min-h-[calc(100dvh-var(--header-h))]` idea for the empty state is deferred (cosmetic) |
| RV3-07 | minor | api | `gzip;q=0` still got gzip; both encodings shared one strong ETag | fixed: q-value parsing (`accepts_gzip`) for the report, the catalog map and the middleware (`NegotiatingGZipMiddleware`); gzip variant ETag `…-gz"`; either tag answers 304 | `test_perf.py::test_gzip_q0_is_a_refusal`, `::test_accepts_gzip_parsing`, ETag / 304 assertions in `::test_eval_report_is_gzipped_once_and_matches_the_file` |

## Method / integrity review

| id | severity | owner | problem | status | regression test / deferral reason |
|---|---|---|---|---|---|
| P3-INT-01 | major | eval | `report.json` `code_hash` / `run_key` were computed at the end of the run; files were edited during the scoping and stage-2 runs, so their reports carry provenance that did not produce their rows | fixed: `evaluate()` takes the code hash once at the start, keys the checkpoint on it, writes `code_changed_during_run` (+ `code_hash_end`) and RESULTS.md warns. ADR-0004 and ANALYSIS state that the checkpoint keys `d060eaae06da` / `374c92045c15` are authoritative. Process rule in DECISIONS_LOG: no mutation tests in the live tree during a run | `test_checkpoint.py::test_provenance_is_taken_at_the_start_of_the_run` (patched hash changes mid-run) |
| P3-INT-02 | major | eval | `tuning.toml` no longer reproduced run `51ee172b21c5`: its runs took exploration from the ledger default, now 0.3 | fixed: every non-`explore_*` run pins `exploration = 0.5`. ADR-0004 and ANALYSIS say the re-run reproduces the design, not the bytes (measured: 1 of 8 sampled tasks byte-identical with the pin, because the pin is a `set_exploration` event), and that the other ablations were measured at 0.5 | `test_review_fixes.py::test_full_config_has_no_ablations_and_tuning_config_is_tuning_only` (every non-explore run pins exploration 0.5; mutation: dropping one pin fails it) |
| P3-INT-03 | major | web | Evaluation Findings judged the leader's gap by overlapping marginal CIs, contradicting the paired results; the served-default outcome was not stated | fixed: Findings use the report's paired comparison (either orientation) and its taste-group CI; a served-default line is computed from the comparison row's lower bound against the pre-registered −0.01 margin; marginal wording only as a labelled fallback | `findings.test.ts` (fifth-run numbers: "+0.015 [+0.006, +0.023], so the lead is established"; served-default sentence; orientation flip). Mutation: dropping the paired lookup fails it |
| P3-INT-04 | minor | docs | hybrid's code changed after the scoping run without disclosure | fixed: ADR-0004 "Phase 3 scoping result" and ANALYSIS "Phase 3 tuning" say so and point to the re-check in `51ee172b21c5` | docs only |
| P3-INT-05 | minor | docs | pre-registration evidence lived only outside the repo; the hashed bytes were not stated | fixed: ADR-0007 "Results (sixth full run)" records the exact command (`sed -n '410,476p' … \| shasum -a 256` → `7c4320dce65a…`, re-checked unchanged), the 04:28:50 CET hash file and the 05:03:25 CET checkpoint; ANALYSIS reworded. Future pre-registrations: commit them before the run | docs only |
| P3-INT-06 | minor | docs | hybrid v2's design and the 0.01 margin were chosen after seeing the fourth run on the same evaluation users | fixed: caveat in ANALYSIS (caveat 3) and ADR-0007; fresh evaluation-user salt suggested for the Phase 6 final run | docs only |
| P3-INT-07 | minor | web / docs | stale copy: "penalised rule planned for Phase 3"; hybrid explainer described v1; "ranking comes from B's posterior" | fixed: eval caveat rewritten; explainer describes v2 (blend, pairs from B, B is the default); ANALYSIS TL;DR and DECISIONS_LOG say ranking is a 0.5 blend | `phase3-gate.test.tsx` "the Hybrid explainer says what v2 does" |
| P3-INT-08 | minor | docs | perf.md said 98 (median is 97), compared warm with cold without qualifier, lacked the loopback caveat and the per-metric-median note | fixed in `docs/perf.md` | `python3 -I -c …lighthouse-after.json…` → 97 [96, 97, 97] (re-run at the gate) |
| P3-INT-09 | minor | docs | load range understated (19.3 seen at pauses; an e2e job ran concurrently); `git_dirty` carry-over open | fixed: ANALYSIS "Machine" row; Provenance records a fresh determinism check on the sixth run (12 of 12 tasks byte-identical, `code_hash()` = `54507dbc9b94`). `git_sha` stays dirty until the Phase 3 commit: re-check `code_hash()` there | the `det.py` sample (scratchpad) |

## Exploratory QA (`docs/qa/phase3/explore/`)

| id | severity | owner | problem | status | regression test / deferral reason |
|---|---|---|---|---|---|
| QA3-X01 | major | pipeline | off-brief items (wall clocks, frames, shower caddy, blank canvas, jewellery box, plastic cart) in every stage | **open: needs a user decision** (accept the deferral, or approve the catalog revision with a re-seed and a fresh pre-registered run); not resolvable by a fixer, see VER3 pass below | Any curation change alters the catalog, so it invalidates the fifth / sixth evaluation and the pre-registered served-default decision taken on it, and needs a re-seed, a full re-run and an ANALYSIS rewrite. Counted on the served bundle (dedupe `be35e4fd474dcfa7`, 4,447 items): 96 "Wall Clock" titles, 34 "Picture Frame", 8 "Shower", 7 "Jewelry", 6 "Blank". Plan: one catalog revision (deny rules or a furniture allowlist, plus logo-in-photo removal) batched with the Phase 6 final run on a fresh, pre-registered evaluation-user salt (P3-INT-06) |
| QA3-X02 | major | pipeline | visible variants / near-duplicates (11 "Andrews Contemporary…", Decatur stool variants) | **open: needs a user decision**, same reason and same catalog revision as QA3-X01 | 1,018 of the 4,447 served items share a title with another item (same count). Plan: title-stem + image-cosine variant collapse in the same catalog revision |
| QA3-X03 | major | api | recommendations page and profile strip showed two different lists for one state | fixed: one memoised page per state version and diversity, computed for `max(n, 24)`; smaller `n` gets its prefix. The Lab compare uses the same page rule | `test_phase3_fixes.py::test_strip_grid_and_lab_sizes_show_prefixes_of_one_page` (one `served` row for 6 / 12 / 8 / 24); `test_sessions_flow.py::test_recommendations_after_likes_are_memoised_and_logged`; `test_phase2.py::test_lab_compare_equals_switch_then_recommend_and_writes_nothing` |
| QA3-X04 | major | web | a Lab strategy switch did not refresh the Profile (facets, strip) until reload | fixed: `setStrategy` fires `notifyStrategySwitched`; the profile hook refetches, clears its undo stack and bumps the strip's revision | `phase3-gate.test.tsx` "refetches the profile and the recommendation strip after a switch" |
| QA3-X05 | major | ml | one taste got different facet names under B and hybrid | fixed for the same likes: every strategy labels a facet from all of its member likes with the shared `facet_label` (B used its top-5 by utility, C the 4 nearest its centroid). Different facet memberships still get different names, by design | `test_labels.py::test_one_facet_gets_the_same_name_under_every_strategy`, `::test_every_strategy_labels_a_facet_from_all_its_members` (spy; both mutations fail it); `test_labels_never_rank` unchanged |
| QA3-X06 | major | ml / web | one facet after 19 varied likes made profile edits look broken (boost invisible, mute emptied the strip, "holds most of your likes" overstated) | **mitigated in the UI; root cause open; needs a user decision** (accept the mitigation as the Phase 3 outcome, or schedule a new pre-registered tuning round for C's segmentation). Lone facet: no share bar, it says "Your only look so far", a boost note explains it trades wildcards; muting every facet keeps showing the strategy's wildcards with a note. C's under-segmentation (MLR-04 residual) was tested in Phase 3 stage 2 and not fixed (ADR-0004) | `phase3-gate.test.tsx` "a lone facet", "muting every facet does not empty the strip". Root cause needs a new pre-registered tuning round |
| QA3-X07 | major | web | Lab copy claimed Hybrid "uses each method where it is strongest" | fixed with P3-INT-07 (b) | `phase3-gate.test.tsx` explainer test |
| QA3-X08 | minor | web | Evaluation opened on G1 and P@10 | fixed: opens on G2 (labelled "headline") and NDCG@24 | `eval-view.test.tsx` (default view assertions) |
| QA3-X09 | minor | web | Evaluation: git without dirty flag, raw metric keys, "Noisy 05", internal phase references, 4-digit latencies | fixed: `git ff63ba3 (uncommitted changes)`, worded keys, "Noisy 5%", no phase references, latencies at 2 significant digits | `findings.test.ts` "names user types and rounds latencies"; `eval-view.test.tsx` |
| QA3-X10 | minor | web | Evaluation layout shift 0.0909 when the report renders | guarded: the Playwright footer-below-the-fold check (RV3-06 b). CLS not re-measured with Lighthouse at the gate | `e2e/layout.spec.ts` |
| QA3-X11 | minor | web | Lab latency sparklines drew an earlier strategy's samples next to n = 0 | fixed: sparklines use the active strategy's samples only (the API already tags each sample with its strategy) | `phase3-gate.test.tsx` "the Lab latency curve follows the active strategy" |
| QA3-X12 | minor | web | interstitials show the first 4 Browse likes; "pieces you liked" counts pair winners | deferred to Phase 5 | copy / selection change across three screens and their visual baselines; no correctness impact |
| QA3-X13 | minor | web | "Why this?" copy clumsy; popover covers the card's actions | copy fixed ("Part of a look we're calling …"); placement deferred | placement needs a popover-anchoring change with visual-baseline updates; Phase 5 |
| QA3-X14 | minor | web | touch: facet thumbnails' permanent remove buttons cover the image | deferred to Phase 5 | visual change on the profile baselines; batch with X15 |
| QA3-X15 | minor | web | small tap targets on mobile (header links 20 px tall, "Why this?", footer) | deferred to Phase 5 | changes every page's header and so every visual baseline; batch them in one pass |
| QA3-X16 | minor | web | a switch silently drops facet edits; toast counted log events as "events" | fixed copy: the dialog says facet edits do not carry over; toast says "logged events (reactions, edits and served pages)" | `lab.test.tsx` (dialog and toast text) |
| QA3-X17 | minor | ml | pairs mix categories (executive chair vs throw pillow) | deferred | constraining BALD/EIG candidates changes selection and so every evaluation number; needs its own tuning-split study first |
| QA3-X18 | minor | web | the Browse input lock drops keys pressed during the exit animation | deferred to Phase 5 | input-queue change in the deck; low impact |
| QA3-X19 | minor | web | returning-visitor landing: Resume is secondary, buttons wrap at 1440 px | deferred to Phase 5 | landing layout and its baseline |
| QA3-X20 | minor | web | Lab: "Lab" + "Lab on" pill; raw facet hash ids; facet rows for B; empty "Why these items" after a switch | deferred to Phase 5 | Lab drawer layout pass |
| QA3-X21 | minor | pipeline | the hires stage cache missed on every run (keyed on the rewritten originals manifest) and used cpu_count − 1 = 11 encoders (load 58) | fixed: keyed on the selected originals (item, image, relative path, size); encoders capped at `min(cpu_count − 1, 6)`, `TASTEGRAPH_PIPELINE_WORKERS` overrides | `test_phase3_gate.py` (manifest rewrite keeps the key, a changed original changes it, location independence, worker cap; mutation: keying on the manifest again fails it) |
| QA3-X22 | minor | web | recommendations keyboard model half-roving; focus ring on the Compare heading every round | deferred to Phase 5 | keyboard-model change with e2e keyboard-spec updates |
| QA3-X23 | minor | web | "Pick, Round 1 of about 1" | fixed: a one-round grid stage reads "last round" | `lib.test.ts` (countLabel) |
| QA3-X24 | note | — | machine load 19.9 from other projects at the end of QA | noted | — |

## Builders' open issues

| source | issue | status |
|---|---|---|
| ml | `test_units.py` expected `hybrid`; README names `hybrid`; `score_parts` null in the API | fixed (RV3-01, RV3-02) |
| ml | `make seed` needed to load the 4,447-item catalog | the gate's clean copy seeded it (below); the main tree's DB is re-seeded by whoever next runs `make seed` (hires re-encodes once: the hires code changed) |
| ml | UI text naming hybrid / 0.5 as defaults | checked: no UI text names a default strategy or 0.5 as the initial exploration; the Evaluation page keeps the MLR-04 caveat (reworded, P3-INT-07 a) |
| ml | stored sessions rebuilt at 0.3 | RV3-05 |
| ml | hybrid v2 recommend p50 13.7 ms vs C 4.6 ms not checked against the ADR-0006 benchmark | deferred to Phase 5 (benchmark run on a quiet machine) |
| ml | pca_32 for C / hybrid | deferred: needs its own pre-registered tuning round (ANALYSIS "Next candidates") |
| e2e | hires re-encode on every seed | fixed (QA3-X21) |
| e2e | 1,085 / 4,664 items share a title (screen readers) | with QA3-X02 |
| e2e | `make help` did not list `e2e` | fixed: help regex accepts digits |
| e2e | visual baselines are darwin-only | open: a Linux CI run needs its own `--update-snapshots` (Phase 6 CI) |
| perf | `scripts/perf/tests` not in the root testpaths | open (run with `uv run pytest scripts/perf/tests`); Phase 6 CI |
| perf | fonts ~380 KiB per cold load | design decision (DESIGN.md §3), not changed |
| perf | API worker count for the deployment host | TBD (Phase 7) |
| perf | DECISIONS_LOG entry for gzip / media cache headers | added with RV3-07 ("Gzip negotiation") |
| Phase 2 | `report.json` / `results.json` duplication (~8 MB) | Phase 5 cleanup, unchanged |

## Sixth full run (re-run because RV3-03 changed hybrid's evaluation rows)

`make eval` on bundle `pv2-6bf62ff330e9`: run key `63c9007cfdc3`, code hash `54507dbc9b94`,
57,000 sessions, 0 errors, `total=1145.4s`, 9 of 9 gates pass. A row-by-row comparison of the
checkpoints (`full-afca9453e4f4` vs `full-63c9007cfdc3`, latency excluded) finds 8,355 of
57,000 rows different, all hybrid, in four fields only: `pairwise_accuracy`,
`pairwise_accuracy_ranked_only`, `pairwise_tie_fraction` and `predictive`. So hybrid's held-out
pairwise accuracy and its predictive calibration changed:

- G2 rank-500 pairwise accuracy 0.601 → 0.629.
- G2 predictive ECE 0.156 → 0.172, expected Brier 0.232 → 0.243 (points 1,354,260 →
  2,250,000: the wildcards that now fill the long lists are scored too). G1: ECE 0.289 → 0.280,
  Brier 0.240 → 0.225. G3: ECE 0.0715 → 0.093, Brier 0.159 → 0.188.

NDCG, precision, ILD, coverage, facet recovery, facet-confidence ECE and `analysis.json` (apart
from provenance) did not change. The served-default decision used the fifth run; its inputs (G2
NDCG@24 comparison row, G2 multimodal facet recovery) are unchanged, so it stands. Details:
ADR-0007 "Results (sixth full run)", `docs/eval/ANALYSIS.md`.

The first version of this section (and ANALYSIS, ADR-0007, DECISIONS_LOG) said every
calibration number was unchanged, and ANALYSIS quoted the fifth run's hybrid ECE / Brier under
sixth-run headings; see VER3-01 below.

## Verification pass (`VER3-*`) and second fixer pass

| id | severity | owner | problem | status | regression test / deferral reason |
|---|---|---|---|---|---|
| VER3-01 | major | docs | ANALYSIS printed the fifth run's hybrid G2 predictive ECE / Brier (0.156 / 0.232) under sixth-run headings; ANALYSIS, ADR-0007 (sixth-run section), DECISIONS_LOG and the section above claimed every calibration cell was unchanged. RV3-03 filled hybrid's long lists, so its `predictive` input changed | fixed: ANALYSIS G2 calibration reads hybrid 0.172 / 0.243 (C 0.150 / 0.232); the "identical" claims now say hybrid's held-out pairwise accuracy and predictive calibration changed, and NDCG, precision, ILD, coverage, facet recovery, facet-confidence ECE and `analysis.json` did not. Re-checked: a row-by-row comparison of the two checkpoints (scratchpad `ver3/diff.py`, latency excluded) gave 57,000 rows each, 8,355 differing (all hybrid) in `predictive` (8,355), `pairwise_tie_fraction` (8,332), `pairwise_accuracy` (7,985) and `pairwise_accuracy_ranked_only` (6,733); recomputing predictive calibration from the rows (scratchpad `ver3/pred.py`, the runner's `calibration`, 10 bins) gave hybrid G2 ECE 0.1563 → 0.1718, Brier 0.2320 → 0.2427, n 1,354,260 → 2,250,000; G1 0.2892 → 0.2804 / 0.2401 → 0.2253; G3 0.0715 → 0.0927 / 0.1587 → 0.1877; B and C unchanged. The ADR-0007 pre-registered lines 410-476 still hash to `7c4320dce65a…` | `packages/eval/tests/test_docs_consistency.py`: `test_analysis_quotes_the_served_reports_g2_predictive_calibration` (ANALYSIS line vs `report.json` cells, 3 dp), `test_no_document_claims_the_sixth_runs_calibration_is_unchanged[4 docs]`, plus guards that the stale line and the four replaced wordings are caught. Mutations: restoring the 0.156 / 0.232 line, or the old wording in ANALYSIS, ADR-0007, DECISIONS_LOG or this file, each fails one test |
| QA3-X01 | major | pipeline | off-brief items still served (re-counted on bundle `pv2-6bf62ff330e9`, 4,447 items: 96 "Wall Clock", 34 "Picture Frame", 8 "Shower", 7 "Jewelry", 6 "Blank" titles) | **open, needs a user decision.** A fixer cannot accept a deferral on the user's behalf, and the alternative (a catalog revision now) changes the catalog under the fifth / sixth runs and the pre-registered served-default decision, so it needs a re-seed and a fresh pre-registered evaluation run. Options for the user: (a) accept the Phase 5 / 6 deferral; (b) approve one catalog revision (deny rules or a furniture allowlist, logo-in-photo removal) batched with a re-seed and a fresh pre-registered run | no code change, no test |
| QA3-X02 | major | pipeline | variants / near-duplicates still served (re-counted: 1,018 of 4,447 items share a title with another item) | **open, needs a user decision**, same options as QA3-X01 (title-stem + image-cosine variant collapse in that same revision) | no code change, no test |
| QA3-X06 | major | ml | C under-segments (one facet after varied likes); only the UI is mitigated | **open, needs a user decision**: (a) accept the UI mitigation as the Phase 3 outcome, or (b) schedule a new pre-registered tuning round for C's segmentation (stage 2's penalised split / merge ships off) | UI mitigation tests listed in the QA3-X06 row; no root-cause change |

### Second fixer pass verification (2026-12-30)

- Working tree: `make lint` and `make typecheck` clean; `make test-py` 1,077 passed, 7 skipped,
  coverage 98.15 %; `make test-web` 207 passed; `pnpm build` (apps/web) succeeds.
- Clean copy (`git ls-files -co --exclude-standard`, derived caches cloned, compose project
  `tg-p3r`, ports 55650 / 59650 / 59651 / 58650 / 53650): lint and typecheck clean; `make test-py`
  1,077 passed, 7 skipped, coverage 98.18 %; `make test-web` 207 passed; `make up`; `make seed`
  with `SEED_ORIGINALS=0` loaded 4,447 items (`[seed] done in 13.8s`); `make e2e`: 97 passed,
  9 skipped, 0 failed (4.5 min), visual baselines unchanged; `make eval-smoke`: 528 sessions,
  0 errors, `total=5.6s`, the documented synthetic-bundle pattern (vs `random` pass; `bayes_bt`,
  `multifacet`, `hybrid` vs `popularity` fail). Torn down with `down -v --rmi local` (0
  containers, volumes or images left); copy deleted. Load stayed below 6.

## Gate verification (2026-12-30)

- Working tree: `make lint` (ruff, ruff format, eslint) and `make typecheck` (mypy --strict,
  tsc) clean; `make test-py` 1,067 passed, 7 skipped (opt-in integration tests), coverage 98.15 %
  (threshold 85 %); `make test-web` 207 passed; `next build` succeeds; `make api-client` run
  twice gives the same `schema.d.ts`.
- Clean copy (`git ls-files -co --exclude-standard`, compose project `tg-p3g`, ports 55630 /
  59630 / 59631 / 58630 / 53630): `make up`; `make seed` with `SEED_ORIGINALS=0` loaded 4,447
  items (`[seed] done in 28.3s`); `make e2e` on the real stack: 97 passed, 9 skipped, 0 failed
  (desktop and mobile Chromium, 4.4 min), visual baselines unchanged; `make eval-smoke`: 528
  sessions, 0 errors, `total=5.6s`, with the documented synthetic-bundle pattern (vs `random`
  gates pass; `bayes_bt`, `multifacet`, `hybrid` vs `popularity` fail, as in
  `docs/eval/README.md`). Torn down with `down -v --rmi local`; copy deleted.
