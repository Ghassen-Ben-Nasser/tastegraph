# Phase 2 report: full build

**Date:** 2026-12-30 · **Plan days:** 4–7 · **Status:** done. The verifier's one remaining major (UX2-07) was fixed in a second pass and the gate was re-run green.

## What was built
- **Data:** SigLIP 2, DINOv2 and a hybrid space (concatenation of both, 1,536-d, served). Held-out CLIP B/32 is computed for the eval bundle only and never reaches the database.
  - Leader-based dedupe (ML-4) and a calibrated zero-shot filter (ML-6).
  - Colour/size variants collapsed (UX-08). Curation rules remove off-brief items: pillows, bedding, lights, device stands.
  - Room-scene mains are replaced by a studio alternate photo, or the item is dropped (UX2-07).
  - High-resolution originals feed 512/1024 px variants.
  - One active projection per model (C7).
- **ML:** strategy B `bayes_bt` (Bradley–Terry, Laplace/IRLS, BALD/EIG pairs, Thompson grids), strategy C `multifacet` (facet birth, merge and prune, stable facet ids) and `hybrid`. All 6 strategies are registered.
- **Eval:** `packages/eval`.
  - Users: G1 attribute users, G2 held-out-CLIP users (the headline) and G3 in-space users (an upper bound), with fatigue, drift and position bias.
  - Reporting: paired bootstrap CIs plus cluster CIs, Holm correction, and 9 pre-registered gates.
  - A separate tuning split. The run is checkpointed and resumable, with a load guard.
  - Commands: `make eval`, `make eval-smoke`, `make eval-tuning`.
- **API:** every OpenAPI path is served:
  - pair and grid modes and stage orchestration;
  - multi-facet profile edits;
  - explanation, Lab (replaying the session into other strategies) and strategy switching;
  - the catalog map with ETag, and the eval report;
  - a per-session event cap and a retention purge.
- **Web:** Stage 2 pairs (both/neither), Stage 3 grid, stage interstitials, the taste-profile page (UMAP map, facet cards, edits, undo), recommendations with "why", Lab mode, the Evaluation page (real report, honest empty state), and srcset at 256/512/1024.

## Measured numbers (reproducible)
| What | Value | Source |
|---|---|---|
| Catalog | 6,381 ingested → **4,664 kept** (studio_white 4,030, studio_tinted 634, lifestyle 0; 717 shown with an alternate photo) | `make seed`, `docs/data/pipeline_report.md` |
| Clean-clone `make seed` (full catalog) | 404.7 s; 27,678 media objects | refix gate |
| Originals | 2.22 GB fetched (first pass), hi-res variants 553 MB | `tastegraph-pipeline originals` |
| `make eval` (final run) | 26 m 59 s wall, 6 workers, 0 errors, 9/9 gates pass | `docs/eval/report.json`, run key 2f7020f4f619 |
| G2 NDCG@24 after 40 interactions | **B 0.371**, C 0.337, hybrid 0.335, A 0.266, popularity 0.070, random 0.029 | `docs/eval/RESULTS.md` |
| hybrid − B, G2 | −0.036 [−0.045, −0.027] (cluster CI [−0.085, −0.001]) | `docs/eval/ANALYSIS.md` |
| Facet recovery, G2 multimodal users | hybrid 0.495, C 0.486, B 0.354 | same |
| Exploration 0.1 vs 0.5 (tuning split) | +0.095 to +0.120 G2 NDCG@24 | `make eval-tuning` |
| Tests | Python 964 passed / 7 opt-in skipped, coverage 98.17 % · vitest 185 · Playwright happy-path + full-flow, desktop + mobile, real stack | `make test-py`, `make test-web`, the gate |

## What the evaluation says
- Every learning strategy clearly beats the random and popularity baselines on held-out-model users.
- **B (Bayesian Bradley–Terry) ranks best.** C and the hybrid **recover multiple tastes better** and give more diverse lists.
- The hybrid currently behaves almost exactly like C: it differs by −0.002 on G2. So the evidence-based recommendation in `ANALYSIS.md` is to rank with B and show C's facets in the profile. The served default is still `hybrid`, pending a decision (see below).
- Known caveats are written up there:
  - simulated users are not people;
  - G3 is an upper bound;
  - the popularity baseline is a proxy;
  - C under-segments (388 of 500 multimodal G2 sessions end with too few facets);
  - facet confidence is poorly calibrated, so the UI shows it as low/medium/high.

## Review loop
- Four reviewers produced **50 findings: 15 major and 35 minor.** Four area fixers (api, ml-eval, pipeline, web) fixed every major, each with a mutation-checked regression test. A post-fix gate followed.
- The adversarial verifier failed the gate on UX2-07: off-brief items and room-scene photos in the grid.
- A second pass fixed it with curation rules plus studio alternate photos. It also fixed a flaky property test and a 3 px overflow of the Lab page on mobile, then re-ran `make seed`, `make eval` and the clean-clone e2e gate: all green.
- Tracker: `docs/review/phase2-findings.md`.

## My own checks before committing
- `make lint` and `make typecheck` (mypy strict on 64 + 22 files): clean.
- `make test-py`: 964 passed. `make test-web`: 185 passed. `next build`: OK.
- The first run had one failure, caused by a stale `__pycache__`. After clearing it, the test passes in isolation and in the full suite; the source was unchanged.
- Client-name grep over tracked and untracked files: 0 hits. No `tg-*` containers left. 14 GiB free disk.

## Open / carried forward
- **Decision for the user:** which strategy to serve by default. The options are `bayes_bt` (evidence-based) or `hybrid` (current), and whether to adopt exploration 0.1 (tuning split only).
- Phase 3:
  - C under-segmentation (a penalised split/merge criterion);
  - the visible near-duplicate threshold;
  - `score_parts` is null in explanations (P2-COR-05);
  - the ADR-0007 imputation sensitivity run;
  - a re-run of `make eval` at the committed SHA so `git_sha` is clean.
- Phase 5 cleanup: `report.json` and `results.json` are byte-identical aliases (about 8 MB duplicated); keep one.
