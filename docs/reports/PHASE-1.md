# Phase 1 report: vertical slice

**Date:** 2026-12-29 · **Plan days:** 2–3 · **Status:** done, gate passed

## What was built

One working path from end to end: ABO data, the pipeline, SigLIP 2 embeddings, the Rocchio+MMR strategy, the API (Postgres + pgvector), the swipe UI, and recommendations.

- **Pipeline** (`services/pipeline`) has six cached stages:
  - **ingest:** the ADR-0001 funnel.
  - **images:** 256 px AVIF/WebP, blur placeholder, pHash.
  - **embed:** SigLIP 2 on MPS, plus a zero-shot "is this a product" score.
  - **dedupe:** removes non-products and near-duplicates.
  - **project:** PCA-64, UMAP and 48 k-medoids.
  - **load:** an idempotent upsert, the HNSW index, and LocalFS or S3 media.

  `make seed` downloads ABO if it is missing, checks the SHA-256 of both archives, and fills the database. A second run is all cache hits.
- **ML** (`packages/ml`): `rocchio_mmr` (strategy A) and the `popularity` proxy baseline. Both implement the frozen Strategy protocol.
- **API** (`services/api`):
  - Endpoints: sessions, next, events, recommendations, progress, profile, and `PATCH /profile` (edits and undo).
  - Events are append-only. Retries are safe through idempotent replay, and concurrent writes use optimistic concurrency with jittered backoff.
  - Body limit, rate limits, and 401 for unknown sessions.
- **Web** (`apps/web`): landing page, a swipe deck (drag, keyboard and touch, undo, intent chips) and a recommendations grid with "Why this?". It follows `docs/DESIGN.md`.

## Measured numbers (reproducible)

| What | Value | Command / source |
|---|---|---|
| 1k slice: pipeline result | 1,000 in → 976 kept (6 non-product, 18 near-duplicates removed) | `time make seed`, clean clone 4 (`docs/qa/phase1/README.md`) |
| `make seed` from cold | 2 m 33.6 s wall (147.9 s inside the process) | same |
| `make up` from a clean clone | 25.3 s (Docker cache warm) | `time make up` |
| SigLIP 2 embedding | 12.55 ms/image on MPS (48.6 ms on CPU) | seed.log stage timers, `docs/data/pipeline_report.md` |
| Whole capped catalog | 6,440 in → 5,624 kept | `tastegraph-pipeline seed --limit 0` (pipeline report) |
| Strategy latency, synthetic 10k×768, p95 | pair 3.69 ms · grid9 7.32 ms · recommend24 2.20 ms | `packages/ml/benchmarks` (re-measuring on an idle machine is deferred, ML-8) |
| Tests | 478 Python passed / 4 opt-in skipped, coverage 99.76 % · 70 vitest · Playwright 6 passed / 2 skipped by design (desktop + mobile, real stack) | `make test-py`, `make test-web`, `pnpm exec playwright test` |

These figures came from the clean-clone gate run while the machine was busy with other work. Re-measure on an idle machine before quoting them externally.

## Review loop

There were four independent reviewers (correctness, security, ML method and UX) with **41 findings**: 11 major and 30 minor. All are tracked in `docs/review/phase1-findings.md`.

- **All 11 majors are fixed.** Each has a regression test, and each test was mutation-checked: putting the bug back makes the test fail. The most important ones:
  - **C1:** a retry rebuilt `client_ts`, so a swipe could be counted twice. Now the body is frozen once per action.
  - **C2:** Undo always failed against the real API. `PATCH /profile` is now implemented.
  - **SEC-01/02/03:** ports bind to localhost only, images are pinned by digest, the body limit is in place, and the client IP comes from the right of X-Forwarded-For.
  - **ML-1:** the popularity baseline was a strawman. It now serves a round robin over clusters.
  - **ML-2:** a pair choice no longer counts as a like. It is now a pairwise difference term.
  - **UX-01..04:** empty frames, broken undo, upscaled images and lost focus.
- **19 minors are fixed or partly fixed. 11 are deferred to Phase 2, each with its reason:**
  - catalog re-run items: ML-4/5/6, C7, UX-08/09/13;
  - ML-8 needs an idle machine;
  - UX-11/12 need layout QA on devices.
- **The adversarial verifier** passed the gate. It raised 4 minors (two tests that didn't discriminate, a seed wall-time discrepancy, a stale doc). All 4 were fixed and verified again with mutation checks.

## My own checks before committing

- `make lint` and `make typecheck` (mypy strict on 42 + 18 files, tsc): clean.
- `make test-py`: 478 passed. `make test-web`: 70 passed. `next build`: OK.
- Case-insensitive grep for the client name over all tracked and untracked files: 0 hits.
- No secrets staged. `data/` is ignored. No project containers are left running.

## Open risks / carried into Phase 2

- One verifier run of `make seed` took 13 m 17 s wall against 184 s inside the process. It could not be reproduced (the next run took 2 m 34 s), and the cause is unknown. The machine was loaded at the time.
- The pipeline report's slice statistics (PCA variance, cluster sizes) still come from the earlier 965-item run. They are marked as such and need re-measuring (ML-5).
- `GET /v1/catalog/map` is not served yet (404), so the landing "salon hang" is hidden. Phase 2.
- The resume token is in localStorage and the full CSP is not done (SEC-08, partly fixed). Phase 2/5.

## Next: Phase 2 (full build, days 4–7)

- DINOv2 and the hybrid embedding.
- Scale to the ~5.6k catalog, with high-resolution originals fetched per file from the ABO S3 bucket. Check the total against the 20 GB limit first.
- Strategies B (Bayesian Bradley–Terry + Laplace/EIG/Thompson), C (multi-facet) and the hybrid.
- Stage 2 pairwise and Stage 3 grid UIs, the editable taste profile with the UMAP map, the Lab mode switcher, and the evaluation harness with real numbers on the Evaluation page.
- The deferred Phase 1 minors.
