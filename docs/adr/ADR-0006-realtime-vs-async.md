# ADR-0006: Real-time vs offline vs background split

- **Status:** Accepted (latencies re-measured with the real strategies in Phase 2 and Phase 3, and locally on the current build in Phase 7; on the target host: TBD, after deployment)
- **Date:** 2026-12-29

## Context

The brief sets server-side budgets of **next-item selection p95 < 120 ms** and **recommendations p95 < 300 ms** (brief §1.2). It also says "all embeddings and projections offline; per-interaction posterior updates in-process in the API (closed-form / few Newton steps — milliseconds)". We need to decide what runs where, and to back the "milliseconds" claim with measured numbers before the strategies exist. The benchmark below simulates the hot-path math with numpy/scipy only, the same dependencies `packages/ml` is allowed.

## Options considered

1. **Everything per request**, including embedding images on demand. Rejected: model inference (SigLIP/DINOv2 on CPU) would dominate latency, and it needs torch in the API image.
2. **Everything async** (queue + worker computes the next item after each event, the client polls). Rejected: it adds a queue, a worker and eventual consistency to a loop that has to feel instant, and the math is cheap (measured below).
3. **Three tiers (chosen):** offline batch / per-request in-process / background jobs.

## Decision

| Tier | Where | Work |
|---|---|---|
| **Offline (batch, `services/pipeline`, Typer CLI, run by `make seed` / CI artifacts)** | Developer machine (M3 Pro, MPS) or a one-off job; never in the API | Ingest + cleaning (ADR-0001), image embeddings for SigLIP-family and DINOv2 (ADR-0002) plus the held-out eval model (ADR-0007), L2 normalisation, PCA bases per model version (d ≈ 64–128, chosen by ablation), UMAP 2-D coordinates, k-medoids coverage set / clusters, zero-shot text-probe label vectors for facet naming, thumbnails + blur placeholders (ADR-0008), load into Postgres (`items`, `item_images`, `embeddings`, `projections`) |
| **Per-request, in-process (API, synchronous, inside the request)** | API process, from the in-memory `CatalogView` (ADR-0003) | `update` (Laplace/Newton refit or Rocchio vector update), `select_next` (coverage / EIG pairs / grid slots with exploration), `recommend` (Thompson sample, full-catalog scoring, MMR/DPP re-rank), `profile` (facets, confidence), "because you liked" nearest-liked lookup, profile edits (they are events). One state read + one optimistic-concurrency write + one event append per interaction. |
| **Background / async (not on the request path)** | Separate worker (CLI job or a scheduled container); no queue infra needed for the demo | Re-embedding backfill when a new model version is added (write rows with the new `model_version`, build its HNSW index, then flip the active version, so there is no downtime); re-projection (UMAP/PCA) for a new version; full `make eval` (minutes, CI and dev only); report/chart generation; session/event retention cleanup; HNSW `REINDEX` if needed |

Rules:

- The API **never imports torch** or any model. It only reads precomputed arrays. That keeps the image small and cold start fast (load the matrices only).
- Query-by-text (if ever added) would need the text tower at request time. It is out of scope and would need an ADR amendment.
- Switching the active model version is an explicit admin action. The API reloads its `CatalogView` atomically (build the new view, then swap the reference). In-flight sessions keep the version recorded on their `sessions.embedding_model` row. Sessions on an inactive version are either served from a still-loaded old view or migrated. The default is to keep both loaded during the backfill window.
- BLAS threads are pinned to 1 per worker process (`OPENBLAS_NUM_THREADS=1`, `VECLIB_MAXIMUM_THREADS=1`, `OMP_NUM_THREADS=1`), and concurrency comes from processes/async I/O. See measurement observation 3 for why.

## Measurements

Command (machine as in ADR-0003: Apple M3 Pro, Python 3.12.5, numpy 2.6.0, scipy from `uv run --with scipy`; unrelated containers were running in the background):

```bash
uv run --no-project --with numpy --with scipy python -I scripts/bench/per_request_bench.py \
  --out scripts/bench/results/per_request_default.json
VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  uv run --no-project --with numpy --with scipy python -I scripts/bench/per_request_bench.py \
  --label 1thread --out scripts/bench/results/per_request_1thread.json
```

Each operation is run 1000 times after 30 warm-up calls. The data are synthetic: catalog Z is N × d, L2-normalised, float64 except where noted, with 40 "seen" items excluded. Operations (see the script docstring):

- `score_topk`: float32 `Z @ w`, exclusion mask, top-50.
- `thompson`: Cholesky of the 128 × 128 posterior precision, triangular solve for the sample, full-catalog score, top-50.
- `laplace_update`: 5 Newton steps of the logistic/Bradley–Terry MAP over `n_events` difference vectors, Gaussian prior.
- `posterior_var`: diag(Z Σ Zᵀ) for all items.
- `eig_200_pairs`: BALD expected information gain for 200 candidate pairs, 32 MC samples.
- `mmr_24_of_500`: MMR picks 24 of the top-500.
- `next_pair_total`: update + Σ + UCB over all items + top-50 + EIG over 200 pairs + argmax.
- `recs_total`: Thompson + top-500 + MMR 24 + nearest-liked lookup.

### Results, single BLAS thread (`per_request_1thread.json`), p50 / p95 ms

| Operation | N = 10k, d = 128, 40 events | N = 10k, d = 128, 200 events | N = 10k, d = 64, 40 events | N = 50k, d = 128, 40 events |
|---|---|---|---|---|
| score_topk (10k × 128 matvec + top-50) | 0.073 / 0.079 | 0.091 / 0.097 | 0.077 / 0.085 | 0.838 / 1.114 |
| thompson (Cholesky 128-d sample + score + top-50) | 0.238 / 0.297 | 0.281 / 0.341 | 0.191 / 0.238 | 1.447 / 2.026 |
| laplace_update (5 Newton steps) | 0.408 / 0.419 | 0.630 / 0.684 | 0.222 / 0.230 | 0.545 / 0.611 |
| posterior_var (all items) | 1.727 / 2.077 | 1.640 / 1.889 | 0.784 / 0.896 | 13.599 / 16.755 |
| eig_200_pairs | 6.116 / 6.364 | 6.247 / 6.829 | 1.819 / 2.022 | 7.910 / 8.762 |
| mmr_24_of_500 | 0.713 / 0.811 | 0.724 / 0.900 | 0.533 / 0.611 | 2.534 / 3.310 |
| **next_pair_total** | **8.441 / 9.343** | **8.707 / 9.647** | **2.903 / 3.348** | **23.546 / 26.627** |
| **recs_total** | **0.921 / 1.105** | **0.927 / 1.137** | **0.681 / 0.769** | **3.289 / 4.074** |

### Results, default threads (`per_request_default.json`), selected p50 / p95 ms

| Operation | N = 10k, d = 128, 40 events | N = 50k, d = 128, 40 events |
|---|---|---|
| posterior_var | 1.602 / **5.332** | 13.463 / 16.164 |
| mmr_24_of_500 | 0.701 / 1.109 | 3.063 / **20.357** |
| next_pair_total | 8.408 / 9.608 | 23.233 / **53.650** |
| recs_total | 0.903 / 1.185 | 3.008 / 4.619 |

### Observations

1. **Budgets are met with a wide margin** at the target scale (10k items, d = 128):
   - next-pair p95 **9.34 ms** against a 120 ms budget.
   - recommendations p95 **1.11 ms** against a 300 ms budget.
   - Even at 50k items, next-pair p95 is 26.63 ms (single thread).
   - This covers the math only. DB state read/write, event insert, JSON (de)serialisation of the state and HTTP overhead come on top and were measured end to end in Phase 3 under a k6 load test: see *Phase 3 re-measurement* below and [docs/perf.md](../perf.md).
2. **EIG dominates next-pair selection**, about 6.1 of 8.4 ms at d = 128. It scales roughly with d² (1.82 ms at d = 64), and full-catalog posterior variance scales with N (13.6 ms at 50k). The PCA dimension ablation (ADR-0004) therefore also has a latency side. Both 64 and 128 fit the budget easily.
3. **Multithreaded BLAS made tail latency worse, not better**, for these small matrices:
   - default-threads p95 for `posterior_var` 5.33 ms against 2.08 ms single-threaded (10k).
   - `next_pair_total` at 50k: 53.65 ms against 26.63 ms.
   - Hence the "pin BLAS to 1 thread per worker" rule above.
4. **The host will be slower than an M3 Pro core.** The target is a small shared-vCPU VM (ADR-0009). The slowdown factor is **TBD (measured in Phase 7 by running this same script on the chosen host)**. The roughly 13× margin on next-pair (120 / 9.34) is what lets us accept that risk now.

### Phase 3 re-measurement (2026-12-30)

Re-run on the same Apple M3 Pro when the machine was quiet (1-min load average 3.72 at the start, 3.19 between runs, 2.55 at the end, `uptime`), numpy 2.5.5 (the lockfile pin), BLAS pinned to one thread. Raw output: `scripts/perf/results/bench/`.

```bash
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
uv run --no-project --with numpy --with scipy python -I scripts/bench/per_request_bench.py \
  --label 1thread --out scripts/perf/results/bench/per_request_1thread.json
uv run --frozen python packages/ml/benchmarks/bench_laplace.py
uv run --frozen python packages/ml/benchmarks/bench_strategies.py --repeats 50 --json \
  > scripts/perf/results/bench/strategies.json
```

**Synthetic hot-path math (`per_request_bench.py`, single BLAS thread), p50 / p95 ms.** Same operations as the tables above. These numbers replace the Phase 0 ones as the current figures; the Phase 0 tables stay for provenance (numpy 2.6.0, busier machine).

| Operation | N = 10k, d = 128, 40 events | N = 10k, d = 128, 200 events | N = 10k, d = 64, 40 events | N = 50k, d = 128, 40 events |
|---|---|---|---|---|
| score_topk | 0.059 / 0.062 | 0.072 / 0.074 | 0.081 / 0.084 | 0.400 / 0.422 |
| thompson | 0.183 / 0.222 | 0.192 / 0.234 | 0.146 / 0.188 | 0.764 / 0.914 |
| laplace_update | 0.353 / 0.359 | 0.503 / 0.527 | 0.183 / 0.188 | 0.406 / 0.414 |
| posterior_var | 1.127 / 1.139 | 1.150 / 1.170 | 0.606 / 0.657 | 8.583 / 9.635 |
| eig_200_pairs | 4.300 / 4.793 | 4.339 / 4.968 | 1.246 / 1.284 | 5.408 / 5.928 |
| mmr_24_of_500 | 0.479 / 0.549 | 0.500 / 0.542 | 0.387 / 0.430 | 1.311 / 1.423 |
| **next_pair_total** | **6.047 / 6.270** | **6.170 / 6.705** | **2.022 / 2.089** | **14.611 / 16.361** |
| **recs_total** | **0.649 / 0.709** | **0.690 / 0.795** | **0.502 / 0.549** | **1.660 / 1.889** |

**ML-8: Laplace update (`bench_laplace.py`, the ADR-0004 table), numpy 2.5.5:**

```
python=3.12.5 numpy=2.5.5 scipy=1.18.1 machine=arm64 system=Darwin
    d  n_obs  steps   p50 ms   p95 ms   p99 ms     |grad|
   32     40      5    0.169    0.173    0.181   3.99e-16
   64     40      5    0.202    0.216    0.453   6.35e-16
  128     40      5    0.405    0.417    0.425   5.27e-16
```

The p95s are 12–19 % below the numpy 2.6.0 table in ADR-0004 (0.196 / 0.250 / 0.517 ms), with the same gradient norms, so the pinned numpy does not slow the fit down. ADR-0004's table can cite these as its numpy 2.5.5 figures.

**Real strategies (`bench_strategies.py --repeats 50`, 24-interaction session, cold state copy; N = 1k / 5k / 10k, D × d = 768 × 64, 768 × 128, 1536 × 64, 1536 × 128).** Worst p95 over the grid, by strategy, ms (config; p50):

| strategy | worst `select_next` p95 | worst `recommend n=24` p95 | worst `update+refit` p95 |
|---|---|---|---|
| random | 0.5 (swipe, 10k, 768 × 64) | 0.5 | 0.0 |
| popularity | 2.1 (pair, 10k, 768 × 128) | 2.5 | 0.0 |
| rocchio_mmr | 18.8 (grid, 10k, 1536 × 64; p50 12.7) | 3.2 | 0.2 |
| bayes_bt | 6.1 (grid, 10k, 1536 × 128; p50 4.4) | 2.5 | 1.0 |
| multifacet | 16.2 (grid, 10k, 1536 × 64; p50 15.2) | 11.0 (10k, 1536 × 64) | 3.9 |
| hybrid | 14.8 (grid, 10k, 1536 × 128; p50 13.6) | 30.1 (10k, 1536 × 128; p50 26.5) | 4.4 |

On the quiet machine every worst case is far lower than the Phase 2 run on a busy machine (ADR-0004: `hybrid` 77.4 / 87.5 ms, load 9.6–15.9), which supports that run's reading that the tail came from contention.

**Inside the API, under load (closes observation 1's TBD).** k6 drove 50 concurrent simulated sessions through the full journey (create, 10 swipes, 12 pairs, a 3 × 3 grid, recommendations, an explanation, the profile, the catalog map, one profile edit, recommendations again) against the compose stack: one uvicorn worker, BLAS pinned, 4,447-item catalog, `hybrid` 1,536-d embedding space. Client-side p95, ms (full tables, resources and commands in [docs/perf.md](../perf.md)):

| Run (5 min steady, ~36 req/s) | next (swipe / pair / grid) | event + next selection (swipe / pair / grid) | recommendations n=24 |
|---|---|---|---|
| strategy `bayes_bt` (served default) | 11.3 / 12.4 / 14.3 | 16.5 / 20.0 / 14.2 | 18.1 |
| strategy `hybrid` | 11.0 / 12.6 / 17.5 | 20.0 / 23.4 / 17.8 | 34.4 |

Both runs are well inside the 120 ms / 300 ms budgets, with 0 errors. In a saturation run (same 50 sessions with almost no think time, ~197 req/s, `hybrid`) the single worker reached ~95 % of one core and the pair-event p95 rose to 121.3 ms, just over the budget; with `TASTEGRAPH_WORKERS=4` the same load gave a pair-event p95 of 35.1 ms. So the limit is the single process's CPU, not Postgres (≤ 27 % CPU, ≤ 2 active connections). Size the worker count to the host's cores (each worker holds its own ~440 MiB catalog copy, ADR-0003); observation 4's host slowdown factor stays **TBD (after deployment)**.

## Consequences

- **Positive:**
  - The interaction loop is synchronous and simple: no queue, no worker, no polling, read-your-writes consistency for the session.
  - The eval harness calls exactly the same functions offline.
- **Negative:**
  - The API process is stateful in memory (the `CatalogView`), so it needs a long-lived process, not per-request serverless (ADR-0009).
  - Re-embedding needs the version-flip procedure above instead of an in-place update.
  - CPU-heavy requests block an event-loop worker for about 10 ms. Strategy calls run in a threadpool (`anyio.to_thread`), or the workers are sized so one slow request can't starve health checks. Owner: backend agent. Done in Phase 5 (amendment below, review SEC-P4-01).
- **Follow-ups:** Phase 2 replaces this synthetic benchmark with the real strategy implementations (`packages/eval` latency metric) and records the API p50/p95 per endpoint and per strategy in `docs/perf.md`.

## Amendment 2026-12-30 (Phase 5, api): strategy work off the event loop (SEC-P4-01)

Before this change, `profile`, `explanation`, Lab diagnostics, edits, replays and the first
replay of a cold session ran their numpy work on the event loop. A client looping on one
session's `GET …/profile` therefore stalled every other request of that worker. Changes
(`services/api/src/tastegraph_api/compute.py`, `service.py`, `insights.py`, `middleware.py`):

- **Thread pool with admission control.** Every strategy call runs in a per-process
  `ComputePool`: init, select, update, recommend, profile, diagnostics, load and replay.
  - Size: `TASTEGRAPH_STRATEGY_WORKERS`, default 4. It admits at most workers +
    `TASTEGRAPH_STRATEGY_QUEUE` (default 16) calls; the next one gets 503 `unavailable` with
    `Retry-After: 1`.
  - The request's contextvars (logging fields) are copied into the worker. numpy releases the
    GIL inside BLAS, which is why threads help here.
  - The Lab compare keeps its own pool (`LAB_WORKERS`), and the catalog assembly at load runs in
    `asyncio.to_thread`.
- **One request per session at a time.** A per-process lock is taken for every session
  endpoint. Requests of one session queue behind each other, so a hammered session uses at most
  one worker. Past `TASTEGRAPH_SESSION_MAX_WAITERS` (16) waiting requests on one session, the
  answer is 429 with `Retry-After: 1`.
- **Work caps.**
  - `mode=grid` allows `k ≤ 12`, and `GridEvent.shown_ids` / `picked_ids` allow at most 12
    (was 48).
  - A session holds at most `TASTEGRAPH_MAX_SESSION_EVIDENCE` (default 500) interactions. That
    bounds every replay and every posterior, on top of the 2,000-row log cap.
- **Cost-aware rate limit.** A request that replays a log is charged one extra token per 200
  replayed events after it ran. The bucket may go negative, down to minus the burst.

**Measured.**
- Script: `services/api/scripts/loop_blocking.py`, run against `uv run python -m tastegraph_api`
  on this M3 Pro.
- Setup: one uvicorn worker, BLAS pinned to one thread, rate limiting off, `bayes_bt`, and a
  synthetic `dev_seed` catalog of 4,447 × 768-d items.
- Load: 3 client threads loop on `GET …/profile` of one heavy session. The main thread probes
  `/v1/health` and a second session's `GET …/next` (its pending selection) every 20 ms, for 20 s.
- The 1-minute load average was 1.9 to 4.8 during the runs.
- "Before" is the api and ml source of `13d3c88`, run the same way.

All values are p50 / p95 / max in ms. Every response was 200.

| heavy session | build | `/v1/health` | bystander `GET …/next` | heavy `GET …/profile` |
|---|---|---|---|---|
| 500 swipes | before (`13d3c88`) | 2.18 / 19.6 / 31.03 | 18.05 / 45.64 / 59.78 | 14.65 / 39.17 / 56.86 |
| 500 swipes | after | 0.57 / 6.22 / 34.05 | 5.96 / 9.43 / 38.38 | 18.79 / 43.9 / 64.73 |
| 500 swipes (repeat) | after | 0.58 / 8.69 / 36.99 | 5.98 / 8.91 / 33.96 | 18.53 / 43.56 / 71.57 |
| 1,500 swipes (1,900 asked; the old 2,000-row log cap stopped it) | before | 4.92 / 27.16 / 41.5 | 29.53 / 62.51 / 75.76 | 35.93 / 69.38 / 91.56 |
| 93 grids of k = 48 | before | 47.42 / 76.98 / 97.45 | 52.78 / 125.25 / 214.13 | 119.82 / 144.12 / 205.69 |
| 93 grids of k = 12 + 407 swipes (the new cap) | after | 0.84 / 15.17 / 35.19 | 7.8 / 13.98 / 44.77 | 41.52 / 70.65 / 116.98 |

Notes on the table:
- In the after build, a k = 48 grid is refused with 422, and the heaviest session the caps allow
  is the last row.
- The idle `/v1/health` p50 was 0.31 to 0.47 ms in every run.
- The remaining tail (a 34 to 37 ms max) is most likely GIL contention between the event loop
  and the strategy threads. This was not measured separately.
- The unit-level regression test is
  `test_phase5_fixes.py::test_sec_p4_01_a_hammered_session_does_not_block_the_event_loop`. It
  uses a strategy double that sleeps for 150 ms per profile or recommend call. It fails with the profile computed
  inline and passes with the pool.

## References

- Houlsby et al., "Bayesian Active Learning for Classification and Preference Learning" (BALD), arXiv:1112.5745, 2011
- MacKay, "The evidence framework applied to classification networks" (Laplace approximation), Neural Computation 1992
- Carbonell & Goldstein, "The use of MMR, diversity-based reranking…", SIGIR 1998
- Benchmark script: `scripts/bench/per_request_bench.py`; raw results: `scripts/bench/results/per_request_{default,1thread}.json`
- ADR-0003 (in-process catalog matrix), ADR-0008 (thumbnails offline), ADR-0009 (long-lived API host)
