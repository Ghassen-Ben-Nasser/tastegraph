# ADR-0006: Real-time vs offline vs background split

- **Status:** Accepted (latencies re-measured with the real strategies in Phase 2 and on the target host in Phase 7)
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
   - This covers the math only. DB state read/write, event insert, JSON (de)serialisation of the state and HTTP overhead come on top and are **TBD (measured in Phase 2 via the API's per-request latency histogram, and in Phase 3 under the k6/Locust load test)**.
2. **EIG dominates next-pair selection**, about 6.1 of 8.4 ms at d = 128. It scales roughly with d² (1.82 ms at d = 64), and full-catalog posterior variance scales with N (13.6 ms at 50k). The PCA dimension ablation (ADR-0004) therefore also has a latency side. Both 64 and 128 fit the budget easily.
3. **Multithreaded BLAS made tail latency worse, not better**, for these small matrices:
   - default-threads p95 for `posterior_var` 5.33 ms against 2.08 ms single-threaded (10k).
   - `next_pair_total` at 50k: 53.65 ms against 26.63 ms.
   - Hence the "pin BLAS to 1 thread per worker" rule above.
4. **The host will be slower than an M3 Pro core.** The target is a small shared-vCPU VM (ADR-0009). The slowdown factor is **TBD (measured in Phase 7 by running this same script on the chosen host)**. The roughly 13× margin on next-pair (120 / 9.34) is what lets us accept that risk now.

## Consequences

- **Positive:**
  - The interaction loop is synchronous and simple: no queue, no worker, no polling, read-your-writes consistency for the session.
  - The eval harness calls exactly the same functions offline.
- **Negative:**
  - The API process is stateful in memory (the `CatalogView`), so it needs a long-lived process, not per-request serverless (ADR-0009).
  - Re-embedding needs the version-flip procedure above instead of an in-place update.
  - CPU-heavy requests block an event-loop worker for about 10 ms. Strategy calls run in a threadpool (`anyio.to_thread`), or the workers are sized so one slow request can't starve health checks. Owner: backend agent.
- **Follow-ups:** Phase 2 replaces this synthetic benchmark with the real strategy implementations (`packages/eval` latency metric) and records the API p50/p95 per endpoint and per strategy in `docs/perf.md`.

## References

- Houlsby et al., "Bayesian Active Learning for Classification and Preference Learning" (BALD), arXiv:1112.5745, 2011
- MacKay, "The evidence framework applied to classification networks" (Laplace approximation), Neural Computation 1992
- Carbonell & Goldstein, "The use of MMR, diversity-based reranking…", SIGIR 1998
- Benchmark script: `scripts/bench/per_request_bench.py`; raw results: `scripts/bench/results/per_request_{default,1thread}.json`
- ADR-0003 (in-process catalog matrix), ADR-0008 (thumbnails offline), ADR-0009 (long-lived API host)
