# ADR-0003: Vector store — pgvector as system of record, in-process exact numpy scoring on the hot path

- **Status:** Accepted (re-check with real SigLIP/DINOv2 embeddings in Phase 2; see "Follow-ups")
- **Date:** 2026-12-29

## Context

Every strategy (ADR-0004) needs scores over the **whole catalog** on each request, not just a top-k:

- Thompson-sampled recommendations (Strategy B) score every item under a sampled weight vector.
- EIG pair selection needs posterior means/variances for the candidate pool.
- Multifacet allocation (C) scores per facet.
- MMR/DPP re-ranking needs item–item similarities among candidates.
- The "similar items" / "because you liked" explanation needs nearest neighbours of a few liked items.

The catalog is 3k–10k items (ADR-0001) in two embedding spaces: SigLIP-family (768-d expected) and DINOv2 base (768-d). We also want a margin up to 50k and 1024-d.

The brief's target architecture says "PostgreSQL 16 + pgvector with HNSW index" and "ANN retrieval in pgvector". The brief also says to measure rather than argue. This ADR measures.

## Options considered

1. **pgvector HNSW for all retrieval** (strategies call SQL with a query vector).
2. **In-process numpy brute force** over a matrix loaded at API start (exact), with pgvector only as storage.
3. **Hybrid:** pgvector is the system of record (embeddings table, versioned, backfillable). The API loads the active model version into a numpy matrix at startup (`CatalogView`, ADR-0005/frozen interfaces). All scoring runs in-process. The HNSW index is built and kept for ad-hoc SQL similarity and future scale, not on the request path.
4. **Dedicated vector DB** (Qdrant, Pinecone), compared qualitatively, no accounts:
   - **Qdrant:** self-host or managed. Strong filtering and quantisation, a good choice at ≥ 1M vectors or when payload-filtered ANN is the core workload. Here it would add a second stateful service next to Postgres (which we need anyway for sessions/events/state), plus a second source of truth for embeddings, and it still would not give full-catalog scores.
   - **Pinecone:** managed serverless only. It needs an account (stop-and-ask), adds network round-trips per query, and carries vendor lock-in. It also cannot do the per-request full-catalog matvec that Thompson/EIG need, so the API would still hold a local matrix.
   - Both solve a scale problem (millions of vectors) we do not have, at the cost of an extra moving part. Rejected for this catalog size. Revisit above roughly 1M items (see Consequences).

## Measurements

Machine:
- Apple M3 Pro (12 cores), 36 GB RAM, macOS 26.0.1 (`sysctl -n machdep.cpu.brand_string hw.memsize hw.ncpu` → `Apple M3 Pro`, `38654705664`, `12`).
- Python 3.12.5, numpy 2.6.0.
- Postgres 16.15 + pgvector **0.8.7** in Docker Desktop (VM: 12 CPUs, 7.65 GiB). Other unrelated containers were running on the host during the run, which adds some noise.
- The Postgres timings include a localhost TCP round-trip through the Docker Desktop VM (psycopg 3, binary vector type). That is roughly comparable to a same-region managed DB call; the numpy timings have no I/O.

Commands:

```bash
docker run -d --rm --name tg-day1-bench -e POSTGRES_PASSWORD=tg -p 55433:5432 --shm-size=2g \
  pgvector/pgvector:pg16 postgres -c shared_buffers=1GB -c maintenance_work_mem=2GB
uv run --no-project --with numpy --with 'psycopg[binary]' --with pgvector python -I \
  scripts/bench/vector_store_bench.py --out scripts/bench/results/vector_store.json
docker stop tg-day1-bench
```

Run wall time: `real 10m13.869s`. Raw output: `scripts/bench/results/vector_store.json`.

Setup:
- Synthetic L2-normalised float32 vectors.
- `uniform` = isotropic Gaussian (worst case, no structure). `clustered` = 64 Gaussian centres + noise (σ = 0.6 per dim before normalising), closer to real embeddings but still synthetic.
- Top-k with k = 50.
- 500 queries per configuration for numpy and HNSW. 200 queries for the seq-scan and filtered variants.
- HNSW: `m = 16, ef_construction = 64`, `vector_ip_ops` (inner product = cosine on normalised vectors), 2 parallel maintenance workers (default).
- Recall@50 is measured against exact numpy top-50.
- numpy queries apply an exclusion mask of 50 random "already seen" items, like the real hot path.

### numpy exact top-50 (with exclusion mask), in-process

| N | D | p50 ms | p95 ms | matrix MB (float32) |
|---|---|---|---|---|
| 1k | 768 | 0.032 | 0.036 | 2.93 |
| 5k | 768 | 0.136 | 0.209 | 14.65 |
| 10k | 768 | 0.627 | 0.800 | 29.30 |
| 50k | 768 | 3.333 | 4.333 | 146.48 |
| 1k | 1024 | 0.039 | 0.048 | 3.91 |
| 5k | 1024 | 0.405 | 0.562 | 19.53 |
| 10k | 1024 | 0.978 | 1.611 | 39.06 |
| 50k | 1024 | 4.819 | 6.588 | 195.31 |

(`uniform` rows. The `clustered` rows are the same within noise, e.g. 10k × 768: p50 0.704 / p95 1.089 ms. Recall is 1.0 by definition.)

### pgvector, `clustered` data (the more realistic synthetic case)

| N | D | seq-scan exact p50 / p95 ms | HNSW build s | index MB | table MB | ef=40 p50 / p95 ms, recall@50 | ef=100 p50 / p95, recall | ef=200 p50 / p95, recall | ef=100 + exclude 50 ids (iterative scan) p50 / p95, recall |
|---|---|---|---|---|---|---|---|---|---|
| 1k | 768 | 3.09 / 5.46 | 0.36 | 3.91 | 4.12 | planner used seq scan: 1.95 / 2.14, 1.00 | seq scan: 1.97 / 2.54, 1.00 | seq scan: 2.01 / 3.53, 1.00 | 3.02 / 6.51, 1.00 |
| 5k | 768 | 8.22 / 9.43 | 1.62 | 19.54 | 20.20 | 0.81 / 2.45, **0.555** (only 40 rows) | 1.66 / 3.51, 0.801 | 2.11 / 3.16, 0.947 | 2.16 / 3.18, 0.811 |
| 10k | 768 | 17.10 / 32.51 | 3.82 | 39.07 | 40.31 | 1.09 / 1.73, **0.415** (40 rows) | 1.72 / 3.03, 0.635 | 2.23 / 3.46, 0.824 | 2.63 / 4.31, 0.628 |
| 50k | 768 | 81.11 / 92.41 | 30.26 | 195.32 | 201.16 | 1.77 / 2.70, 0.225 (40 rows) | 2.40 / 4.03, 0.316 | 3.29 / 6.00, 0.408 | 3.38 / 5.98, 0.314 |
| 10k | 1024 | 20.29 / 24.88 | 4.73 | 78.13 | 53.55 | 1.22 / 1.97, 0.401 (40 rows) | 1.78 / 2.81, 0.630 | 2.71 / 4.23, 0.823 | 2.67 / 3.87, 0.641 |
| 50k | 1024 | 100.71 / 112.74 | 36.59 | 390.63 | 267.37 | 1.98 / 2.94, 0.220 (40 rows) | 2.48 / 4.17, 0.317 | 3.42 / 6.25, 0.414 | 4.03 / 7.04, 0.348 |

### pgvector, `uniform` data (worst case)

At 10k × 768: build 11.88 s, ef = 100 recall 0.455, ef = 200 recall 0.663 (p95 20.30 ms). At 50k × 768: build 112.04 s, ef = 200 recall 0.242. The full table is in the JSON.

### Observations (all from the run above)

1. **Exact numpy is faster than approximate pgvector at every size tested.** At 10k × 768 numpy p95 is 0.80 ms (exact). HNSW ef = 100 p95 is 3.03 ms at recall 0.635, and the pgvector exact seq scan p95 is 32.5 ms. Even at 50k × 1024, numpy p95 is 6.59 ms.
2. **HNSW recall@50 on these synthetic vectors is low** at the brief's default parameters:
   - 10k clustered: 0.415 / 0.635 / 0.824 for ef_search 40 / 100 / 200.
   - Synthetic high-dimensional Gaussians have much higher intrinsic dimension than real image embeddings, so this likely **understates** real-data recall. The real-data figure is **TBD (measured in Phase 2 on SigLIP/DINOv2 vectors)**.
   - Either way, approximate top-k is unacceptable as input to the eval harness: missed true neighbours would silently distort P@10 / NDCG.
3. **`hnsw.ef_search` < LIMIT caps the result count.** With ef_search = 40 and LIMIT 50, every query returned **40 rows** (`rows_returned_min = 40`). This is a footgun to document: always set `ef_search ≥ k`.
4. **At N = 1k the planner ignores the HNSW index** (`uses_hnsw_index = false` in the JSON) and seq-scans, which is correct and fine.
5. **Filtering with `hnsw.iterative_scan = relaxed_order`** (pgvector ≥ 0.8) returned a full 50 rows in all queries (`short_results = 0`). Recall is similar to unfiltered at the same ef.
6. **Memory is a non-issue in-process:**
   - Two models × 10k × 768 × float32 = 58.6 MB (2 × 29.30 MB from the table).
   - The PCA-reduced 10k × 128 float64 matrices add about 9.8 MB each (10,000 × 128 × 8 B, computed, not measured).
   - HNSW index size is 1–2× the raw vector size (39.07 MB index for 10k × 768 against a 29.30 MB matrix; 78.13 MB for 10k × 1024 against 39.06 MB).
7. **HNSW build time** is seconds at our scale (3.8 s for 10k × 768 clustered). It does not drive the decision, but it matters for the re-embedding backfill (ADR-0006).

## Decision

**Option 3 (hybrid), decided by the numbers above.**

- **PostgreSQL 16 + pgvector is the system of record** for embeddings: `embeddings(item_id, model, model_version, dim, vec vector(dim), created_at)`, `unique(item_id, model, model_version)`. Versioning plus a backfill job allows re-embedding without downtime (ADR-0006).
- **The hot path is in-process and exact.** At startup (and on an explicit "activate model version" signal), the API loads, for each active `(model, model_version)`, one L2-normalised float32 matrix plus the PCA/UMAP/cluster arrays into an immutable `CatalogView` shared by all requests.
  - Every strategy call (`select_next`, `recommend`, `profile`) and the "similar items" / "because you liked" endpoints use numpy exact scoring.
  - Measured cost at the target scale: < 1 ms p95 for a 10k × 768 top-50.
- **An HNSW index is still created** (`vector_ip_ops`, `m = 16, ef_construction = 64`), on the embeddings table filtered per model version (partial index per active version, or an expression/cast index; the schema owner decides the mechanics). It is used for ad-hoc SQL similarity (ops, notebooks, data-quality near-duplicate checks in the pipeline) and as the documented scale-out path. The API sets `hnsw.ef_search ≥ k` (at least 100) and `hnsw.iterative_scan = relaxed_order` whenever it queries it.
- **No dedicated vector DB.**

This is a conscious deviation from the brief's "ANN retrieval in pgvector" for the request path. Full-catalog scoring is required anyway by Thompson/EIG, and at ≤ 50k items exact scoring is both faster and correct.

## Consequences

- **Positive:**
  - Exact, deterministic scores, which the eval harness and the Hypothesis determinism tests need.
  - Fewer DB round-trips per request: one state read/write, no vector query.
  - Identical scoring code in eval (offline) and API (online), so the simulation results transfer.
  - pgvector still gives versioned storage, joins with metadata, and an index for SQL users.
- **Negative / risks:**
  - The API process holds the catalog in RAM. That is about 60–200 MB at our sizes (measured matrix sizes above), so the API host needs ≥ 512 MB and preferably 1 GB (ADR-0009).
  - Each worker process holds its own copy unless it is loaded via `mmap` of a `.npy` snapshot. Use 1–2 Uvicorn workers, or mmap. This also makes **serverless functions a poor fit**: every cold start would reload the matrix from Postgres.
  - Startup must load the matrices before readiness passes. The `/readyz` endpoint gates on `CatalogView` loaded.
  - The approach stops scaling around the point where an exact matvec exceeds the latency budget. The measurement shows 6.6 ms p95 at 50k × 1024, so extrapolating linearly, about 1M items would cost on the order of 100+ ms (an **estimate, not measured**). Above that, move retrieval to HNSW (or Qdrant) for candidate generation (top ~2k) and keep exact re-scoring in-process.
- **Follow-ups:**
  - Re-run the recall measurement on the real SigLIP/DINOv2 matrices (Phase 2, pipeline + this script pointed at the real `embeddings` table). Record whether HNSW recall@50 at ef = 100/200 is good enough for the "similar items" SQL path.
  - Add the `ef_search ≥ k` rule to `docs/RUNBOOK.md` (owner: orchestrator).

## References

- pgvector README (HNSW parameters, `hnsw.ef_search`, iterative index scans added in 0.8.0): https://github.com/pgvector/pgvector
- Malkov & Yashunin, "Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs", IEEE TPAMI 2018 / arXiv:1603.09320
- Qdrant documentation: https://qdrant.tech/documentation/ ; Pinecone documentation: https://docs.pinecone.io/ (qualitative comparison only, no accounts created)
- Benchmark script: `scripts/bench/vector_store_bench.py`; raw results: `scripts/bench/results/vector_store.json`
