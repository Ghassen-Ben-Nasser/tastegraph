# Tastegraph architecture

Tastegraph learns a furniture aesthetic from a person's reactions to images: swipes, pairwise choices and grid picks. It turns that into an editable taste profile and recommendations.

This document maps the system: its components, how data flows offline and online, what a single swipe does end to end, and where it runs.

Every latency or size target below is a **target from the brief** unless a measurement and its command are cited. Measured numbers live in the ADRs, in `docs/perf.md` and in `docs/eval/report.json`. Anything not yet measured is marked **TBD (Phase N)**.

## 1. Components and where each package fits

```
tastegraph/
  apps/web/              Next.js App Router UI (swipe deck, pair chooser, grid, profile, recs, Lab)
  packages/api-client/   TS client generated from the API's OpenAPI (openapi-typescript + openapi-fetch)
  services/api/          FastAPI /v1 — sessions, events, profile, recs, Lab; persistence; metrics
  services/pipeline/     Offline Typer CLI — ingest, clean, embed, project, cluster, thumbnails, load
  packages/ml/           Pure preference-learning library (numpy + scipy only): strategies + math
  packages/eval/         Simulated designers, metrics, report + charts (imports packages/ml)
  infra/                 docker compose, Dockerfiles, deploy templates
  docs/                  ADRs, API contract (docs/api/openapi.yaml), evaluation, runbook
```

```mermaid
flowchart LR
  subgraph Browser
    WEB[apps/web<br/>Next.js + api-client]
  end
  subgraph Online
    API[services/api<br/>FastAPI /v1]
    ML[(packages/ml<br/>in-process strategies)]
    PG[(PostgreSQL 16<br/>+ pgvector)]
    OBJ[(Object storage<br/>local / MinIO / S3-R2 + CDN)]
  end
  subgraph Offline
    PIPE[services/pipeline<br/>Typer CLI]
    EVAL[packages/eval<br/>simulation harness]
    ABO[[ABO listings + images<br/>CC BY 4.0]]
  end
  WEB -- JSON /v1 --> API
  WEB -- image GETs --> OBJ
  API -- import --> ML
  API -- asyncpg --> PG
  PIPE -- reads --> ABO
  PIPE -- items, embeddings, projections --> PG
  PIPE -- thumbnails AVIF/WebP --> OBJ
  EVAL -- import --> ML
  EVAL -- report.json + charts --> DOCS[(docs/eval)]
  API -- serves report --> DOCS
```

Dependency rules. CI enforces them through import-linter or the equivalent; how is TBD (Phase 1).

- `packages/ml` depends only on numpy and scipy. It has no web, DB, torch or pydantic code. Strategies only ever see a `CatalogView`: item ids, the L2-normalised embedding matrix of **one** embedding space, PCA coordinates, UMAP xy, cluster labels, medoids and categories.
- `packages/eval` depends on `packages/ml` and never on the API or the DB. That way the strategies served live are byte-for-byte the strategies evaluated.
- `services/api` depends on `packages/ml`. It owns the DB schema (Alembic) and the HTTP contract.
- `services/pipeline` writes the DB and object storage. It shares no runtime with the API, only the schema.
- `apps/web` talks to the API only through the generated `packages/api-client`. There are no hand-written fetch types.

## 2. Offline vs online

| Concern | Where | Why |
|---|---|---|
| Ingest ABO metadata, clean (broken / low-res, pHash + cosine near-dup, zero-shot non-product filter, category balance), normalise metadata | **Offline** (pipeline) | Heavy and one-time. Each step's counts and thresholds go to `docs/data_report.md`. |
| Image embeddings (`google/siglip2-base-patch16-256` and `facebook/dinov2-base`, each 768-d, plus their 1,536-d hybrid; `laion/CLIP-ViT-B-32-laion2B-s34B-b79K` for eval ground truth only), L2-normalised, tagged with model + pinned revision | **Offline** (pipeline, local MPS) | GPU/MPS-bound. Never on the request path (ADR-0002, ADR-0006). |
| UMAP 2-D, PCA bases, k-medoids coverage set, per embedding version | **Offline** | Deterministic with seeds. Stored in `projections` / `projection_points`. |
| Thumbnail variants (AVIF/WebP) + blur placeholders | **Offline** | Write-once, immutable assets (ADR-0008). |
| Strategy `select_next` / `update` / `recommend` / `profile` | **Online, in-process** in the API | Closed-form or a few Newton steps on a matrix held in memory. Target is next-item p95 < 120 ms and recommendations p95 < 300 ms server-side. Measured: **TBD (Phase 2/3)**, reported in ADR-0006 and `docs/perf.md`. |
| Nearest-neighbour retrieval / scoring | **Online**: in-process exact numpy scoring over the whole catalog on the hot path; pgvector stays the system of record | Decided by measurement in ADR-0003. Every strategy needs whole-catalog scores, which HNSW top-k cannot give. HNSW indexes still exist for ad-hoc SQL and as the scale-out path (ADR-0005 §E). |
| Simulated-user evaluation | **Offline** (`make eval`) | Deterministic. Its output is committed, and the Lab page only reads it. |

At API start-up, the API loads every enabled embedding space into an immutable `CatalogView`: the embedding matrix, PCA coordinates, UMAP xy and clusters. `/v1/ready` reports `catalog: ok` only after that load. At the upper target size, the matrix is about 30.7 MB per space (arithmetic, not a measurement: 10,000 items × 768 dims × 4 bytes for float32, assuming 768-dim embeddings per ADR-0002). The exact memory footprint is **TBD (Phase 2)**.

### Data model (summary; full rationale in ADR-0005)

```mermaid
erDiagram
  items ||--o{ item_images : has
  items ||--o{ embeddings : "1 per (model, version)"
  projections ||--o{ projection_points : contains
  items ||--o{ projection_points : placed
  sessions ||--o{ strategy_states : "1 per strategy"
  sessions ||--o{ events : "append-only log"
  items {
    text id PK
  }
  embeddings { bigint id PK
    text model
    text model_version
    int dim
    vector vec }
  sessions { uuid id PK
    bytea resume_token_hash
    text strategy
    bigint seed }
  strategy_states { uuid session_id PK
    text strategy PK
    int version
    jsonb state
    bigint last_event_id
    jsonb pending_selection }
  events { bigint id PK
    int seq
    text mode
    text kind
    jsonb payload
    text idempotency_key
    float latency_ms }
```

Key points:

- `embeddings.vec` is a dimensionless `vector` column. Each (model, model_version) gets a partial expression HNSW index, `(vec::vector(d)) vector_cosine_ops WHERE model=… AND model_version=…`, created by `tastegraph_ensure_embedding_hnsw()`.
- `events` rejects UPDATE through a trigger, enforces `mode = kind` for interactions and `mode IS NULL` for profile edits, and is unique on `(session_id, idempotency_key)`.

## 3. Online request lifecycle: one swipe

1. **The UI already holds the card.** The web app fetched `GET /v1/sessions/{id}/next?mode=swipe&k=3`, which returned the current card plus two to prefetch. It preloaded their AVIF/WebP variants from the CDN. The selection is persisted as `pending_selection`, so a refresh shows the same cards.
2. **The user swipes right** (gesture, → key or button). The UI moves to the next prefetched card optimistically and sends `POST /v1/sessions/{id}/events?next_mode=swipe&next_k=3` with:
   - `Authorization: Bearer <resume_token>`;
   - `Idempotency-Key: <uuid>`, generated once per gesture and reused on retry;
   - body `{event: {kind: "swipe", item_id, verdict: "like", dwell_ms}, selection_id, expected_state_version}`.
3. **Middleware** assigns or echoes `X-Request-ID`, applies the rate limit and strict CORS, starts the Prometheus timer and binds structured-log context.
4. **Pydantic v2** validates the body against the frozen event union (discriminator `kind`). An invalid body returns 422 problem+json.
5. **Auth.** The API takes `sha256(token)` and compares it to `sessions.resume_token_hash`. A mismatch returns 401.
6. **One DB transaction:**
   1. Look up `(session_id, idempotency_key)`. Same `request_hash`: return the stored result with 200 and `Idempotency-Replayed: true`. Different hash: 422.
   2. Load `strategy_states` for the active strategy and decode `state` with `from_dict`. If `expected_state_version` does not match, return 409.
   3. Call `strategy.update(state, event)`. This is pure, in-process and timed into `latency_ms` and a histogram labelled by strategy.
   4. If `next_mode` was requested, call `serve_selection(strategy, new_state, "swipe", 3)` (`tastegraph_ml.replay`). It returns the selection, a `served` event (impression log) and the state after `update(state, served)`, which re-keys the RNG from `(session seed, seq)`.
   5. `INSERT events (…, seq = last + 1, latency_ms, state_version)` for the swipe, then the `served` row with `seq = last + 2`. A unique violation means a concurrent duplicate and returns 409 `idempotency-in-flight`.
   6. `UPDATE strategy_states SET state, pending_selection, last_event_id, version = version + 1 WHERE version = :v`. Zero rows means a race: retry up to 3 times, then return 409. `last_event_id` is informational; catch-up on a strategy switch selects the tail by `seq > state.event_count` (ADR-0005 decision 4).
   7. Commit.
7. **Response 201:** `{event_id, seq, state_version, latency_ms, next: Selection}`. The UI reconciles its optimistic state. On error it rolls back the card and shows a designed error state.

```mermaid
sequenceDiagram
  autonumber
  actor U as Designer
  participant W as apps/web
  participant A as services/api
  participant S as packages/ml strategy
  participant D as Postgres (pgvector)
  participant C as CDN / object storage

  W->>A: GET /v1/sessions/{id}/next?mode=swipe&k=3
  A->>D: SELECT strategy_states (pending_selection?)
  alt no pending selection for (mode,k)
    A->>S: serve_selection(state, swipe, 3)
    S-->>A: Selection + reasoning, served event, update(state, served)
    A->>D: INSERT events (served, seq); UPDATE strategy_states ... WHERE version=:v
  end
  A-->>W: 200 Selection (3 items, reasoning, state_version)
  W->>C: preload AVIF/WebP for cards 2..3
  U->>W: swipe right (like)
  W->>W: optimistic advance to next card
  W->>A: POST /v1/sessions/{id}/events?next_mode=swipe&next_k=3<br/>Idempotency-Key, expected_state_version
  A->>A: validate (Pydantic), auth (sha256 token)
  A->>D: BEGIN; SELECT event by (session, idempotency_key)
  alt key already used, same hash
    A-->>W: 200 original result (Idempotency-Replayed: true)
  else new key
    A->>D: SELECT strategy_states (version v)
    A->>S: update(state, swipe like)
    S-->>A: new state
    A->>S: serve_selection(new state, swipe, 3)
    S-->>A: next Selection, served event, state'
    A->>D: INSERT events (swipe seq n, served seq n+1)
    A->>D: UPDATE strategy_states SET version=v+1 WHERE version=v
    alt 0 rows (concurrent write)
      A-->>W: 409 problem+json (current_state_version)
      W->>W: roll back optimistic card, refetch
    else ok
      A->>D: COMMIT
      A-->>W: 201 EventAccepted + next Selection
    end
  end
```

The other session endpoints follow the same pattern. The contract is in `docs/api/openapi.yaml`.

- **Pair and grid** events go through the same path with a different `kind` and mode.
- **Profile edits** (`PATCH …/profile`) store one event per edit (`mode` NULL) and return the updated profile. Kinds: `remove_item`, `mute_facet`, `unmute_facet`, `boost_facet`, `set_exploration`, and `undo {target_seq}`. Every edit, undo included, is applied with `update`. For an undo (swipe deck "Undo last", un-remove), the state drops the target from its observation list and refits from the rest (ADR-0004 / ADR-0005 decision 7). The API validates undo targets and the active strategy's facet ids before appending (422 otherwise).
- **Recommendations** (`GET …/recommendations`) go through `serve_recommendations`, append a `served` row and are memoised per `(n, diversity)` until the next client event or edit.
- **Strategy switch** (`PUT …/strategy`) catches up (`catch_up`) or replays (`replay`) the full event log, `served` rows included, into the target strategy's state. Facet edits naming facets the target strategy lacks are no-ops in `update` (facet ids are strategy-specific).

## 4. Deployment view

```mermaid
flowchart TB
  subgraph Local["Local: make up (docker compose)"]
    lweb[web: next start] --> lapi[api: uvicorn]
    lapi --> lpg[(postgres16 + pgvector)]
    lweb --> lminio[(MinIO)]
    lpipe[pipeline: make seed] --> lpg
    lpipe --> lminio
  end
  subgraph Prod["Production (target)"]
    vercel[Vercel: apps/web] -->|HTTPS /v1| papi[API host: Fly.io Machine<br/>ADR-0009, Proposed]
    papi --> ppg[(Fly Managed Postgres + pgvector<br/>ADR-0009, Proposed)]
    vercel --> cdn[(Cloudflare R2 + CDN<br/>ADR-0008 / ADR-0009, Proposed)]
  end
```

- **Web:** Vercel. The user approved this direction.
- **API host, managed Postgres with pgvector, and object storage + CDN:** ADR-0009 proposes a Fly.io Machine (shared-cpu-1x, 1 GB, region `iad`), Fly Managed Postgres (same region) and a Cloudflare R2 public bucket. This is Proposed: accounts are created only after explicit user approval.

**Operational rules** (from the measurements in ADR-0003 and ADR-0006):

- Any query that uses an HNSW index sets `SET LOCAL hnsw.ef_search = max(100, k)` (and `hnsw.iterative_scan = relaxed_order`). With `ef_search < LIMIT`, pgvector silently returns only `ef_search` rows.
- Pin BLAS to one thread per worker process: `VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`. Multithreaded BLAS made tail latency worse for these small matrices. Concurrency comes from processes, async I/O and, since Phase 5, a bounded per-process strategy thread pool (`TASTEGRAPH_STRATEGY_WORKERS`, default 4): no strategy call runs on the event loop, requests of one session run one at a time, and a full pool answers 503 with `Retry-After` (review SEC-P4-01; ADR-0006 amendment, Phase 5).
- The API container is stateless. All session state is in Postgres, so horizontal scaling only needs a shared DB, plus a shared rate-limit store if more than one replica runs. Replica count: **TBD (ADR-0009)**.
- Migrations run as a one-off release step: `alembic -c services/api/alembic.ini upgrade head`. They are never run at app start.
- The pipeline runs on a developer machine (MPS) and loads the production DB and bucket once per catalog version. Re-embedding is a backfill of a new `model_version` plus `tastegraph_ensure_embedding_hnsw(...)` plus flipping the active projection. No downtime and, since Phase 5, no API restart is needed (ADR-0005 amendment, Phase 5; review COR-01 / COR-02):
  - every `TASTEGRAPH_CATALOG_REFRESH_S` seconds (default 30) the API compares the active projections and the active item set with its loaded catalog, loads the new one in the background and swaps it in atomically; the old catalog serves until then;
  - a session of the old version is served from its model's active version: its log is replayed there (events on items the new version lacks are dropped from the replay, never from the log) and the session row is moved to the new version;
  - deactivated items (`items.is_active = false`) stay in the loaded catalog so old evidence still replays, but they are masked from every served selection, recommendation page, onboarding medoid and the map.
- Do not run `tastegraph-api` replicas with different catalog versions behind one balancer for longer than the refresh interval: a session moved to the new version by one replica cannot be read by a replica that has not reloaded yet (it answers 503 until it does).

## 5. Cross-cutting concerns

- **Observability:**
  - structured JSON logs carrying `request_id`, `session_id` and `strategy`;
  - Prometheus `/metrics` with HTTP latency histograms per route and strategy-call histograms per (strategy, call);
  - `events.latency_ms` as the per-interaction record;
  - the Lab panel, which shows recent latencies per call.
- **Security:**
  - anonymous bearer resume tokens, of which only a hash is stored;
  - strict CORS allowlist and rate limiting;
  - input validation with `additionalProperties: false` on every request body;
  - no secrets in the repo; config comes from env (`TASTEGRAPH_DATABASE_URL`, …).
- **Errors:** RFC 9457 `application/problem+json` with stable `urn:tastegraph:problem:*` types and a `request_id`.
- **Determinism:** the seed is stored per session and the RNG state is carried inside the strategy state, so `select_next` / `recommend` are deterministic given the stored state. Every served selection or recommendation page is logged as a `served` event whose application re-keys the RNG to a pure function of `(seed, seq)`. Replaying the full log (`served` included) from `init_state(catalog, seed)` therefore reproduces the stored state bit-for-bit, RNG position included (ADR-0005 decision 1; Hypothesis property test in `packages/ml/tests/test_replay.py`). Eval runs are seeded, and `make eval` is reproducible.

## 6. Decision index

| ADR | Topic |
|---|---|
| ADR-0001 | Dataset (ABO, CC BY 4.0) |
| ADR-0002 | Embedding models (SigLIP 2 + DINOv2), versions, normalization, hybrid |
| ADR-0003 | Vector store: pgvector as system of record, in-process exact numpy scoring on the hot path (**measured**) |
| ADR-0004 | Posterior method (Bradley–Terry / logistic, Laplace) |
| ADR-0005 | State persistence, idempotency, concurrency, embeddings schema |
| ADR-0006 | Real-time vs async split |
| ADR-0007 | Simulation ground truth |
| ADR-0008 | Image storage |
| ADR-0009 | Deployment target |
