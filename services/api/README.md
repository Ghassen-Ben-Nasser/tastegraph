# tastegraph-api

FastAPI service for the versioned `/v1` API. The contract is `docs/api/openapi.yaml`. The
document FastAPI generates at `/openapi.json` is checked against that draft by
`tests/test_openapi_equivalence.py`, which compares paths, methods, parameters, status codes,
schema names, properties, `required` sets and enums.

## Endpoint status (Phase 2: every path in the OpenAPI draft is served)

| Endpoint | State |
|---|---|
| `POST /v1/sessions` | done. Strategy default `TASTEGRAPH_DEFAULT_STRATEGY` (`hybrid`, Phase 5 pre-registered rule, ADR-0007; falls back to `rocchio_mmr`, then `random`, with a warning if not registered). The one-time `resume_token` is returned once and only its SHA-256 is stored |
| `GET /v1/sessions/{id}` | done (resume with `Authorization: Bearer <token>`). `progress.stages` runs swipe → pair → grid → feed with `STAGE_TARGETS`; `suggested_mode` is the server's choice of the next mode |
| `GET /v1/sessions/{id}/next` | done for `mode=swipe` (k cards), `mode=pair` (k pairs, items ordered l0, r0, l1, r1, …) and `mode=grid` (up to 9 cells with `slot`). `serve_selection` + `served` event + repeatable pending selection (ADR-0005 decision 5) |
| `POST /v1/sessions/{id}/events` | done for swipe, pair (left/right/both/neither), grid and feed. `Idempotency-Key` + request hash, `expected_state_version` (409), internal retries, optional `next_mode` / `next_k`. A pair must be one served pair (left, right in served order), a grid's `shown_ids` must equal one served grid, and each may be answered once (again after an undo): otherwise 422 `not-served`, nothing appended. Past `MAX_SESSION_EVENTS` log rows: 422 `session-event-limit` |
| `GET /v1/sessions/{id}/recommendations` | done. `serve_recommendations` + `served` event, memoised per `(n, diversity)` |
| `GET /v1/sessions/{id}/profile` | done: facets of the active strategy (several for multi-facet strategies), reactions of every evidence kind (`liked`, `disliked`, `saved`, `pair_won`, `pair_lost`, `grid_picked`, `grid_passed`; the latest wins, removed items excluded), removed items, exploration. `label_candidates` stays empty (no labels in the catalog yet) |
| `PATCH /v1/sessions/{id}/profile` | done: `remove_item`, `mute_facet`, `unmute_facet`, `boost_facet`, `set_exploration`, `undo`. Same `Idempotency-Key` + hash replay; 422 `invalid-undo` / `unknown-facet` append nothing; the pending selection is cleared |
| `GET /v1/sessions/{id}/items/{item_id}/explanation` | done. Nearest positive items (cosine in the session's space; the strategy's own `because_item_ids` first), the facet (from the recommendation, else the nearest facet), reasoning, score and `score_parts` (from `Scored.reasons` when the strategy sets it). Read-only |
| `GET /v1/sessions/{id}/lab` | done. Strategy diagnostics, the last selection with its reasoning (kept after the event that answered it), recent strategy-call latencies and p50 / p95 per call, state size |
| `POST /v1/sessions/{id}/lab` | done (additive). "What would strategy X recommend now": replays the session's log into each requested strategy (cached per session / strategy / catalog version, caught up with the log tail) and returns each one's recommendations side by side with overlap against the active one. Read-only |
| `PUT /v1/sessions/{id}/strategy` | done. Rebuilds the target's state from the event log (catch-up of a stored state, else a full replay), then makes it active. Bit-for-bit equal to a fresh replay (tested) |
| `GET /v1/items/{id}` | done (`Cache-Control: public, max-age=3600`, `ETag`, 304). Lists every stored variant (256 / 512 / 1024 when the pipeline wrote them); `image.url` is the largest |
| `GET /v1/catalog/map` | done. Columnar UMAP points (ids, x, y, cluster, category index, smallest thumbnail URL) + cluster summaries. Built once per catalog load; strong `ETag`, 304, gzip when accepted, `Cache-Control: public, max-age=300` |
| `GET /v1/eval/report` | done. Serves `EVAL_REPORT_PATH` (default `docs/eval/report.json`) verbatim, `ETag` / 304; 404 problem while the file is missing or not a JSON object. `?view=summary` (Phase 6) returns only what the Evaluation page reads, with the same printed numbers (`eval_summary.py`; 605 KB instead of 1.42 MB gzipped for the Phase 5 report) |
| `GET /v1/health`, `GET /v1/ready`, `GET /metrics` | done |

## Layout

| Module | What it does |
|---|---|
| `settings.py` | pydantic-settings, `TASTEGRAPH_` prefix (table below) |
| `main.py` | app factory: middleware, error handlers, routes, `/media`, OpenAPI post-processing |
| `routes.py` | HTTP layer (thin) |
| `service.py` | the ADR-0005 transaction recipes: auth, optimistic concurrency, idempotency, served log, pending selection |
| `catalog_store.py` | loads one immutable `CatalogView` per embedding space from Postgres at start-up (ADR-0003), plus the prebuilt catalog-map payload (JSON, gzip, ETag) |
| `insights.py` | explanation, Lab state and the Lab strategy comparison (replay cache, `StateCache`) |
| `purge.py` | `tastegraph-api-purge`: retention purge of idle sessions (SEC-04) |
| `schemas.py` | Pydantic models named exactly like the draft's component schemas |
| `middleware.py` | request id, JSON access log, Prometheus timing, `Cache-Control: no-store`, token-bucket rate limit |
| `problems.py` | RFC 9457 `application/problem+json` for every error, framework errors included |
| `metrics.py`, `ratelimit.py`, `security.py`, `logs.py` | Prometheus families, token bucket, token/request hashing, JSON logging |
| `dev_seed.py` | writes a **synthetic** catalog (tests, local latency loops; never real data) |

## Run

```bash
# against a migrated database with a catalog (make seed), on 127.0.0.1:8000
TASTEGRAPH_DATABASE_URL=postgresql+asyncpg://tastegraph:tastegraph@localhost:5432/tastegraph \
  uv run tastegraph-api
```

**Migrations.** The app never migrates itself. Run `uv run alembic -c services/api/alembic.ini upgrade head`
as a seed or release step. The Docker image's entrypoint (`infra/docker/api/entrypoint.sh`)
runs the same command before uvicorn when `TASTEGRAPH_MIGRATE_ON_START=1`; that is the image
default, and docker compose uses it. Alembic serialises concurrent upgrades on the
`alembic_version` row, and upgrading an up-to-date schema is a no-op, so this is safe for the
single-replica local stack. In production, set `TASTEGRAPH_MIGRATE_ON_START=0` and run the
migration once as a release step.

**Catalog pick-up.** The API starts with an empty database: `/v1/health` reports 200 and
`/v1/ready` reports 503 with `catalog: fail`. Until a catalog is loaded, it retries the load at
most every `TASTEGRAPH_CATALOG_RETRY_S` seconds, so `make seed` after `make up` works without a
restart. Loading a *new* catalog version while one is already loaded still needs a restart
(an admin reload is TBD (Phase 3)). The loader picks the projection version by `is_active`
only (never `created_at`) and refuses to start if active projections of the same model span
several model versions (C7).

## Settings (`TASTEGRAPH_*`)

| Variable | Default | Notes |
|---|---|---|
| `DATABASE_URL` | `postgresql+asyncpg://tastegraph:tastegraph@localhost:5432/tastegraph` | `postgres://` URLs are rewritten to asyncpg |
| `MIGRATION_DATABASE_URL` | unset | SEC-P4-04: read only by `infra/docker/api/entrypoint.sh`, which runs `alembic -x db_url=…` as the owner role and unsets it before starting the server. In compose, `DATABASE_URL` uses the non-superuser DML-only `tastegraph_app` role created by `infra/db/init/002_roles.sh`; an existing dev volume needs `make db-roles` once |
| `DB_POOL_SIZE` / `DB_MAX_OVERFLOW` / `DB_STATEMENT_TIMEOUT_MS` | 10 / 10 / 5000 | |
| `API_HOST` / `API_PORT` / `WORKERS` | 127.0.0.1 / 8000 / 1 | every worker holds its own catalog copy (ADR-0003) |
| `LOG_LEVEL` / `LOG_JSON` | INFO / true | one JSON object per line, with `request_id`, `session_id`, `strategy` |
| `DEFAULT_STRATEGY` | `hybrid` (Phase 5 served default, ADR-0007 Phase 5 rule, eval run `bc91abbd2044`; Phase 3 served `bayes_bt`) | if it is not registered in `tastegraph_ml`, sessions fall back to `rocchio_mmr`, then `random`, and a warning is logged. The response's `strategy` always shows the real one |
| `MAX_SESSION_EVENTS` | 2000 | SEC-04: log rows per session (events, `served` rows, edits). Past it, appends get 422 `session-event-limit`; a repeated `GET …/next` of the pending selection still answers, and `GET …/recommendations` is served read-only (nothing appended; SEC-P2-02) |
| `MAX_SESSION_EVIDENCE` | 500 | SEC-P4-01: interactions per session (swipe, pair, grid and feed events, undone ones included). Past it, events get 422 `session-event-limit`; this bounds every replay and every strategy call |
| `STRATEGY_WORKERS` / `STRATEGY_QUEUE` | 4 / 16 | SEC-P4-01: every strategy call (init, select, update, recommend, profile, diagnostics, replay) runs in this thread pool, never on the event loop. At most workers + queue calls are admitted; more get 503 `unavailable` + `Retry-After: 1` |
| `SESSION_MAX_WAITERS` | 16 | SEC-P4-01: requests of one session run one at a time (per-process lock); more than this many waiting on one session get 429 `rate-limited` + `Retry-After: 1` |
| `STRICT_SERVED_CHECK` | true | SEC-P4-02: a swipe must answer a served card with no live swipe yet, a feed event an item of a served recommendation page (422 `not-served`). `false` is for synthetic load scripts only |
| `CATALOG_REFRESH_S` | 30 | COR-01 / COR-02: at most this often (on a request, in the background) the store compares the active projections and the active item set with the loaded catalog and reloads it if either changed; the old catalog serves until the new one is swapped in. 0 = never (restart to pick up a flip) |
| `METRICS_TOKEN` | unset | SEC-P4-03: `GET /metrics` needs `Authorization: Bearer <token>`; unset or empty = 404 |
| `EXPOSE_DOCS` | false | SEC-P4-03: serve `/docs` and `/redoc` (the `/openapi.json` schema is always served) |
| `READINESS_CACHE_S` | 1.5 | SEC-P4-03: `/v1/ready` reuses its last DB check this long, so probes cannot load the database |
| `LAB_CACHE_SIZE` | 256 | LRU entries of replayed Lab states (and as many comparison results) per process |
| `LAB_WORKERS` | 2 | threads of the Lab comparison pool; at most 2x this many comparisons are in flight, more get 503 `unavailable` + `Retry-After: 1` (SEC-P2-01). Strategy switches and every other strategy call use the `STRATEGY_WORKERS` pool, so a Lab flood cannot starve them |
| `RETENTION_IDLE_DAYS` | 30 | default horizon of `tastegraph-api-purge` |
| `EVAL_REPORT_PATH` | unset | file served by `GET /v1/eval/report`; unset = `docs/eval/report.json` under the repo root |
| `DEFAULT_EMBEDDING` | `hybrid` | the evaluated and served space (ADR-0002, ADR-0004); must be a key of `EMBEDDING_SPACES`. A single-space synthetic catalog sets it explicitly (the API tests use `siglip2-base`) |
| `EMBEDDING_SPACES` | `siglip2-base=google/siglip2-base-patch16-256,dinov2-base=facebook/dinov2-base,hybrid=hybrid:siglip2+dinov2` | logical name -> `embeddings.model` |
| `CATALOG_RETRY_S` | 5 | |
| `STAGE_TARGETS` | `swipe=10,pair=12,grid=1` | `StageProgress` targets |
| `CORS_ORIGINS` | `http://localhost:3000,http://127.0.0.1:3000` | exact origins; `*` is rejected |
| `RATE_LIMIT_PER_S` / `RATE_LIMIT_BURST` / `RATE_LIMIT_ENABLED` | 20 / 60 / true | per client IP, per process; health, ready, metrics, media and preflights are exempt. SEC-P4-01: a request that replays a session's log is charged one extra token per 200 replayed events after it ran (the balance may go negative, down to minus the burst) |
| `SESSION_RATE_PER_S` / `SESSION_RATE_BURST` | 0.5 / 30 | an extra, stricter bucket for `POST /v1/sessions` (each creates rows) |
| `LAB_RATE_PER_S` / `LAB_RATE_BURST` | 1 / 5 | an extra bucket for `POST …/lab` and `PUT …/strategy` (each may replay up to `MAX_SESSION_EVENTS` rows; SEC-P2-01) |
| `EXAMPLE_RATE_PER_S` / `EXAMPLE_RATE_BURST` | 0.1 / 5 | an extra bucket for `POST /v1/sessions/example` (each clone writes ~80 log rows), on top of the session bucket. Every bucket of a request is checked before any is charged |
| `EXAMPLE_FIXTURE` | unset | fixture cloned by `POST /v1/sessions/example`; unset = the committed `example_fixture.json` |
| `TRUSTED_PROXY_HOPS` | 0 | number of trusted reverse proxies in front of the API. 0 = use the TCP peer; N = use the Nth `X-Forwarded-For` entry from the right (the leftmost entries are client-controlled). uvicorn's own `proxy_headers` is off |
| `MAX_BODY_BYTES` | 65536 | request bodies above this are 413 `payload-too-large` before parsing (Content-Length or counted chunked bodies) |
| `LIMIT_CONCURRENCY` | 200 | uvicorn `limit_concurrency`: above it new connections get 503 |
| `MEDIA_BACKEND` | `local` | `local` mounts `MEDIA_ROOT` at `/media`; `s3` serves nothing (URLs point at the bucket) |
| `MEDIA_ROOT` / `MEDIA_BASE_URL` | `data/media` / `http://localhost:8000/media` | image URL = `MEDIA_BASE_URL/<key>` |
| `ALEMBIC_INI` | `services/api/alembic.ini` | readiness compares `alembic_version` with this head |

## Data contract with the pipeline

The catalog loader (`catalog_store.py`) reads the following tables.

- **`embeddings`.** Rows for `(model, model_version)`, where `model` is the value in
  `TASTEGRAPH_EMBEDDING_SPACES`. Vectors must be L2-normalised float32: `CatalogView` rejects
  anything else, and the API never re-normalises.
- **`projections`.** The newest active (`is_active`) projections of that model: `pca` (the
  per-item `coords` are the PCA coordinates), `umap2d` (`coords` = `[x, y]`) and `kmedoids`
  (`cluster`, `is_medoid`). If one is missing, a fallback is logged: PCA falls back to the raw
  embeddings, UMAP to zeros, and clusters to 0 with no medoids.
- **`projection_version`.** `CatalogView.projection_version` is the `pca` projection's
  `version` when the `kmedoids` projection has the same version. Otherwise it is
  `pca=<v>+kmedoids=<v>`.
- **`items`.** Active items with an embedding and a point in every active projection. Item
  order is `ORDER BY item_id`.
- **`item_images`.** The `role = 'main'` row. Each `variants` entry needs `format`
  (avif/webp/jpeg), `width`, `height`, and one of `url`, `key`, `storage_key` or `path`. The
  fallback `ItemImage.url` is the largest WebP/JPEG variant, else `storage_key`.

## Log conventions (ADR-0005)

- **Seq.** `seq` is gap-free per session and equals `state.event_count` after the event.
- **Mode.** Evidence rows have `mode = kind`. Served rows have `mode` = the served mode
  (`feed` for recommendations).
- **Served rows.** They get the server key `served:<request id>:<seq>`. The `:<seq>` suffix
  keeps the key unique even when a client reuses an `X-Request-ID`. Their `request_hash` is
  the hash of the call parameters.
- **Per-row metadata.** Every row stores `strategy`, `state_version` (after the write) and
  `latency_ms` (the strategy call time).
- **Replay.** Replaying the log reproduces the stored state bit-for-bit
  (`tests/test_idempotency_concurrency.py::test_stored_state_equals_replay_of_the_log`).
- **Malformed path ids.** A malformed session or item id in the path returns 404, not 422. The
  draft documents no 422 for those operations.

## Tests

```bash
uv run pytest services/api -q
```

- **Database.** The DB-backed tests start a throwaway `pgvector/pgvector:pg16` container,
  `tg-p2-api-pg` on `127.0.0.1:55530` (override with `TG_API_TEST_PG_NAME` /
  `TG_API_TEST_PG_PORT`), for the session. They migrate it with
  `alembic upgrade head`, seed `synthetic_catalog(n=60)` and remove the container at the end.
- **Without Docker** these tests are skipped.
- **Existing database.** `TG_API_TEST_DATABASE_URL` points the tests at an already-migrated
  empty database instead.

- **Multi-facet double.** `tests/facet_double.py` registers a small two-facet strategy as
  `multifacet` for the tests that need deterministic facets and `Scored.reasons`
  (fixture `facet_double`; the real registry entry is restored afterwards).
  `test_full_journey_on_every_registered_strategy` runs the real strategies.

## Retention purge (SEC-04)

```bash
uv run tastegraph-api-purge --idle-days 30 --dry-run   # count only
uv run tastegraph-api-purge --idle-days 30             # delete (batches of --batch, default 500)
# in the compose stack: docker compose exec api tastegraph-api-purge
```

Deletes sessions whose `last_seen_at` is older than N days, with their events and strategy
states (FK cascade), in batches with `FOR UPDATE SKIP LOCKED`, and prints one JSON line
(`{"idle_days", "dry_run", "sessions", "events"}`). It is a command, not a background task: run
it from cron or a scheduled job.

## Phase 2 latency (sequential loop; the load test is Phase 3)

Measured 2026-12-29 on an Apple M3 Pro under heavy unrelated load (load average 9 to 21 during
the runs, other projects' containers running). The API ran natively (`.venv/bin/tastegraph-api`,
1 uvicorn worker, BLAS pinned to one thread as in the image) against Postgres 16 + pgvector in
a throwaway container. The catalog was synthetic: 5,600 items × 1,536-d (the hybrid
dimension), PCA 64-d. Rate limiting was off. Strategy: `hybrid`; `POST …/lab` compared
`hybrid, rocchio_mmr, bayes_bt, multifacet`.

```bash
docker run -d --rm --name tg-p2-api-lat -p 127.0.0.1:55532:5432 \
  -e POSTGRES_USER=tastegraph -e POSTGRES_PASSWORD=tastegraph -e POSTGRES_DB=tastegraph pgvector/pgvector:pg16
export TASTEGRAPH_DATABASE_URL=postgresql+asyncpg://tastegraph:tastegraph@127.0.0.1:55532/tastegraph
uv run alembic -c services/api/alembic.ini upgrade head
uv run python -m tastegraph_api.dev_seed --n 5600 --dim 1536 --reduced-dim 64
TASTEGRAPH_EMBEDDING_SPACES=hybrid=synthetic/random-unit TASTEGRAPH_DEFAULT_EMBEDDING=hybrid \
  TASTEGRAPH_RATE_LIMIT_ENABLED=false TASTEGRAPH_API_PORT=55531 \
  OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/tastegraph-api &
uv run python -I services/api/scripts/latency_phase2.py --base-url http://127.0.0.1:55531 \
  --sessions 10 --steps 20 --strategy hybrid
```

200 recorded sequential requests per endpoint (10 sessions × 20 rounds of 7 log rows each, so
sessions end at 140 rows). The first session ran 3 extra, unrecorded warm-up rounds.

| Endpoint | client wall p50 / p95 / max ms | server strategy time p50 / p95 ms |
|---|---|---|
| `GET …/next?mode=swipe&k=3` | 25.56 / 43.10 / 112.76 | 10.83 / 17.82 |
| `GET …/next?mode=pair&k=1` | 14.89 / 31.63 / 71.88 | 4.83 / 7.09 |
| `GET …/next?mode=grid&k=9` | 28.71 / 43.96 / 93.09 | 18.28 / 24.61 |
| `POST …/events` (swipe) | 9.37 / 22.39 / 150.40 | 0.04 / 0.06 |
| `POST …/events` (pair) | 8.67 / 23.34 / 154.92 | 0.03 / 0.05 |
| `POST …/events` (grid) | 9.26 / 23.67 / 70.61 | 0.04 / 0.07 |
| `GET …/recommendations?n=24` | 31.65 / 50.65 / 169.21 | 20.88 / 29.00 |
| `GET …/items/{id}/explanation` | 11.73 / 22.77 / 33.52 | |
| `GET …/lab` | 16.64 / 30.11 / 82.52 | |
| `POST …/lab` (4 strategies, 7-row catch-up each) | 48.89 / 69.01 / 150.77 | |
| `GET /v1/catalog/map` (gzip) | 1.49 / 3.65 / 29.84 | |
| `GET /v1/catalog/map` (`If-None-Match`, 304) | 0.75 / 2.14 / 16.69 | |
| `PUT …/strategy` (full replay of 140 to 161 rows; 30 samples) | 15.38 / 45.74 / 47.61 | |

The catalog map body is 480,961 bytes as JSON and 68,723 bytes gzip-encoded on the wire for
5,600 points.

**Near the event cap.** One session ran 283 rounds (1,981 log rows), with 280 rounds recorded,
via `… --sessions 1 --steps 280 --strategy hybrid`. Over the whole session, the medians were:
`GET …/next` swipe 100.07 ms (p95 251.70), grid 124.31 ms (p95 285.74),
`GET …/recommendations` 87.96 ms (p95 180.10), `POST …/events` about 22 to 26 ms,
`POST …/lab` 181.71 ms (p95 375.22), and `GET /v1/catalog/map` 1.68 ms. A full-replay
`PUT …/strategy` of 1,981 rows took 115.59 ms p50 (3 samples, max 123.04). The strategies' own
time grows with the session's history, so the cap also bounds per-request work.

## Latency smoke (Phase 1; the real load test is Phase 3)

Measured 2026-12-29 on an Apple M3 Pro. The API ran in its Docker image (1 uvicorn worker, BLAS
pinned to one thread), and Postgres 16 + pgvector ran in a second container on the same
Docker network. The catalog was synthetic, 1,000 items × 768-d with PCA 64-d. Rate limiting
was off, and other unrelated containers were running.

```bash
docker network create tg-p1-api-net
docker run -d --rm --name tg-p1-api-pg --network tg-p1-api-net -p 127.0.0.1:55442:5432 \
  -e POSTGRES_USER=tastegraph -e POSTGRES_PASSWORD=tastegraph -e POSTGRES_DB=tastegraph pgvector/pgvector:pg16
docker build -f infra/docker/api/Dockerfile -t tastegraph-api:p1-test .
docker run -d --rm --name tg-p1-api-app --network tg-p1-api-net -p 127.0.0.1:55443:8000 \
  -e TASTEGRAPH_DATABASE_URL=postgresql+asyncpg://tastegraph:tastegraph@tg-p1-api-pg:5432/tastegraph \
  -e TASTEGRAPH_EMBEDDING_SPACES=siglip2-base=synthetic/random-unit -e TASTEGRAPH_DEFAULT_EMBEDDING=siglip2-base \
  -e TASTEGRAPH_RATE_LIMIT_ENABLED=false \
  tastegraph-api:p1-test
TASTEGRAPH_DATABASE_URL=postgresql+asyncpg://tastegraph:tastegraph@127.0.0.1:55442/tastegraph \
  uv run python -m tastegraph_api.dev_seed --n 1000 --dim 768 --reduced-dim 64
uv run python -I services/api/scripts/latency_loop.py --base-url http://127.0.0.1:55443 \
  --sessions 10 --steps 21 --strategy rocchio_mmr
```

The loop sent 205 sequential requests per endpoint; the first 5 rounds of the first session
were warm-up and are not counted. Strategy: `rocchio_mmr`.

| Endpoint | client wall p50 / p95 / max ms | server strategy time p50 / p95 ms |
|---|---|---|
| `GET …/next?mode=swipe&k=3` | 5.81 / 9.57 / 45.68 | 1.08 / 2.10 |
| `POST …/events` (swipe) | 4.46 / 8.03 / 29.65 | 0.02 / 0.04 |
| `GET …/recommendations?n=24` | 5.73 / 9.37 / 13.08 | 1.23 / 1.96 |

The client wall time includes HTTP over the Docker port mapping, auth, 4–6 Postgres round
trips and the JSON (de)serialisation of the state. Catalog load at start-up for this catalog:
`load_ms` 94.3 in the API's `catalog loaded` log line. Real-catalog numbers are
TBD (Phase 3, `docs/perf.md`).
