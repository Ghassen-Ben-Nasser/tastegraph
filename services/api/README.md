# tastegraph-api

FastAPI service for the versioned `/v1` API. The contract is `docs/api/openapi.yaml`. The
document FastAPI generates at `/openapi.json` is checked against that draft by
`tests/test_openapi_equivalence.py`, which compares paths, methods, parameters, status codes,
schema names, properties, `required` sets and enums.

## Phase 1 status

| Endpoint | State |
|---|---|
| `POST /v1/sessions` | done. Strategy default `TASTEGRAPH_DEFAULT_STRATEGY` (`rocchio_mmr`); the one-time `resume_token` is returned once and only its SHA-256 is stored |
| `GET /v1/sessions/{id}` | done (resume with `Authorization: Bearer <token>`) |
| `GET /v1/sessions/{id}/next` | done. `serve_selection` + `served` event + repeatable pending selection (ADR-0005 decision 5) |
| `POST /v1/sessions/{id}/events` | done. `Idempotency-Key` + request hash, `expected_state_version` (409), internal retries, optional `next_mode` / `next_k` |
| `GET /v1/sessions/{id}/recommendations` | done. `serve_recommendations` + `served` event, memoised per `(n, diversity)` |
| `GET /v1/sessions/{id}/profile` | basic: facets, liked/disliked reactions, removed items. Label candidates come in Phase 2 |
| `GET /v1/items/{id}` | done (`Cache-Control: public, max-age=3600`, `ETag`, 304) |
| `GET /v1/health`, `GET /v1/ready`, `GET /metrics` | done |
| `PATCH /v1/sessions/{id}/profile` | done (Phase 1 review C2): `remove_item`, `mute_facet`, `unmute_facet`, `boost_facet`, `set_exploration`, `undo`. Same `Idempotency-Key` + hash replay; 422 `invalid-undo` / `unknown-facet` append nothing; the pending selection is cleared |
| `…/explanation`, `…/lab`, `PUT …/strategy`, `/v1/catalog/map`, `/v1/eval/report` | Phase 2 |

## Layout

| Module | What it does |
|---|---|
| `settings.py` | pydantic-settings, `TASTEGRAPH_` prefix (table below) |
| `main.py` | app factory: middleware, error handlers, routes, `/media`, OpenAPI post-processing |
| `routes.py` | HTTP layer (thin) |
| `service.py` | the ADR-0005 transaction recipes: auth, optimistic concurrency, idempotency, served log, pending selection |
| `catalog_store.py` | loads one immutable `CatalogView` per embedding space from Postgres at start-up (ADR-0003) |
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
restart. Loading a *new* catalog version while one is already loaded needs a restart; the
Phase 2 admin reload replaces this.

## Settings (`TASTEGRAPH_*`)

| Variable | Default | Notes |
|---|---|---|
| `DATABASE_URL` | `postgresql+asyncpg://tastegraph:tastegraph@localhost:5432/tastegraph` | `postgres://` URLs are rewritten to asyncpg |
| `DB_POOL_SIZE` / `DB_MAX_OVERFLOW` / `DB_STATEMENT_TIMEOUT_MS` | 10 / 10 / 5000 | |
| `API_HOST` / `API_PORT` / `WORKERS` | 127.0.0.1 / 8000 / 1 | every worker holds its own catalog copy (ADR-0003) |
| `LOG_LEVEL` / `LOG_JSON` | INFO / true | one JSON object per line, with `request_id`, `session_id`, `strategy` |
| `DEFAULT_STRATEGY` | `rocchio_mmr` | if it is not registered in `tastegraph_ml`, sessions fall back to `random` and a warning is logged. The response's `strategy` always shows the real one |
| `DEFAULT_EMBEDDING` | `siglip2-base` | |
| `EMBEDDING_SPACES` | `siglip2-base=google/siglip2-base-patch16-256,dinov2-base=facebook/dinov2-base,hybrid=hybrid:siglip2+dinov2` | logical name -> `embeddings.model` |
| `CATALOG_RETRY_S` | 5 | |
| `STAGE_TARGETS` | `swipe=10,pair=12,grid=1` | `StageProgress` targets |
| `CORS_ORIGINS` | `http://localhost:3000,http://127.0.0.1:3000` | exact origins; `*` is rejected |
| `RATE_LIMIT_PER_S` / `RATE_LIMIT_BURST` / `RATE_LIMIT_ENABLED` | 20 / 60 / true | per client IP, per process; health, ready, metrics, media and preflights are exempt |
| `SESSION_RATE_PER_S` / `SESSION_RATE_BURST` | 0.5 / 30 | an extra, stricter bucket for `POST /v1/sessions` (each creates rows) |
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
  `tg-p1-api-pg` on `127.0.0.1:55442`, for the session. They migrate it with
  `alembic upgrade head`, seed `synthetic_catalog(n=60)` and remove the container at the end.
- **Without Docker** these tests are skipped.
- **Existing database.** `TG_API_TEST_DATABASE_URL` points the tests at an already-migrated
  empty database instead.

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
  -e TASTEGRAPH_EMBEDDING_SPACES=siglip2-base=synthetic/random-unit -e TASTEGRAPH_RATE_LIMIT_ENABLED=false \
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
TBD (Phase 2/3, `docs/perf.md`).
