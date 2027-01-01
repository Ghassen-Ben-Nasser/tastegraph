# infra

Container definitions for Tastegraph's local stack and CI stack. How to run and operate them is
in [`docs/RUNBOOK.md`](../docs/RUNBOOK.md). How the parts fit together is in
[`docs/ARCHITECTURE.md`](../docs/ARCHITECTURE.md).

## Files

| Path | What it is |
|---|---|
| `docker-compose.yml` | The local stack: Postgres 16 + pgvector, MinIO, API, web. `make up` runs `docker compose -f infra/docker-compose.yml up -d --build`. |
| `docker-compose.prod.yml` | Production-mode stack, standalone (no dev mounts). Required secrets come from `.env.prod`. Migrations run in a one-shot `migrate` job. The API is DML-only, has 1 CPU / 1 GiB, and has no S3 credentials. Media is served by MinIO through the S3 backend. CORS is strict, docs are off, metrics need a token. `make up-prod / seed-prod / smoke-prod / down-prod`. |
| `docker-compose.ci.yml` | Override for the CI and E2E stack: mounts the synthetic seed's media (`CI_MEDIA_DIR`) in place of `data/media`, and the example-session fixture made on that catalog (`CI_EXAMPLE_DIR`). Use it through `make e2e-stack`. |
| `docker/api/Dockerfile` | API image: multi-stage uv build, runtime on `python:3.12-slim-bookworm`, user `app` (uid 10001), healthcheck on `/v1/health`. Installs only `tastegraph-api` and `tastegraph-ml`; the build fails if torch is importable. |
| `docker/api/entrypoint.sh` | Runs `tastegraph-migrate` when `TASTEGRAPH_MIGRATE_ON_START=1`, then unsets `TASTEGRAPH_MIGRATION_DATABASE_URL` and execs the server. The command `tastegraph-migrate` itself is passed through untouched (Fly runs the ENTRYPOINT before `release_command`). |
| `docker/api/migrate.sh` | `tastegraph-migrate` in the image: `alembic upgrade head` as the owner role when `TASTEGRAPH_MIGRATION_DATABASE_URL` is set, with retries. |
| `docker/web/Dockerfile` | Web image: pnpm install from the lockfile (pnpm tarball checked against a pinned SHA-512), `next build`, runtime is the standalone server as user `node`, healthcheck on `/`. `NEXT_PUBLIC_*` values are build arguments. |
| `db/init/001_extensions.sql` | `CREATE EXTENSION vector` on the first start of a volume. Alembic owns the schema. |
| `db/init/002_roles.sh` | Creates the DML-only role `tastegraph_app` that the API connects as. It is idempotent; `make db-roles` re-applies it to an existing volume. |
| `deploy/fly.toml`, `../apps/web/vercel.json` | Deploy templates for ADR-0009 (API on Fly.io, web on Vercel). Both are checked by `services/api/tests/test_env_example.py` and validate against their published JSON schemas (`https://openapi.vercel.sh/vercel.json`, SchemaStore `fly.json`; jsonschema 4.26.0, 0 errors, re-run after the Phase 7 fix pass; a bad `[checks]` type is rejected). They have never been run against an account. |
| `deploy/env.production.example`, `deploy/gen_env_example.py` | Every environment variable, grouped by where production sets it. Generated (`make env-example`); a test fails when it is stale. |
| `scripts/prod.sh` | The production-mode stack's `env`, `up`, `seed`, `smoke` and `down` commands, behind the `*-prod` make targets. |
| `scripts/seed.sh` | `make seed`: downloads ABO if missing (size and SHA-256 checked), then runs `tastegraph-pipeline seed` against the compose Postgres. |

A third override, `scripts/perf/docker-compose.perf.yml`, lives with the load test. It raises
the rate limits and sets a metrics token for k6 ([`docs/perf.md`](../docs/perf.md)).

## Compose services

| Service | Image | Host port (override) | Volume | Limits |
|---|---|---|---|---|
| `postgres` | `pgvector/pgvector:pg16`, pinned by digest | 5432 (`POSTGRES_PORT`) | `pgdata` | 2 CPU, 2 GiB, 512 PIDs |
| `minio` | `pgsty/minio` (community build of the MinIO server; `minio/minio` left Docker Hub), pinned by tag and digest | 9000, console 9001 (`MINIO_PORT`, `MINIO_CONSOLE_PORT`) | `miniodata` | 1 CPU, 1 GiB, 256 PIDs |
| `api` | built from `docker/api/Dockerfile` | 8000 (`API_PORT`) | `data/media` and `docs/eval` mounted read-only | `API_CPU_LIMIT` (2), `API_MEM_LIMIT` (2g), 256 PIDs |
| `web` | built from `docker/web/Dockerfile` | 3000 (`WEB_PORT`) | none | `WEB_CPU_LIMIT` (1), `WEB_MEM_LIMIT` (512m), 256 PIDs |

- Start order follows healthchecks: postgres and minio healthy → api healthy → web.
- The api healthcheck is liveness only: the API is healthy before `make seed`, and
  `/v1/ready` reports whether a catalog is loaded.
- Media is served by the API from `data/media` by default (`TASTEGRAPH_MEDIA_BACKEND=local`).
  MinIO is there for the S3 path (ADR-0008). To use it, set `TASTEGRAPH_MEDIA_BACKEND=s3` for
  the pipeline and the API, set `TASTEGRAPH_MEDIA_BASE_URL` to the bucket URL, and build the
  web with `NEXT_PUBLIC_MEDIA_URL` set to the media origin, or the CSP blocks the images.

## Security defaults

- Every published port binds to `127.0.0.1` (`BIND_ADDR`). The credentials in the compose file
  are local-development defaults; put real ones in `infra/.env`, which is git-ignored. Compose
  reads `.env` from this directory, not from the repository root.
- Every service runs with `no-new-privileges`. api and web drop all capabilities and run on a
  read-only root filesystem with a tmpfs `/tmp` (web also gets a tmpfs Next.js cache).
- The API connects as `tastegraph_app` (no DDL). Migrations run as the owner role in the
  entrypoint, and the owner URL never reaches the server process.
- Base and pulled images are pinned by digest. A test in `scripts/ci/tests/` checks the
  Playwright image tag against `apps/web/package.json`.
- The API image pins BLAS to one thread per process (`OPENBLAS_NUM_THREADS`,
  `VECLIB_MAXIMUM_THREADS`, `OMP_NUM_THREADS`, `MKL_NUM_THREADS` = 1; ADR-0006).

## Production

No deployment exists yet. Live demo URL: **TBD (after deployment)**.

- **Target:** [ADR-0009](../docs/adr/ADR-0009-deployment-target.md). The web goes on Vercel
  Hobby (the user's decision). The API runs as one always-on Fly.io Machine. Postgres with pgvector
  is Fly Managed Postgres, and the images go in a Cloudflare R2 bucket.
- **Guide:** [`docs/DEPLOY.md`](../docs/DEPLOY.md) has the step-by-step guide, the measured
  local production run, costs, verification and rollback. It also lists the steps that need
  the user's go-ahead: every account, every resource, every push and every deploy.
- **Rehearsal:** `make up-prod && make seed-prod && make smoke-prod` rehearses production
  locally with the same images and settings. `make down-prod` removes it.
