# Runbook

How to run, check and operate Tastegraph locally and in CI. Every CI job is a make target, so
a red job can be reproduced with the command in its row.

## CI jobs (`.github/workflows/ci.yml`)

| Job | What it checks | Run it locally |
|---|---|---|
| `python-lint` | `ruff check .`, `ruff format --check .` | `make lint` (Python half) |
| `python-typecheck` | mypy `--strict` on ml / eval / api, lenient on the pipeline | `make typecheck` (Python half) |
| `python-test` | every workspace test suite with the 85% coverage gate on `tastegraph_ml` + `tastegraph_eval`, including the Hypothesis property tests and the DB / S3 integration tests; then `check_skips.py` fails the job if any of those integration tests skipped; then `make test-ci-scripts` (CI helpers, the synthetic seed, the DB-role test, which needs `psql`), checked the same way | see [DB-backed tests](#db-backed-tests) |
| `eval-smoke` | `make eval-smoke` twice: no errors, both runs identical (timings and provenance stripped), and `docs/eval/smoke/report.json` equal to a fresh run | `make eval-smoke-check` |
| `web-lint-typecheck` | eslint, `tsc --noEmit` | `make lint` / `make typecheck` (web half) |
| `web-test-build` | vitest, `next build` | `make test-web && pnpm -C apps/web build` |
| `e2e-mock` | the whole Playwright suite (journeys, gestures, keyboard, axe, network failure, layout, **visual baselines**) against the mock API, desktop + mobile, in the pinned Playwright image | `make e2e-linux` |
| `e2e-stack` | the whole Playwright suite against the docker compose stack (postgres + pgvector, minio, api, web) seeded with a synthetic catalog; snapshots ignored (`e2e-mock` owns them) | `make e2e-stack` |
| `audit` | `pnpm audit --prod --audit-level=high`; `pip-audit --strict` on `uv export --frozen --no-dev` | `make audit` |
| `compose-config` | the compose file, the CI override and the perf override all parse | `docker compose -f infra/docker-compose.yml config --quiet` |

All actions are pinned to full commit SHAs (tag in the trailing comment) and all images by
digest (review SEC-P4-05). To bump an action: `git ls-remote --tags
https://github.com/<owner>/<repo>` and copy the commit of the new tag (for an annotated tag, the
`^{}` line). `scripts/ci/tests/test_ci_scripts.py` fails on any `uses:` that is not a 40-hex SHA.

### DB-backed tests

The pipeline integration tests create and drop their own databases on `TG_TEST_DATABASE_URL`.
The API tests migrate and seed the empty database at `TG_API_TEST_DATABASE_URL` (without it
they start their own throwaway container through Docker). The S3 media-store test needs MinIO
at `TG_TEST_S3_ENDPOINT`. CI provides all three; locally:

```bash
docker run -d --rm --name tg-test-pg -e POSTGRES_USER=tastegraph -e POSTGRES_PASSWORD=tastegraph \
  -e POSTGRES_DB=tastegraph -p 127.0.0.1:55440:5432 pgvector/pgvector:pg16
docker run -d --rm --name tg-test-minio -e MINIO_ROOT_USER=tastegraph \
  -e MINIO_ROOT_PASSWORD=tastegraph-dev-secret -p 127.0.0.1:59440:9000 minio/minio server /data
uv run python -c "import psycopg; psycopg.connect('postgresql://tastegraph:tastegraph@localhost:55440/tastegraph', autocommit=True).execute('CREATE DATABASE tastegraph_api')"
TG_TEST_DATABASE_URL=postgresql://tastegraph:tastegraph@localhost:55440/tastegraph \
TG_API_TEST_DATABASE_URL=postgresql+asyncpg://tastegraph:tastegraph@localhost:55440/tastegraph_api \
TG_TEST_S3_ENDPOINT=http://localhost:59440 \
  uv run pytest --cov=tastegraph_ml --cov=tastegraph_eval --junitxml=data/derived/pytest.xml
uv run python scripts/ci/check_skips.py data/derived/pytest.xml
docker stop tg-test-pg tg-test-minio
```

`check_skips.py` accepts only the opt-in real-model skips (`TG_TEST_MODELS=1` downloads SigLIP
2); any other skip in a CI run means a service is not wired and fails the job (review COR-05).

### Eval smoke

`make eval-smoke` writes to the untracked `data/derived/eval_smoke` (review P4-ML-08: it used to
write into the tracked `docs/eval/smoke`). The committed copy in `docs/eval/smoke` is what the
web unit tests and the compose example (`TASTEGRAPH_EVAL_REPORT_PATH=/app/docs/eval/smoke/report.json`)
read, so it must match the code: after any change under `packages/ml` or `packages/eval` that
moves a smoke number, run `make eval-smoke-docs` and commit the result. `make eval-smoke-check`
(the CI job) says which field went stale. The smoke numbers are a harness check on a synthetic
bundle, never results.

### E2E: which fixture, and why

The brief asks for Playwright against the docker compose stack in CI. `make seed` cannot run in
CI: it needs the 3.25 GB ABO image archive (`IMAGES_TAR_SIZE` in `infra/scripts/seed.sh`) and the
SigLIP 2 / DINOv2 weights (2.9 GiB + 661 MiB in this machine's Hugging Face cache, `du -shL`).
The CI-sized fixture is `scripts/ci/seed_synthetic.py`:

- it writes a tiny synthetic ABO download (`tastegraph_pipeline.testing.build_abo`: 8
  categories x 40 listings plus deliberate junk, generated 256 px product shots: a 1.7 MB tar; 322 items after curation, loaded in 5.2 s
  on the development machine);
- it runs the **real** `ingest`, `images`, `dedupe`, `project` and `load` stages on it (real
  thumbnails, real projections, real HNSW indexes, real alembic migration); only the model
  forward pass is replaced, by the torch-free `fake_embed_stage` (same files, same four spaces,
  Gaussian vectors seeded by each image's SHA-256);
- the thumbnails go to `data/derived/ci_seed/media`, which `infra/docker-compose.ci.yml` mounts
  in place of `data/media`, so a local run never mixes with a real seed.

Considered and rejected: a cached small real seed (the small-image archive is one tar, so a
slice still needs the whole download once, and the cache would hold ABO images plus model
weights, several GB, under GitHub's per-repository cache limit and with a redistribution
question for the images); the API's `dev_seed` (its image keys point at files
that do not exist, so every image-loading assertion would fail).

Consequence: on the stack job, recommendations are random by construction. The suite checks
behaviour (journeys, persistence, resume, switching, accessibility, network failure), never
taste. Taste quality is the evaluation harness's job (`make eval`).

`make e2e-stack` uses its own compose project (`tastegraph-e2e`) and ports (postgres 55432,
minio 59000/59001, api 58000, web 53000; override with `E2E_STACK_*`), and always ends with
`docker compose down -v --rmi local`. The individual steps are `e2e-stack-up`,
`e2e-stack-seed`, `e2e-stack-test` and `e2e-stack-down`.

### Visual baselines

Playwright stores baselines per OS (`apps/web/e2e/__screenshots__/{darwin,linux}/`). CI
compares the Linux set inside `mcr.microsoft.com/playwright:v1.66.1-noble` (pinned by digest).
After a deliberate UI change, re-render them in that same image and review the diff:

```bash
make e2e-baselines-linux      # visual.spec.ts --update-snapshots in the pinned image
git diff --stat apps/web/e2e/__screenshots__/linux
make e2e-linux-clean          # optional: drop the Linux node_modules / .next volumes
```

The image tag must equal `@playwright/test` in `apps/web/package.json`; bump the Makefile
`PLAYWRIGHT_IMAGE` and the `e2e-mock` job together (a test checks both). The local runs use the
arm64 variant of the image on Apple silicon and CI the amd64 variant; the comparison tolerance
(`maxDiffPixelRatio: 0.01`) covers anti-aliasing differences between the two.

## Local stack

```bash
make up && make seed     # postgres + pgvector, minio, api, web; then the real catalog
make logs                # follow the logs
make down                # stop (volumes kept)
docker compose -f infra/docker-compose.yml down -v   # stop and delete the data volumes
```

### Hardening (review SEC-P4-07)

Every service runs with `no-new-privileges` and CPU / memory / PID limits; api and web also run
with every capability dropped and a read-only root filesystem (`/tmp` and the Next.js cache are
tmpfs). Override the api / web limits with `API_CPU_LIMIT`, `API_MEM_LIMIT` (default 2g: one worker peaked at 491.9 MiB with the full catalog in
`docs/perf.md`, and a catalog hot reload briefly holds a second copy),
`WEB_CPU_LIMIT`, `WEB_MEM_LIMIT` (default 512m). The load-test override starts
`PERF_API_WORKERS` uvicorn workers, each with its own catalog copy (4 workers peaked at
1,743.9 MiB in `docs/perf.md`): raise `API_MEM_LIMIT` with it, e.g. `API_MEM_LIMIT=4g`.
An api container killed by the memory limit shows `OOMKilled: true` in `docker inspect`.

### Database roles (review SEC-P4-04)

| Role | Used by | Rights |
|---|---|---|
| `tastegraph` (`POSTGRES_USER`) | alembic migrations (entrypoint, through `TASTEGRAPH_MIGRATION_DATABASE_URL`), `make seed`, `tastegraph-pipeline activate` | owner, superuser (the image's bootstrap user) |
| `tastegraph_app` (`TASTEGRAPH_APP_DB_USER`) | the API server, `tastegraph-api-purge` | CONNECT, schema USAGE, SELECT / INSERT / UPDATE / DELETE on every table, USAGE / SELECT on sequences (also on tables created by later migrations); no DDL, no `COPY ... PROGRAM` |

`infra/db/init/002_roles.sh` creates the app role on the first start of a new volume. A volume
created before it existed has no app role, and the api then fails to connect with `password
authentication failed for user "tastegraph_app"`. Run once:

```bash
make db-roles            # idempotent; also re-applies TASTEGRAPH_APP_DB_PASSWORD
docker compose -f infra/docker-compose.yml restart api
```

Set `POSTGRES_PASSWORD` and `TASTEGRAPH_APP_DB_PASSWORD` in a git-ignored `.env` for anything
beyond a local demo.

## Dependency audit

`make audit` (CI job `audit`) runs `pnpm audit --prod --audit-level=high` and `pip-audit
--strict` (pinned version, `PIP_AUDIT_VERSION`) on `uv export --frozen --no-dev`. An advisory
can only be accepted in the Makefile's `AUDIT_IGNORE`, with its reason next to it. Accepted
today (2026-12-30):

| Advisory | Package | Why accepted | Remove when |
|---|---|---|---|
| GHSA-rr9w-vmjp-9cg9 (CVE-2026-137940) | pillow 13.0.0 (no fixed release listed) | crash in `ImageMath` integer divide on a mode-I image from a crafted TIFF; nothing calls `ImageMath`, the pipeline decodes only JPEG / PNG / WEBP (`images.DECODE_FORMATS`), and pillow is not in the API image | a fixed pillow is in `uv.lock` |
