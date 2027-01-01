# Runbook

How to run, test, evaluate and operate Tastegraph. The commands come from the Makefile, the
scripts and the phase runs of this repository. The operational procedures in §5 follow the code
paths named next to them, but have not been rehearsed end to end on a production host. Every
number names its source: a committed report, or the command that measured it. The system design
is in [`ARCHITECTURE.md`](ARCHITECTURE.md).

**Contents**

1. [Prerequisites](#1-prerequisites)
2. [Local stack](#2-local-stack)
3. [Evaluation](#3-evaluation)
4. [Tests and CI](#4-tests-and-ci)
5. [Operational procedures](#5-operational-procedures)
6. [Troubleshooting](#6-troubleshooting)
7. [Environment variables](#7-environment-variables)

## 1. Prerequisites

- [uv](https://docs.astral.sh/uv/), Python 3.12 (uv installs it).
- Node 22 (`.nvmrc`) with pnpm. vitest and jsdom need Node 22. Select it in every new shell:
  `source ~/.nvm/nvm.sh && nvm use 22`.
- Docker with compose v2.
- For `make seed` on Apple silicon the pipeline uses MPS. Other machines fall back to CUDA or
  CPU (`TASTEGRAPH_DEVICE` forces one).

### Time and disk on a fresh clone

Measured on 2026-12-30 on a fresh `git clone` of commit `156e31f`, on an Apple M3 Pro (12 cores,
36 GiB) shared with other workloads (1-min load average under 5). Ports were moved with
`COMPOSE_PROJECT_NAME=tg-p6m` and the `*_PORT` variables. A second fresh-clone run the same day
(`tg-p6n`) gave `make up` 29.98 s and `make seed` 128.2 s (`[seed] done in 125.2s`).

| Step | Wall time | Conditions |
|---|---:|---|
| `make up` | 34.6 s | Docker layer cache warm (both images had been built on this machine before), and the old `minio/minio` image cached locally. A build from an empty Docker cache: TBD, not measured. |
| `uv sync --frozen` (first `uv run`) | 0.9 s | uv package cache warm |
| `make seed` | 2 min 12 s | Pipeline cache and ABO files already on disk, reused with `TASTEGRAPH_DERIVED_DIR` / `TASTEGRAPH_ABO_DIR` (`[seed] done in 130.6s`). It indexed 3,465 originals, loaded 3,465 items with 10,395 embedding rows, and wrote 20,542 media objects. |
| `make seed` from nothing | TBD | Not timed end to end on a clean machine. The last full rebuild of the catalog took 328 s for the pipeline stages (embedding 185.2 s) plus 462.6 s for the seed (mostly the originals fetch, 218.3 s), on a shared machine ([`data/pipeline_report.md`](data/pipeline_report.md), "Phase 5 catalog revision"). Downloading the 3.25 GB ABO image archive comes on top and depends on your connection. |

| Disk (fresh clone, current catalog) | Size | How measured |
|---|---:|---|
| Fresh clone | 151 MB | `du -sh` |
| Python environment `.venv` | 1.2 GB | `du -sh .venv` (uv clones files from its cache copy-on-write, so the real cost can be lower) |
| Docker images built (`api`, `web`) | 626 MB + 401 MB | `docker system df -v` |
| Postgres volume after seed | 302 MB | `docker system df -v` |
| `data/media` (thumbnails served at `/media`) | 435 MB | `du -sh data/media` |
| ABO downloads (`data/raw/abo`) | 3.25 GB image tar + 87 MB listings tar, + 83 MB extracted listings | sizes pinned in `infra/scripts/seed.sh`; `du -sh` |
| ABO originals for the kept items | 1.34 GB | `planned_bytes` 1,341,778,987 in the seed log |
| Pipeline cache for this catalog (`data/derived`) | about 0.97 GB | `du -sk` of the stage directories the seed used |
| Model weights (Hugging Face cache) | 2.9 GB + 661 MB | `du -shL ~/.cache/huggingface/hub/models--*` |

### Disk on the development machine

The development machine has run every catalog version of this project, so its directories also
hold media, originals and caches of earlier catalogs. That is why `data/media` and the originals
are larger here than in the fresh-clone table above (`du -sh`, 2026-12-30):

| Path | Size | What |
|---|---:|---|
| `data/raw/abo` | 3.2 G | ABO listings and the 256 px image tar (3,253,381,120 bytes, pinned in `infra/scripts/seed.sh`) |
| `data/raw/abo_originals` | 3.1 G | ABO original-resolution images, fetched for the items kept by each catalog version (1.34 GB for the current one) |
| `data/derived` | 4.1 G | Stage caches, eval bundle, eval checkpoints (`eval_runs` 1.2 G) |
| `data/media` | 724 M | Thumbnail variants served at `/media`, current and earlier catalogs (435 MB for the current one) |
| Hugging Face cache | 2.9 G + 661 M | SigLIP 2 and DINOv2 weights (`du -shL ~/.cache/huggingface/hub/models--*`) |

Keep at least 5 GiB free on top of this. The originals step skips itself when less would
remain (`services/pipeline/src/tastegraph_pipeline/hires.py`, disk guard).

## 2. Local stack

```bash
make install        # uv sync + pnpm install
make up             # postgres + pgvector, minio, api, web (docker compose, builds images)
                    # (MinIO is the community build pgsty/minio: minio/minio left Docker Hub)
make seed           # download ABO if missing, run the pipeline, load Postgres + media
make logs           # follow the logs
make down           # stop (volumes kept)
```

| Service | URL (default host port) | Health |
|---|---|---|
| web | http://localhost:3000 | `GET /` |
| api | http://localhost:8000 | liveness `GET /v1/health`; readiness `GET /v1/ready`; routing probe `GET /v1/serving` (catalog in memory only; what Fly routes on) |
| postgres | localhost:5432 | `pg_isready` |
| minio | http://localhost:9000, console :9001 | `/minio/health/live` |

Every port binds to 127.0.0.1 (`BIND_ADDR`), and each one can be moved with `POSTGRES_PORT`,
`MINIO_PORT`, `MINIO_CONSOLE_PORT`, `API_PORT` and `WEB_PORT`.

**Readiness.** The API starts before the catalog exists. `/v1/ready` answers `503` with
`"catalog": "fail"` until `make seed` has loaded one. The API then picks the catalog up within
`TASTEGRAPH_CATALOG_RETRY_S` (5 s) without a restart:

```bash
curl -s localhost:${API_PORT:-8000}/v1/ready
# {"status":"ready","checks":{"database":"ok","migrations":"ok","catalog":"ok"}}
```

**What `make seed` does.** It runs `infra/scripts/seed.sh`, which:

1. downloads the ABO archives if they are missing, verifying size and SHA-256;
2. runs `tastegraph-pipeline seed`: every stage, cached by content hash;
3. writes the eval bundle;
4. loads Postgres and the media store.

On a clean copy it took 364.3 s, including re-encoding the hi-res variants
([`docs/perf.md`](perf.md)). The Phase 5 catalog run took 462.6 s, most of it the originals
fetch and encoding ([`docs/data/pipeline_report.md`](data/pipeline_report.md)).

A warm re-run skips every pipeline stage, but it still re-plans the originals against the ABO
bucket, which needs the network: on a fresh clone with all 3,465 originals already on disk, the
`[originals]` step took 96.2 s (plan 48.6 s, fetch pass 47.5 s, 0 bytes fetched) and the whole
seed 125.2 s. Use `SEED_ORIGINALS=0` for a pure reload with no network. Options:

```bash
SEED_LIMIT=300 make seed     # category-balanced slice instead of the whole catalog
SEED_ORIGINALS=0 make seed   # 256 px variants only, no originals fetch
SEED_ORIGINALS=1 make seed   # always fetch originals (errors are fatal)
TASTEGRAPH_PIPELINE_WORKERS=4 make seed   # fewer encoder processes on a shared machine
```

**Running a second stack next to the first** (what perf and QA did on this shared machine):
give it its own project name and ports.

```bash
export COMPOSE_PROJECT_NAME=tg-mine POSTGRES_PORT=55620 MINIO_PORT=59620 MINIO_CONSOLE_PORT=59621 \
       API_PORT=58620 WEB_PORT=53620
make up && make seed
curl -s localhost:$API_PORT/v1/ready && open http://localhost:$WEB_PORT
docker compose -f infra/docker-compose.yml down -v --rmi local   # teardown: containers, volumes, built images
```

**Reusing an existing ABO download and pipeline cache** (saves about 5 GB and the downloads,
which is how the fresh-clone timings in §1 were taken):

```bash
TASTEGRAPH_ABO_DIR=<other tree>/data/raw/abo TASTEGRAPH_DERIVED_DIR=<other tree>/data/derived make seed
```

The originals have no variable of their own: they always live next to the ABO directory, in
`$(dirname $TASTEGRAPH_ABO_DIR)/abo_originals` (`services/pipeline/src/tastegraph_pipeline/hires.py`).
Pointing `TASTEGRAPH_ABO_DIR` at a directory without that sibling re-fetches about 1.34 GB.
The seed log's `example_url` always shows port 8000; the API builds the real image URLs from its
own settings, so a moved `API_PORT` still serves images correctly.

**Without Docker, for API or web development:**

```bash
uv run alembic -c services/api/alembic.ini upgrade head   # against TASTEGRAPH_DATABASE_URL
uv run tastegraph-api                                      # 127.0.0.1:8000
pnpm -C apps/web dev                                       # http://localhost:3000
pnpm -C apps/web mock-api                                  # optional: the Playwright mock API
make api-client                                            # regenerate packages/api-client after an API change
```

**Where compose reads `.env`.** `make` calls `docker compose -f infra/docker-compose.yml`, so
compose reads **`infra/.env`**, not a `.env` at the repository root. Both paths are git-ignored.
`infra/scripts/seed.sh` runs on the host and reads `POSTGRES_*` from your shell, so export the
same values before `make seed`.

### Hardening

Every service runs with `no-new-privileges` and CPU, memory and PID limits. api and web also
drop every capability and run on a read-only root filesystem (`/tmp` and the Next.js cache are
tmpfs).

- Override the api limits with `API_CPU_LIMIT` and `API_MEM_LIMIT`. The memory default is 2g:
  one worker peaked at 491.9 MiB with the full catalog ([`docs/perf.md`](perf.md)), and a
  catalog hot reload briefly holds a second copy.
- Override the web limits with `WEB_CPU_LIMIT` and `WEB_MEM_LIMIT` (default 512m).
- Each uvicorn worker holds its own catalog copy: 4 workers peaked at 1,743.9 MiB in
  `docs/perf.md`. Raise `API_MEM_LIMIT` with `TASTEGRAPH_WORKERS`.
- An api container killed by the memory limit shows `OOMKilled: true` in `docker inspect`.

### Database roles

| Role | Used by | Rights |
|---|---|---|
| `tastegraph` (`POSTGRES_USER`) | alembic migrations (entrypoint, through `TASTEGRAPH_MIGRATION_DATABASE_URL`), `make seed`, `tastegraph-pipeline activate` | owner, superuser (the image's bootstrap user) |
| `tastegraph_app` (`TASTEGRAPH_APP_DB_USER`) | the API server, `tastegraph-api-purge` | CONNECT, schema USAGE; SELECT only on the catalog tables (`items`, `item_images`, `embeddings`, `projections`, `projection_points`) and `alembic_version`; SELECT / INSERT / UPDATE / DELETE on `sessions`, SELECT / INSERT / UPDATE on `strategy_states`, SELECT / INSERT on the append-only `events`; USAGE / SELECT on sequences. No DDL, no `COPY ... PROGRAM` (review DS-P7-05). |

`infra/db/init/002_roles.sh` creates the app role on the first start of a new volume; it needs
`TASTEGRAPH_APP_DB_PASSWORD` and has no fallback password (the dev compose passes its dev
value). The table grants are applied by `tastegraph-migrate` after every migration
(`tastegraph_api.db.grants`, which also narrows a role an older script gave DML on every
table); a new table must be listed there, or the API role cannot use it. A volume
created before that script existed has no app role. The API then fails with `password
authentication failed for user "tastegraph_app"`. Run `make db-roles` once (see
[§5](#rotate-secrets)).

## 3. Evaluation

```bash
make eval            # full run on the real eval bundle; writes docs/eval/{report.json,RESULTS.md,*.svg}
make eval-tuning     # tuning-split ablations (defaults are chosen here, never on evaluation users)
make eval-smoke      # small synthetic run, about 10 s; writes the untracked data/derived/eval_smoke
```

- `make eval` needs the eval bundle that `make seed` writes
  (`data/derived/eval_bundle/<projection_version>/`).
- The committed run took 2,574 s with 6 workers: 19,000 tasks, 76,000 simulated sessions, 0
  errors (`timings` and `n_errors` in `docs/eval/report.json`; run key `bc91abbd2044`, code hash
  `fe5dff08a865`).
- **Resumable.** Every finished task is appended to
  `data/derived/eval_runs/<config>-<run key>/tasks.jsonl`. Re-running the same command skips
  finished tasks, and a resumed run reports exactly what an uninterrupted one would.
- **Load guard.** Task submission pauses while the 1-minute load average is above 16
  (`--max-load`). By default the runner uses at most `min(6, cpus − 1)` workers. Both limits
  exist because an earlier run without them drove the machine to a load of about 180, and it
  rebooted ([`docs/eval/README.md`](eval/README.md)).
- For a long run, detach it and keep the log next to the checkpoint:

  ```bash
  nohup make eval > data/derived/eval_runs/full-run.log 2>&1 < /dev/null &
  wc -l data/derived/eval_runs/full-*/tasks.jsonl     # progress
  ```

The API serves `docs/eval/report.json` at `GET /v1/eval/report`, and the Evaluation page reads
it from there. The page asks for `?view=summary`: only the keys it reads, with the same printed
numbers (`services/api/src/tastegraph_api/eval_summary.py`). Without the parameter, the API
returns the file byte for byte. Results and their reading: [`docs/eval/RESULTS.md`](eval/RESULTS.md) and
[`docs/eval/ANALYSIS.md`](eval/ANALYSIS.md).

## 4. Tests and CI

```bash
make lint            # ruff check + ruff format --check + eslint
make typecheck       # mypy --strict (ml, eval, api), mypy (pipeline), tsc --noEmit
make test-py         # pytest with the 85% coverage gate on tastegraph_ml + tastegraph_eval
make test-web        # vitest
make test            # both: about 2.7 min (1,264 passed, 7 skipped, coverage 98.14%; vitest 263 passed)
make e2e             # Playwright against a running, seeded stack (desktop + mobile)
make e2e-mock        # Playwright against the mock API (no stack)
```

### CI jobs (`.github/workflows/ci.yml`)

Every CI job is a make target, so a red job can be reproduced with the command in its row.
The lint, typecheck, eval-smoke and e2e-stack jobs install with `make ci-sync` (`uv sync
--frozen` without torch's CUDA wheels) and set `UV_NO_SYNC=1` so a later `uv run` does not
install them again. `python-test` runs the full `uv sync --frozen`, because the embed-stage
test imports torch.

| Job | What it checks | Run it locally |
|---|---|---|
| `python-lint` | `ruff check .`, `ruff format --check .` | `make lint` (Python half) |
| `python-typecheck` | mypy `--strict` on ml, eval and api; lenient on the pipeline | `make typecheck` (Python half) |
| `python-test` | Every workspace test suite with the 85% coverage gate on `tastegraph_ml` + `tastegraph_eval`, including the Hypothesis property tests and the DB / S3 integration tests. Then `check_skips.py` fails the job if any of those integration tests skipped. Then `make test-ci-scripts` (CI helpers, the synthetic seed, and the DB-role test, which needs `psql`), checked the same way. | see [DB-backed tests](#db-backed-tests) |
| `eval-smoke` | `make eval-smoke` twice: no errors, the two fresh runs identical (timings and provenance stripped), and the committed `docs/eval/smoke/report.json` matching a fresh run within rel 1e-3 / abs 1e-4 (macOS and Linux floats differ by up to 2.6e-5) | `make eval-smoke-check` |
| `web-lint-typecheck` | eslint, `tsc --noEmit` | `make lint` / `make typecheck` (web half) |
| `web-test-build` | vitest, `next build` | `make test-web && pnpm -C apps/web build` |
| `e2e-mock` | The whole Playwright suite (journeys, gestures, keyboard, axe, network failure, layout, **visual baselines**) against the mock API, desktop + mobile, in the pinned Playwright image | `make e2e-linux` |
| `e2e-stack` | The whole Playwright suite against the docker compose stack seeded with a synthetic catalog; snapshots ignored (`e2e-mock` owns them) | `make e2e-stack` |
| `audit` | `pnpm audit --prod --audit-level=high`; `pip-audit --strict` on `uv export --frozen --no-dev` | `make audit` |
| `compose-config` | `make check-images` (every pinned image in compose, Dockerfiles, the workflow and the Makefile still resolves on its registry), then the compose file, the CI override and the perf override all parse | `make check-images && docker compose -f infra/docker-compose.yml config --quiet` |

All actions are pinned to full commit SHAs, with the tag in a trailing comment, and all images
are pinned by digest. To bump an action, run `git ls-remote --tags
https://github.com/<owner>/<repo>` and copy the commit of the new tag (for an annotated tag, the
`^{}` line). `scripts/ci/tests/test_ci_scripts.py` fails on any `uses:` that is not a 40-hex
SHA.

CI status on the remote: **TBD** (the repository has not been pushed).

### DB-backed tests

- The pipeline integration tests create and drop their own databases on `TG_TEST_DATABASE_URL`.
- The API tests migrate and seed the empty database at `TG_API_TEST_DATABASE_URL`. Without it,
  they start their own throwaway container through Docker.
- The S3 media-store test needs MinIO at `TG_TEST_S3_ENDPOINT`.

CI provides all three. Locally:

```bash
docker run -d --rm --name tg-test-pg -e POSTGRES_USER=tastegraph -e POSTGRES_PASSWORD=tastegraph \
  -e POSTGRES_DB=tastegraph -p 127.0.0.1:55440:5432 pgvector/pgvector:pg16
docker run -d --rm --name tg-test-minio -e MINIO_ROOT_USER=tastegraph \
  -e MINIO_ROOT_PASSWORD=tastegraph-dev-secret -p 127.0.0.1:59440:9000 \
  pgsty/minio:RELEASE.2026-08-04T00-00-00Z@sha256:b6bfe7239bfc83fb90d31612d9704d86039dd714f7904b3f1ad68f211e602372 server /data
uv run python -c "import psycopg; psycopg.connect('postgresql://tastegraph:tastegraph@localhost:55440/tastegraph', autocommit=True).execute('CREATE DATABASE tastegraph_api')"
TG_TEST_DATABASE_URL=postgresql://tastegraph:tastegraph@localhost:55440/tastegraph \
TG_API_TEST_DATABASE_URL=postgresql+asyncpg://tastegraph:tastegraph@localhost:55440/tastegraph_api \
TG_TEST_S3_ENDPOINT=http://localhost:59440 \
  uv run pytest --cov=tastegraph_ml --cov=tastegraph_eval --junitxml=data/derived/pytest.xml
uv run python scripts/ci/check_skips.py data/derived/pytest.xml
docker stop tg-test-pg tg-test-minio
```

`check_skips.py` accepts only the opt-in real-model skips (`TG_TEST_MODELS=1` downloads SigLIP
2). Any other skip in a CI run means a service is not wired, and the job fails.

### Eval smoke

- `make eval-smoke` writes to the untracked `data/derived/eval_smoke`.
- The web unit tests and the compose example
  (`TASTEGRAPH_EVAL_REPORT_PATH=/app/docs/eval/smoke/report.json`) read the committed copy in
  `docs/eval/smoke`, so that copy must match the code. After any change under `packages/ml` or
  `packages/eval` that moves a smoke number, run `make eval-smoke-docs` and commit the result.
- `make eval-smoke-check`, the CI job, names the field that went stale.
- The smoke numbers check the harness on a synthetic bundle. They are never results.
- Some quality gates print `gate [   fail]` on the synthetic bundle (for example "bayes_bt beats
  popularity on G2 NDCG@24"). That is expected: the synthetic items carry no real taste signal.
  The smoke run checks determinism and `errors=0`; gates fail the run only with `--strict-gates`.

### E2E: which fixture, and why

`make seed` cannot run in CI. It needs the 3.25 GB ABO image archive and the SigLIP 2 / DINOv2
weights (§1). The CI-sized fixture is `scripts/ci/seed_synthetic.py`:

- It writes a tiny synthetic ABO download (`tastegraph_pipeline.testing.build_abo`): 8
  categories × 40 listings plus deliberate junk, as generated 256 px product shots in a 1.7 MB
  tar. After curation that gives 322 items, loaded in 5.2 s on the development machine.
- It runs the **real** `ingest`, `images`, `dedupe`, `project` and `load` stages on that data:
  real thumbnails, real projections, real HNSW indexes, the real alembic migration. Only the
  model forward pass is replaced, by the torch-free `fake_embed_stage`. It writes the same
  files and the same four spaces, with Gaussian vectors seeded by each image's SHA-256.
- The thumbnails go to `data/derived/ci_seed/media`. `infra/docker-compose.ci.yml` mounts that
  directory in place of `data/media`, so a local run never mixes with a real seed.
- `make e2e-stack-seed` then writes an example-session fixture made on that catalog
  (`make_example_fixture.py --auto`) to `data/derived/ci_seed/example`, which the override
  mounts and names in `TASTEGRAPH_EXAMPLE_FIXTURE`. It fails the job if fewer than two looks form.

On the stack job, recommendations are therefore random by construction. The suite checks
behaviour (journeys, persistence, resume, switching, accessibility, network failure), never
taste. Taste quality is the evaluation harness's job.

`make e2e-stack` uses its own compose project (`tastegraph-e2e`) and its own ports: postgres
55432, minio 59000/59001, api 58000, web 53000 (override with `E2E_STACK_*`). It always ends
with `docker compose down -v --rmi local`. The individual steps are `e2e-stack-up`,
`e2e-stack-seed`, `e2e-stack-test` and `e2e-stack-down`.

### Visual baselines

Playwright stores baselines per OS (`apps/web/e2e/__screenshots__/{darwin,linux}/`). CI
compares the Linux set inside `mcr.microsoft.com/playwright:v1.66.1-noble`, pinned by digest.
After a deliberate UI change, re-render them in that same image and review the diff:

```bash
make e2e-baselines-linux      # visual.spec.ts --update-snapshots in the pinned image
git diff --stat apps/web/e2e/__screenshots__/linux
make e2e-linux-clean          # optional: drop the Linux node_modules / .next volumes
```

The image tag must equal `@playwright/test` in `apps/web/package.json`. Bump the Makefile's
`PLAYWRIGHT_IMAGE` and the `e2e-mock` job together; a test checks both.

### Dependency audit

`make audit` runs `pnpm audit --prod --audit-level=high` and `pip-audit --strict` (pinned at
`PIP_AUDIT_VERSION`) on `uv export --frozen --no-dev`. An advisory can only be accepted in the
Makefile's `AUDIT_IGNORE`, with its reason next to it. Accepted on 2026-12-30:

| Advisory | Package | Why accepted | Remove when |
|---|---|---|---|
| GHSA-rr9w-vmjp-9cg9 (CVE-2026-137940) | pillow 13.0.0 (no fixed release listed) | A crash in the `ImageMath` integer divide on a mode-I image from a crafted TIFF. Nothing calls `ImageMath`, the pipeline decodes only JPEG / PNG / WEBP (`images.DECODE_FORMATS`), and pillow is not in the API image. | a fixed pillow is in `uv.lock` |

## 5. Operational procedures

Commands are written for the local compose stack. `C` is shorthand:

```bash
C="docker compose -f infra/docker-compose.yml"
```

### Re-seed

```bash
make seed
```

- The load is idempotent: every write is an upsert on the natural key.
- Items that are no longer in the catalog are set `is_active = false`, never deleted, so old
  session logs still replay (`services/pipeline/src/tastegraph_pipeline/load.py`).
- The new projection version is activated in the same commit.
- A running API swaps the new catalog in within `TASTEGRAPH_CATALOG_REFRESH_S` (30 s), with no
  restart. Check it with `curl -s localhost:${API_PORT:-8000}/v1/ready` and the `catalog loaded` log line
  (`make logs`), which reports `items`, `inactive` and `model_version`.

### Full reset

```bash
$C down -v          # deletes the pgdata and miniodata volumes: every session is lost
make up && make seed
```

`data/media` and `data/derived` are host directories and survive the reset. Delete them only
when you want a cold pipeline run.

### Re-embed with a new model revision

1. Change the pinned revision (or the preprocessing version) in
   `services/pipeline/src/tastegraph_pipeline/embedders.py`. The embedding rows' `model_version`
   is derived from both, so the new vectors land next to the old ones.
2. Run `make seed`. The embed stage's cache key changes, so it recomputes. The load stage writes
   the new `(model, model_version)` rows and their projections, activates them in one commit,
   then builds the new partial HNSW index.
3. Running APIs detect the change and swap catalogs in the background (step 3 of ARCHITECTURE
   §8). Sessions on the old version are replayed into the new one on their next request.
4. Check `catalog loaded ... model_version=<new>` in the logs.

The old rows stay in `embeddings`, which is what makes rollback possible. A *different* model
(a new Hugging Face id) needs code changes: the embedder spec, the API's
`TASTEGRAPH_EMBEDDING_SPACES`, and the embedding-name enum in `services/api`. That needs an
ADR-0002 amendment.

### Catalog version flip and rollback

```bash
# list loaded versions (owner role)
$C exec postgres psql -U tastegraph -c \
  "SELECT version, model, is_active, n_items, created_at FROM projections WHERE kind = 'pca' ORDER BY created_at"
# re-activate an older one
TASTEGRAPH_DATABASE_URL=postgresql://tastegraph:tastegraph@localhost:${POSTGRES_PORT:-5432}/tastegraph \
  uv run tastegraph-pipeline activate <projection_version>
```

- `activate` flips every model's `pca`, `umap2d` and `kmedoids` projections of that version
  and deactivates the others, in one commit. APIs reload within the refresh interval.
- **Limitation:** `activate` does not touch `items.is_active`. Items that the newer load
  deactivated stay inactive and are masked from every served page. A full rollback means
  re-loading the older catalog's artifacts (`tastegraph-pipeline load` from the matching
  `data/derived` caches).
- With several API replicas behind one balancer, a replica that has not reloaded yet answers
  `503` for sessions another replica already migrated, until its own refresh (ARCHITECTURE §8).

### Rotate secrets

All of these live in `infra/.env` (git-ignored). Changing an environment value needs
`$C up -d <service>`: `docker compose restart` keeps the old environment.

| Secret | Steps |
|---|---|
| `TASTEGRAPH_METRICS_TOKEN` | Set the new value in `infra/.env`, run `$C up -d api`, then update the scraper's `Authorization: Bearer` header. The API reads it at start-up. |
| `TASTEGRAPH_APP_DB_PASSWORD` (API role) | Set it in `infra/.env`, run `make db-roles` (it re-applies the password with `ALTER ROLE`, idempotently), then `$C up -d api`. |
| `POSTGRES_PASSWORD` (owner) | The image applies it only when a volume is first created. On an existing volume, run `$C exec postgres psql -U tastegraph -c "ALTER ROLE tastegraph PASSWORD '<new>'"`, then set it in `infra/.env`, run `$C up -d api` (the entrypoint migrates as the owner), and export it before the next `make seed`. |
| `MINIO_ROOT_USER` / `MINIO_ROOT_PASSWORD` | Used by the pipeline upload with `TASTEGRAPH_MEDIA_BACKEND=s3` only. Change them in `infra/.env`, `$C up -d minio`, and pass the same values to the pipeline (`TASTEGRAPH_S3_ACCESS_KEY_ID`, `TASTEGRAPH_S3_SECRET_ACCESS_KEY`). |
| Session resume tokens | Per session, returned once, with no rotation endpoint. To revoke a session, delete it as the owner. Its states and events cascade: `$C exec postgres psql -U tastegraph -c "DELETE FROM sessions WHERE id = '<uuid>'"`. |

### Retention purge

```bash
$C exec api tastegraph-api-purge --dry-run              # counts sessions idle > TASTEGRAPH_RETENTION_IDLE_DAYS (30)
$C exec api tastegraph-api-purge --idle-days 30         # deletes in batches; idempotent; run from cron
```

### Migrations

The compose entrypoint runs `alembic upgrade head` as the owner role before starting uvicorn
(`TASTEGRAPH_MIGRATE_ON_START=1`). With more than one replica, set it to `0` and run the
migration once as a release step:

```bash
uv run alembic -c services/api/alembic.ini -x db_url=<owner URL> upgrade head
```

`0002_journey_events` adds the `journey_events` table (early-results choices and example
sessions; ADR-0005 amendment 2026-12-31). The grants step after it gives the API role
`SELECT, INSERT` on it.

### Example session fixture

"See an example result" clones `services/api/src/tastegraph_api/example_fixture.json`. It names
the catalog bundle it was built on. After a catalog rebuild, check it and, if needed, rebuild it
against a seeded database:

```bash
TASTEGRAPH_DATABASE_URL=<url> uv run python services/api/scripts/make_example_fixture.py --check   # looks and skipped reactions
TASTEGRAPH_DATABASE_URL=<url> uv run python services/api/scripts/make_example_fixture.py --write   # rewrite the fixture
```

If fewer than 80% of its reactions are on active items, the endpoint answers
`503 example-unavailable` and the landing link suggests starting a session instead. If the
loaded catalog version differs from the fixture's `catalog`, the API still clones it but logs
`example fixture was made on another catalog` and counts
`tastegraph_example_catalog_mismatch_total`: run `--check` against that catalog then.

The e2e-stack job (`make e2e-stack-seed`) writes a fixture for its synthetic catalog with
`make_example_fixture.py --write --auto --out <work>/example/example_fixture.json`; the CI
compose override mounts it and sets `TASTEGRAPH_EXAMPLE_FIXTURE`.

**Deploying the example and the journey events** (release checklist):

1. Confirm the production API serves projection `pv2-af83dde02a35` (the fixture's `catalog`),
   or run `make_example_fixture.py --check` against a database with the production catalog.
   It must print two looks.
2. Deploy the API first. Its release command (`tastegraph-migrate`) runs migration
   `0002_journey_events` and re-applies the role grants for the new table.
3. Smoke-test it: `POST /v1/sessions/example` answers 201 with 41 reactions, and
   `POST /v1/sessions/<id>/journey` with that session's token answers 201.
4. Only then deploy the web app. Shipped before the API, the landing link answers "Couldn't
   open the example" and journey events are dropped (nothing else breaks).

Funnel counts: a retried click can log the same choice twice, so count distinct sessions, e.g.
`SELECT kind, payload->>'choice', count(DISTINCT session_id) FROM journey_events GROUP BY 1, 2`.

## 6. Troubleshooting

Each row is a problem seen during this project, with its fix.

| Symptom | Cause | Fix |
|---|---|---|
| `make up` fails with `port is already allocated`, or the app shows another project's data | Another stack on the same host holds 5432, 8000 or 3000 | Pick free ports and a project name (§2, "Running a second stack"). Find the holder with `lsof -nP -iTCP:8000 -sTCP:LISTEN`. The web bakes `NEXT_PUBLIC_API_URL` from `API_PORT` at build time, and `make up` rebuilds. |
| `make up` fails to pull `minio/minio` (`pull access denied` or `manifest unknown`) | The upstream image left Docker Hub; a tree older than Phase 6 still pins it | Use the current `infra/docker-compose.yml`, which pins `pgsty/minio` by digest. `make check-images` lists any pinned image that no longer resolves. |
| `make seed` on Linux downloads the 3.25 GB archive again, or the seed-script tests time out | An older `seed.sh` called BSD `stat -f %z` first, which on GNU prints filesystem info and exits 0 | Fixed: `file_size()` now tries GNU `stat -c %s` first. |
| `/v1/ready` is `503` with `"catalog": "fail"` | No catalog loaded yet, or the API cannot read it | Run `make seed`. The API retries every 5 s. If it stays `fail` after a seed, check `make logs` for `catalog load failed` (for example, active projections of two versions). |
| The API logs `password authentication failed for user "tastegraph_app"` | The Postgres volume predates `002_roles.sh`, or the app password changed | `make db-roles`, then `$C up -d api`. |
| Product images do not load with `TASTEGRAPH_MEDIA_BACKEND=s3` | The web CSP allows images only from the API origin unless told otherwise | Rebuild the web with `NEXT_PUBLIC_MEDIA_URL=http://localhost:9000` (the media origin) and set `TASTEGRAPH_MEDIA_BASE_URL` to the bucket URL. |
| `make seed` pushes the 1-minute load very high | The hi-res stage re-encodes every image in parallel. The load reached 68.5 in the Phase 3 perf run (`docs/perf.md`), and 58 with 11 encoders in QA. | The default is now `min(cpus − 1, 6)` workers. Lower it with `TASTEGRAPH_PIPELINE_WORKERS=4`, or skip originals with `SEED_ORIGINALS=0`. |
| `make eval` makes no progress and logs that it is waiting for load | The load guard pauses submission above a 1-minute load of 16 | Expected on a busy machine. It resumes by itself. Raise it with `--max-load` only on a dedicated machine. |
| Disk fills during a seed or an eval | ABO archives, originals, stage caches and eval checkpoints add up to about 11 G (§1) | `du -sh data/raw/* data/derived/*`. Old eval checkpoints in `data/derived/eval_runs/` can go (the committed reports keep their numbers), as can unused stage keys under `data/derived/<stage>/`. `docker system df` shows image and volume use. |
| A test fails with behaviour the source no longer has, and passes in isolation | A stale `__pycache__` from moved or renamed modules (pytest runs with `--import-mode=importlib`) | `find apps packages services scripts -name __pycache__ -type d -prune -exec rm -rf {} +`, then re-run. Seen in Phases 2 and 5. |
| The real-stack e2e run, or the UI right after a seed, shows `429 Too Many Requests` | All requests from one host share one per-client bucket (20/s, burst 60). Seeding helpers and parallel tests drain it. | The recommendations grid and the Lab drawer wait out one busy refusal (`429` or `503`, honouring `Retry-After`) before they show the rate-limit message; elsewhere, wait a few seconds and reload. Run e2e with one worker, the Playwright default against a real stack (`apps/web/playwright.config.ts`). For load scripts use `scripts/perf/docker-compose.perf.yml`, or set `TASTEGRAPH_RATE_LIMIT_ENABLED=false` locally, never in production. |
| `503` with `Retry-After` under load | The strategy pool is full (4 workers + 16 queued), or the Lab pool is | Back off. For real traffic, add workers (`TASTEGRAPH_WORKERS`) and memory (`API_MEM_LIMIT`); see `docs/perf.md` runs 3 and 4. |
| `409 version-conflict` | Two writes to one session raced past 4 attempts, or a stale `expected_state_version` | Refetch and retry. In the UI, reload: the session resumes from the server's state. |
| `GET /metrics` is `404` | `TASTEGRAPH_METRICS_TOKEN` is unset (deliberate) | Set it and send `Authorization: Bearer <token>`. |
| A Hugging Face model download stalls and restarts from zero | The xet transfer backend stalled on a slow link (DECISIONS_LOG, Phase 1) | `HF_HUB_DISABLE_XET=1 make seed`. |
| vitest or jsdom errors on install or run | Node older than 22 | `source ~/.nvm/nvm.sh && nvm use 22`. |
| The api container restarts with `OOMKilled: true` | `TASTEGRAPH_WORKERS` above 1 without more memory; each worker holds the catalog | Raise `API_MEM_LIMIT` (4 workers peaked at 1,743.9 MiB, `docs/perf.md`). |

## 7. Environment variables

### API (`services/api/src/tastegraph_api/settings.py`)

Generated from the settings model. Regenerate after a settings change:

```bash
uv run python - <<'EOF'
from pathlib import Path
from tastegraph_api.settings import Settings
root = Path.cwd().resolve()
print("| Variable | Default | Description (from `settings.py`) |\n|---|---|---|")
for name, f in Settings.model_fields.items():
    d = f.get_default()
    d = f"`<repo>/{d.relative_to(root)}`" if isinstance(d, Path) else ("unset" if d is None else f"`{d}`")
    print(f"| `TASTEGRAPH_{name.upper()}` | {d} | {(f.description or '').replace('|', '/')} |")
EOF
```

| Variable | Default | Description (from `settings.py`) |
|---|---|---|
| `TASTEGRAPH_API_HOST` | `127.0.0.1` |  |
| `TASTEGRAPH_API_PORT` | `8000` |  |
| `TASTEGRAPH_WORKERS` | `1` |  |
| `TASTEGRAPH_LOG_LEVEL` | `INFO` |  |
| `TASTEGRAPH_LOG_JSON` | `True` |  |
| `TASTEGRAPH_DATABASE_URL` | `postgresql+asyncpg://tastegraph:tastegraph@localhost:5432/tastegraph` |  |
| `TASTEGRAPH_DB_POOL_SIZE` | `10` |  |
| `TASTEGRAPH_DB_MAX_OVERFLOW` | `10` |  |
| `TASTEGRAPH_DB_STATEMENT_TIMEOUT_MS` | `5000` |  |
| `TASTEGRAPH_ALEMBIC_INI` | `<repo>/services/api/alembic.ini` |  |
| `TASTEGRAPH_DEFAULT_STRATEGY` | `hybrid` | Strategy of new sessions. If it is not registered in tastegraph_ml (yet), sessions fall back to rocchio_mmr, then random (logged). |
| `TASTEGRAPH_DEFAULT_EMBEDDING` | `hybrid` | Embedding space of new sessions; must be a key of embedding_spaces. |
| `TASTEGRAPH_EMBEDDING_SPACES` | `siglip2-base=google/siglip2-base-patch16-256,dinov2-base=facebook/dinov2-base,hybrid=hybrid:siglip2+dinov2` |  |
| `TASTEGRAPH_CATALOG_RETRY_S` | `5.0` | Minimum seconds between catalog load attempts while no catalog is loaded (the API starts before `make seed` and picks the catalog up without a restart). |
| `TASTEGRAPH_CATALOG_REFRESH_S` | `30.0` | Once a catalog is loaded, seconds between checks of the active projections and active items; a change is reloaded in the background and swapped in atomically (review COR-01 / COR-02). 0 disables hot reload (then a restart picks changes up). |
| `TASTEGRAPH_STAGE_TARGETS` | `swipe=10,pair=12,grid=1` |  |
| `TASTEGRAPH_MAX_SESSION_EVENTS` | `2000` | Per-session log cap (every row: evidence, edits, undo, served). An append beyond it is 422 `session-event-limit` (review SEC-04). It also bounds the O(events) replay of a Lab strategy switch / comparison. |
| `TASTEGRAPH_MAX_SESSION_EVIDENCE` | `500` | Per-session cap on interactions (swipe / pair / grid / feed rows, undone ones included); beyond it 422 `session-event-limit` (review SEC-P4-01). |
| `TASTEGRAPH_STRICT_SERVED_CHECK` | `True` | Swipe and feed events must answer an item this session was served, at most once per item (feed: per verdict) until undone; else 422 `not-served` (review SEC-P4-02). Turn off only for synthetic load scripts that post arbitrary ids. |
| `TASTEGRAPH_STRATEGY_WORKERS` | `4` | Threads that run strategy calls off the event loop (review SEC-P4-01). |
| `TASTEGRAPH_STRATEGY_QUEUE` | `16` | Strategy calls that may wait for a worker; more are shed with 503 + Retry-After. |
| `TASTEGRAPH_SESSION_MAX_WAITERS` | `16` | Requests of one session that may wait while another of its requests runs (requests of a session are serialised); more are 429 + Retry-After. |
| `TASTEGRAPH_LAB_CACHE_SIZE` | `256` | Replayed (session, strategy) states kept in memory for Lab comparisons. |
| `TASTEGRAPH_LAB_WORKERS` | `2` | Threads of the Lab comparison pool. At most 2x this many comparisons are in flight; more are shed with 503 + Retry-After (review SEC-P2-01). |
| `TASTEGRAPH_RETENTION_IDLE_DAYS` | `30` | `tastegraph-api-purge` deletes sessions idle for longer than this. |
| `TASTEGRAPH_EVAL_REPORT_PATH` | unset | JSON served by `GET /v1/eval/report`. Unset: docs/eval/report.json of the source checkout. |
| `TASTEGRAPH_EXAMPLE_FIXTURE` | unset | Fixture cloned by `POST /v1/sessions/example`. Unset: the committed example_fixture.json (made on the real catalog). The CI stack points it at a fixture made on its synthetic catalog. |
| `TASTEGRAPH_CORS_ORIGINS` | `http://localhost:3000,http://127.0.0.1:3000` |  |
| `TASTEGRAPH_RATE_LIMIT_PER_S` | `20.0` |  |
| `TASTEGRAPH_RATE_LIMIT_BURST` | `60` |  |
| `TASTEGRAPH_RATE_LIMIT_ENABLED` | `True` |  |
| `TASTEGRAPH_SESSION_RATE_PER_S` | `0.5` | Extra bucket for `POST /v1/sessions` (anonymous session creation). |
| `TASTEGRAPH_SESSION_RATE_BURST` | `30` |  |
| `TASTEGRAPH_LAB_RATE_PER_S` | `1.0` | Extra bucket for `POST .../lab` and `PUT .../strategy` (each replays up to max_session_events rows; review SEC-P2-01). |
| `TASTEGRAPH_LAB_RATE_BURST` | `5` |  |
| `TASTEGRAPH_EXAMPLE_RATE_PER_S` | `0.1` | Extra bucket for `POST /v1/sessions/example` (each clone writes ~80 log rows; on top of the session-creation bucket). |
| `TASTEGRAPH_EXAMPLE_RATE_BURST` | `5` |  |
| `TASTEGRAPH_TRUSTED_PROXY_HOPS` | `0` | Number of reverse proxies in front of the API that append to X-Forwarded-For. 0 = use the TCP peer. n = the n-th hop from the right, never a client-written one: 1 for one appending proxy whose own address is not appended (nginx, Render). Fly.io appends the app's own IP after the client's, so it needs 2 (fly.toml sets 2 as the fallback; review DS-P7-01). |
| `TASTEGRAPH_CLIENT_IP_HEADER` | unset | Header the edge proxy sets to the client address (Fly.io: `fly-client-ip`, set in fly.toml). When set and present it is the rate-limit key; otherwise `TASTEGRAPH_TRUSTED_PROXY_HOPS` applies. Never set it when clients can reach the API without that proxy. docs/DEPLOY.md §8 checks it on the first deploy. |
| `TASTEGRAPH_MAX_BODY_BYTES` | `65536` |  |
| `TASTEGRAPH_METRICS_TOKEN` | unset | Bearer token required by `GET /metrics` (review SEC-P4-03). Unset: `/metrics` answers 404. |
| `TASTEGRAPH_EXPOSE_DOCS` | `False` | Serve the interactive `/docs` and `/redoc` pages (off by default, review SEC-P4-03; `/openapi.json` is always served). |
| `TASTEGRAPH_READINESS_CACHE_S` | `1.5` | `GET /v1/ready` reuses its last result for this long (it runs two DB queries and is not rate limited). |
| `TASTEGRAPH_LIMIT_CONCURRENCY` | `200` | uvicorn: 503 above this many in-flight requests. |
| `TASTEGRAPH_MEDIA_BACKEND` | `local` |  |
| `TASTEGRAPH_MEDIA_ROOT` | `<repo>/data/media` |  |
| `TASTEGRAPH_MEDIA_BASE_URL` | `http://localhost:8000/media` |  |

Notes on the rows without a description:

- `TASTEGRAPH_DEFAULT_EMBEDDING` defaults to `hybrid`, the space the evaluation ran in, in
  code and in compose (a unit test keeps the two equal). A synthetic catalog seeded under one
  other space name must set it to that name.
- `TASTEGRAPH_EMBEDDING_SPACES` maps a logical space name to `embeddings.model`.
  `TASTEGRAPH_STAGE_TARGETS` sets the onboarding length per stage.
- `TASTEGRAPH_CORS_ORIGINS` takes exact origins, comma-separated; `*` is refused at start-up.
- `TASTEGRAPH_RATE_LIMIT_*` is the per-client token bucket (requests per second, burst);
  `TASTEGRAPH_RATE_LIMIT_ENABLED=false` turns every bucket off.
- `TASTEGRAPH_MEDIA_BACKEND=local` serves `TASTEGRAPH_MEDIA_ROOT` at `/media`.
  `TASTEGRAPH_MEDIA_BASE_URL` is the prefix of every image URL the API returns.
- `TASTEGRAPH_WORKERS` is the number of uvicorn processes, each with its own catalog copy.

### Container and compose only

| Variable | Default | Read by |
|---|---|---|
| `TASTEGRAPH_MIGRATE_ON_START` | `1` in the image; `0` in the prod stack and on Fly | `infra/docker/api/entrypoint.sh`: run `tastegraph-migrate` before the server |
| `TASTEGRAPH_MIGRATION_DATABASE_URL` | owner URL in compose | `tastegraph-migrate` (`infra/docker/api/migrate.sh`) only. The entrypoint unsets it before the server starts, and passes it through when the command is `tastegraph-migrate` (the prod `migrate` job, Fly's `release_command`). |
| `TASTEGRAPH_MIGRATE_ATTEMPTS` / `TASTEGRAPH_MIGRATE_RETRY_S` | `30` / `2` | `tastegraph-migrate` (`python -m tastegraph_api.db.wait`): connection attempts while the database is unreachable, and the seconds between them. The migration itself runs once; a real error is not retried (review DS-P7-08). |
| `POSTGRES_USER` / `POSTGRES_PASSWORD` / `POSTGRES_DB` | `tastegraph` / `tastegraph` / `tastegraph` | postgres image (first start), `seed.sh` |
| `TASTEGRAPH_APP_DB_USER` / `TASTEGRAPH_APP_DB_PASSWORD` | `tastegraph_app` / required by `002_roles.sh` (no default; the dev compose passes `tastegraph-app`) | `002_roles.sh`, the API's database URL in compose; the user name also by `tastegraph-migrate` (grants) |
| `MINIO_ROOT_USER` / `MINIO_ROOT_PASSWORD`, `S3_BUCKET` | `tastegraph` / `tastegraph-dev-secret`, `tastegraph-images` | minio, `seed.sh` with the s3 backend |
| `BIND_ADDR` | `127.0.0.1` | every published port |
| `POSTGRES_PORT`, `MINIO_PORT`, `MINIO_CONSOLE_PORT`, `API_PORT`, `WEB_PORT` | 5432, 9000, 9001, 8000, 3000 | published host ports |
| `API_CPU_LIMIT`, `API_MEM_LIMIT`, `WEB_CPU_LIMIT`, `WEB_MEM_LIMIT` | 2, 2g, 1, 512m | container limits |
| `CI_MEDIA_DIR` | required by the CI override | `infra/docker-compose.ci.yml` |
| `CI_EXAMPLE_DIR` | required by the CI override (the synthetic example fixture) | `infra/docker-compose.ci.yml` |

The dev compose file also passes `TASTEGRAPH_S3_*` to the api container. The API does not read
them: it only builds URLs from `TASTEGRAPH_MEDIA_BASE_URL`, and uploads are the pipeline's job.
The production-mode stack and Fly give the API no S3 credentials at all.

### Production

- **Full list.** Every variable, grouped by where production sets it, is in
  [`infra/deploy/env.production.example`](../infra/deploy/env.production.example). The groups
  are: Fly secrets, `fly.toml` `[env]`, image defaults, code defaults, the database-role setup,
  the pipeline seed, and the Vercel env.
- **Generated, with a guard.** `make env-example` generates it from `settings.py`, the
  container scripts, `002_roles.sh`, the pipeline and the web.
  `services/api/tests/test_env_example.py` (part of `make test-py`) fails if a new variable
  is missing or the file is stale. It also fails if `fly.toml` sets a name nothing reads.
- **Local production-mode stack** (`infra/docker-compose.prod.yml`, `make up-prod`):
  - It reads its secrets from `infra/.env.prod`. That file is generated once with random
    values, mode 600, and git-ignored: `POSTGRES_PASSWORD`, `TASTEGRAPH_APP_DB_PASSWORD`,
    `MINIO_ROOT_PASSWORD`, `TASTEGRAPH_METRICS_TOKEN`.
  - Each one is required (`${VAR:?}`).
  - The host ports default to 54000 (Postgres), 59000 / 60001 (MinIO), 60000 (API) and
    56000 (web). They can be overridden with the same names as the dev stack, and
    `PROD_ENV_FILE` selects another secrets file.
- **Deployment** steps, costs and rollback: [`docs/DEPLOY.md`](DEPLOY.md).

### Web (build time; `NEXT_PUBLIC_*` values are inlined by `next build`)

| Variable | Default | Effect |
|---|---|---|
| `NEXT_PUBLIC_API_URL` | `http://localhost:${API_PORT:-8000}` | API origin; also a CSP `connect-src` |
| `NEXT_PUBLIC_MEDIA_URL` | the API URL | Second CSP `img-src` origin; set it for an S3, R2 or CDN media host |
| `NEXT_PUBLIC_REPO_URL` | unset | Shows the "Data license" link in the footer. Compose passes it as a build argument (empty by default, which hides the link). |

### Pipeline (`services/pipeline/src/tastegraph_pipeline/config.py`)

| Variable | Default | Meaning |
|---|---|---|
| `TASTEGRAPH_ABO_DIR` | `<repo>/data/raw/abo` | ABO download. The originals always go to its sibling `abo_originals` (no variable of their own) |
| `TASTEGRAPH_DERIVED_DIR` | `<repo>/data/derived` | Stage caches |
| `TASTEGRAPH_MEDIA_DIR` | `<repo>/data/media` | Local media root |
| `TASTEGRAPH_DATABASE_URL` | `postgresql://tastegraph:tastegraph@localhost:5432/tastegraph` | Target database (owner role) |
| `TASTEGRAPH_MEDIA_BACKEND` | `local` | `local` or `s3` |
| `TASTEGRAPH_MEDIA_BASE_URL` | depends on the backend | Public base URL of media keys |
| `TASTEGRAPH_S3_ENDPOINT_URL` / `_BUCKET` / `_ACCESS_KEY_ID` / `_SECRET_ACCESS_KEY` / `_REGION` | — / — / — / — / `us-east-1` | S3-compatible store |
| `TASTEGRAPH_DEVICE` | auto: `mps`, then `cuda`, then `cpu` | Torch device for embedding |
| `TASTEGRAPH_PIPELINE_WORKERS` | `min(cpus − 1, 6)` | Image-encoding worker processes |
| `SEED_LIMIT`, `SEED_ORIGINALS` | `0` (whole catalog), unset (auto) | `infra/scripts/seed.sh` |
