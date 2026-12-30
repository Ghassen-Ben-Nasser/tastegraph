# Tastegraph

A visual discovery engine for furniture aesthetics. It learns what a designer likes from their
reactions to images (swipes, pairwise choices, grid picks), with no style categories and no
questionnaire. It then gives them an editable taste profile and recommendations that explain
themselves.

> Status: **Phase 0 (Day 1)**. Scaffold, architecture decisions and frozen interfaces.
> Results, screenshots and a live demo link will be added once the evaluation harness has produced
> real numbers. This README will not show a metric that the harness did not produce.

## Repository layout

```
apps/web/              Next.js (App Router) + TypeScript strict + Tailwind
services/api/          FastAPI, Pydantic v2, versioned /v1, Alembic migrations
services/pipeline/     Offline ingest / clean / embed / project jobs (Typer CLI)
packages/ml/           Preference-learning strategies (numpy + scipy only)
packages/eval/         Simulated designers, metrics, report generation
packages/api-client/   TS client generated from the OpenAPI schema
infra/                 docker-compose (Postgres 16 + pgvector, MinIO, API, web), Dockerfiles
docs/                  PLAN, ADRs, architecture, design, decisions log
```

## Quickstart (development)

Requirements: [uv](https://docs.astral.sh/uv/), Node 22 LTS (frozen in `.nvmrc`) with pnpm,
Docker. Node 22 is required (vitest and jsdom need it); if your default Node is older, select 22
in every new shell first:

```bash
nvm install 22 && nvm use 22   # or: nvm alias default 22
make install       # uv sync + pnpm install
make test          # pytest + vitest
make lint          # ruff + eslint
make typecheck     # mypy --strict + tsc
make up            # local stack via docker compose
make seed          # download ABO if missing, run the pipeline, load Postgres + media
make eval          # full evaluation (docs/eval); make eval-smoke for the small-N harness check
```

## CI

`.github/workflows/ci.yml` runs every gate on each push and pull request: ruff, mypy, pytest
with the 85% coverage gate and the DB / S3 integration tests (pgvector service, MinIO), the
eval smoke test (twice, deterministic, committed report fresh), vitest + `next build`,
Playwright against the mock API (Linux visual baselines) and against the docker compose stack
seeded with a synthetic catalog, a dependency audit and a compose config check. Every job is a
make target you can run locally; [`docs/RUNBOOK.md`](docs/RUNBOOK.md) maps each job to its
command and covers the local stack's operations.

```bash
make eval-smoke-check   # CI job eval-smoke
make e2e-linux          # CI job e2e-mock (pinned Playwright image)
make e2e-stack          # CI job e2e-stack (compose stack + synthetic seed, then teardown)
make audit              # CI job audit
```

## Decisions

See [`docs/adr/`](docs/adr/README.md) for architecture decisions, and
[`docs/DECISIONS_LOG.md`](docs/DECISIONS_LOG.md) for the trade-offs and surprises along the way.

## Data

Product images and metadata come from the Amazon Berkeley Objects dataset (CC BY 4.0). Attribution
and terms are in [`DATA_LICENSE.md`](DATA_LICENSE.md).

## License

Source code: MIT, see [`LICENSE`](LICENSE). Data and model licenses: [`DATA_LICENSE.md`](DATA_LICENSE.md).
