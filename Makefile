# Tastegraph developer entry points. Run `make help` for the list.
SHELL := /bin/bash
.DEFAULT_GOAL := help

COMPOSE := docker compose -f infra/docker-compose.yml
PIP_AUDIT_VERSION ?= 2.9.0
AUDIT_REQS ?= data/derived/audit-requirements.txt
# Advisories accepted after review, each with its reason (docs/RUNBOOK.md, "Dependency audit"):
#   GHSA-rr9w-vmjp-9cg9 (CVE-2026-137940, pillow 13.0.0, no fixed release yet): a crash in
#   ImageMath integer divide on a mode-I image from a crafted TIFF. Unreachable here: nothing calls
#   ImageMath, the pipeline decodes only JPEG / PNG / WEBP (images.DECODE_FORMATS), and pillow is
#   not in the API image. Drop the ignore once a fixed pillow is locked.
AUDIT_IGNORE ?= GHSA-rr9w-vmjp-9cg9
MYPY_STRICT := packages/ml/src packages/eval/src services/api/src services/api/alembic packages/ml/benchmarks
MYPY_LENIENT := services/pipeline/src

# The CI lint, typecheck, eval-smoke and e2e-stack jobs install the locked environment without
# torch's Linux-only CUDA stack (nvidia-*, cuda-*, triton: about 2.6 GB of x86_64 wheels per
# job). None of them imports torch: mypy only reads torch's type hints (so torch itself stays),
# and the synthetic seed runs the torch-free stages. python-test installs everything, because
# one embed-stage test imports torch. The list is read from uv.lock, so a new CUDA wheel is
# skipped too. CI sets UV_NO_SYNC=1 so that a later `uv run` does not install them again.
UV_CI_SKIP = $(shell grep -oE '^name = "(nvidia-[a-z0-9-]+|cuda-[a-z0-9-]+|triton)"' uv.lock | cut -d'"' -f2)

.PHONY: help install ci-sync check-images up down logs seed eval eval-tuning eval-smoke eval-smoke-docs eval-smoke-check test test-py test-web test-ci-scripts lint typecheck fmt api-client audit db-roles

help: ## Show available targets
	@grep -E '^[a-zA-Z0-9_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

install: ## Install Python (uv) and JS (pnpm) dependencies
	uv sync
	pnpm install

ci-sync: ## CI: install the locked Python environment without the CUDA wheels (run later steps with UV_NO_SYNC=1)
	uv sync --frozen $(addprefix --no-install-package ,$(UV_CI_SKIP))

check-images: ## CI: fail if a pinned image (compose, Dockerfiles, workflow) no longer resolves on its registry
	bash scripts/ci/check_images.sh

up: ## Start the local stack (postgres+pgvector, minio, api, web)
	$(COMPOSE) up -d --build

down: ## Stop the local stack (volumes are kept)
	$(COMPOSE) down

logs: ## Tail stack logs
	$(COMPOSE) logs -f

seed: ## Download ABO if missing, run the pipeline (cached), write the eval bundle, load Postgres (full catalog; SEED_LIMIT=N for a slice; hi-res originals auto, SEED_ORIGINALS=0/1 to force)
	./infra/scripts/seed.sh

EVAL_OUT ?= docs/eval
# Untracked by default (review P4-ML-08): `make eval-smoke` never dirties docs/eval/smoke.
EVAL_SMOKE_OUT ?= data/derived/eval_smoke
EVAL_SMOKE_DOCS := docs/eval/smoke
EVAL_SMOKE_CHECK_DIR ?= data/derived/eval_smoke_check
EVAL_TUNING_OUT ?= docs/eval/tuning

EVAL_RUNS ?= data/derived/eval_runs

eval: ## Full evaluation on the real eval bundle (regenerates docs/eval/*; resumable via EVAL_RUNS checkpoints)
	uv run tastegraph-eval run --config packages/eval/configs/full.toml --out $(EVAL_OUT) --checkpoint-dir $(EVAL_RUNS)

eval-tuning: ## Tuning-split ablations (defaults are chosen here, never on evaluation users; regenerates docs/eval/tuning)
	uv run tastegraph-eval run --config packages/eval/configs/tuning.toml --out $(EVAL_TUNING_OUT) --checkpoint-dir $(EVAL_RUNS)

eval-smoke: ## Small-N evaluation on the synthetic bundle (< 2 min); writes EVAL_SMOKE_OUT (default: untracked data/derived/eval_smoke)
	uv run tastegraph-eval run --config packages/eval/configs/smoke.toml --out $(EVAL_SMOKE_OUT)

eval-smoke-docs: ## Regenerate the committed smoke report (docs/eval/smoke) after an ml / eval change
	uv run tastegraph-eval run --config packages/eval/configs/smoke.toml --out $(EVAL_SMOKE_DOCS)

eval-smoke-check: ## CI gate: eval-smoke twice; fails on errors, non-determinism or a stale docs/eval/smoke
	$(MAKE) --no-print-directory eval-smoke EVAL_SMOKE_OUT=$(EVAL_SMOKE_CHECK_DIR)/a
	$(MAKE) --no-print-directory eval-smoke EVAL_SMOKE_OUT=$(EVAL_SMOKE_CHECK_DIR)/b
	uv run python scripts/ci/smoke_compare.py $(EVAL_SMOKE_CHECK_DIR)/a $(EVAL_SMOKE_CHECK_DIR)/b --committed $(EVAL_SMOKE_DOCS)

test: test-py test-web ## Run all tests

test-py: ## Run Python tests (coverage gate >= 85% on tastegraph_ml + tastegraph_eval)
	uv run pytest --cov=tastegraph_ml --cov=tastegraph_eval --cov-report=term

test-web: ## Run web unit tests (vitest)
	pnpm -C apps/web test

test-ci-scripts: ## Tests of the CI helpers and of scripts/perf, scripts/originals (outside the root testpaths)
	uv run pytest -p no:cacheprovider scripts/ci/tests scripts/perf/tests scripts/originals/tests scripts/eval/tests $(CI_SCRIPTS_PYTEST_ARGS)

lint: ## Lint Python (ruff) and web (eslint)
	uv run ruff check .
	uv run ruff format --check .
	pnpm -r --if-present lint

typecheck: ## Type-check Python (mypy) and TypeScript (tsc)
	uv run mypy $(MYPY_STRICT)
	uv run mypy $(MYPY_LENIENT)
	pnpm -r --if-present typecheck

fmt: ## Auto-format Python and apply safe lint fixes
	uv run ruff format .
	uv run ruff check --fix .

api-client: ## Generate the TS API client from the OpenAPI schema
	pnpm -C packages/api-client generate

audit: ## Dependency audit (CI job `audit`): pnpm prod deps (high and up) and the locked Python runtime deps
	pnpm audit --prod --audit-level=high
	uv export --frozen --no-dev --no-emit-workspace --no-hashes --quiet -o $(AUDIT_REQS)
	uvx --from pip-audit==$(PIP_AUDIT_VERSION) pip-audit --strict --no-deps --disable-pip -r $(AUDIT_REQS) \
		$(foreach id,$(AUDIT_IGNORE),--ignore-vuln $(id))

db-roles: ## Create / refresh the DML-only API role on a running stack (once, for volumes made before SEC-P4-04)
	$(COMPOSE) exec -T postgres bash < infra/db/init/002_roles.sh

.PHONY: e2e
e2e: ## Playwright e2e on the running stack (make up && make seed first); desktop + mobile, one worker; E2E_ARGS="--repeat-each=3"
	E2E_BASE_URL=$${E2E_BASE_URL:-http://localhost:$${WEB_PORT:-3000}} E2E_API_URL=$${E2E_API_URL:-http://localhost:$${API_PORT:-8000}} pnpm -C apps/web exec playwright test $(E2E_ARGS)

# ------------------------------------------------------------------- CI E2E (review COR-05)
# The pinned Playwright image: the same Chromium and fonts as the CI job `e2e-mock`. Keep the tag
# equal to apps/web's @playwright/test version (scripts/ci/tests checks it).
PLAYWRIGHT_IMAGE ?= mcr.microsoft.com/playwright:v1.66.1-noble@sha256:6e51ecafc37cbc4a35e851b5610767561f89e7f0de7d2e91032b74a24f854199
E2E_CONTAINER_VOLUMES := -v tastegraph-e2e-nm:/work/node_modules -v tastegraph-e2e-web-nm:/work/apps/web/node_modules \
	-v tastegraph-e2e-client-nm:/work/packages/api-client/node_modules -v tastegraph-e2e-next:/work/apps/web/.next \
	-v tastegraph-e2e-store:/root/.local/share/pnpm

.PHONY: e2e-mock e2e-linux e2e-baselines-linux e2e-linux-clean e2e-stack e2e-stack-up e2e-stack-seed e2e-stack-test e2e-stack-down

e2e-mock: ## Playwright against the mock API on this machine (no stack; this OS's baselines)
	E2E_MOCK=1 pnpm -C apps/web exec playwright test $(E2E_ARGS)

e2e-linux: ## CI job e2e-mock, locally: the mock-API suite in the pinned Playwright image (Linux baselines)
	docker run --rm --ipc=host -e CI=true -v "$(CURDIR)":/work $(E2E_CONTAINER_VOLUMES) -w /work $(PLAYWRIGHT_IMAGE) \
		bash scripts/ci/e2e-container.sh $(E2E_ARGS)

e2e-baselines-linux: ## Re-render the Linux visual baselines (apps/web/e2e/__screenshots__/linux) after a deliberate UI change
	$(MAKE) --no-print-directory e2e-linux E2E_ARGS="visual.spec.ts --update-snapshots $(E2E_ARGS)"

e2e-linux-clean: ## Remove the docker volumes that e2e-linux uses (Linux node_modules, .next, pnpm store)
	docker volume rm tastegraph-e2e-nm tastegraph-e2e-web-nm tastegraph-e2e-client-nm tastegraph-e2e-next tastegraph-e2e-store

# Compose stack + synthetic seed (scripts/ci/seed_synthetic.py). Own project name, media dir and
# ports, so it never touches a running dev stack; override E2E_STACK_* to move them.
E2E_STACK_PROJECT ?= tastegraph-e2e
E2E_STACK_WORK ?= $(CURDIR)/data/derived/ci_seed
E2E_STACK_PG_PORT ?= 55432
E2E_STACK_MINIO_PORT ?= 59000
E2E_STACK_MINIO_CONSOLE_PORT ?= 59001
E2E_STACK_API_PORT ?= 58000
E2E_STACK_WEB_PORT ?= 53000
E2E_STACK_ENV := COMPOSE_PROJECT_NAME=$(E2E_STACK_PROJECT) CI_MEDIA_DIR=$(E2E_STACK_WORK)/media CI_EXAMPLE_DIR=$(E2E_STACK_WORK)/example \
	POSTGRES_PORT=$(E2E_STACK_PG_PORT) MINIO_PORT=$(E2E_STACK_MINIO_PORT) MINIO_CONSOLE_PORT=$(E2E_STACK_MINIO_CONSOLE_PORT) \
	API_PORT=$(E2E_STACK_API_PORT) WEB_PORT=$(E2E_STACK_WEB_PORT)
# Extra `-f <file>` overrides for a local experiment (e.g. a different image); CI leaves it empty.
E2E_STACK_COMPOSE_EXTRA ?=
E2E_STACK_COMPOSE := $(E2E_STACK_ENV) docker compose -f infra/docker-compose.yml -f infra/docker-compose.ci.yml $(E2E_STACK_COMPOSE_EXTRA)

e2e-stack: ## CI job e2e-stack, locally: compose stack + synthetic seed + Playwright, then teardown (no ABO download)
	$(MAKE) --no-print-directory e2e-stack-up
	$(MAKE) --no-print-directory e2e-stack-seed
	$(MAKE) --no-print-directory e2e-stack-test || { $(E2E_STACK_COMPOSE) logs --tail 200 api web; $(MAKE) --no-print-directory e2e-stack-down; exit 1; }
	$(MAKE) --no-print-directory e2e-stack-down

e2e-stack-up: ## Build and start the E2E stack (waits for every healthcheck)
	mkdir -p $(E2E_STACK_WORK)/media $(E2E_STACK_WORK)/example
	$(E2E_STACK_COMPOSE) up -d --build --wait --wait-timeout 300

e2e-stack-seed: ## Load the synthetic catalog into the E2E stack, then wait for /v1/ready
	TASTEGRAPH_DATABASE_URL=postgresql://tastegraph:tastegraph@localhost:$(E2E_STACK_PG_PORT)/tastegraph \
		uv run python scripts/ci/seed_synthetic.py --work $(E2E_STACK_WORK) --media-dir $(E2E_STACK_WORK)/media \
		--media-base-url http://localhost:$(E2E_STACK_API_PORT)/media
	# The example session on the synthetic catalog (the committed fixture names real items).
	TASTEGRAPH_DATABASE_URL=postgresql://tastegraph:tastegraph@localhost:$(E2E_STACK_PG_PORT)/tastegraph \
		uv run python -I services/api/scripts/make_example_fixture.py --write --auto --check \
		--out $(E2E_STACK_WORK)/example/example_fixture.json
	uv run python scripts/ci/wait_ready.py http://localhost:$(E2E_STACK_API_PORT)/v1/ready --timeout 120

e2e-stack-test: ## Playwright (desktop + mobile, one worker) against the E2E stack; visual baselines are e2e-linux's job
	CI=true E2E_BASE_URL=http://localhost:$(E2E_STACK_WEB_PORT) E2E_API_URL=http://localhost:$(E2E_STACK_API_PORT) \
		pnpm -C apps/web exec playwright test --ignore-snapshots $(E2E_ARGS)

e2e-stack-down: ## Stop the E2E stack; delete its volumes and locally built images
	$(E2E_STACK_COMPOSE) down -v --rmi local --remove-orphans

# ------------------------------------------------------------- production-mode stack (Phase 7)
# infra/docker-compose.prod.yml: the production images run as production runs them (one-shot
# migration job, DML-only DB role, S3 media from MinIO, strict CORS, metrics token, no mounts).
# Secrets come from infra/.env.prod (generated once, git-ignored). docs/DEPLOY.md has the details.
.PHONY: up-prod seed-prod smoke-prod down-prod env-example env-example-check

up-prod: ## Production-mode stack on ports 56000 (web) / 60000 (api) / 59000 (MinIO) / 54000 (pg)
	./infra/scripts/prod.sh up

seed-prod: ## Seed the production-mode stack (owner role; media to MinIO through the S3 backend)
	./infra/scripts/prod.sh seed

smoke-prod: ## Check the production-mode stack: ready, headers, CORS, users, media, Playwright
	./infra/scripts/prod.sh smoke

down-prod: ## Stop the production-mode stack; delete its volumes and locally built images
	./infra/scripts/prod.sh down

env-example: ## Regenerate infra/deploy/env.production.example from settings.py, the pipeline and the web
	uv run python infra/deploy/gen_env_example.py --write

env-example-check: ## Fail if infra/deploy/env.production.example is stale or misses a variable
	uv run python infra/deploy/gen_env_example.py --check
