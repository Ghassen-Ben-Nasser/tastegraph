# Tastegraph developer entry points. Run `make help` for the list.
SHELL := /bin/bash
.DEFAULT_GOAL := help

COMPOSE := docker compose -f infra/docker-compose.yml
MYPY_STRICT := packages/ml/src packages/eval/src services/api/src services/api/alembic packages/ml/benchmarks
MYPY_LENIENT := services/pipeline/src

.PHONY: help install up down logs seed eval eval-tuning eval-smoke test test-py test-web lint typecheck fmt api-client

help: ## Show available targets
	@grep -E '^[a-zA-Z0-9_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

install: ## Install Python (uv) and JS (pnpm) dependencies
	uv sync
	pnpm install

up: ## Start the local stack (postgres+pgvector, minio, api, web)
	$(COMPOSE) up -d --build

down: ## Stop the local stack (volumes are kept)
	$(COMPOSE) down

logs: ## Tail stack logs
	$(COMPOSE) logs -f

seed: ## Download ABO if missing, run the pipeline (cached), write the eval bundle, load Postgres (full catalog; SEED_LIMIT=N for a slice; hi-res originals auto, SEED_ORIGINALS=0/1 to force)
	./infra/scripts/seed.sh

EVAL_OUT ?= docs/eval
EVAL_SMOKE_OUT ?= docs/eval/smoke
EVAL_TUNING_OUT ?= docs/eval/tuning

EVAL_RUNS ?= data/derived/eval_runs

eval: ## Full evaluation on the real eval bundle (regenerates docs/eval/*; resumable via EVAL_RUNS checkpoints)
	uv run tastegraph-eval run --config packages/eval/configs/full.toml --out $(EVAL_OUT) --checkpoint-dir $(EVAL_RUNS)

eval-tuning: ## Tuning-split ablations (defaults are chosen here, never on evaluation users; regenerates docs/eval/tuning)
	uv run tastegraph-eval run --config packages/eval/configs/tuning.toml --out $(EVAL_TUNING_OUT) --checkpoint-dir $(EVAL_RUNS)

eval-smoke: ## Small-N evaluation on the synthetic bundle (< 2 min, CI); EVAL_SMOKE_OUT=dir
	uv run tastegraph-eval run --config packages/eval/configs/smoke.toml --out $(EVAL_SMOKE_OUT)

test: test-py test-web ## Run all tests

test-py: ## Run Python tests (coverage gate >= 85% on tastegraph_ml + tastegraph_eval)
	uv run pytest --cov=tastegraph_ml --cov=tastegraph_eval --cov-report=term

test-web: ## Run web unit tests (vitest)
	pnpm -C apps/web test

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

.PHONY: e2e
e2e: ## Playwright e2e on the running stack (make up && make seed first); desktop + mobile, one worker; E2E_ARGS="--repeat-each=3"
	E2E_BASE_URL=$${E2E_BASE_URL:-http://localhost:$${WEB_PORT:-3000}} E2E_API_URL=$${E2E_API_URL:-http://localhost:$${API_PORT:-8000}} pnpm -C apps/web exec playwright test $(E2E_ARGS)
