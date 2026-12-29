# Tastegraph developer entry points. Run `make help` for the list.
SHELL := /bin/bash
.DEFAULT_GOAL := help

COMPOSE := docker compose -f infra/docker-compose.yml
MYPY_STRICT := packages/ml/src packages/eval/src services/api/src services/api/alembic packages/ml/benchmarks
MYPY_LENIENT := services/pipeline/src

.PHONY: help install up down logs seed eval eval-smoke test test-py test-web lint typecheck fmt api-client

help: ## Show available targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

install: ## Install Python (uv) and JS (pnpm) dependencies
	uv sync
	pnpm install

up: ## Start the local stack (postgres+pgvector, minio, api, web)
	$(COMPOSE) up -d --build

down: ## Stop the local stack (volumes are kept)
	$(COMPOSE) down

logs: ## Tail stack logs
	$(COMPOSE) logs -f

seed: ## Load cleaned catalog, embeddings and projections into Postgres
	@echo "seed: TODO Phase 1 (tastegraph-pipeline ingest/embed/seed)"

eval: ## Run the full evaluation harness (regenerates docs/eval/*)
	@echo "eval: TODO Phase 2 (tastegraph-eval full run)"

eval-smoke: ## Run a small-N evaluation for CI
	@echo "eval-smoke: TODO Phase 2 (tastegraph-eval small-N run)"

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
