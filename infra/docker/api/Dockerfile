# syntax=docker/dockerfile:1
# Tastegraph API image: multi-stage, uv-based, non-root, with a healthcheck.
#
# Build (from the repo root):  docker build -f infra/docker/api/Dockerfile -t tastegraph-api .
#
# Only the `tastegraph-api` package and its dependencies (tastegraph-ml: numpy + scipy) are
# installed; the pipeline's torch / transformers / umap stack is never pulled in (ADR-0006).
# The other workspace members contribute their pyproject.toml only, which uv needs to read the
# workspace lockfile.

# Pinned by tag and multi-arch index digest (review SEC-P4-05; `docker buildx imagetools inspect`).
ARG PYTHON_IMAGE=python:3.12-slim-bookworm@sha256:632b142d1919e68b62ff253ce73cec78dc0ea7ae7809f096f50e36311ac3d0b2
ARG UV_IMAGE=ghcr.io/astral-sh/uv:0.12.18@sha256:3adc3706091ce7c2fe595e669628caedd6d951551b92b258b7e7dbe06d9440bc

FROM ${UV_IMAGE} AS uv

# --------------------------------------------------------------------------------- build stage
FROM ${PYTHON_IMAGE} AS build
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/opt/venv
WORKDIR /app

# 1) Third-party dependencies only (cached layer; changes only when the lockfile changes).
COPY pyproject.toml uv.lock ./
COPY packages/ml/pyproject.toml packages/ml/README.md packages/ml/
COPY packages/eval/pyproject.toml packages/eval/README.md packages/eval/
COPY services/api/pyproject.toml services/api/README.md services/api/
COPY services/pipeline/pyproject.toml services/pipeline/README.md services/pipeline/
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --package tastegraph-api --no-install-workspace

# 2) Our code, installed non-editable into the venv.
COPY packages/ml/src packages/ml/src
COPY services/api/src services/api/src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --package tastegraph-api --no-editable \
    && ! /opt/venv/bin/python -c "import torch" 2>/dev/null

# ------------------------------------------------------------------------------- runtime stage
FROM ${PYTHON_IMAGE} AS runtime
RUN groupadd --system --gid 10001 app \
    && useradd --system --uid 10001 --gid app --home-dir /app --shell /usr/sbin/nologin app
WORKDIR /app
COPY --from=build /opt/venv /opt/venv
# Alembic scripts: the entrypoint (or a release job) runs `alembic upgrade head`; the app never
# migrates by itself.
COPY services/api/alembic.ini services/api/alembic.ini
COPY services/api/alembic services/api/alembic
COPY --chmod=0755 infra/docker/api/entrypoint.sh /usr/local/bin/tastegraph-entrypoint
COPY --chmod=0755 infra/docker/api/migrate.sh /usr/local/bin/tastegraph-migrate
# The committed evaluation report, served by GET /v1/eval/report (Phase 7: production has no
# docs/eval mount; the local compose stack mounts docs/eval over this path, so `make eval` output
# still shows up without a rebuild).
COPY docs/eval/report.json /app/docs/eval/report.json
RUN mkdir -p /app/data/media && chown -R app:app /app/data

ENV PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    OPENBLAS_NUM_THREADS=1 \
    VECLIB_MAXIMUM_THREADS=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    TASTEGRAPH_API_HOST=0.0.0.0 \
    TASTEGRAPH_API_PORT=8000 \
    TASTEGRAPH_ALEMBIC_INI=/app/services/api/alembic.ini \
    TASTEGRAPH_MEDIA_ROOT=/app/data/media \
    TASTEGRAPH_EVAL_REPORT_PATH=/app/docs/eval/report.json \
    TASTEGRAPH_MIGRATE_ON_START=1

USER app
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --start-period=20s --retries=5 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/v1/health', timeout=2)"]
ENTRYPOINT ["tastegraph-entrypoint"]
CMD ["tastegraph-api"]
