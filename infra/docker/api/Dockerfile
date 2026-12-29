# syntax=docker/dockerfile:1
# TODO Phase 1: harden (multi-stage with uv cache mounts, pinned base digest, alembic upgrade on start).
# Placeholder that builds and runs the Day 1 API skeleton as a non-root user.
FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH=/opt/venv/bin:$PATH
WORKDIR /app
COPY pyproject.toml uv.lock ./
COPY packages/ml packages/ml
COPY packages/eval packages/eval
COPY services/api services/api
COPY services/pipeline services/pipeline
RUN uv sync --frozen --no-dev --package tastegraph-api
RUN useradd --create-home --uid 10001 app
USER app
EXPOSE 8000
ENV TASTEGRAPH_API_HOST=0.0.0.0 TASTEGRAPH_API_PORT=8000
CMD ["tastegraph-api"]
