"""FastAPI application factory.

``create_app()`` wires settings, the async engine, the catalog loader, middleware (request id,
structured access log, Prometheus, strict CORS, rate limiting), RFC 9457 error handlers, the
``/v1`` routes and, when ``TASTEGRAPH_MEDIA_BACKEND=local``, static ``/media`` files.

The app never runs migrations (``alembic upgrade head`` is a release / seed step; the Docker
entrypoint runs it before uvicorn, see ``infra/docker/api/entrypoint.sh``).
"""

from __future__ import annotations

import logging
import mimetypes
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI
from fastapi.openapi.utils import get_openapi
from fastapi.staticfiles import StaticFiles
from starlette.middleware.cors import CORSMiddleware

from tastegraph_api import __version__
from tastegraph_api.logs import configure_logging
from tastegraph_api.middleware import (
    BodyLimitMiddleware,
    RateLimitMiddleware,
    RequestContextMiddleware,
)
from tastegraph_api.problems import install_problem_handlers
from tastegraph_api.routes import NO_VALIDATION_ERROR_OPS, ops, v1
from tastegraph_api.runtime import Runtime
from tastegraph_api.schemas import Problem
from tastegraph_api.settings import Settings

__all__ = ["create_app"]

log = logging.getLogger("tastegraph.app")

# StaticFiles guesses Content-Type from the OS mime table, which lacks these in slim images
# (WebP was served as application/octet-stream in the compose container).
mimetypes.add_type("image/webp", ".webp")
mimetypes.add_type("image/avif", ".avif")

EXPOSED_HEADERS = ["X-Request-ID", "Idempotency-Replayed", "Location", "Retry-After", "ETag"]
ALLOWED_HEADERS = [
    "Authorization",
    "Content-Type",
    "Idempotency-Key",
    "If-None-Match",
    "X-Request-ID",
]


def _openapi(app: FastAPI) -> dict[str, Any]:
    """FastAPI's document, adjusted to the draft's conventions.

    * FastAPI's implicit ``422 HTTPValidationError`` responses become ``Problem`` responses
      (that is what the error handlers actually return) and its two helper schemas are dropped.
    * Operations that only take path ids never fail validation (malformed ids are 404), so
      FastAPI's implicit 422 is removed from them.
    * ``Problem`` (referenced from ``responses`` only) is added to the components.
    """
    if app.openapi_schema:
        return app.openapi_schema
    doc = get_openapi(
        title=app.title,
        version=app.version,
        summary="Visual furniture-aesthetic discovery engine — sessions, interactions, taste "
        "profiles.",
        routes=app.routes,
        tags=[
            {"name": t}
            for t in (
                "sessions",
                "interaction",
                "profile",
                "recommendations",
                "lab",
                "catalog",
                "eval",
                "ops",
            )
        ],
        separate_input_output_schemas=False,
    )
    schemas = doc.setdefault("components", {}).setdefault("schemas", {})
    problem = Problem.model_json_schema(ref_template="#/components/schemas/{model}")
    schemas.update(problem.pop("$defs", {}))
    schemas["Problem"] = problem
    for name in ("HTTPValidationError", "ValidationError"):
        schemas.pop(name, None)
    for item in doc.get("paths", {}).values():
        for op in item.values():
            if op.get("operationId") in NO_VALIDATION_ERROR_OPS:
                op.get("responses", {}).pop("422", None)
            response = op.get("responses", {}).get("422")
            if response and "application/json" in response.get("content", {}):
                response["description"] = "Request failed validation."
                response["content"] = {
                    "application/problem+json": {"schema": {"$ref": "#/components/schemas/Problem"}}
                }
    app.openapi_schema = doc
    return doc


def create_app(settings: Settings | None = None, runtime: Runtime | None = None) -> FastAPI:
    """Build the application. Pass ``runtime`` to share an engine (tests)."""
    settings = settings or (runtime.settings if runtime else Settings())
    configure_logging(settings.log_level, json_output=settings.log_json)
    rt = runtime or Runtime.from_settings(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        await rt.startup()
        try:
            yield
        finally:
            if runtime is None:
                await rt.shutdown()

    app = FastAPI(
        title="Tastegraph API",
        version=__version__,
        lifespan=lifespan,
        separate_input_output_schemas=False,
    )
    app.state.runtime = rt
    install_problem_handlers(app)
    app.include_router(v1)
    app.include_router(ops)
    if settings.media_backend == "local":
        settings.media_root.mkdir(parents=True, exist_ok=True)
        app.mount("/media", StaticFiles(directory=settings.media_root), name="media")

    # Starlette: the last middleware added is the outermost.
    app.add_middleware(BodyLimitMiddleware, max_bytes=settings.max_body_bytes)
    app.add_middleware(
        RateLimitMiddleware,
        limiter=rt.limiter,
        session_limiter=rt.session_limiter,
        lab_limiter=rt.lab_limiter,
        metrics=rt.metrics,
        trusted_proxy_hops=settings.trusted_proxy_hops,
        enabled=lambda: settings.rate_limit_enabled,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_methods=["GET", "POST", "PATCH", "PUT", "OPTIONS"],
        allow_headers=ALLOWED_HEADERS,
        expose_headers=EXPOSED_HEADERS,
        allow_credentials=False,
        max_age=600,
    )
    app.add_middleware(RequestContextMiddleware, metrics=rt.metrics)
    app.openapi = lambda: _openapi(app)  # type: ignore[method-assign]
    return app


def app_factory() -> FastAPI:
    """Entry point for ``uvicorn --factory tastegraph_api.main:app_factory``."""
    return create_app()
