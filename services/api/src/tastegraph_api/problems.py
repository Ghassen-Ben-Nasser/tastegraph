"""RFC 9457 ``application/problem+json`` errors with stable ``urn:tastegraph:problem:*`` types.

Every error the API returns, including framework errors (404 for unknown routes, 405, request
validation) and unexpected exceptions (500), goes through :func:`problem_response`, so clients
only ever have to handle one error shape.
"""

from __future__ import annotations

import logging
import socket
from collections.abc import Mapping
from http import HTTPStatus
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from sqlalchemy import exc as sa_exc
from starlette.exceptions import HTTPException as StarletteHTTPException

from tastegraph_api.logs import current_request_id

__all__ = [
    "DEPENDENCY_ERRORS",
    "PROBLEM_CONTENT_TYPE",
    "ProblemError",
    "install_problem_handlers",
    "problem_response",
]

PROBLEM_CONTENT_TYPE = "application/problem+json"
PROBLEM_PREFIX = "urn:tastegraph:problem:"

log = logging.getLogger("tastegraph.errors")

DEPENDENCY_ERRORS: tuple[type[Exception], ...] = (
    sa_exc.OperationalError,
    sa_exc.InterfaceError,
    sa_exc.TimeoutError,
    ConnectionError,
    TimeoutError,
    socket.gaierror,
)
"""Exceptions that mean "the database is unreachable / overloaded" -> 503 + ``Retry-After``
(``asyncio.TimeoutError`` is :class:`TimeoutError`; asyncpg raises ``ConnectionRefusedError``
or ``socket.gaierror`` before SQLAlchemy can wrap them)."""

_SLUG_BY_STATUS: dict[int, str] = {
    400: "bad-request",
    401: "unauthorized",
    403: "forbidden",
    404: "not-found",
    405: "method-not-allowed",
    409: "conflict",
    413: "payload-too-large",
    415: "unsupported-media-type",
    422: "validation",
    429: "rate-limited",
    500: "internal",
    503: "unavailable",
}


class ProblemError(Exception):
    """Raise anywhere in a request to return a problem+json response.

    Args:
        status: HTTP status code.
        slug: Problem type slug (``urn:tastegraph:problem:<slug>``).
        title: Short, stable, human-readable summary of the problem type.
        detail: Occurrence-specific explanation.
        headers: Extra response headers (e.g. ``Retry-After``, ``WWW-Authenticate``).
        extra: Extension members (e.g. ``current_state_version``).
    """

    def __init__(
        self,
        status: int,
        slug: str,
        title: str,
        detail: str | None = None,
        *,
        headers: Mapping[str, str] | None = None,
        **extra: Any,
    ) -> None:
        super().__init__(detail or title)
        self.status = status
        self.slug = slug
        self.title = title
        self.detail = detail
        self.headers = dict(headers or {})
        self.extra = extra


def problem_response(
    status: int,
    slug: str,
    title: str,
    *,
    detail: str | None = None,
    instance: str | None = None,
    headers: Mapping[str, str] | None = None,
    extra: Mapping[str, Any] | None = None,
) -> JSONResponse:
    """Build a problem+json response; ``request_id`` is taken from the log context."""
    body: dict[str, Any] = {"type": PROBLEM_PREFIX + slug, "title": title, "status": status}
    if detail:
        body["detail"] = detail
    if instance:
        body["instance"] = instance
    request_id = current_request_id()
    if request_id:
        body["request_id"] = request_id
    if extra:
        body.update(extra)
    return JSONResponse(
        body, status_code=status, headers=dict(headers or {}), media_type=PROBLEM_CONTENT_TYPE
    )


def _title(status: int) -> str:
    try:
        return HTTPStatus(status).phrase
    except ValueError:
        return "Error"


def _validation_errors(exc: RequestValidationError) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for err in exc.errors():
        loc = [p if isinstance(p, int) else str(p) for p in err.get("loc", ())]
        out.append({"loc": loc, "msg": str(err.get("msg", "")), "type": str(err.get("type", ""))})
    return out


def _missing_idempotency_key(errors: list[dict[str, Any]]) -> bool:
    return any(
        e["type"] == "missing"
        and len(e["loc"]) == 2
        and e["loc"][0] == "header"
        and str(e["loc"][1]).lower() == "idempotency-key"
        for e in errors
    )


def install_problem_handlers(app: FastAPI) -> None:
    """Register exception handlers that render every error as problem+json."""

    @app.exception_handler(ProblemError)
    async def _problem(request: Request, exc: ProblemError) -> JSONResponse:
        return problem_response(
            exc.status,
            exc.slug,
            exc.title,
            detail=exc.detail,
            instance=request.url.path,
            headers=exc.headers,
            extra=exc.extra,
        )

    @app.exception_handler(RequestValidationError)
    async def _validation(request: Request, exc: RequestValidationError) -> JSONResponse:
        errors = _validation_errors(exc)
        if _missing_idempotency_key(errors):
            return problem_response(
                400,
                "missing-idempotency-key",
                "Missing Idempotency-Key header",
                detail=f"{request.method} {request.url.path} requires an Idempotency-Key header.",
                instance=request.url.path,
            )
        return problem_response(
            422,
            "validation",
            "Request validation failed",
            instance=request.url.path,
            extra={"errors": errors},
        )

    @app.exception_handler(StarletteHTTPException)
    async def _http(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        status = exc.status_code
        detail = exc.detail if isinstance(exc.detail, str) else None
        title = _title(status)
        return problem_response(
            status,
            _SLUG_BY_STATUS.get(status, "error"),
            title,
            detail=detail if detail != title else None,
            instance=request.url.path,
            headers=exc.headers,
        )

    async def _unavailable(request: Request, exc: Exception) -> JSONResponse:
        # The database is unreachable / the pool timed out: a dependency outage, not a bug.
        log.warning(
            "dependency unavailable",
            extra={"path": request.url.path, "error": f"{type(exc).__name__}: {exc}"},
        )
        return problem_response(
            503,
            "unavailable",
            "Service temporarily unavailable",
            detail="A dependency (database) is unavailable; retry shortly.",
            instance=request.url.path,
            headers={"Retry-After": "1"},
        )

    for exc_type in DEPENDENCY_ERRORS:
        app.add_exception_handler(exc_type, _unavailable)

    @app.exception_handler(Exception)
    async def _unhandled(request: Request, exc: Exception) -> JSONResponse:
        log.exception("unhandled error", extra={"path": request.url.path})
        return problem_response(500, "internal", "Internal server error", instance=request.url.path)
