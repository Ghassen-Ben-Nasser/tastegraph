"""Pure-ASGI middleware: request ids + access log + metrics, rate limiting, body size limit.

Order (outermost first), as installed by :func:`tastegraph_api.main.create_app`::

    RequestContext  ->  CORS  ->  RateLimit  ->  BodyLimit  ->  FastAPI routing / handlers

``RequestContext`` is outermost so that every response (429s, 413s, 500s and CORS preflights
included) carries ``X-Request-ID`` and ``X-Content-Type-Options: nosniff`` and is timed; it
also turns an unhandled exception into a 500 problem while the request id is still bound.
``CORS`` wraps the limiter and the body limit so that a 429 / 413 is readable by the browser.
"""

from __future__ import annotations

import logging
import re
import time
import uuid
from collections.abc import Callable
from typing import Any

from starlette.datastructures import Headers, MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from tastegraph_api.logs import request_id_var, session_id_var, strategy_var
from tastegraph_api.metrics import Metrics
from tastegraph_api.problems import problem_response
from tastegraph_api.ratelimit import (
    RateDecision,
    RequestCharge,
    TokenBucketLimiter,
    request_charge_var,
)

__all__ = ["BodyLimitMiddleware", "RateLimitMiddleware", "RequestContextMiddleware", "client_key"]

access_log = logging.getLogger("tastegraph.access")
error_log = logging.getLogger("tastegraph.errors")

_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")
_UNVERSIONED_EXEMPT = ("/metrics", "/v1/health", "/v1/ready", "/v1/serving")
_EXAMPLE_PATH = "/v1/sessions/example"
_SESSION_CREATING = frozenset({"/v1/sessions", _EXAMPLE_PATH})
_LAB_COSTLY = re.compile(r"^/v1/sessions/[^/]+/(lab|strategy)$")
_LAB_METHODS = frozenset({"POST", "PUT"})


def _route_template(scope: Scope) -> str:
    route = scope.get("route")
    path = getattr(route, "path", None)
    if isinstance(path, str):
        return path
    if scope.get("path", "").startswith("/media/"):
        return "/media"
    return "unmatched"


class RequestContextMiddleware:
    """Assign / echo ``X-Request-ID``, time the request, log it and record its histogram.

    Session endpoints (``/v1/sessions/...``) get ``Cache-Control: no-store``: ``GET .../next``
    and ``.../recommendations`` change server state and must never be cached (ADR-0005).
    """

    def __init__(self, app: ASGIApp, metrics: Metrics) -> None:
        self.app = app
        self.metrics = metrics

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        incoming = Headers(scope=scope).get("x-request-id", "")
        request_id = incoming if _REQUEST_ID_RE.match(incoming) else uuid.uuid4().hex
        tokens = (
            request_id_var.set(request_id),
            session_id_var.set(None),
            strategy_var.set(None),
        )
        path: str = scope.get("path", "")
        no_store = path.startswith("/v1/sessions")
        status = 500
        started = False
        start = time.perf_counter()

        async def send_wrapper(message: Message) -> None:
            nonlocal status, started
            if message["type"] == "http.response.start":
                started = True
                status = int(message["status"])
                headers = MutableHeaders(scope=message)
                headers["X-Request-ID"] = request_id
                headers["X-Content-Type-Options"] = "nosniff"
                if no_store:
                    headers["Cache-Control"] = "no-store"
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        except Exception:
            # Rendered here (not in Starlette's outer ServerErrorMiddleware) so that the 500
            # body and the log line still carry the request id.
            error_log.exception("unhandled error", extra={"path": path})
            if started:
                raise
            response = problem_response(500, "internal", "Internal server error", instance=path)
            await response(scope, receive, send_wrapper)
        finally:
            elapsed = time.perf_counter() - start
            route = _route_template(scope)
            method = scope.get("method", "")
            self.metrics.http_duration.labels(
                route=route, method=method, status=str(status)
            ).observe(elapsed)
            if route not in ("/metrics", "/v1/health", "/v1/serving"):
                access_log.info(
                    "request",
                    extra={
                        "method": method,
                        "route": route,
                        "path": path,
                        "status": status,
                        "duration_ms": round(elapsed * 1000, 3),
                    },
                )
            request_id_var.reset(tokens[0])
            session_id_var.reset(tokens[1])
            strategy_var.reset(tokens[2])


def client_key(
    scope: Scope, trusted_proxy_hops: int = 0, client_ip_header: str | None = None
) -> str:
    """The rate-limit key of a request: the client address as seen by the last trusted proxy.

    With ``trusted_proxy_hops = 0`` it is the TCP peer. Behind ``n`` proxies that each *append*
    to ``X-Forwarded-For`` (nginx ``$proxy_add_x_forwarded_for``, Render, Fly, most load
    balancers), the hop the outermost trusted proxy wrote is the ``n``-th from the **right**;
    everything to its left is client-controlled and is never used (taking the leftmost hop
    would let a client pick a fresh bucket per request). Missing / short headers fall back to
    the peer address.

    ``client_ip_header`` (for example ``fly-client-ip``) takes precedence when it is set and the
    request carries it: the edge proxy writes that header itself, overwriting any client value.
    On Fly.io the rightmost ``X-Forwarded-For`` entry is the app's own (shared) IP, not the
    client's, so ``trusted_proxy_hops = 1`` there would put every visitor in one bucket (review
    DS-P7-01). Without the header the ``X-Forwarded-For`` / peer rules above apply.
    """
    if client_ip_header:
        value = Headers(scope=scope).get(client_ip_header, "").strip()
        if value:
            return value
    client: Any = scope.get("client")
    peer = str(client[0]) if client else "unknown"
    if trusted_proxy_hops <= 0:
        return peer
    forwarded = ",".join(Headers(scope=scope).getlist("x-forwarded-for"))
    hops = [h.strip() for h in forwarded.split(",") if h.strip()]
    if len(hops) < trusted_proxy_hops:
        return peer
    return hops[-trusted_proxy_hops]


class RateLimitMiddleware:
    """Per-client token bucket; 429 problem+json with ``Retry-After`` when exhausted.

    The key is :func:`client_key` (the ``client_ip_header`` value if configured and present,
    else the peer address or the ``trusted_proxy_hops``-th ``X-Forwarded-For`` hop from the
    right). ``POST /v1/sessions`` and ``POST /v1/sessions/example`` additionally draw from a
    stricter ``session_limiter`` (anonymous session creation is the cheapest way to grow the
    database), and the example also from its own ``example_limiter`` (one clone writes ~80 log
    rows). ``POST .../lab`` and ``PUT .../strategy`` draw from ``lab_limiter`` (each replays up
    to ``max_session_events`` log rows into a strategy). Every bucket is checked before any is
    charged. Health, readiness, metrics, media and CORS preflights are exempt.
    """

    def __init__(
        self,
        app: ASGIApp,
        limiter: TokenBucketLimiter,
        metrics: Metrics,
        *,
        trusted_proxy_hops: int = 0,
        client_ip_header: str | None = None,
        session_limiter: TokenBucketLimiter | None = None,
        lab_limiter: TokenBucketLimiter | None = None,
        example_limiter: TokenBucketLimiter | None = None,
        enabled: Callable[[], bool] = lambda: True,
    ) -> None:
        self.app = app
        self.limiter = limiter
        self.session_limiter = session_limiter
        self.lab_limiter = lab_limiter
        self.example_limiter = example_limiter
        self.metrics = metrics
        self.trusted_proxy_hops = trusted_proxy_hops
        self.client_ip_header = client_ip_header
        self.enabled = enabled

    def _buckets(self, path: str, method: object) -> list[TokenBucketLimiter]:
        """The buckets this request draws from: always the general one, plus the stricter ones
        of the costly endpoints."""
        buckets = [self.limiter]
        if method == "POST" and path in _SESSION_CREATING and self.session_limiter is not None:
            buckets.append(self.session_limiter)
        if method == "POST" and path == _EXAMPLE_PATH and self.example_limiter is not None:
            # An example clone writes ~80 log rows: its own small bucket (review R3).
            buckets.append(self.example_limiter)
        if method in _LAB_METHODS and _LAB_COSTLY.match(path) and self.lab_limiter is not None:
            buckets.append(self.lab_limiter)
        return buckets

    def _admit(self, key: str, path: str, method: object) -> RateDecision:
        """Check every bucket first, then take one token from each, so a request one bucket
        refuses spends nothing from the others (review R3)."""
        buckets = self._buckets(path, method)
        for bucket in buckets:
            decision = bucket.peek(key)
            if not decision.allowed:
                return decision
        for bucket in buckets:
            decision = bucket.hit(key)
        return decision

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        path: str = scope.get("path", "")
        if (
            scope["type"] != "http"
            or not self.enabled()
            or scope.get("method") == "OPTIONS"
            or path in _UNVERSIONED_EXEMPT
            or path.startswith("/media/")
        ):
            await self.app(scope, receive, send)
            return
        key = client_key(scope, self.trusted_proxy_hops, self.client_ip_header)
        decision = self._admit(key, path, scope.get("method"))
        if decision.allowed:
            charge = RequestCharge()
            token = request_charge_var.set(charge)
            try:
                await self.app(scope, receive, send)
            finally:
                request_charge_var.reset(token)
                self.limiter.charge(key, charge.extra)
            return
        self.metrics.rate_limited.inc()
        response = problem_response(
            429,
            "rate-limited",
            "Too many requests",
            detail=f"Retry after {decision.retry_after_s} s.",
            instance=path,
            headers={"Retry-After": str(decision.retry_after_s)},
        )
        await response(scope, receive, send)


_BODY_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})


class BodyLimitMiddleware:
    """Reject request bodies larger than ``max_bytes`` with 413 before the app parses them.

    A declared ``Content-Length`` above the limit is answered at once, without reading the body.
    Otherwise (chunked or undeclared bodies) the body is buffered up to the limit and the
    request is answered with 413 as soon as it passes it; a body within the limit is handed to
    the app unchanged. Real payloads are a few KiB (an event names at most 48 ids), so the
    buffer is small and Starlette never holds an oversized body in memory.
    """

    def __init__(self, app: ASGIApp, max_bytes: int) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def _reject(self, scope: Scope, receive: Receive, send: Send) -> None:
        response = problem_response(
            413,
            "payload-too-large",
            "Payload too large",
            detail=f"Request bodies are limited to {self.max_bytes} bytes.",
            instance=scope.get("path"),
            headers={"Connection": "close"},
        )
        await response(scope, receive, send)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope.get("method") not in _BODY_METHODS:
            await self.app(scope, receive, send)
            return
        declared = Headers(scope=scope).get("content-length")
        if declared is not None and (not declared.isdigit() or int(declared) > self.max_bytes):
            await self._reject(scope, receive, send)
            return
        chunks: list[bytes] = []
        size = 0
        while True:
            message = await receive()
            if message["type"] != "http.request":  # http.disconnect: nothing left to serve
                return
            body: bytes = message.get("body", b"")
            size += len(body)
            if size > self.max_bytes:
                await self._reject(scope, receive, send)
                return
            chunks.append(body)
            if not message.get("more_body", False):
                break
        buffered: Message | None = {
            "type": "http.request",
            "body": b"".join(chunks),
            "more_body": False,
        }

        async def replay() -> Message:
            nonlocal buffered
            if buffered is not None:
                message, buffered = buffered, None
                return message
            return await receive()

        await self.app(scope, replay, send)
