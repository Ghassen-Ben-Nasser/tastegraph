"""``/v1`` routes (contract: ``docs/api/openapi.yaml``; every path of the draft is served)."""

from __future__ import annotations

import gzip
import hashlib
import hmac
import json
import re
import uuid
from dataclasses import dataclass
from pathlib import Path as FsPath
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Header, Path, Query, Request, Response
from fastapi.responses import JSONResponse, PlainTextResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from prometheus_client import CONTENT_TYPE_LATEST
from sqlalchemy import text

from tastegraph_api import __version__
from tastegraph_api import schemas as s
from tastegraph_api.catalog_store import build_image
from tastegraph_api.eval_summary import summarize
from tastegraph_api.problems import PROBLEM_CONTENT_TYPE, ProblemError
from tastegraph_api.runtime import Runtime
from tastegraph_ml.defaults import DEFAULT_DIVERSITY

__all__ = ["ops", "v1"]

ATTRIBUTION = "Amazon Berkeley Objects (ABO) dataset, CC BY 4.0."

_bearer = HTTPBearer(scheme_name="sessionToken", auto_error=False)

v1 = APIRouter(prefix="/v1")
ops = APIRouter()

_PROBLEM_TEXT = {
    400: "Malformed request (e.g. missing `Idempotency-Key`).",
    401: "Missing or invalid session token.",
    404: "Resource not found.",
    409: "State version conflict or Idempotency-Key in flight.",
    422: "Request failed validation, or an Idempotency-Key was reused with a different body.",
    429: "Too many requests.",
    503: "Unavailable: database or catalog not loaded, the session state cannot be rebuilt, "
    "or the server is busy (then with `Retry-After`).",
}


def problems(*codes: int) -> dict[int | str, dict[str, Any]]:
    """OpenAPI ``responses`` entries for problem+json errors (schema ``Problem``)."""
    return {
        code: {
            "description": _PROBLEM_TEXT[code],
            "content": {PROBLEM_CONTENT_TYPE: {"schema": {"$ref": "#/components/schemas/Problem"}}},
        }
        for code in codes
    }


def runtime(request: Request) -> Runtime:
    """The app's :class:`Runtime` (settings, engine, catalogs, service, metrics)."""
    rt: Runtime = request.app.state.runtime
    return rt


def bearer_token(
    creds: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
) -> str | None:
    """The bearer token, if any (validated by the service against the stored hash)."""
    return creds.credentials if creds else None


RT = Annotated[Runtime, Depends(runtime)]
Token = Annotated[str | None, Depends(bearer_token)]
# Path ids are plain strings and parsed by hand: a malformed id is a resource that does not
# exist (404), not a validation error, which keeps these operations' documented responses equal
# to the draft (no 422).
SessionIdPath = Annotated[str, Path(json_schema_extra={"format": "uuid"})]
# Documented with the ``ItemId`` bounds of the draft (review COR-07) but validated by hand
# (``_item_id``): an id that cannot exist is a 404, not a 422.
ItemIdPath = Annotated[
    str,
    Path(json_schema_extra={"minLength": 1, "maxLength": 64, "pattern": r"^[A-Za-z0-9_-]+$"}),
]
_ITEM_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
NO_VALIDATION_ERROR_OPS = frozenset(
    {"getSession", "getProfile", "getItem", "getExplanation", "getLabState", "getEvalReport"}
)
"""Operations whose only inputs are path ids (and the bearer token): they never return 422."""


def _session_id(raw: str) -> uuid.UUID:
    try:
        return uuid.UUID(raw)
    except ValueError:
        raise ProblemError(404, "not-found", "Session not found") from None


def _item_id(raw: str) -> str:
    if not _ITEM_ID_RE.match(raw):
        raise ProblemError(404, "not-found", "Item not found")
    return raw


def _etag_matches(request: Request, etag: str) -> bool:
    """RFC 9110 weak comparison of ``If-None-Match`` (a list, ``*`` or ``W/`` tags)."""
    header = request.headers.get("if-none-match")
    if not header:
        return False
    tags = {t.strip().removeprefix("W/") for t in header.split(",")}
    return "*" in tags or etag.removeprefix("W/") in tags


def accepts_gzip(header: str | None) -> bool:
    """Whether an ``Accept-Encoding`` header accepts gzip (RFC 9110 12.5.3, review RV3-07).

    True iff a ``gzip`` (or ``x-gzip``) coding, or else ``*``, is listed with ``q > 0``. An
    explicit ``gzip;q=0`` refuses gzip even when ``*`` is accepted.
    """
    if not header:
        return False
    qs: dict[str, float] = {}
    for part in header.lower().split(","):
        coding, *params = (p.strip() for p in part.split(";"))
        if not coding:
            continue
        q = 1.0
        for param in params:
            key, _, value = param.partition("=")
            if key.strip() == "q":
                try:
                    q = float(value)
                except ValueError:
                    q = 0.0
        qs["gzip" if coding == "x-gzip" else coding] = q
    if "gzip" in qs:
        return qs["gzip"] > 0
    return qs.get("*", 0.0) > 0


def gzip_etag(etag: str) -> str:
    """The strong validator of the gzip variant: distinct per encoding (RFC 9110 8.8.3)."""
    return etag[:-1] + '-gz"'


def _negotiated(
    request: Request, *, body: bytes, gzip_body: bytes, etag: str, headers: dict[str, str]
) -> Response:
    """Identity or gzip variant of a cached JSON body, each with its own ``ETag``.

    ``If-None-Match`` with either variant's tag answers 304 (both carry the same content).
    """
    gz = accepts_gzip(request.headers.get("accept-encoding"))
    variant = gzip_etag(etag) if gz else etag
    headers = {**headers, "ETag": variant, "Vary": "Accept-Encoding"}
    if _etag_matches(request, etag) or _etag_matches(request, gzip_etag(etag)):
        return Response(status_code=304, headers=headers)
    if gz:
        headers["Content-Encoding"] = "gzip"
        return Response(gzip_body, media_type="application/json", headers=headers)
    return Response(body, media_type="application/json", headers=headers)


# ------------------------------------------------------------------------------ sessions


@v1.post(
    "/sessions",
    tags=["sessions"],
    operation_id="createSession",
    summary="Create an anonymous discovery session.",
    status_code=201,
    response_model=s.SessionCreated,
    responses=problems(422, 429, 503),
)
async def create_session(
    rt: RT, response: Response, body: s.CreateSessionRequest | None = None
) -> s.SessionCreated:
    """Create a session, initialise the strategy state and return the one-time token."""
    created = await rt.service.create_session(body or s.CreateSessionRequest())
    response.headers["Location"] = f"/v1/sessions/{created.session.id}"
    return created


@v1.post(
    "/sessions/example",
    tags=["sessions"],
    operation_id="createExampleSession",
    summary="Create a fresh, pre-filled example session for this visitor.",
    status_code=201,
    response_model=s.SessionCreated,
    responses=problems(422, 429, 503),
)
async def create_example_session(
    rt: RT, response: Response, body: s.CreateExampleSessionRequest | None = None
) -> s.SessionCreated:
    """A new session of the caller's own, filled from the committed example fixture."""
    created = await rt.service.create_example_session(body or s.CreateExampleSessionRequest())
    response.headers["Location"] = f"/v1/sessions/{created.session.id}"
    return created


@v1.get(
    "/sessions/{session_id}",
    tags=["sessions"],
    operation_id="getSession",
    summary="Resume / inspect a session.",
    response_model=s.Session,
    responses=problems(401, 404, 429, 503),
)
async def get_session(rt: RT, session_id: SessionIdPath, token: Token) -> s.Session:
    """Session summary with stats and onboarding progress."""
    return await rt.service.get_session(_session_id(session_id), token)


@v1.get(
    "/sessions/{session_id}/next",
    tags=["interaction"],
    operation_id="getNextItems",
    summary="Get the next items to show for an interaction mode.",
    response_model=s.Selection,
    responses=problems(401, 404, 409, 422, 429, 503),
)
async def get_next_items(
    rt: RT,
    session_id: SessionIdPath,
    token: Token,
    mode: Annotated[s.InteractionMode, Query()],
    k: Annotated[
        int | None,
        Query(
            ge=1,
            le=48,
            description="Defaults: swipe 3, pair 1, grid 9, feed 12. For `pair`, `k` counts "
            "pairs and must be at most 3; for `grid`, at most 12 cells (422 otherwise).",
        ),
    ] = None,
) -> s.Selection:
    """Pending selection (same `mode`, `k`) or a fresh one, logged as a `served` event."""
    return await rt.service.next_items(_session_id(session_id), token, mode, k)


@v1.post(
    "/sessions/{session_id}/events",
    tags=["interaction"],
    operation_id="postEvent",
    summary="Record an interaction (swipe / pair / grid / feed) and update the learner.",
    status_code=201,
    response_model=s.EventAccepted,
    responses={
        200: {
            "description": "Idempotent replay of a previously accepted event (no state change).",
            "model": s.EventAccepted,
            "headers": {"Idempotency-Replayed": {"schema": {"type": "string", "enum": ["true"]}}},
        },
        **problems(400, 401, 404, 409, 422, 429, 503),
    },
)
async def post_event(
    rt: RT,
    *,
    session_id: SessionIdPath,
    token: Token,
    body: s.PostEventRequest,
    response: Response,
    idempotency_key: Annotated[str, Header(alias="Idempotency-Key", min_length=1, max_length=255)],
    next_mode: Annotated[s.InteractionMode | None, Query()] = None,
    next_k: Annotated[
        int | None,
        Query(ge=1, le=48, description="Same semantics and defaults as `k` on `GET .../next`."),
    ] = None,
) -> s.EventAccepted:
    """Append the event and apply ``update`` (idempotent, optimistic concurrency)."""
    accepted, replayed = await rt.service.post_event(
        _session_id(session_id),
        token,
        idempotency_key,
        body,
        next_mode=next_mode,
        next_k=next_k,
    )
    if replayed:
        response.status_code = 200
        response.headers["Idempotency-Replayed"] = "true"
    return accepted


@v1.post(
    "/sessions/{session_id}/journey",
    tags=["interaction"],
    operation_id="postJourneyEvent",
    summary="Log a funnel event (no learner state changes).",
    status_code=201,
    response_model=s.JourneyEventAccepted,
    responses=problems(401, 404, 422, 429, 503),
)
async def post_journey_event(
    rt: RT, session_id: SessionIdPath, token: Token, body: s.JourneyEventRequest
) -> s.JourneyEventAccepted:
    """Append to ``journey_events`` (never replayed into a strategy state)."""
    return await rt.service.log_journey(_session_id(session_id), token, body)


@v1.get(
    "/sessions/{session_id}/profile",
    tags=["profile"],
    operation_id="getProfile",
    summary="Get the learned, inspectable taste profile.",
    response_model=s.TasteProfile,
    responses=problems(401, 404, 429, 503),
)
async def get_profile(rt: RT, session_id: SessionIdPath, token: Token) -> s.TasteProfile:
    """``profile(state)`` with item payloads and map regions."""
    return await rt.service.profile(_session_id(session_id), token)


@v1.patch(
    "/sessions/{session_id}/profile",
    tags=["profile"],
    operation_id="editProfile",
    summary="Edit the profile (remove item, mute / unmute / boost facet, exploration, undo).",
    response_model=s.ProfilePatchResponse,
    responses={
        200: {
            "description": "Edits applied (or idempotently replayed — see `Idempotency-Replayed`).",
            "headers": {"Idempotency-Replayed": {"schema": {"type": "string", "enum": ["true"]}}},
        },
        **problems(400, 401, 404, 409, 422, 429, 503),
    },
)
async def edit_profile(
    rt: RT,
    *,
    session_id: SessionIdPath,
    token: Token,
    body: s.ProfilePatchRequest,
    response: Response,
    idempotency_key: Annotated[str, Header(alias="Idempotency-Key", min_length=1, max_length=255)],
) -> s.ProfilePatchResponse:
    """Apply 1..20 edits atomically (each its own event; idempotent, optimistic concurrency)."""
    result = await rt.service.edit_profile(_session_id(session_id), token, idempotency_key, body)
    if result.replayed:
        response.headers["Idempotency-Replayed"] = "true"
    return result


@v1.get(
    "/sessions/{session_id}/recommendations",
    tags=["recommendations"],
    operation_id="getRecommendations",
    summary="Ranked recommendations from the full catalog with diversity re-ranking.",
    response_model=s.Recommendations,
    responses=problems(401, 404, 409, 422, 429, 503),
)
async def get_recommendations(
    rt: RT,
    session_id: SessionIdPath,
    token: Token,
    n: Annotated[int, Query(ge=1, le=100)] = 24,
    diversity: Annotated[
        float,
        Query(ge=0, le=1, description="0 = pure relevance, 1 = maximum diversity."),
    ] = DEFAULT_DIVERSITY,
) -> s.Recommendations:
    """``recommend(state, n, diversity)``, logged as a `served` event and memoised."""
    return await rt.service.recommendations(_session_id(session_id), token, n, diversity)


@v1.get(
    "/sessions/{session_id}/items/{item_id}/explanation",
    tags=["recommendations"],
    operation_id="getExplanation",
    summary="Why is this item recommended? (nearest liked neighbours + facet)",
    response_model=s.Explanation,
    responses=problems(401, 404, 429, 503),
)
async def get_explanation(
    rt: RT, session_id: SessionIdPath, item_id: ItemIdPath, token: Token
) -> s.Explanation:
    """Nearest positively reacted-to neighbours, facet and (if memoised) score parts."""
    return await rt.insights.explanation(_session_id(session_id), token, _item_id(item_id))


@v1.get(
    "/sessions/{session_id}/lab",
    tags=["lab"],
    operation_id="getLabState",
    summary="Evaluator view — strategy internals, last selection reasoning, latencies.",
    response_model=s.LabState,
    responses=problems(401, 404, 429, 503),
)
async def get_lab_state(rt: RT, session_id: SessionIdPath, token: Token) -> s.LabState:
    """``Strategy.diagnostics``, last selection and per-call latencies of the active strategy."""
    return await rt.insights.lab_state(_session_id(session_id), token)


@v1.post(
    "/sessions/{session_id}/lab",
    tags=["lab"],
    operation_id="compareStrategies",
    summary="Side by side — what would each strategy recommend now (read-only).",
    response_model=s.LabComparison,
    responses=problems(401, 404, 422, 429, 503),
)
async def compare_strategies(
    rt: RT, session_id: SessionIdPath, token: Token, body: s.LabCompareRequest | None = None
) -> s.LabComparison:
    """Replay the log into each strategy and rank (no log row, no state change)."""
    return await rt.insights.lab_compare(
        _session_id(session_id), token, body or s.LabCompareRequest()
    )


@v1.put(
    "/sessions/{session_id}/strategy",
    tags=["lab"],
    operation_id="setStrategy",
    summary="Switch the session's active strategy live (Lab mode).",
    response_model=s.StrategySwitched,
    responses=problems(401, 404, 409, 422, 429, 503),
)
async def set_strategy(
    rt: RT, session_id: SessionIdPath, token: Token, body: s.SetStrategyRequest
) -> s.StrategySwitched:
    """Catch up (or replay) the target strategy from the log and make it active."""
    return await rt.service.set_strategy(_session_id(session_id), token, body.strategy)


# --------------------------------------------------------------------------------- catalog

_ITEM = text(
    "SELECT i.id, i.title, i.category, i.product_type, i.brand, i.color, i.material, i.style, "
    "i.attributes, i.source, i.license, i.updated_at, img.width, img.height, img.storage_key, "
    "img.variants, img.blur_data_url FROM items i LEFT JOIN item_images img "
    "ON img.item_id = i.id AND img.role = 'main' WHERE i.id = :id"
)


@v1.get(
    "/items/{item_id}",
    tags=["catalog"],
    operation_id="getItem",
    summary="Item detail.",
    response_model=s.ItemDetail,
    responses=problems(404, 429),
)
async def get_item(rt: RT, item_id: ItemIdPath, request: Request) -> Response:
    """Catalog item with all its image variants (incl. 512 / 1024 px when the pipeline made
    them) and license attribution (cacheable, ETag)."""
    _item_id(item_id)
    async with rt.engine.connect() as conn:
        row = (await conn.execute(_ITEM, {"id": item_id})).first()
    if row is None:
        raise ProblemError(404, "not-found", "Item not found")
    image = build_image(
        title=row.title,
        category=row.category,
        width=row.width,
        height=row.height,
        storage_key=row.storage_key,
        variants=row.variants,
        blur_data_url=row.blur_data_url,
        media_base_url=rt.settings.media_base_url,
    )
    detail = s.ItemDetail(
        id=row.id,
        title=row.title,
        category=row.category,
        image=image,
        product_type=row.product_type,
        brand=row.brand,
        color=row.color,
        material=row.material,
        style=row.style,
        attributes=row.attributes,
        source="abo",
        license=row.license,
        attribution=ATTRIBUTION,
    )
    body = detail.model_dump_json()
    etag = '"' + hashlib.sha256(body.encode()).hexdigest()[:16] + '"'
    headers = {"Cache-Control": "public, max-age=3600", "ETag": etag}
    if _etag_matches(request, etag):
        return Response(status_code=304, headers=headers)
    return Response(body, media_type="application/json", headers=headers)


@v1.get(
    "/catalog/map",
    tags=["catalog"],
    operation_id="getCatalogMap",
    summary="Precomputed UMAP 2-D points for the whole catalog (columnar).",
    response_model=s.CatalogMap,
    responses={304: {"description": "Not modified."}, **problems(404, 422)},
)
async def get_catalog_map(
    rt: RT,
    request: Request,
    embedding_model: Annotated[s.EmbeddingModelName | None, Query()] = None,
) -> Response:
    """The served projection's points, clusters and thumbnails (built once per catalog load).

    Cacheable (``ETag`` = hash of the body, ``If-None-Match`` -> 304) and gzip-encoded when
    the client accepts it.
    """
    await rt.catalogs.ensure_loaded(rt.engine)
    name = embedding_model or rt.service.default_embedding
    cat = rt.catalogs.get(name)
    if cat is None or cat.map is None:
        raise ProblemError(
            404, "not-found", "Catalog map not found", f"No catalog is loaded for {name.value!r}."
        )
    return _negotiated(
        request,
        body=cat.map.body,
        gzip_body=cat.map.gzip_body,
        etag=cat.map.etag,
        headers={"Cache-Control": "public, max-age=300"},
    )


# ------------------------------------------------------------------------------------ eval


@dataclass(frozen=True, slots=True)
class _ReportFile:
    path: FsPath
    mtime_ns: int
    size: int
    body: bytes
    etag: str
    gzip_body: bytes


_REPORT_CACHE: dict[FsPath, _ReportFile] = {}
# The `summary` view per report file version (computed on its first request).
_SUMMARY_CACHE: dict[tuple[FsPath, int, int], _ReportFile] = {}


def _summary_of(report: _ReportFile) -> _ReportFile:
    """The `view=summary` body of ``report`` (eval_summary.py), built once per file version."""
    key = (report.path, report.mtime_ns, report.size)
    cached = _SUMMARY_CACHE.get(key)
    if cached is not None:
        return cached
    body = json.dumps(
        summarize(json.loads(report.body)), separators=(",", ":"), ensure_ascii=False
    ).encode()
    etag = '"eval-s-' + hashlib.sha256(body).hexdigest()[:20] + '"'
    summary = _ReportFile(
        report.path,
        report.mtime_ns,
        report.size,
        body,
        etag,
        gzip.compress(body, 6, mtime=0),
    )
    # Keep only the current version of each file.
    for k in [k for k in _SUMMARY_CACHE if k[0] == report.path]:
        del _SUMMARY_CACHE[k]
    _SUMMARY_CACHE[key] = summary
    return summary


def _load_report(candidates: tuple[FsPath, ...]) -> _ReportFile | None:
    """The first existing report file, re-read only when its mtime / size change."""
    for path in candidates:
        try:
            stat = path.stat()
        except OSError:
            continue
        cached = _REPORT_CACHE.get(path)
        if cached and (cached.mtime_ns, cached.size) == (stat.st_mtime_ns, stat.st_size):
            return cached
        try:
            body = path.read_bytes()
            doc = json.loads(body)
        except (OSError, ValueError):
            continue
        if not isinstance(doc, dict):
            continue
        etag = '"eval-' + hashlib.sha256(body).hexdigest()[:20] + '"'
        # Compressed once per file version (perf: the full report is ~2 MB of JSON and ~10x
        # smaller gzipped; compressing it per request would cost CPU on every page view).
        gz = gzip.compress(body, 6, mtime=0)
        report = _ReportFile(path, stat.st_mtime_ns, stat.st_size, body, etag, gz)
        _REPORT_CACHE[path] = report
        return report
    return None


@v1.get(
    "/eval/report",
    tags=["eval"],
    operation_id="getEvalReport",
    summary="The committed evaluation report (`docs/eval/report.json`) consumed by the Lab page.",
    response_model=s.EvalReport,
    responses={304: {"description": "Not modified."}, **problems(404)},
)
async def get_eval_report(
    rt: RT,
    request: Request,
    view: Annotated[
        s.EvalReportView,
        Query(
            description="`full` (default): the report file byte for byte. `summary`: only what "
            "the Evaluation page reads, every number it prints unchanged (about a third of "
            "the gzipped size; DOD7-eval-lighthouse)."
        ),
    ] = "full",
) -> Response:
    """The evaluation harness output, served verbatim (404 problem until `make eval` ran)."""
    report = _load_report(rt.settings.eval_report_candidates)
    if report is None:
        raise ProblemError(
            404,
            "not-found",
            "Evaluation report not found",
            "No evaluation report yet: run `make eval` to generate docs/eval/report.json.",
        )
    if view == "summary":
        report = _summary_of(report)
    return _negotiated(
        request,
        body=report.body,
        gzip_body=report.gzip_body,
        etag=report.etag,
        headers={"Cache-Control": "public, max-age=60"},
    )


# ------------------------------------------------------------------------------------- ops


@v1.get(
    "/health",
    tags=["ops"],
    operation_id="health",
    summary="Liveness — the process is up (does not touch the database).",
    response_model=s.Health,
)
async def health() -> s.Health:
    """Liveness probe."""
    return s.Health(status="ok", version=__version__)


@v1.get(
    "/ready",
    tags=["ops"],
    operation_id="ready",
    summary="Readiness — database reachable, migrations at head, catalog loaded in memory.",
    response_model=s.Readiness,
    responses={
        503: {"description": "Not ready (body lists the failing checks).", "model": s.Readiness}
    },
)
async def ready(rt: RT) -> JSONResponse:
    """Readiness probe: DB ``SELECT 1``, Alembic revision == head, catalog in memory."""
    readiness = await rt.readiness()
    return JSONResponse(
        readiness.model_dump(mode="json"), status_code=200 if readiness.status == "ready" else 503
    )


@v1.get("/serving", include_in_schema=False)
async def serving(rt: RT) -> JSONResponse:
    """Routing probe for the edge (Fly ``[[http_service.checks]]``; review DS-P7-06).

    200 once the catalog is in memory, without a database query while it stays loaded: a
    database blip or a maintenance window must not take the only machine out of routing while
    the in-memory catalog can still answer reads. ``GET /v1/ready`` (database, migrations,
    catalog) stays the deploy gate and the monitoring check. Not part of the public API.
    """
    loaded = await rt.catalogs.ensure_loaded(rt.engine)
    return JSONResponse(
        {"status": "serving" if loaded else "not_serving", "catalog": "ok" if loaded else "fail"},
        status_code=200 if loaded else 503,
        headers={"Cache-Control": "no-store"},
    )


@ops.get(
    "/metrics",
    tags=["ops"],
    operation_id="metrics",
    summary="Prometheus metrics (latency histograms per endpoint and per strategy).",
    description=(
        "Needs `Authorization: Bearer <TASTEGRAPH_METRICS_TOKEN>`; without a configured token, "
        "or with a wrong one, 404 (review SEC-P4-03)."
    ),
    response_class=PlainTextResponse,
    responses={200: {"content": {"text/plain": {"schema": {"type": "string"}}}}},
)
async def metrics(rt: RT, request: Request) -> Response:
    """Prometheus text exposition, behind ``TASTEGRAPH_METRICS_TOKEN`` (review SEC-P4-03).

    Without the configured bearer token (or when none is configured) the endpoint answers 404,
    so it does not reveal that it exists.
    """
    expected = rt.settings.metrics_token
    header = request.headers.get("authorization", "")
    scheme, _, given = header.partition(" ")
    if (
        expected is None
        or scheme.lower() != "bearer"
        or not hmac.compare_digest(given.strip().encode(), expected.get_secret_value().encode())
    ):
        raise ProblemError(404, "not-found", "Not found")
    return Response(rt.metrics.render(), media_type=CONTENT_TYPE_LATEST)
