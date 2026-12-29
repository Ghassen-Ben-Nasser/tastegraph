"""Session use cases: the transaction recipes of ADR-0005, independent of HTTP.

Every state-changing call runs in **one** transaction:

1. authenticate the session (``sha256(token)`` vs ``sessions.resume_token_hash``);
2. read the active strategy's ``strategy_states`` row (``version`` = optimistic lock);
3. decode the state, call the pure strategy function (timed into ``latency_ms`` and the
   per-strategy histogram);
4. ``INSERT`` the log row(s) with ``seq = state.event_count`` (gap-free per session);
5. ``UPDATE strategy_states ... WHERE version = :v``; zero rows (a concurrent writer) or a
   ``(session_id, seq)`` unique violation rolls the transaction back and the whole recipe is
   retried after a short jittered backoff, up to :data:`MAX_ATTEMPTS` times, before
   ``409 version-conflict``. A retried ``GET`` re-reads the pending selection / memo first, so a
   request that lost the race usually returns what the winner served; the state-serving ``GET``
   recipes get :data:`MAX_GET_ATTEMPTS`, because their callers never asked for a version check
   and a 409 there is never actionable.

Serving (``GET .../next``, ``next_mode`` on ``POST .../events``, ``GET .../recommendations``)
goes through :func:`tastegraph_ml.serve_selection` / :func:`~tastegraph_ml.serve_recommendations`
and appends a ``served`` row, so replaying the log reproduces the stored state bit-for-bit.
The served selection / recommendation page is memoised in ``strategy_states.pending_selection``
(``{"selection": {...}, "recommendations": {...}}``) until the next client event, which makes
repeated ``GET`` calls return the same items without another ``served`` row (decision 5).

``PATCH .../profile`` (edits and undo) follows the same recipe: one event row per edit
(``mode`` NULL), validated against the live state *before* it is appended (``unknown-item``,
``unknown-facet``, ``invalid-undo``), then the pending selection and memo are cleared.

Server-written idempotency keys live in reserved namespaces that clients cannot use
(:data:`RESERVED_KEY_PREFIXES`): ``served:<uuid>:<seq>`` for served rows and
``edit:<digest>:<i>`` for the 2nd.. edit of a batch.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import random
import secrets
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from sqlalchemy import text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

from tastegraph_api import schemas as s
from tastegraph_api.catalog_store import CatalogStore, LoadedCatalog
from tastegraph_api.logs import bind
from tastegraph_api.metrics import Metrics
from tastegraph_api.problems import ProblemError
from tastegraph_api.security import hash_token, new_resume_token, request_hash, tokens_match
from tastegraph_ml import (
    CatalogMismatchError,
    InteractionMode,
    InvalidUndoError,
    LoggedEvent,
    SerializationError,
    Strategy,
    StrategyState,
    TastegraphMLError,
    UnknownItemError,
    available,
    create,
    event_from_dict,
    event_to_dict,
    load_state,
    replay,
    serve_recommendations,
    serve_selection,
)
from tastegraph_ml.types import (
    BoostFacetEvent,
    MuteFacetEvent,
    UnmuteFacetEvent,
    event_item_ids,
)

__all__ = [
    "DEFAULT_K",
    "LABEL_DISCLAIMER",
    "MAX_ATTEMPTS",
    "MAX_GET_ATTEMPTS",
    "MAX_PAIRS",
    "RESERVED_KEY_PREFIXES",
    "SessionService",
]

log = logging.getLogger("tastegraph.sessions")

MAX_ATTEMPTS = 4
"""1 attempt + 3 internal retries on an optimistic-concurrency race (ADR-0005 decision 2)."""

MAX_GET_ATTEMPTS = 8
"""Attempts for ``GET .../next`` and ``GET .../recommendations`` (review finding C3)."""

RETRY_BASE_S = 0.005
"""Backoff before retry ``n`` is uniform in ``[0, RETRY_BASE_S * 2**n]`` (jitter breaks the
lockstep in which immediate retries of a burst all collide again)."""

RESERVED_KEY_PREFIXES = ("served:", "edit:")
"""Idempotency-Key namespaces written by the server only (client keys there are a 422)."""

DEFAULT_K: dict[str, int] = {"swipe": 3, "pair": 1, "grid": 9, "feed": 12}
MAX_PAIRS = 3
LABEL_DISCLAIMER = "Labels are our best guess at words for what you picked."
EVIDENCE_KINDS = ("swipe", "pair", "grid", "feed")
EDIT_KINDS = ("remove_item", "mute_facet", "unmute_facet", "boost_facet", "set_exploration")
STAGES: tuple[tuple[int, str], ...] = ((1, "swipe"), (2, "pair"), (3, "grid"))

_SESSION = text(
    "SELECT id, resume_token_hash, strategy, embedding_model, embedding_model_version, seed, "
    "created_at, updated_at FROM sessions WHERE id = :sid"
)
_STATE = text(
    "SELECT version, schema_version, state, pending_selection FROM strategy_states "
    "WHERE session_id = :sid AND strategy = :strategy"
)
_SAVE_STATE = text(
    "UPDATE strategy_states SET state = CAST(:state AS jsonb), schema_version = :schema_version, "
    "version = version + 1, pending_selection = CAST(:pending AS jsonb), "
    "last_event_id = :last_event_id, updated_at = now() "
    "WHERE session_id = :sid AND strategy = :strategy AND version = :version RETURNING version"
)
_TOUCH = text("UPDATE sessions SET updated_at = now(), last_seen_at = now() WHERE id = :sid")
_INSERT_EVENT = text(
    "INSERT INTO events (session_id, seq, client_ts, mode, kind, payload, strategy, "
    "state_version, latency_ms, idempotency_key, request_hash) VALUES (:sid, :seq, :client_ts, "
    ":mode, :kind, CAST(:payload AS jsonb), :strategy, :state_version, :latency_ms, :key, :hash) "
    "RETURNING id"
)
_BY_KEY = text(
    "SELECT id, seq, kind, strategy, state_version, latency_ms, request_hash FROM events "
    "WHERE session_id = :sid AND idempotency_key = :key"
)
_BY_KEYS = text(
    "SELECT id, seq, kind FROM events WHERE session_id = :sid AND idempotency_key = ANY(:keys)"
)
_LOG = text("SELECT seq, payload FROM events WHERE session_id = :sid ORDER BY seq")
_COUNTS = text(
    "SELECT e.kind, count(*) AS n FROM events e WHERE e.session_id = :sid "
    "AND e.kind NOT IN ('served', 'undo') AND NOT EXISTS (SELECT 1 FROM events u "
    "WHERE u.session_id = e.session_id AND u.kind = 'undo' "
    "AND (u.payload->>'target_seq')::int = e.seq) GROUP BY e.kind"
)
_INSERT_SESSION = text(
    "INSERT INTO sessions (resume_token_hash, strategy, embedding_model, "
    "embedding_model_version, seed) VALUES (:hash, :strategy, :model, :mv, :seed) "
    "RETURNING id, created_at, updated_at"
)
_INSERT_STATE = text(
    "INSERT INTO strategy_states (session_id, strategy, schema_version, version, state) "
    "VALUES (:sid, :strategy, :schema_version, 1, CAST(:state AS jsonb))"
)


_DUMMY_HASH = hashlib.sha256(b"tastegraph:no-such-session").digest()


class _RaceError(Exception):
    """The optimistic ``UPDATE ... WHERE version = :v`` matched no row."""


@dataclass(frozen=True, slots=True)
class _SessionRow:
    id: uuid.UUID
    strategy: str
    embedding_model: str
    embedding_model_version: str
    seed: int
    created_at: datetime
    updated_at: datetime


@dataclass(frozen=True, slots=True)
class _StateRow:
    version: int
    schema_version: int
    state: dict[str, Any]
    pending: dict[str, Any]


@dataclass(frozen=True, slots=True)
class _Ctx:
    session: _SessionRow
    catalog: LoadedCatalog
    strategy: Strategy[Any]

    @property
    def name(self) -> str:
        return self.session.strategy


def _json(value: Any) -> str:
    return json.dumps(value, separators=(",", ":"))


def _unauthorized(detail: str | None = None) -> ProblemError:
    return ProblemError(
        401,
        "unauthorized",
        "Invalid session token",
        detail,
        headers={"WWW-Authenticate": 'Bearer realm="tastegraph"'},
    )


def _validation(loc: list[str | int], msg: str) -> ProblemError:
    return ProblemError(
        422,
        "validation",
        "Request validation failed",
        msg,
        errors=[{"loc": loc, "msg": msg, "type": "value_error"}],
    )


def _check_key(key: str) -> None:
    if key.startswith(RESERVED_KEY_PREFIXES):
        raise _validation(
            ["header", "Idempotency-Key"],
            f"Idempotency-Key must not start with {' or '.join(RESERVED_KEY_PREFIXES)}",
        )


def _edit_key(key: str, index: int) -> str:
    """Idempotency key of the ``index``-th edit of a batch (the first one uses ``key`` itself)."""
    if index == 0:
        return key
    return f"edit:{hashlib.sha256(key.encode()).hexdigest()[:40]}:{index}"


def _served_key(seq: int) -> str:
    """A server-only key for a ``served`` row (never derived from client input)."""
    return f"served:{uuid.uuid4().hex}:{seq}"


def _check_k(mode: str, k: int | None, param: str) -> int:
    k = DEFAULT_K[mode] if k is None else k
    if mode == "pair" and k > MAX_PAIRS:
        raise _validation(["query", param], f"{param} counts pairs in pair mode: at most 3")
    return k


class SessionService:
    """Session, interaction, recommendation and profile use cases over Postgres."""

    def __init__(
        self,
        engine: AsyncEngine,
        catalogs: CatalogStore,
        metrics: Metrics,
        *,
        default_strategy: str,
        default_embedding: str,
        stage_targets: dict[str, int],
    ) -> None:
        self.engine = engine
        self.catalogs = catalogs
        self.metrics = metrics
        self.default_strategy = default_strategy
        self.default_embedding = s.EmbeddingModelName(default_embedding)
        self.stage_targets = stage_targets
        self._strategies: dict[str, Strategy[Any]] = {}

    # ------------------------------------------------------------------ strategies / catalog

    def strategy(self, name: str) -> Strategy[Any]:
        """The (stateless, shared) strategy instance registered under ``name``."""
        if name not in self._strategies:
            self._strategies[name] = create(name)
        return self._strategies[name]

    def resolve_default_strategy(self) -> str:
        """The configured default, or ``random`` (logged) while it is not registered yet."""
        if self.default_strategy in available():
            return self.default_strategy
        log.warning(
            "default strategy not registered; falling back to random",
            extra={"configured": self.default_strategy, "available": list(available())},
        )
        return "random"

    async def _catalog(self, name: s.EmbeddingModelName) -> LoadedCatalog:
        await self.catalogs.ensure_loaded(self.engine)
        cat = self.catalogs.get(name)
        if cat is None:
            raise ProblemError(
                503,
                "unavailable",
                "Service temporarily unavailable",
                f"The catalog for embedding space {name.value!r} is not loaded.",
            )
        return cat

    # -------------------------------------------------------------------------- transactions

    async def _run[T](
        self, fn: Callable[[AsyncConnection], Awaitable[T]], attempts: int = MAX_ATTEMPTS
    ) -> T:
        for attempt in range(attempts):
            try:
                async with self.engine.begin() as conn:
                    return await fn(conn)
            except _RaceError:
                self.metrics.version_conflicts.labels(outcome="retried").inc()
            except IntegrityError as exc:
                if "uq_events_session_id_seq" not in str(exc):
                    raise
                self.metrics.version_conflicts.labels(outcome="retried").inc()
            log.info("optimistic-concurrency retry", extra={"attempt": attempt + 1})
            if attempt + 1 < attempts and RETRY_BASE_S > 0:
                await asyncio.sleep(random.uniform(0, RETRY_BASE_S * 2**attempt))  # noqa: S311
        self.metrics.version_conflicts.labels(outcome="conflict").inc()
        raise ProblemError(
            409,
            "version-conflict",
            "State version conflict",
            "The session state changed concurrently; refetch and retry.",
        )

    async def _ctx(self, conn: AsyncConnection, session_id: uuid.UUID, token: str | None) -> _Ctx:
        if not token:
            raise _unauthorized("Missing bearer token")
        row = (await conn.execute(_SESSION, {"sid": session_id})).first()
        # An unknown id answers like a wrong token (401, same hash-compare work), so the API is
        # no oracle for which session ids exist. Malformed ids are still 404 (routes).
        stored = row.resume_token_hash if row is not None else _DUMMY_HASH
        if not tokens_match(token, stored) or row is None:
            raise _unauthorized()
        sess = _SessionRow(
            id=row.id,
            strategy=row.strategy,
            embedding_model=row.embedding_model,
            embedding_model_version=row.embedding_model_version,
            seed=int(row.seed),
            created_at=row.created_at,
            updated_at=row.updated_at,
        )
        bind(session_id=str(sess.id), strategy=sess.strategy)
        await self.catalogs.ensure_loaded(self.engine)
        cat = self.catalogs.by_version(sess.embedding_model, sess.embedding_model_version)
        if cat is None:
            raise ProblemError(
                503,
                "unavailable",
                "Service temporarily unavailable",
                "The catalog version this session was created with is not loaded.",
            )
        return _Ctx(session=sess, catalog=cat, strategy=self.strategy(sess.strategy))

    async def _state_row(self, conn: AsyncConnection, ctx: _Ctx) -> _StateRow:
        row = (await conn.execute(_STATE, {"sid": ctx.session.id, "strategy": ctx.name})).first()
        if row is None:  # pragma: no cover - created with the session; Phase 2 strategy switch
            raise ProblemError(404, "not-found", "Strategy state not found")
        return _StateRow(
            version=int(row.version),
            schema_version=int(row.schema_version),
            state=row.state,
            pending=dict(row.pending_selection or {}),
        )

    async def _decode(self, conn: AsyncConnection, ctx: _Ctx, row: _StateRow) -> StrategyState:
        try:
            return load_state(row.state, ctx.catalog.view)
        except (SerializationError, CatalogMismatchError, UnknownItemError) as exc:
            # ADR-0005 decision 1: an unloadable snapshot is rebuilt from the log.
            log.warning("state snapshot unusable; replaying the log", extra={"error": str(exc)})
            rows = (await conn.execute(_LOG, {"sid": ctx.session.id})).all()
            events = [LoggedEvent(int(r.seq), event_from_dict(r.payload)) for r in rows]
            try:
                rebuilt: StrategyState = replay(
                    ctx.strategy, ctx.catalog.view, ctx.session.seed, events
                )
                return rebuilt
            except TastegraphMLError as replay_exc:
                raise ProblemError(
                    503,
                    "unavailable",
                    "Service temporarily unavailable",
                    "The session state cannot be rebuilt against the loaded catalog.",
                ) from replay_exc

    async def _append(
        self,
        conn: AsyncConnection,
        ctx: _Ctx,
        *,
        seq: int,
        payload: dict[str, Any],
        mode: str | None,
        state_version: int,
        latency_ms: float,
        key: str,
        hash_: bytes,
        client_ts: datetime | None = None,
    ) -> int:
        result = await conn.execute(
            _INSERT_EVENT,
            {
                "sid": ctx.session.id,
                "seq": seq,
                "client_ts": client_ts,
                "mode": mode,
                "kind": payload["kind"],
                "payload": _json(payload),
                "strategy": ctx.name,
                "state_version": state_version,
                "latency_ms": round(latency_ms, 3),
                "key": key,
                "hash": hash_,
            },
        )
        self.metrics.events_total.labels(kind=payload["kind"], strategy=ctx.name).inc()
        return int(result.scalar_one())

    async def _save(
        self,
        conn: AsyncConnection,
        ctx: _Ctx,
        *,
        state: StrategyState,
        version: int,
        pending: dict[str, Any],
        last_event_id: int,
    ) -> int:
        result = await conn.execute(
            _SAVE_STATE,
            {
                "state": _json(state.to_dict()),
                "schema_version": state.schema_version,
                "pending": _json(pending) if pending else None,
                "last_event_id": last_event_id,
                "sid": ctx.session.id,
                "strategy": ctx.name,
                "version": version,
            },
        )
        new_version = result.scalar_one_or_none()
        if new_version is None:
            raise _RaceError
        await conn.execute(_TOUCH, {"sid": ctx.session.id})
        return int(new_version)

    # ------------------------------------------------------------------- progress and views

    async def _counts(self, conn: AsyncConnection, session_id: uuid.UUID) -> dict[str, int]:
        rows = (await conn.execute(_COUNTS, {"sid": session_id})).all()
        return {r.kind: int(r.n) for r in rows}

    def _progress(self, counts: dict[str, int]) -> s.StageProgress:
        stages = [
            s.StageEntry(
                stage=stage,
                mode=s.InteractionMode(mode),
                target=self.stage_targets[mode],
                completed=counts.get(mode, 0),
            )
            for stage, mode in STAGES
        ]
        current = next((e.stage for e in stages if e.completed < e.target), 4)
        return s.StageProgress(current_stage=current, stages=stages)

    def _session_out(
        self, ctx: _Ctx, version: int, schema_version: int, counts: dict[str, int]
    ) -> s.Session:
        progress = self._progress(counts)
        by_mode = s.ModeCounts(**{m: counts.get(m, 0) for m in EVIDENCE_KINDS})
        suggested = (
            progress.stages[progress.current_stage - 1].mode
            if progress.current_stage <= len(STAGES)
            else s.InteractionMode.FEED
        )
        return s.Session(
            id=str(ctx.session.id),
            created_at=ctx.session.created_at,
            updated_at=ctx.session.updated_at,
            strategy=s.StrategyName(ctx.name),
            embedding=ctx.catalog.space,
            state_version=version,
            schema_version=schema_version,
            stats=s.SessionStats(
                interactions_total=sum(counts.get(m, 0) for m in EVIDENCE_KINDS),
                by_mode=by_mode,
                edits_total=sum(counts.get(m, 0) for m in EDIT_KINDS),
            ),
            suggested_mode=suggested,
            progress=progress,
        )

    def _selection_out(
        self, ctx: _Ctx, pend: dict[str, Any], version: int, progress: s.StageProgress
    ) -> s.Selection:
        items = [
            s.SelectedItem(
                item=ctx.catalog.summary(i["item_id"]),
                slot=s.SelectionSlot(i["slot"]),
                reasoning=i["reasoning"],
                score=i.get("score"),
                facet_id=i.get("facet_id"),
            )
            for i in pend["items"]
        ]
        return s.Selection(
            selection_id=pend["selection_id"],
            mode=s.InteractionMode(pend["mode"]),
            k=pend["k"],
            strategy=s.StrategyName(pend["strategy"]),
            state_version=version,
            items=items,
            latency_ms=pend["latency_ms"],
            served_seq=pend["served_seq"],
            progress=progress,
        )

    async def _serve_selection(
        self,
        conn: AsyncConnection,
        ctx: _Ctx,
        state: StrategyState,
        mode: str,
        k: int,
        *,
        state_version: int,
    ) -> tuple[StrategyState, dict[str, Any], int]:
        """Select + append the ``served`` row; returns (new state, pending dict, event id)."""
        with self.metrics.time_strategy(ctx.name, "select_next") as timer:
            served = serve_selection(ctx.strategy, state, InteractionMode(mode), k)
        seq = served.state.event_count
        params = {"call": "select_next", "mode": mode, "k": k}
        event_id = await self._append(
            conn,
            ctx,
            seq=seq,
            payload=event_to_dict(served.event),
            mode=mode,
            state_version=state_version,
            latency_ms=timer.ms,
            key=_served_key(seq),
            hash_=request_hash(params),
        )
        pend = {
            "selection_id": "sel_" + secrets.token_hex(8),
            "mode": mode,
            "k": k,
            "strategy": served.result.strategy,
            "served_seq": seq,
            "latency_ms": round(timer.ms, 3),
            "items": [
                {
                    "item_id": it.item_id,
                    "slot": it.slot.value,
                    "reasoning": it.reasoning,
                    "score": it.score,
                    "facet_id": it.facet_id,
                }
                for it in served.result.items
            ],
        }
        return served.state, pend, event_id

    # ----------------------------------------------------------------------------- use cases

    async def create_session(self, req: s.CreateSessionRequest) -> s.SessionCreated:
        """``POST /v1/sessions``: init the strategy state and issue the one-time token."""
        name = req.strategy.value if req.strategy else self.resolve_default_strategy()
        if name not in available():
            raise _validation(["body", "strategy"], f"strategy {name!r} is not available yet")
        cat = await self._catalog(req.embedding_model or self.default_embedding)
        seed = req.seed if req.seed is not None else secrets.randbits(53)
        token = new_resume_token()
        strategy = self.strategy(name)
        with self.metrics.time_strategy(name, "init_state"):
            state = strategy.init_state(cat.view, seed)

        async def tx(conn: AsyncConnection) -> s.SessionCreated:
            row = (
                await conn.execute(
                    _INSERT_SESSION,
                    {
                        "hash": hash_token(token),
                        "strategy": name,
                        "model": cat.model,
                        "mv": cat.model_version,
                        "seed": seed,
                    },
                )
            ).one()
            await conn.execute(
                _INSERT_STATE,
                {
                    "sid": row.id,
                    "strategy": name,
                    "schema_version": state.schema_version,
                    "state": _json(state.to_dict()),
                },
            )
            ctx = _Ctx(
                session=_SessionRow(
                    id=row.id,
                    strategy=name,
                    embedding_model=cat.model,
                    embedding_model_version=cat.model_version,
                    seed=seed,
                    created_at=row.created_at,
                    updated_at=row.updated_at,
                ),
                catalog=cat,
                strategy=strategy,
            )
            bind(session_id=str(row.id), strategy=name)
            session = self._session_out(ctx, 1, state.schema_version, {})
            return s.SessionCreated(session=session, resume_token=token)

        async with self.engine.begin() as conn:
            created = await tx(conn)
        log.info("session created", extra={"embedding": cat.name.value})
        return created

    async def get_session(self, session_id: uuid.UUID, token: str | None) -> s.Session:
        """``GET /v1/sessions/{id}``: resume / inspect."""
        async with self.engine.connect() as conn:
            ctx = await self._ctx(conn, session_id, token)
            row = await self._state_row(conn, ctx)
            counts = await self._counts(conn, ctx.session.id)
        return self._session_out(ctx, row.version, row.schema_version, counts)

    async def next_items(
        self,
        session_id: uuid.UUID,
        token: str | None,
        mode: s.InteractionMode,
        k: int | None,
    ) -> s.Selection:
        """``GET /v1/sessions/{id}/next``: pending selection or a fresh, logged one."""
        k = _check_k(mode.value, k, "k")

        async def tx(conn: AsyncConnection) -> s.Selection:
            ctx = await self._ctx(conn, session_id, token)
            row = await self._state_row(conn, ctx)
            pend = row.pending.get("selection")
            if pend and pend["mode"] == mode.value and pend["k"] == k:
                counts = await self._counts(conn, ctx.session.id)
                return self._selection_out(ctx, pend, row.version, self._progress(counts))
            state = await self._decode(conn, ctx, row)
            new_state, pend, event_id = await self._serve_selection(
                conn,
                ctx,
                state,
                mode.value,
                k,
                state_version=row.version + 1,
            )
            version = await self._save(
                conn,
                ctx,
                state=new_state,
                version=row.version,
                pending={**row.pending, "selection": pend},
                last_event_id=event_id,
            )
            counts = await self._counts(conn, ctx.session.id)
            return self._selection_out(ctx, pend, version, self._progress(counts))

        return await self._run(tx, MAX_GET_ATTEMPTS)

    async def post_event(
        self,
        session_id: uuid.UUID,
        token: str | None,
        idempotency_key: str,
        body: s.PostEventRequest,
        *,
        next_mode: s.InteractionMode | None,
        next_k: int | None,
    ) -> tuple[s.EventAccepted, bool]:
        """``POST /v1/sessions/{id}/events``; returns (result, replayed)."""
        _check_key(idempotency_key)
        raw_event = body.event.root.model_dump(mode="json")
        try:
            event = event_from_dict(raw_event)
        except SerializationError as exc:
            raise _validation(["body", "event"], str(exc)) from exc
        hash_ = request_hash(body.model_dump(mode="json"))
        nk = _check_k(next_mode.value, next_k, "next_k") if next_mode else None

        async def tx(conn: AsyncConnection) -> tuple[s.EventAccepted, bool]:
            ctx = await self._ctx(conn, session_id, token)
            existing = (
                await conn.execute(_BY_KEY, {"sid": ctx.session.id, "key": idempotency_key})
            ).first()
            if existing is not None:
                return await self._replayed(
                    conn, ctx, existing=existing, hash_=hash_, next_mode=next_mode, next_k=nk
                ), True
            row = await self._state_row(conn, ctx)
            if (
                body.expected_state_version is not None
                and body.expected_state_version != row.version
            ):
                self.metrics.version_conflicts.labels(outcome="conflict").inc()
                raise ProblemError(
                    409,
                    "version-conflict",
                    "State version conflict",
                    f"Expected state version {body.expected_state_version} but the current "
                    f"version is {row.version}.",
                    current_state_version=row.version,
                )
            unknown = [i for i in event_item_ids(event) if i not in ctx.catalog.view]
            if unknown:
                raise ProblemError(
                    422,
                    "unknown-item",
                    "Unknown catalog item",
                    f"Not in the session's catalog: {', '.join(sorted(set(unknown)))}",
                )
            state = await self._decode(conn, ctx, row)
            with self.metrics.time_strategy(ctx.name, "update") as timer:
                try:
                    new_state = ctx.strategy.update(state, event)
                except TastegraphMLError as exc:
                    raise _validation(["body", "event"], str(exc)) from exc
            version = row.version + 1
            event_id = await self._append(
                conn,
                ctx,
                seq=new_state.event_count,
                payload=event_to_dict(event),
                mode=raw_event["kind"],
                state_version=version,
                latency_ms=timer.ms,
                key=idempotency_key,
                hash_=hash_,
                client_ts=body.client_ts,
            )
            seq = new_state.event_count
            pending: dict[str, Any] = {}
            last_id = event_id
            if next_mode is not None and nk is not None:
                new_state, pend, last_id = await self._serve_selection(
                    conn,
                    ctx,
                    new_state,
                    next_mode.value,
                    nk,
                    state_version=version,
                )
                pending["selection"] = pend
            saved = await self._save(
                conn,
                ctx,
                state=new_state,
                version=row.version,
                pending=pending,
                last_event_id=last_id,
            )
            nxt = None
            if "selection" in pending:
                counts = await self._counts(conn, ctx.session.id)
                nxt = self._selection_out(ctx, pending["selection"], saved, self._progress(counts))
            accepted = s.EventAccepted(
                event_id=event_id,
                seq=seq,
                kind=raw_event["kind"],
                strategy=s.StrategyName(ctx.name),
                state_version=saved,
                replayed=False,
                latency_ms=round(timer.ms, 3),
                next=nxt,
            )
            return accepted, False

        try:
            return await self._run(tx)
        except IntegrityError as exc:
            if "uq_events_session_id_idempotency_key" not in str(exc):
                raise
        # A concurrent request with the same key committed between our lookup and insert.
        async with self.engine.connect() as conn:
            ctx = await self._ctx(conn, session_id, token)
            existing = (
                await conn.execute(_BY_KEY, {"sid": ctx.session.id, "key": idempotency_key})
            ).first()
            if existing is not None:
                return await self._replayed(
                    conn, ctx, existing=existing, hash_=hash_, next_mode=next_mode, next_k=nk
                ), True
        raise ProblemError(
            409,
            "idempotency-in-flight",
            "Request with this Idempotency-Key is still in progress",
        )

    async def _replayed(
        self,
        conn: AsyncConnection,
        ctx: _Ctx,
        *,
        existing: Any,
        hash_: bytes,
        next_mode: s.InteractionMode | None,
        next_k: int | None,
    ) -> s.EventAccepted:
        if bytes(existing.request_hash) != hash_ or existing.kind not in EVIDENCE_KINDS:
            raise ProblemError(
                422,
                "idempotency-key-reused",
                "Idempotency-Key reused with a different request body",
            )
        self.metrics.idempotent_replays.inc()
        row = await self._state_row(conn, ctx)
        nxt = None
        pend = row.pending.get("selection")
        if (
            next_mode is not None
            and pend
            and pend["mode"] == next_mode.value
            and pend["k"] == next_k
        ):
            counts = await self._counts(conn, ctx.session.id)
            nxt = self._selection_out(ctx, pend, row.version, self._progress(counts))
        return s.EventAccepted(
            event_id=int(existing.id),
            seq=int(existing.seq),
            kind=existing.kind,
            strategy=s.StrategyName(existing.strategy),
            state_version=int(existing.state_version),
            replayed=True,
            latency_ms=float(existing.latency_ms or 0.0),
            next=nxt,
        )

    async def recommendations(
        self,
        session_id: uuid.UUID,
        token: str | None,
        n: int,
        diversity: float,
    ) -> s.Recommendations:
        """``GET /v1/sessions/{id}/recommendations`` (memoised per ``(n, diversity)``)."""

        async def tx(conn: AsyncConnection) -> s.Recommendations:
            ctx = await self._ctx(conn, session_id, token)
            row = await self._state_row(conn, ctx)
            memo = row.pending.get("recommendations")
            if memo and memo["n"] == n and memo["diversity"] == diversity:
                return self._recs_out(ctx, memo, row.version)
            state = await self._decode(conn, ctx, row)
            with self.metrics.time_strategy(ctx.name, "recommend") as timer:
                served = serve_recommendations(ctx.strategy, state, n, diversity)
            seq = served.state.event_count
            event_id = await self._append(
                conn,
                ctx,
                seq=seq,
                payload=event_to_dict(served.event),
                mode="feed",
                state_version=row.version + 1,
                latency_ms=timer.ms,
                key=_served_key(seq),
                hash_=request_hash({"call": "recommend", "n": n, "diversity": diversity}),
            )
            memo = {
                "n": n,
                "diversity": diversity,
                "strategy": ctx.name,
                "served_seq": seq,
                "latency_ms": round(timer.ms, 3),
                "items": [
                    {
                        "item_id": r.item_id,
                        "score": r.score,
                        "slot": r.slot.value,
                        "facet_id": r.facet_id,
                        "reasoning": r.reasoning,
                        "because_item_ids": list(r.because_item_ids[:3]),
                    }
                    for r in served.result
                ],
            }
            version = await self._save(
                conn,
                ctx,
                state=served.state,
                version=row.version,
                pending={**row.pending, "recommendations": memo},
                last_event_id=event_id,
            )
            return self._recs_out(ctx, memo, version)

        return await self._run(tx, MAX_GET_ATTEMPTS)

    def _recs_out(self, ctx: _Ctx, memo: dict[str, Any], version: int) -> s.Recommendations:
        return s.Recommendations(
            strategy=s.StrategyName(memo["strategy"]),
            state_version=version,
            n=memo["n"],
            diversity=memo["diversity"],
            latency_ms=memo["latency_ms"],
            items=[
                s.ScoredItem(
                    rank=rank,
                    item=ctx.catalog.summary(r["item_id"]),
                    score=r["score"],
                    slot=r["slot"],
                    facet_id=r["facet_id"],
                    reasoning=r["reasoning"],
                    because_item_ids=r["because_item_ids"],
                )
                for rank, r in enumerate(memo["items"], start=1)
            ],
        )

    async def profile(self, session_id: uuid.UUID, token: str | None) -> s.TasteProfile:
        """``GET /v1/sessions/{id}/profile`` (read-only: ``profile`` uses no RNG)."""
        async with self.engine.connect() as conn:
            ctx = await self._ctx(conn, session_id, token)
            row = await self._state_row(conn, ctx)
            state = await self._decode(conn, ctx, row)
        return self._profile_out(ctx, state, row.version)

    def _profile_out(self, ctx: _Ctx, state: StrategyState, version: int) -> s.TasteProfile:
        with self.metrics.time_strategy(ctx.name, "profile"):
            prof = ctx.strategy.profile(state)
        view = ctx.catalog.view
        facets = []
        for f in prof.facets:
            region = None
            if f.representative_item_ids:
                xy = view.umap_xy[view.indices_of(list(f.representative_item_ids))]
                centre = xy.mean(axis=0)
                radius = float(((xy - centre) ** 2).sum(axis=1).max() ** 0.5)
                region = s.MapRegion(x=float(centre[0]), y=float(centre[1]), radius=radius)
            facets.append(
                s.Facet(
                    id=f.facet_id,
                    label=f.label,
                    label_candidates=[],
                    weight=f.weight,
                    confidence=f.confidence,
                    supporting_interactions=f.supporting_interactions,
                    representative_items=[
                        ctx.catalog.summary(i) for i in f.representative_item_ids
                    ],
                    muted=f.muted,
                    boost=f.boost,
                    region=region,
                )
            )
        reactions = [s.ItemReaction(item_id=i, reaction="liked") for i in prof.liked_item_ids]
        reactions += [
            s.ItemReaction(item_id=i, reaction="disliked") for i in prof.disliked_item_ids
        ]
        return s.TasteProfile(
            session_id=str(ctx.session.id),
            strategy=s.StrategyName(ctx.name),
            state_version=version,
            interaction_count=prof.interaction_count,
            exploration=prof.exploration,
            facets=facets,
            reactions=reactions,
            removed_item_ids=list(prof.removed_item_ids),
            label_disclaimer=LABEL_DISCLAIMER,
        )

    # ------------------------------------------------------------------------ profile edits

    def _check_edit(self, ctx: _Ctx, state: StrategyState, event: Any, index: int) -> None:
        """Pre-append validation of one live edit (ADR-0005 decisions 4 and 7)."""
        unknown = [i for i in event_item_ids(event) if i not in ctx.catalog.view]
        if unknown:
            raise ProblemError(
                422,
                "unknown-item",
                "Unknown catalog item",
                f"Not in the session's catalog: {', '.join(sorted(set(unknown)))}",
            )
        if isinstance(event, MuteFacetEvent | UnmuteFacetEvent | BoostFacetEvent):
            facets = {f.facet_id for f in ctx.strategy.profile(state).facets}
            if event.facet_id not in facets:
                raise ProblemError(
                    422,
                    "unknown-facet",
                    "Unknown facet",
                    f"edits[{index}]: facet {event.facet_id!r} is not in the current profile.",
                )

    async def edit_profile(
        self,
        session_id: uuid.UUID,
        token: str | None,
        idempotency_key: str,
        body: s.ProfilePatchRequest,
    ) -> s.ProfilePatchResponse:
        """``PATCH /v1/sessions/{id}/profile``: apply 1..20 edits atomically, in order."""
        _check_key(idempotency_key)
        try:
            events = [event_from_dict(e.root.model_dump(mode="json")) for e in body.edits]
        except SerializationError as exc:
            raise _validation(["body", "edits"], str(exc)) from exc
        hash_ = request_hash(body.model_dump(mode="json"))
        keys = [_edit_key(idempotency_key, i) for i in range(len(events))]

        async def tx(conn: AsyncConnection) -> s.ProfilePatchResponse:
            ctx = await self._ctx(conn, session_id, token)
            existing = (
                await conn.execute(_BY_KEY, {"sid": ctx.session.id, "key": idempotency_key})
            ).first()
            if existing is not None:
                return await self._edits_replayed(
                    conn, ctx, existing=existing, hash_=hash_, keys=keys
                )
            row = await self._state_row(conn, ctx)
            if (
                body.expected_state_version is not None
                and body.expected_state_version != row.version
            ):
                self.metrics.version_conflicts.labels(outcome="conflict").inc()
                raise ProblemError(
                    409,
                    "version-conflict",
                    "State version conflict",
                    f"Expected state version {body.expected_state_version} but the current "
                    f"version is {row.version}.",
                    current_state_version=row.version,
                )
            state = await self._decode(conn, ctx, row)
            version = row.version + 1
            event_ids: list[int] = []
            seqs: list[int] = []
            for index, (event, key) in enumerate(zip(events, keys, strict=True)):
                self._check_edit(ctx, state, event, index)
                with self.metrics.time_strategy(ctx.name, "update") as timer:
                    try:
                        state = ctx.strategy.update(state, event)
                    except InvalidUndoError as exc:
                        raise ProblemError(
                            422, "invalid-undo", "Invalid undo", f"edits[{index}]: {exc}"
                        ) from exc
                    except TastegraphMLError as exc:
                        raise _validation(["body", "edits", index], str(exc)) from exc
                event_ids.append(
                    await self._append(
                        conn,
                        ctx,
                        seq=state.event_count,
                        payload=event_to_dict(event),
                        mode=None,
                        state_version=version,
                        latency_ms=timer.ms,
                        key=key,
                        hash_=hash_,
                    )
                )
                seqs.append(state.event_count)
            saved = await self._save(
                conn, ctx, state=state, version=row.version, pending={}, last_event_id=event_ids[-1]
            )
            return s.ProfilePatchResponse(
                profile=self._profile_out(ctx, state, saved),
                event_ids=event_ids,
                seqs=seqs,
                replayed=False,
            )

        try:
            return await self._run(tx)
        except IntegrityError as exc:
            if "uq_events_session_id_idempotency_key" not in str(exc):
                raise
        async with self.engine.connect() as conn:
            ctx = await self._ctx(conn, session_id, token)
            existing = (
                await conn.execute(_BY_KEY, {"sid": ctx.session.id, "key": idempotency_key})
            ).first()
            if existing is not None:
                return await self._edits_replayed(
                    conn, ctx, existing=existing, hash_=hash_, keys=keys
                )
        raise ProblemError(
            409,
            "idempotency-in-flight",
            "Request with this Idempotency-Key is still in progress",
        )

    async def _edits_replayed(
        self, conn: AsyncConnection, ctx: _Ctx, *, existing: Any, hash_: bytes, keys: list[str]
    ) -> s.ProfilePatchResponse:
        if bytes(existing.request_hash) != hash_ or existing.kind in EVIDENCE_KINDS:
            raise ProblemError(
                422,
                "idempotency-key-reused",
                "Idempotency-Key reused with a different request body",
            )
        self.metrics.idempotent_replays.inc()
        rows = (await conn.execute(_BY_KEYS, {"sid": ctx.session.id, "keys": keys})).all()
        by_seq = sorted(rows, key=lambda r: int(r.seq))
        row = await self._state_row(conn, ctx)
        state = await self._decode(conn, ctx, row)
        return s.ProfilePatchResponse(
            profile=self._profile_out(ctx, state, row.version),
            event_ids=[int(r.id) for r in by_seq],
            seqs=[int(r.seq) for r in by_seq],
            replayed=True,
        )
