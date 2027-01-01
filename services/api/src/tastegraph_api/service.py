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
(:data:`RESERVED_KEY_PREFIXES`): ``served:<uuid>:<seq>`` for served rows,
``edit:<digest>:<i>`` for the 2nd.. edit of a batch and ``example:<fixture>:<seq>`` for the
reactions of an example session.

**Example sessions** (``POST /v1/sessions/example``, :mod:`tastegraph_api.example`): a fresh
session per visitor, filled from the committed fixture through the same log (``served`` +
evidence rows, folded with ``Strategy.update``), so its state replays bit-for-bit like any other.

**Journey events** (``POST .../journey`` and the example creation) go to ``journey_events``, a
separate append-only table without ``seq``: they never reach a strategy state or a replay.

Phase 2 additions:

* **Served-selection check.** A ``pair`` event must answer a pair this session was served (same
  left / right order) that has no live (not undone) answer yet; a ``grid`` event's
  ``shown_ids`` must equal a served grid that has no live answer. Otherwise 422 ``not-served``
  (nothing appended). Pairs are checked against the log, not only the pending selection, so a
  ``k > 1`` pair selection can be answered pair by pair.
* **Event cap.** Every append beyond ``max_session_events`` rows is 422
  ``session-event-limit`` (review SEC-04); pending selections / memoised recommendations are
  still returned because they append nothing. ``POST .../events?next_mode=`` whose evidence
  lands exactly on the cap is accepted with ``next: null`` (the ``served`` row would not fit).
  ``GET .../recommendations`` on a full session is served read-only: computed from the stored
  state, nothing appended or saved (review SEC-P2-02), so a full session keeps its feed.
* **Strategy switch** (``PUT .../strategy``) catches up or replays the target strategy's state
  from the log (ADR-0005 decision 4), see :meth:`SessionService.set_strategy`.
* **Explanation, Lab state** and the read-only **Lab comparison** live in
  :mod:`tastegraph_api.insights`.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import random
import secrets
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any

from sqlalchemy import text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

from tastegraph_api import schemas as s
from tastegraph_api.catalog_store import CatalogStore, LoadedCatalog
from tastegraph_api.compute import ComputePool, SessionLocks
from tastegraph_api.example import FIXTURE_PATH, MIN_APPLIED_SHARE, build_log, load_fixture, plan
from tastegraph_api.logs import bind
from tastegraph_api.metrics import Metrics
from tastegraph_api.problems import ProblemError
from tastegraph_api.ratelimit import request_charge_var
from tastegraph_api.security import hash_token, new_resume_token, request_hash, tokens_match
from tastegraph_api.serving import reactions_of, serve_page, serve_select
from tastegraph_ml import (
    CatalogMismatchError,
    CatalogView,
    InteractionMode,
    InvalidUndoError,
    LoggedEvent,
    SerializationError,
    ServedCall,
    ServedEvent,
    Strategy,
    StrategyState,
    TastegraphMLError,
    UndoEvent,
    UnknownItemError,
    UnknownStrategyError,
    available,
    catch_up,
    create,
    event_from_dict,
    event_to_dict,
    load_state,
    replay,
)
from tastegraph_ml.score_parts import score_parts as ml_score_parts
from tastegraph_ml.types import (
    BoostFacetEvent,
    FeedEvent,
    GridEvent,
    MuteFacetEvent,
    PairEvent,
    SwipeEvent,
    UnmuteFacetEvent,
    event_item_ids,
)

__all__ = [
    "DEFAULT_K",
    "DIVERSITY_STEP",
    "FALLBACK_STRATEGIES",
    "LABEL_DISCLAIMER",
    "MAX_ATTEMPTS",
    "MAX_GET_ATTEMPTS",
    "MAX_GRID_K",
    "MAX_PAIRS",
    "RESERVED_KEY_PREFIXES",
    "WORK_EVENTS_PER_TOKEN",
    "SessionService",
    "quantize_diversity",
    "replay_log",
]

log = logging.getLogger("tastegraph.sessions")

MAX_ATTEMPTS = 4
"""1 attempt + 3 internal retries on an optimistic-concurrency race (ADR-0005 decision 2)."""

MAX_GET_ATTEMPTS = 8
"""Attempts for ``GET .../next`` and ``GET .../recommendations`` (review finding C3)."""

RETRY_BASE_S = 0.005
"""Backoff before retry ``n`` is uniform in ``[0, RETRY_BASE_S * 2**n]`` (jitter breaks the
lockstep in which immediate retries of a burst all collide again)."""

RESERVED_KEY_PREFIXES = ("served:", "edit:", "example:")
LABELLED_STRATEGIES = frozenset({"bayes_bt", "multifacet", "hybrid"})
"""Strategies whose constructor takes ``label_vocabulary`` (facet labels, review UX2-03)."""
"""Idempotency-Key namespaces written by the server only (client keys there are a 422)."""

DEFAULT_K: dict[str, int] = {"swipe": 3, "pair": 1, "grid": 9, "feed": 12}
MAX_PAIRS = 3
MAX_GRID_K = 12
"""Grid cells per selection (review SEC-P4-01: ``k=48`` grids made a session cheap to fill)."""
DEFAULT_MAX_SESSION_EVIDENCE = 500
"""Evidence rows (swipe / pair / grid / feed, undone ones included) one session may log."""
WORK_EVENTS_PER_TOKEN = 200
"""Rate-limit cost: a state-reading request costs one extra token per this many logged events
(review SEC-P4-01; the strategy work of ``/profile`` and ``/recommendations`` grows with the
log)."""
DIVERSITY_STEP = 0.01
"""``diversity`` is rounded to this step everywhere it keys a page: the recommendation memo and
the Lab comparison (review COR-03, SEC-P2-01)."""
LABEL_DISCLAIMER = "Labels are our best guess at words for what you picked."
RECS_PAGE_FLOOR = 24
"""Smallest recommendation page computed and memoised (the OpenAPI default ``n``)."""
FALLBACK_STRATEGIES = ("rocchio_mmr", "random")
"""Used, in order, when the configured default strategy is not registered (yet)."""
DEFAULT_MAX_SESSION_EVENTS = 2_000
EVIDENCE_KINDS = ("swipe", "pair", "grid", "feed")
EDIT_KINDS = ("remove_item", "mute_facet", "unmute_facet", "boost_facet", "set_exploration")
STAGES: tuple[tuple[int, str], ...] = ((1, "swipe"), (2, "pair"), (3, "grid"))

_TOKEN_HASH = text("SELECT resume_token_hash FROM sessions WHERE id = :sid")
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
# ``strategy = :strategy``: a writer whose session row read predates a committed strategy switch
# must not commit into the old strategy's state (zero rows -> retry with the new active one).
_TOUCH = text(
    "UPDATE sessions SET updated_at = now(), last_seen_at = now() "
    "WHERE id = :sid AND strategy = :strategy RETURNING id"
)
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
_LOG_TAIL = text(
    "SELECT seq, payload FROM events WHERE session_id = :sid AND seq > :after ORDER BY seq"
)
_LAST_EVENT_ID = text("SELECT max(id) FROM events WHERE session_id = :sid")
_SERVED_PAIRS = text(
    "SELECT e.payload->'item_ids' AS ids FROM events e WHERE e.session_id = :sid "
    "AND e.kind = 'served' AND e.mode = 'pair' AND e.payload->'item_ids' @> CAST(:ids AS jsonb)"
)
_ANSWERED_PAIR = text(
    "SELECT 1 FROM events e WHERE e.session_id = :sid AND e.kind = 'pair' "
    "AND e.payload->>'left_id' = :left AND e.payload->>'right_id' = :right "
    "AND NOT EXISTS (SELECT 1 FROM events u WHERE u.session_id = e.session_id "
    "AND u.kind = 'undo' AND (u.payload->>'target_seq')::int = e.seq) LIMIT 1"
)
_SERVED_ITEM = text(
    "SELECT 1 FROM events e WHERE e.session_id = :sid AND e.kind = 'served' AND e.mode = :mode "
    "AND e.payload->'item_ids' @> CAST(:ids AS jsonb) LIMIT 1"
)
_ANSWERED_SWIPE = text(
    "SELECT 1 FROM events e WHERE e.session_id = :sid AND e.kind = 'swipe' "
    "AND e.payload->>'item_id' = :item "
    "AND NOT EXISTS (SELECT 1 FROM events u WHERE u.session_id = e.session_id "
    "AND u.kind = 'undo' AND (u.payload->>'target_seq')::int = e.seq) LIMIT 1"
)
_ANSWERED_FEED = text(
    "SELECT 1 FROM events e WHERE e.session_id = :sid AND e.kind = 'feed' "
    "AND e.payload->>'item_id' = :item AND e.payload->>'verdict' = :verdict "
    "AND NOT EXISTS (SELECT 1 FROM events u WHERE u.session_id = e.session_id "
    "AND u.kind = 'undo' AND (u.payload->>'target_seq')::int = e.seq) LIMIT 1"
)
_EVIDENCE_COUNT = text(
    "SELECT count(*) FROM events WHERE session_id = :sid "
    "AND kind IN ('swipe', 'pair', 'grid', 'feed')"
)
_VERSION_ACTIVE = text(
    "SELECT EXISTS (SELECT 1 FROM projections WHERE is_active AND model = :model "
    "AND model_version = :mv)"
)
_MIGRATE_SESSION = text(
    "UPDATE sessions SET embedding_model_version = :new "
    "WHERE id = :sid AND embedding_model = :model AND embedding_model_version = :old"
)
# Repair (no version bump): the rebuilt snapshot is the same logical state, so clients' state
# versions stay valid; memoised pages are dropped because they may name items of the old catalog.
_REPAIR_STATE = text(
    "UPDATE strategy_states SET state = CAST(:state AS jsonb), schema_version = :schema_version, "
    "pending_selection = NULL, updated_at = now() "
    "WHERE session_id = :sid AND strategy = :strategy AND version = :version"
)
_SERVED_GRID = text(
    "SELECT 1 FROM events e WHERE e.session_id = :sid AND e.kind = 'served' AND e.mode = 'grid' "
    "AND e.payload->'item_ids' @> CAST(:ids AS jsonb) "
    "AND jsonb_array_length(e.payload->'item_ids') = :n LIMIT 1"
)
_ANSWERED_GRID = text(
    "SELECT 1 FROM events e WHERE e.session_id = :sid AND e.kind = 'grid' "
    "AND e.payload->'shown_ids' @> CAST(:ids AS jsonb) "
    "AND jsonb_array_length(e.payload->'shown_ids') = :n "
    "AND NOT EXISTS (SELECT 1 FROM events u WHERE u.session_id = e.session_id "
    "AND u.kind = 'undo' AND (u.payload->>'target_seq')::int = e.seq) LIMIT 1"
)
# NO KEY UPDATE (not FOR UPDATE): event inserts hold a FK ``KEY SHARE`` lock on the session row,
# which FOR UPDATE would wait for while the writer waits for the state row: a deadlock.
_LOCK_SESSION = text("SELECT strategy FROM sessions WHERE id = :sid FOR NO KEY UPDATE")
_BUMP_STATE = text(
    "UPDATE strategy_states SET version = version + 1, updated_at = now() "
    "WHERE session_id = :sid AND strategy = :strategy RETURNING version"
)
_UPSERT_STATE = text(
    "INSERT INTO strategy_states (session_id, strategy, schema_version, version, state, "
    "last_event_id) VALUES (:sid, :strategy, :schema_version, 1, CAST(:state AS jsonb), :last) "
    "ON CONFLICT (session_id, strategy) DO UPDATE SET state = EXCLUDED.state, "
    "schema_version = EXCLUDED.schema_version, version = strategy_states.version + 1, "
    "pending_selection = NULL, last_event_id = EXCLUDED.last_event_id, updated_at = now() "
    "RETURNING version"
)
_SET_STRATEGY = text(
    "UPDATE sessions SET strategy = :strategy, updated_at = now(), last_seen_at = now() "
    "WHERE id = :sid RETURNING updated_at"
)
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
_SET_LAST_EVENT = text(
    "UPDATE strategy_states SET last_event_id = :last"
    " WHERE session_id = :sid AND strategy = :strategy"
)
_INSERT_JOURNEY = text(
    "INSERT INTO journey_events (session_id, client_ts, kind, payload) "
    "VALUES (:sid, :client_ts, :kind, CAST(:payload AS jsonb)) RETURNING id"
)
_JOURNEY_COUNT = text("SELECT count(*) FROM journey_events WHERE session_id = :sid")
# Review R1/R2: serialises the journey posts of one session (so the cap is exact) and keeps the
# session row from being deleted before the FK insert. NO KEY UPDATE, like _LOCK_SESSION: it
# does not block the FK ``KEY SHARE`` of concurrent event inserts.
_LOCK_JOURNEY = text("SELECT 1 FROM sessions WHERE id = :sid FOR NO KEY UPDATE")
MAX_JOURNEY_EVENTS = 50
"""Funnel rows one session may log (``POST .../journey``); beyond it 422."""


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

    @property
    def migrating(self) -> bool:
        """The session is pinned to a catalog version that is no longer loaded (COR-01): it is
        served from the same model's loaded version and its row is migrated on first use."""
        return self.session.embedding_model_version != self.catalog.model_version


def quantize_diversity(value: float) -> float:
    """``value`` rounded to :data:`DIVERSITY_STEP` and clamped to ``[0, 1]``."""
    steps = round(1 / DIVERSITY_STEP)
    return min(1.0, max(0.0, math.floor(value * steps + 0.5) / steps))


def _placeholder(strategy: str) -> ServedEvent:
    """A no-evidence stand-in that keeps a dropped event's ``seq`` in the replayed log."""
    return ServedEvent(
        call=ServedCall.SELECT_NEXT, mode=InteractionMode.SWIPE, strategy=strategy, item_ids=(), k=0
    )


def _drop_unknown(
    events: list[LoggedEvent], view: CatalogView, strategy: str
) -> tuple[list[LoggedEvent], int]:
    """``events`` with every event naming an item outside ``view`` replaced by a placeholder.

    ``served`` rows keep their known ids (pairs only when both sides are known); an ``undo``
    whose target was replaced is replaced too (it would be an invalid undo). Returns the log
    and the number of evidence / edit events dropped.
    """
    out: list[LoggedEvent] = []
    dropped: set[int] = set()
    for row in events:
        event = row.event
        ids = event_item_ids(event)
        if isinstance(event, ServedEvent):
            if any(i not in view for i in ids):
                if event.mode is InteractionMode.PAIR:
                    pairs = zip(ids[::2], ids[1::2], strict=True)
                    known = tuple(i for p in pairs if p[0] in view and p[1] in view for i in p)
                else:
                    known = tuple(i for i in ids if i in view)
                event = replace(event, item_ids=known)
        elif (isinstance(event, UndoEvent) and event.target_seq in dropped) or any(
            i not in view for i in ids
        ):
            event = _placeholder(strategy)
            dropped.add(row.seq)
        out.append(LoggedEvent(row.seq, event))
    return out, len(dropped)


def replay_log(
    strategy: Strategy[Any], view: CatalogView, seed: int, events: list[LoggedEvent]
) -> StrategyState:
    """:func:`tastegraph_ml.replay`, tolerant of items that left the catalog (COR-01 / COR-02).

    A log that only names items of ``view`` replays exactly. If an event names an item the view
    no longer has (an item dropped by a re-embedding into a new version), that event, and an
    undo of it, is replaced by a no-evidence placeholder with the same ``seq``, so the rest of
    the evidence still folds in (logged as a warning).
    """
    try:
        state: StrategyState = replay(strategy, view, seed, events)
        return state
    except UnknownItemError:
        cleaned, dropped = _drop_unknown(events, view, strategy.name)
        log.warning(
            "log names items outside the loaded catalog; replayed without them",
            extra={"dropped_events": dropped, "events": len(events)},
        )
        rebuilt: StrategyState = replay(strategy, view, seed, cleaned)
        return rebuilt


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


def _example_unavailable(detail: str) -> ProblemError:
    return ProblemError(503, "example-unavailable", "Example session unavailable", detail)


def _not_served(detail: str) -> ProblemError:
    return ProblemError(422, "not-served", "Event does not answer a served selection", detail)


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


def score_parts(scored: Any) -> dict[str, float] | None:
    """Additive score parts of a ``Scored``, rounded to 6 digits, or None.

    Phase 3 (review RV3-01, P2-COR-05): the shipped ``tastegraph_ml`` strategies encode their
    parts in the frozen ``Scored.tags`` as ``score_part:<name>=<value>``
    (:func:`tastegraph_ml.score_parts`); those are read when there is no ``reasons`` attribute.
    A ``reasons`` attribute (a mapping or ``(name, value)`` pairs, used by the test doubles) wins
    when set. Non-finite or non-numeric values are dropped. None when neither is present.
    """
    raw = getattr(scored, "reasons", None)
    if not raw:
        raw = ml_score_parts(scored)
    if not raw:
        return None
    pairs = raw.items() if isinstance(raw, dict) else raw
    out: dict[str, float] = {}
    try:
        for name, value in pairs:
            if isinstance(value, int | float) and not isinstance(value, bool):
                number = float(value)
                if math.isfinite(number):
                    out[str(name)] = round(number, 6)
    except (TypeError, ValueError):
        return None
    return out or None


def _check_token(token: str, stored: bytes | None) -> None:
    """401 unless ``token`` matches ``stored``. An unknown id (``stored`` None) answers like a
    wrong token (401, same hash-compare work), so the API is no oracle for which session ids
    exist. Malformed ids are still 404 (routes)."""
    if not tokens_match(token, stored if stored is not None else _DUMMY_HASH) or stored is None:
        raise _unauthorized()


def _check_k(mode: str, k: int | None, param: str) -> int:
    k = DEFAULT_K[mode] if k is None else k
    if mode == "pair" and k > MAX_PAIRS:
        raise _validation(["query", param], f"{param} counts pairs in pair mode: at most 3")
    if mode == "grid" and k > MAX_GRID_K:
        raise _validation(["query", param], f"{param} counts grid cells: at most {MAX_GRID_K}")
    return k


def _servable(ctx: _Ctx, items: list[dict[str, Any]]) -> bool:
    """Every item of a memoised selection / page may still be shown (COR-02: an item can be
    deactivated by a catalog reload after the page was memoised)."""
    return all(ctx.catalog.servable(i["item_id"]) for i in items)


def _charge(events: int) -> None:
    """Report the work of a state-reading request to the rate limiter (SEC-P4-01)."""
    charge = request_charge_var.get()
    if charge is not None:
        charge.add(events / WORK_EVENTS_PER_TOKEN)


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
        max_session_events: int = DEFAULT_MAX_SESSION_EVENTS,
        max_session_evidence: int = DEFAULT_MAX_SESSION_EVIDENCE,
        strict_served_check: bool = True,
        pool: ComputePool | None = None,
        locks: SessionLocks | None = None,
        example_fixture: Path = FIXTURE_PATH,
    ) -> None:
        self.example_fixture = example_fixture
        self.max_session_events = max_session_events
        self.max_session_evidence = max_session_evidence
        self.strict_served_check = strict_served_check
        self.pool = pool or ComputePool(workers=4, queue=16)
        self.locks = locks or SessionLocks()
        self.engine = engine
        self.catalogs = catalogs
        self.metrics = metrics
        self.default_strategy = default_strategy
        self.default_embedding = s.EmbeddingModelName(default_embedding)
        self.stage_targets = stage_targets
        self._strategies: dict[str, Strategy[Any]] = {}
        self._vocab_of: dict[str, object | None] = {}

    # ------------------------------------------------------------------ strategies / catalog

    def strategy(self, name: str) -> Strategy[Any]:
        """The (stateless, shared) strategy instance registered under ``name``.

        Strategies that name facets (:data:`LABELLED_STRATEGIES`) get the catalog's zero-shot
        label vocabulary (review UX2-03). It only changes facet *words*, never ranking or state,
        so the instance is rebuilt when a catalog (re)load brings a vocabulary.
        """
        vocab = self.catalogs.label_vocabulary if name in LABELLED_STRATEGIES else None
        cached = self._strategies.get(name)
        if cached is None or self._vocab_of.get(name) is not vocab:
            cached = create(name, label_vocabulary=vocab) if vocab is not None else create(name)
            self._strategies[name] = cached
            self._vocab_of[name] = vocab
        return cached

    def resolve_default_strategy(self) -> str:
        """The configured default, else the first registered of :data:`FALLBACK_STRATEGIES`.

        ``bayes_bt`` is the configured default (Phase 3, ADR-0007 served-default rule). If the
        configured name is not registered, sessions get the first registered fallback and a
        warning is logged. This never raises, whatever is (not) registered.
        """
        names = available()
        if self.default_strategy in names:
            return self.default_strategy
        fallback = next((n for n in FALLBACK_STRATEGIES if n in names), names[0])
        log.warning(
            "default strategy not registered; falling back",
            extra={
                "configured": self.default_strategy,
                "fallback": fallback,
                "available": list(names),
            },
        )
        return fallback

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

    @asynccontextmanager
    async def hold(self, session_id: uuid.UUID, token: str | None) -> AsyncIterator[None]:
        """Authenticate, then hold the session's lock (review NEW-01).

        The token is checked on its own short connection *before* the per-session lock is
        taken, so requests that carry only the session id (it is in every web URL) and a wrong
        or missing token answer 401 without queueing on the owner's lock or using up its
        ``max_waiters`` slots. ``_ctx`` checks the token again inside the transaction.
        """
        await self._authenticate(session_id, token)
        async with self.locks.hold(str(session_id)):
            yield

    async def _authenticate(self, session_id: uuid.UUID, token: str | None) -> None:
        if not token:
            raise _unauthorized("Missing bearer token")
        async with self.engine.connect() as conn:
            row = (await conn.execute(_TOKEN_HASH, {"sid": session_id})).first()
        _check_token(token, row.resume_token_hash if row is not None else None)

    async def _ctx(self, conn: AsyncConnection, session_id: uuid.UUID, token: str | None) -> _Ctx:
        if not token:
            raise _unauthorized("Missing bearer token")
        row = (await conn.execute(_SESSION, {"sid": session_id})).first()
        _check_token(token, row.resume_token_hash if row is not None else None)
        if row is None:  # pragma: no cover - _check_token already raised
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
        # Review COR-01: a session pinned to a version that is no longer loaded (the pipeline
        # flipped the active version) is served from the loaded version of the same model; its
        # state is rebuilt from the log (``_decode``) and its row migrated.
        cat = self.catalogs.by_version(sess.embedding_model, sess.embedding_model_version)
        if cat is None:
            cat = await self._fallback_catalog(conn, sess)
        if cat is None:
            raise ProblemError(
                503,
                "unavailable",
                "Service temporarily unavailable",
                "The catalog this session was created with is not loaded.",
            )
        return _Ctx(session=sess, catalog=cat, strategy=self.strategy(sess.strategy))

    async def _fallback_catalog(
        self, conn: AsyncConnection, sess: _SessionRow
    ) -> LoadedCatalog | None:
        """The loaded catalog of the session's model, unless the session's own version is the
        active one in the database: then this process is the stale one (another replica already
        migrated the session), so it reloads and answers 503 instead of migrating back."""
        cat = self.catalogs.by_model(sess.embedding_model)
        if cat is None:
            return None
        params = {"model": sess.embedding_model, "mv": sess.embedding_model_version}
        if (await conn.execute(_VERSION_ACTIVE, params)).scalar_one():
            self.catalogs.refresh_soon(self.engine)
            raise ProblemError(
                503,
                "unavailable",
                "Service temporarily unavailable",
                "The catalog version of this session is still loading.",
                headers={"Retry-After": "1"},
            )
        return cat

    async def _state_row(self, conn: AsyncConnection, ctx: _Ctx) -> _StateRow:
        row = (await conn.execute(_STATE, {"sid": ctx.session.id, "strategy": ctx.name})).first()
        if row is None:  # pragma: no cover - created with the session; Phase 2 strategy switch
            raise ProblemError(404, "not-found", "Strategy state not found")
        pending = dict(row.pending_selection or {})
        if ctx.migrating:  # memoised pages name items of the old catalog version
            pending = {}
        return _StateRow(
            version=int(row.version),
            schema_version=int(row.schema_version),
            state=row.state,
            pending=pending,
        )

    def _load_or_none(self, ctx: _Ctx, raw: dict[str, Any]) -> StrategyState | None:
        try:
            return load_state(raw, ctx.catalog.view)
        except (SerializationError, CatalogMismatchError, UnknownItemError) as exc:
            log.warning("state snapshot unusable; replaying the log", extra={"error": str(exc)})
            return None

    async def _decode(
        self, conn: AsyncConnection, ctx: _Ctx, row: _StateRow, *, repair: bool = False
    ) -> StrategyState:
        """The stored state, else (ADR-0005 decision 1) a rebuild from the log.

        Decoding and replay run on the compute pool. After a rebuild a migrating session's row
        is moved to the loaded catalog version (COR-01); with ``repair`` (read-only requests,
        which save nothing else) the rebuilt snapshot is written back too, so the next request
        does not replay again. Raises 503 only if the log cannot be replayed at all.
        """
        state = await self.pool.run(self._load_or_none, ctx, row.state)
        if state is not None:
            _charge(state.event_count)
            if ctx.migrating:  # pragma: no cover - a version flip always changes the fingerprint
                await self._migrate(conn, ctx)
            return state
        rows = (await conn.execute(_LOG, {"sid": ctx.session.id})).all()
        events = [LoggedEvent(int(r.seq), event_from_dict(r.payload)) for r in rows]
        try:
            with self.metrics.time_strategy(ctx.name, "replay"):
                rebuilt = await self.pool.run(
                    replay_log, ctx.strategy, ctx.catalog.view, ctx.session.seed, events
                )
        except TastegraphMLError as replay_exc:
            raise ProblemError(
                503,
                "unavailable",
                "Service temporarily unavailable",
                "The session state cannot be rebuilt against the loaded catalog.",
            ) from replay_exc
        _charge(rebuilt.event_count)
        if ctx.migrating:
            await self._migrate(conn, ctx)
        if repair:
            await conn.execute(
                _REPAIR_STATE,
                {
                    "state": _json(rebuilt.to_dict()),
                    "schema_version": rebuilt.schema_version,
                    "sid": ctx.session.id,
                    "strategy": ctx.name,
                    "version": row.version,
                },
            )
        return rebuilt

    async def _migrate(self, conn: AsyncConnection, ctx: _Ctx) -> None:
        """Move the session row to the loaded catalog version (idempotent; COR-01)."""
        await conn.execute(
            _MIGRATE_SESSION,
            {
                "new": ctx.catalog.model_version,
                "sid": ctx.session.id,
                "model": ctx.session.embedding_model,
                "old": ctx.session.embedding_model_version,
            },
        )
        log.info(
            "session migrated to the loaded catalog version",
            extra={
                "from_version": ctx.session.embedding_model_version,
                "to_version": ctx.catalog.model_version,
            },
        )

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
        if seq > self.max_session_events:
            raise ProblemError(
                422,
                "session-event-limit",
                "Session event limit reached",
                f"This session has reached its limit of {self.max_session_events} logged events.",
            )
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
        previous: dict[str, Any] | None = None,
    ) -> int:
        # The latest served selection survives the clear (Lab's ``last_selection``); only the
        # ``selection`` key is the repeatable pending selection.
        prev = previous or {}
        last = pending.get("selection") or prev.get("selection") or prev.get("last_selection")
        if last:
            pending = {**pending, "last_selection": last}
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
        touched = await conn.execute(_TOUCH, {"sid": ctx.session.id, "strategy": ctx.name})
        if touched.first() is None:
            raise _RaceError
        return int(new_version)

    async def _check_served(self, conn: AsyncConnection, ctx: _Ctx, event: Any) -> None:
        """An evidence event must answer something this session was served (422 else).

        * ``pair`` / ``grid``: a served pair (same order) / grid (same ids) without a live answer.
        * ``swipe`` (review SEC-P4-02): the item was in a served swipe selection and has no live
          (not undone) swipe yet; undo, then swipe again, still works.
        * ``feed``: the item was on a served recommendation page or feed selection, and has no
          live feed event with the same verdict (changing like -> save is allowed, repeating
          a verdict is not).

        The swipe / feed checks can be turned off with ``TASTEGRAPH_STRICT_SERVED_CHECK=false``
        (synthetic load scripts that post arbitrary ids).
        """
        sid = ctx.session.id
        if isinstance(event, SwipeEvent | FeedEvent):
            if not self.strict_served_check:
                return
            item = event.item_id
            mode = "swipe" if isinstance(event, SwipeEvent) else "feed"
            params = {"sid": sid, "mode": mode, "ids": _json([item])}
            if (await conn.execute(_SERVED_ITEM, params)).first() is None:
                raise _not_served(f"item {item} was not served to this session in {mode} mode")
            if isinstance(event, SwipeEvent):
                live = await conn.execute(_ANSWERED_SWIPE, {"sid": sid, "item": item})
            else:
                live = await conn.execute(
                    _ANSWERED_FEED, {"sid": sid, "item": item, "verdict": event.verdict.value}
                )
            if live.first() is not None:
                raise _not_served(f"item {item} is already answered (undo it first)")
        elif isinstance(event, PairEvent):
            left, right = event.left_id, event.right_id
            rows = (
                await conn.execute(_SERVED_PAIRS, {"sid": sid, "ids": _json([left, right])})
            ).all()
            served = any(
                ids[i] == left and ids[i + 1] == right
                for r in rows
                for ids in [list(r.ids)]
                for i in range(0, len(ids) - 1, 2)
            )
            if not served:
                raise _not_served(f"pair ({left}, {right}) was not served to this session")
            answered = (
                await conn.execute(_ANSWERED_PAIR, {"sid": sid, "left": left, "right": right})
            ).first()
            if answered is not None:
                raise _not_served(f"pair ({left}, {right}) is already answered (undo it first)")
        elif isinstance(event, GridEvent):
            params = {"sid": sid, "ids": _json(list(event.shown_ids)), "n": len(event.shown_ids)}
            if (await conn.execute(_SERVED_GRID, params)).first() is None:
                raise _not_served("shown_ids do not match a grid served to this session")
            if (await conn.execute(_ANSWERED_GRID, params)).first() is not None:
                raise _not_served("this grid is already answered (undo it first)")

    async def _apply_evidence(
        self, conn: AsyncConnection, ctx: _Ctx, row: _StateRow, event: Any
    ) -> tuple[StrategyState, float]:
        """Validate one evidence event (known items, served, cap) and ``update`` (on the pool)."""
        unknown = [i for i in event_item_ids(event) if i not in ctx.catalog.view]
        if unknown:
            raise ProblemError(
                422,
                "unknown-item",
                "Unknown catalog item",
                f"Not in the session's catalog: {', '.join(sorted(set(unknown)))}",
            )
        await self._check_served(conn, ctx, event)
        await self._check_evidence_cap(conn, ctx)
        state = await self._decode(conn, ctx, row)

        def apply() -> tuple[StrategyState, float]:
            with self.metrics.time_strategy(ctx.name, "update") as timer:
                try:
                    updated: StrategyState = ctx.strategy.update(state, event)
                except TastegraphMLError as exc:
                    raise _validation(["body", "event"], str(exc)) from exc
            return updated, timer.ms

        return await self.pool.run(apply)

    async def _check_evidence_cap(self, conn: AsyncConnection, ctx: _Ctx) -> None:
        """422 ``session-event-limit`` once the session logged ``max_session_evidence``
        interactions (undone ones included; review SEC-P4-01: strategy work grows with them)."""
        evidence = (await conn.execute(_EVIDENCE_COUNT, {"sid": ctx.session.id})).scalar_one()
        if int(evidence) >= self.max_session_evidence:
            raise ProblemError(
                422,
                "session-event-limit",
                "Session event limit reached",
                f"This session has reached its limit of {self.max_session_evidence} interactions.",
            )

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

        def compute() -> tuple[Any, float]:
            with self.metrics.time_strategy(ctx.name, "select_next") as timer:
                served = serve_select(ctx.strategy, state, InteractionMode(mode), k, ctx.catalog)
            return served, timer.ms

        served, ms = await self.pool.run(compute)
        seq = served.state.event_count
        params = {"call": "select_next", "mode": mode, "k": k}
        event_id = await self._append(
            conn,
            ctx,
            seq=seq,
            payload=event_to_dict(served.event),
            mode=mode,
            state_version=state_version,
            latency_ms=ms,
            key=_served_key(seq),
            hash_=request_hash(params),
        )
        pend = {
            "selection_id": "sel_" + secrets.token_hex(8),
            "mode": mode,
            "k": k,
            "strategy": served.result.strategy,
            "served_seq": seq,
            "latency_ms": round(ms, 3),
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

        def init() -> StrategyState:
            with self.metrics.time_strategy(name, "init_state"):
                initial: StrategyState = strategy.init_state(cat.view, seed)
            return initial

        state = await self.pool.run(init)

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

    async def create_example_session(self, req: s.CreateExampleSessionRequest) -> s.SessionCreated:
        """``POST /v1/sessions/example``: a fresh session filled from the example fixture.

        One transaction: the session, its state, two log rows per applicable reaction
        (``served`` + evidence, ``seq`` 1..2n) and an ``example_session_created`` journey row.
        503 ``example-unavailable`` if the fixture cannot be read or too few of its items are
        servable in the loaded catalog (nothing is written then).
        """
        try:
            fixture = load_fixture(self.example_fixture)
        except (OSError, ValueError) as exc:
            log.error("example fixture unusable", extra={"error": str(exc)})
            raise _example_unavailable("The example session is not set up on this server.") from exc
        name = self.resolve_default_strategy()
        cat = await self._catalog(self.default_embedding)
        if fixture.catalog != cat.view.projection_version:
            # Review R4: the same item ids on a rebuilt catalog may cluster differently, so the
            # example can lose a look without any item missing. Say so; `make_example_fixture.py
            # --check` on that catalog tells whether the fixture needs rewriting (RUNBOOK).
            log.warning(
                "example fixture was made on another catalog",
                extra={
                    "fixture": fixture.id,
                    "fixture_catalog": fixture.catalog,
                    "loaded_catalog": cat.view.projection_version,
                },
            )
            self.metrics.example_catalog_mismatch.inc()
        chosen = plan(fixture, cat.servable)
        total = len(fixture.reactions)
        if chosen.applied == 0 or chosen.applied < MIN_APPLIED_SHARE * total:
            log.warning(
                "example fixture does not fit the loaded catalog",
                extra={"fixture": fixture.id, "applied": chosen.applied, "skipped": chosen.skipped},
            )
            raise _example_unavailable("The example's pieces are not in the current catalog.")
        if 2 * chosen.applied > self.max_session_events or (
            chosen.applied > self.max_session_evidence
        ):
            raise _example_unavailable("The example is larger than this server's session limits.")
        strategy = self.strategy(name)

        def build() -> tuple[StrategyState, list[Any], float]:
            with self.metrics.time_strategy(name, "example") as timer:
                state, events = build_log(strategy, cat.view, fixture.seed, chosen.reactions)
            return state, events, timer.ms

        state, events, ms = await self.pool.run(build)
        token = new_resume_token()

        async def tx(conn: AsyncConnection) -> s.SessionCreated:
            row = (
                await conn.execute(
                    _INSERT_SESSION,
                    {
                        "hash": hash_token(token),
                        "strategy": name,
                        "model": cat.model,
                        "mv": cat.model_version,
                        "seed": fixture.seed,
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
                    seed=fixture.seed,
                    created_at=row.created_at,
                    updated_at=row.updated_at,
                ),
                catalog=cat,
                strategy=strategy,
            )
            bind(session_id=str(row.id), strategy=name)
            last_id = 0
            per_row = ms / max(1, len(events))
            for seq, event in enumerate(events, start=1):
                payload = event_to_dict(event)
                served = payload["kind"] == "served"
                mode = payload["mode"] if served else payload["kind"]
                last_id = await self._append(
                    conn,
                    ctx,
                    seq=seq,
                    payload=payload,
                    mode=str(mode),
                    state_version=1,
                    latency_ms=per_row,
                    key=_served_key(seq) if served else f"example:{fixture.id}:{seq}",
                    hash_=request_hash(payload),
                )
            await conn.execute(_SET_LAST_EVENT, {"last": last_id, "sid": row.id, "strategy": name})
            await self._journey(
                conn,
                row.id,
                {
                    "kind": s.JourneyEventKind.EXAMPLE_SESSION_CREATED.value,
                    "origin": req.origin.value,
                    "fixture": fixture.id,
                    "applied": chosen.applied,
                    "skipped": chosen.skipped,
                },
            )
            counts = await self._counts(conn, row.id)
            session = self._session_out(ctx, 1, state.schema_version, counts)
            return s.SessionCreated(session=session, resume_token=token)

        async with self.engine.begin() as conn:
            created = await tx(conn)
        self.metrics.journey_events_total.labels(
            kind=s.JourneyEventKind.EXAMPLE_SESSION_CREATED.value
        ).inc()
        log.info(
            "example session created",
            extra={"fixture": fixture.id, "applied": chosen.applied, "skipped": chosen.skipped},
        )
        return created

    async def _journey(
        self,
        conn: AsyncConnection,
        session_id: uuid.UUID,
        payload: dict[str, Any],
        client_ts: datetime | None = None,
    ) -> int:
        """Insert one journey row. The caller counts it in ``journey_events_total`` once its
        transaction has committed (review QA-ER-05)."""
        result = await conn.execute(
            _INSERT_JOURNEY,
            {
                "sid": session_id,
                "client_ts": client_ts,
                "kind": payload["kind"],
                "payload": _json(payload),
            },
        )
        return int(result.scalar_one())

    async def log_journey(
        self, session_id: uuid.UUID, token: str | None, body: s.JourneyEventRequest
    ) -> s.JourneyEventAccepted:
        """``POST .../journey``: append a funnel event (no strategy state).

        One transaction: the token check, then a row lock on the session (reviews R1, R2), so
        concurrent posts of one session are serialised and the cap of
        :data:`MAX_JOURNEY_EVENTS` is exact, and a session deleted meanwhile answers 401 like
        an unknown one instead of failing the FK insert. The token is checked before the lock,
        so a wrong token never waits on the owner's row (review NEW-01).
        """
        if not token:
            raise _unauthorized("Missing bearer token")
        payload = body.event.model_dump(mode="json")
        try:
            async with self.engine.begin() as conn:
                row = (await conn.execute(_TOKEN_HASH, {"sid": session_id})).first()
                _check_token(token, row.resume_token_hash if row is not None else None)
                if (await conn.execute(_LOCK_JOURNEY, {"sid": session_id})).first() is None:
                    raise _unauthorized()  # deleted since the token check
                count = (await conn.execute(_JOURNEY_COUNT, {"sid": session_id})).scalar_one()
                if int(count) >= MAX_JOURNEY_EVENTS:
                    raise ProblemError(
                        422,
                        "journey-event-limit",
                        "Journey event limit reached",
                        f"This session has logged {MAX_JOURNEY_EVENTS} journey events.",
                    )
                event_id = await self._journey(conn, session_id, payload, body.client_ts)
        except IntegrityError as exc:
            # The row lock makes this unreachable for a deleted session; any other constraint
            # failure is still a clear answer, never a bare 500.
            log.warning("journey event rejected", extra={"error": str(exc.orig)})
            raise _unauthorized() from exc
        self.metrics.journey_events_total.labels(kind=payload["kind"]).inc()
        return s.JourneyEventAccepted(event_id=event_id, kind=s.JourneyEventKind(payload["kind"]))

    async def get_session(self, session_id: uuid.UUID, token: str | None) -> s.Session:
        """``GET /v1/sessions/{id}``: resume / inspect.

        The state is decoded (rebuilt from the log and repaired if needed), so a session whose
        state cannot be rebuilt answers 503 here too, like every other session endpoint
        (review COR-02), and the client can offer to start a new session.
        """
        async with self.hold(session_id, token), self.engine.begin() as conn:
            ctx = await self._ctx(conn, session_id, token)
            row = await self._state_row(conn, ctx)
            await self._decode(conn, ctx, row, repair=True)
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
            if (
                pend
                and pend["mode"] == mode.value
                and pend["k"] == k
                and _servable(ctx, pend["items"])
            ):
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
                previous=row.pending,
            )
            counts = await self._counts(conn, ctx.session.id)
            return self._selection_out(ctx, pend, version, self._progress(counts))

        async with self.hold(session_id, token):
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
            new_state, update_ms = await self._apply_evidence(conn, ctx, row, event)
            version = row.version + 1
            event_id = await self._append(
                conn,
                ctx,
                seq=new_state.event_count,
                payload=event_to_dict(event),
                mode=raw_event["kind"],
                state_version=version,
                latency_ms=update_ms,
                key=idempotency_key,
                hash_=hash_,
                client_ts=body.client_ts,
            )
            seq = new_state.event_count
            pending: dict[str, Any] = {}
            last_id = event_id
            # Serve the next selection only if its `served` row fits under the event cap: the
            # evidence that lands exactly on the cap must not be rolled back (P2-COR-03).
            if (
                next_mode is not None
                and nk is not None
                and new_state.event_count + 1 <= self.max_session_events
            ):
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
                previous=row.pending,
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
                latency_ms=round(update_ms, 3),
                next=nxt,
            )
            return accepted, False

        try:
            async with self.hold(session_id, token):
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
        """``GET /v1/sessions/{id}/recommendations``.

        One page per state version and ``diversity`` (review QA3, "two different lists"): the
        page is computed for ``max(n, RECS_PAGE_FLOOR)`` items and memoised; any later request
        with ``n`` up to the memoised size gets its first ``n`` items. So the profile strip
        (6), the recommendations grid (12) and the Lab (8) show prefixes of one draw instead of
        three independent Thompson draws. A ``served`` event carries no evidence (it only
        re-keys the strategy's RNG), so serving the larger page changes nothing else.

        ``diversity`` is quantized to :data:`DIVERSITY_STEP` (the Lab uses the same key, so its
        active entry is this memoised page, review COR-03). The page goes through
        :func:`tastegraph_api.serving.serve_page` (no inactive items, family cap).
        """
        diversity = quantize_diversity(diversity)

        async def tx(conn: AsyncConnection) -> s.Recommendations:
            ctx = await self._ctx(conn, session_id, token)
            row = await self._state_row(conn, ctx)
            memo = row.pending.get("recommendations")
            if (
                memo
                and memo["n"] >= n
                and memo["diversity"] == diversity
                and _servable(ctx, memo["items"])
            ):
                return self._recs_out(ctx, memo, row.version, n)
            state = await self._decode(conn, ctx, row)
            page_n = max(n, RECS_PAGE_FLOOR)

            def compute() -> tuple[Any, float]:
                with self.metrics.time_strategy(ctx.name, "recommend") as timer:
                    page = serve_page(ctx.strategy, state, page_n, diversity, ctx.catalog)
                return page, timer.ms

            served, ms = await self.pool.run(compute)
            seq = served.state.event_count
            memo = {
                "n": page_n,
                "diversity": diversity,
                "strategy": ctx.name,
                "served_seq": seq,
                "latency_ms": round(ms, 3),
                "items": [
                    {
                        "item_id": r.item_id,
                        "score": r.score,
                        "slot": r.slot.value,
                        "facet_id": r.facet_id,
                        "reasoning": r.reasoning,
                        "because_item_ids": list(r.because_item_ids[:3]),
                        "reasons": score_parts(r),
                    }
                    for r in served.result
                ],
            }
            if seq > self.max_session_events:
                # Review SEC-P2-02: a full session can still read its recommendations. The
                # ``served`` row would not fit, so the page is computed from the stored state
                # and returned without appending or saving anything (state_version unchanged).
                # The stored state and its RNG do not move, so a repeat returns the same page.
                return self._recs_out(ctx, memo, row.version, n)
            event_id = await self._append(
                conn,
                ctx,
                seq=seq,
                payload=event_to_dict(served.event),
                mode="feed",
                state_version=row.version + 1,
                latency_ms=ms,
                key=_served_key(seq),
                hash_=request_hash({"call": "recommend", "n": page_n, "diversity": diversity}),
            )
            version = await self._save(
                conn,
                ctx,
                state=served.state,
                version=row.version,
                pending={**row.pending, "recommendations": memo},
                last_event_id=event_id,
                previous=row.pending,
            )
            return self._recs_out(ctx, memo, version, n)

        async with self.hold(session_id, token):
            return await self._run(tx, MAX_GET_ATTEMPTS)

    def _recs_out(self, ctx: _Ctx, memo: dict[str, Any], version: int, n: int) -> s.Recommendations:
        """The first ``n`` items of the memoised page."""
        return s.Recommendations(
            strategy=s.StrategyName(memo["strategy"]),
            state_version=version,
            n=n,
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
                for rank, r in enumerate(memo["items"][:n], start=1)
            ],
        )

    async def profile(self, session_id: uuid.UUID, token: str | None) -> s.TasteProfile:
        """``GET /v1/sessions/{id}/profile`` (read-only: ``profile`` uses no RNG)."""
        async with self.hold(session_id, token):
            async with self.engine.begin() as conn:
                ctx = await self._ctx(conn, session_id, token)
                row = await self._state_row(conn, ctx)
                state = await self._decode(conn, ctx, row, repair=True)
            return await self.pool.run(self._profile_out, ctx, state, row.version)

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
        derived = reactions_of(state)
        if derived is None:  # a state without a ledger: the profile's like / dislike lists
            derived = {i: ("liked", 0) for i in prof.liked_item_ids}
            derived.update({i: ("disliked", 0) for i in prof.disliked_item_ids})
        reactions = [s.ItemReaction(item_id=i, reaction=r) for i, (r, _) in derived.items()]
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
            start = await self._decode(conn, ctx, row)
            version = row.version + 1

            def apply_all() -> list[tuple[StrategyState, float]]:
                out: list[tuple[StrategyState, float]] = []
                current = start
                for index, event in enumerate(events):
                    self._check_edit(ctx, current, event, index)
                    with self.metrics.time_strategy(ctx.name, "update") as timer:
                        try:
                            current = ctx.strategy.update(current, event)
                        except InvalidUndoError as exc:
                            raise ProblemError(
                                422, "invalid-undo", "Invalid undo", f"edits[{index}]: {exc}"
                            ) from exc
                        except TastegraphMLError as exc:
                            raise _validation(["body", "edits", index], str(exc)) from exc
                    out.append((current, timer.ms))
                return out

            applied = await self.pool.run(apply_all)
            event_ids: list[int] = []
            seqs: list[int] = []
            for (after, ms), event, key in zip(applied, events, keys, strict=True):
                event_ids.append(
                    await self._append(
                        conn,
                        ctx,
                        seq=after.event_count,
                        payload=event_to_dict(event),
                        mode=None,
                        state_version=version,
                        latency_ms=ms,
                        key=key,
                        hash_=hash_,
                    )
                )
                seqs.append(after.event_count)
            state = applied[-1][0]
            saved = await self._save(
                conn,
                ctx,
                state=state,
                version=row.version,
                pending={},
                last_event_id=event_ids[-1],
                previous=row.pending,
            )
            return s.ProfilePatchResponse(
                profile=await self.pool.run(self._profile_out, ctx, state, saved),
                event_ids=event_ids,
                seqs=seqs,
                replayed=False,
            )

        try:
            async with self.hold(session_id, token):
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
            profile=await self.pool.run(self._profile_out, ctx, state, row.version),
            event_ids=[int(r.id) for r in by_seq],
            seqs=[int(r.seq) for r in by_seq],
            replayed=True,
        )

    # ------------------------------------------------------------------------ strategy switch

    async def set_strategy(
        self, session_id: uuid.UUID, token: str | None, target: s.StrategyName
    ) -> s.StrategySwitched:
        """``PUT /v1/sessions/{id}/strategy``: make ``target`` active, rebuilt from the log.

        One transaction (ADR-0005 decision 4):

        1. the active strategy's state row gets ``version + 1``. That takes its row lock and
           makes every in-flight write of the old strategy (``UPDATE ... WHERE version = :v``)
           fail and retry, and its retry then sees the new active strategy, so no event is
           applied to the old state after the log is read here;
        2. ``SELECT ... FOR NO KEY UPDATE`` on the session row serialises concurrent switches
           (it does not conflict with the FK ``KEY SHARE`` lock an event insert holds); if the
           active strategy changed meanwhile the transaction is retried. Locks are taken in the
           writers' order (state row, then session row), so a switch never deadlocks with an
           event write;
        3. the target's stored state (if any) is caught up with the log tail
           (``seq > state.event_count``), else the full log is replayed into
           ``init_state(catalog, session.seed)``; an unloadable stored state is replayed too;
        4. the target row is upserted (pending selection cleared) and ``sessions.strategy`` set.
        """
        name = target.value
        if name not in available():
            raise _validation(["body", "strategy"], f"strategy {name!r} is not available")

        async def tx(conn: AsyncConnection) -> s.StrategySwitched:
            ctx = await self._ctx(conn, session_id, token)
            previous = ctx.name
            if previous == name:
                row = await self._state_row(conn, ctx)
                counts = await self._counts(conn, ctx.session.id)
                return s.StrategySwitched(
                    session=self._session_out(ctx, row.version, row.schema_version, counts),
                    previous_strategy=s.StrategyName(previous),
                    replayed_events=0,
                )
            await conn.execute(_BUMP_STATE, {"sid": ctx.session.id, "strategy": previous})
            locked = (await conn.execute(_LOCK_SESSION, {"sid": ctx.session.id})).scalar_one()
            if str(locked) != previous:  # a concurrent switch won: start over
                raise _RaceError
            if ctx.migrating:
                await self._migrate(conn, ctx)
            strategy = self.strategy(name)
            target_ctx = _Ctx(
                session=_SessionRow(
                    id=ctx.session.id,
                    strategy=name,
                    embedding_model=ctx.session.embedding_model,
                    embedding_model_version=ctx.session.embedding_model_version,
                    seed=ctx.session.seed,
                    created_at=ctx.session.created_at,
                    updated_at=ctx.session.updated_at,
                ),
                catalog=ctx.catalog,
                strategy=strategy,
            )
            stored = (await conn.execute(_STATE, {"sid": ctx.session.id, "strategy": name})).first()
            with self.metrics.time_strategy(name, "replay"):
                state, replayed = await self._rebuild(conn, target_ctx, stored)
            last_id = (await conn.execute(_LAST_EVENT_ID, {"sid": ctx.session.id})).scalar()
            version = (
                await conn.execute(
                    _UPSERT_STATE,
                    {
                        "sid": ctx.session.id,
                        "strategy": name,
                        "schema_version": state.schema_version,
                        "state": _json(state.to_dict()),
                        "last": last_id,
                    },
                )
            ).scalar_one()
            updated_at = (
                await conn.execute(_SET_STRATEGY, {"sid": ctx.session.id, "strategy": name})
            ).scalar_one()
            bind(strategy=name)
            counts = await self._counts(conn, ctx.session.id)
            out_ctx = _Ctx(
                session=replace(target_ctx.session, updated_at=updated_at),
                catalog=ctx.catalog,
                strategy=strategy,
            )
            log.info(
                "strategy switched",
                extra={"previous": previous, "target": name, "replayed_events": replayed},
            )
            return s.StrategySwitched(
                session=self._session_out(out_ctx, int(version), state.schema_version, counts),
                previous_strategy=s.StrategyName(previous),
                replayed_events=replayed,
            )

        async with self.hold(session_id, token):
            return await self._run(tx)

    async def _rebuild(
        self, conn: AsyncConnection, ctx: _Ctx, stored: Any
    ) -> tuple[StrategyState, int]:
        """Catch ``stored`` up with the log tail, else replay the whole log (state, applied)."""
        if stored is not None:
            try:
                state = load_state(stored.state, ctx.catalog.view)
                rows = (
                    await conn.execute(
                        _LOG_TAIL, {"sid": ctx.session.id, "after": state.event_count}
                    )
                ).all()
                tail = [LoggedEvent(int(r.seq), event_from_dict(r.payload)) for r in rows]
                caught: StrategyState = await self.pool.run(catch_up, ctx.strategy, state, tail)
                return caught, len(tail)
            except (TastegraphMLError, UnknownStrategyError) as exc:
                log.warning("stored state unusable; replaying the log", extra={"error": str(exc)})
        rows = (await conn.execute(_LOG, {"sid": ctx.session.id})).all()
        events = [LoggedEvent(int(r.seq), event_from_dict(r.payload)) for r in rows]
        try:
            rebuilt: StrategyState = await self.pool.run(
                replay_log, ctx.strategy, ctx.catalog.view, ctx.session.seed, events
            )
        except TastegraphMLError as exc:
            raise ProblemError(
                503,
                "unavailable",
                "Service temporarily unavailable",
                "The session log cannot be replayed into this strategy.",
            ) from exc
        return rebuilt, len(events)
