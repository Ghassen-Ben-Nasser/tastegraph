"""Read-only session insights: item explanations, the Lab state and the Lab comparison.

None of these writes to the database or appends a log row, so none of them can influence the
session they describe.

* :meth:`Insights.explanation` (``GET .../items/{item_id}/explanation``): the item's nearest
  positively reacted-to neighbours (cosine in the session's embedding space), its facet and,
  when the item is on the memoised recommendation page, the strategy's own reasoning, score and
  score parts (``score_part:`` tags of ``Scored``, see :func:`tastegraph_api.service.score_parts`).
* :meth:`Insights.lab_state` (``GET .../lab``): ``Strategy.diagnostics``, state size, the latest
  served selection with its per-item reasoning, and strategy-call latencies from the log.
* :meth:`Insights.lab_compare` (``POST .../lab``): for each requested strategy, the session's
  whole log replayed into ``init_state(catalog, session.seed)`` and ``recommend(n, diversity)``
  on the result. Replayed states are cached per ``(session, strategy, catalog version)`` and
  caught up with the log tail; whole results are cached per ``event_count``. The cache is read
  once per request (a snapshot taken while choosing the log range to fetch), so a concurrent
  eviction cannot leave the worker with a log tail that does not fit its starting state, and
  the tail is bounded by the active state's ``event_count`` so every strategy is ranked on the
  same events. ``diversity`` is quantized to 0.01 (cache key and ``recommend``). The CPU work
  runs on a small dedicated thread pool (``TASTEGRAPH_LAB_WORKERS``); when all its slots are
  taken a comparison is shed with 503 + ``Retry-After`` instead of queueing, and strategy
  switches never wait behind it (they use the default executor).
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy import text

from tastegraph_api import schemas as s
from tastegraph_api.catalog_store import LoadedCatalog
from tastegraph_api.problems import ProblemError
from tastegraph_api.service import (
    DIVERSITY_STEP,
    RECS_PAGE_FLOOR,
    SessionService,
    quantize_diversity,
    replay_log,
)
from tastegraph_api.serving import POSITIVE_REACTIONS, reactions_of, recommend_page
from tastegraph_ml import (
    LoggedEvent,
    Scored,
    Strategy,
    StrategyState,
    TastegraphMLError,
    available,
    catch_up,
    event_from_dict,
)

__all__ = [
    "DIVERSITY_STEP",
    "STRATEGY_DESCRIPTIONS",
    "Insights",
    "StateCache",
    "quantize_diversity",
]

STRATEGY_DESCRIPTIONS: dict[str, str] = {
    "random": "Baseline 0: uniform random selection and ranking.",
    "popularity": "Baseline 1: cluster-size prior (a popularity proxy), then the centroid of "
    "what you liked.",
    "rocchio_mmr": "A: Rocchio taste vector (likes minus dislikes) with MMR diversity re-ranking.",
    "bayes_bt": "B: Bayesian Bradley-Terry / logistic model, Laplace posterior, max-EIG pairs, "
    "Thompson-sampled recommendations.",
    "multifacet": "C: multi-facet mixture: several tastes, each with its own posterior; slots "
    "allocated per facet plus wildcards.",
    "hybrid": "Hybrid: coverage onboarding, then B's active pairs, then C's facets for "
    "recommendations.",
}


MAX_NEIGHBOURS = 5

_LATENCY_ROWS = text(
    "SELECT kind, payload->>'call' AS call, strategy, latency_ms, ts FROM events "
    "WHERE session_id = :sid AND latency_ms IS NOT NULL ORDER BY seq DESC LIMIT 50"
)
_LATENCY_STATS = text(
    "SELECT CASE WHEN kind = 'served' THEN payload->>'call' ELSE 'update' END AS call, "
    "count(*) AS n, "
    "percentile_cont(0.5) WITHIN GROUP (ORDER BY latency_ms) AS p50, "
    "percentile_cont(0.95) WITHIN GROUP (ORDER BY latency_ms) AS p95 "
    "FROM events WHERE session_id = :sid AND strategy = :strategy AND latency_ms IS NOT NULL "
    "GROUP BY 1"
)
_LOG_TAIL = text(
    "SELECT seq, payload FROM events "
    "WHERE session_id = :sid AND seq > :after AND seq <= :count ORDER BY seq"
)


def _description(name: str) -> str:
    return STRATEGY_DESCRIPTIONS.get(name, name)


@dataclass(frozen=True, slots=True)
class _Computed:
    items: list[s.ScoredItem]
    ids: tuple[str, ...]
    replayed: int
    replay_ms: float
    recommend_ms: float
    summary: dict[str, Any]


@dataclass(frozen=True, slots=True)
class _CompareJob:
    sid: str
    version: str
    count: int
    n: int
    diversity: float
    active: str
    active_state: StrategyState
    catalog: LoadedCatalog
    seed: int
    after: int
    """``rows`` hold the log's ``(after, count]`` range."""
    rows: list[LoggedEvent]
    cached_states: dict[str, StrategyState] = field(default_factory=dict)
    """Snapshot of the state cache taken when ``after`` was chosen (each ``<= count``)."""
    cached_results: dict[str, _Computed] = field(default_factory=dict)
    """Snapshot of the result cache taken when ``after`` was chosen."""
    served_page: list[s.ScoredItem] | None = None
    """The active strategy's memoised (served) recommendation page, first ``n`` items."""


class StateCache:
    """A small thread-safe LRU of replayed strategy states and comparison results."""

    def __init__(self, size: int) -> None:
        self.size = size
        self._states: OrderedDict[tuple[str, ...], StrategyState] = OrderedDict()
        self._results: OrderedDict[tuple[Any, ...], _Computed] = OrderedDict()
        self._lock = threading.Lock()

    def _put[K, V](self, store: OrderedDict[K, V], key: K, value: V) -> None:
        with self._lock:
            store[key] = value
            store.move_to_end(key)
            while len(store) > self.size:
                store.popitem(last=False)

    def _get[K, V](self, store: OrderedDict[K, V], key: K) -> V | None:
        with self._lock:
            value = store.get(key)
            if value is not None:
                store.move_to_end(key)
            return value

    def state(self, key: tuple[str, ...]) -> StrategyState | None:
        """The cached replayed state for ``(session, strategy, catalog version)``."""
        return self._get(self._states, key)

    def put_state(self, key: tuple[str, ...], state: StrategyState) -> None:
        """Remember a replayed state (only if it is newer than the cached one)."""
        cached = self.state(key)
        if cached is None or cached.event_count <= state.event_count:
            self._put(self._states, key, state)

    def result(self, key: tuple[Any, ...]) -> _Computed | None:
        """A cached comparison result."""
        return self._get(self._results, key)

    def put_result(self, key: tuple[Any, ...], value: _Computed) -> None:
        """Remember a comparison result."""
        self._put(self._results, key, value)


class Insights:
    """Explanation, Lab state and Lab comparison over a :class:`SessionService`."""

    def __init__(self, service: SessionService, cache_size: int = 256, workers: int = 2) -> None:
        self.service = service
        self.cache = StateCache(cache_size)
        self.workers = workers
        self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="lab")
        self._slots = asyncio.Semaphore(workers * 2)

    def close(self) -> None:
        """Stop the Lab thread pool (queued comparisons are cancelled)."""
        self._pool.shutdown(wait=False, cancel_futures=True)

    # ---------------------------------------------------------------------------- helpers

    def scored_items(self, catalog: LoadedCatalog, recs: Sequence[Scored]) -> list[s.ScoredItem]:
        """API ``ScoredItem`` list from strategy output (rank = position)."""
        return [
            s.ScoredItem(
                rank=rank,
                item=catalog.summary(r.item_id),
                score=r.score,
                slot=r.slot.value,
                facet_id=r.facet_id,
                reasoning=r.reasoning,
                because_item_ids=list(r.because_item_ids[:3]),
            )
            for rank, r in enumerate(recs, start=1)
        ]

    # ------------------------------------------------------------------------ explanation

    async def explanation(
        self, session_id: uuid.UUID, token: str | None, item_id: str
    ) -> s.Explanation:
        """Why is ``item_id`` (not) a good fit for this session's taste?"""
        svc = self.service
        async with svc.hold(session_id, token):
            async with svc.engine.begin() as conn:
                ctx = await svc._ctx(conn, session_id, token)
                if item_id not in ctx.catalog.view:
                    raise ProblemError(404, "not-found", "Item not found")
                row = await svc._state_row(conn, ctx)
                state = await svc._decode(conn, ctx, row, repair=True)
            return await svc.pool.run(self._explain, ctx, row, state, item_id)

    def _explain(self, ctx: Any, row: Any, state: StrategyState, item_id: str) -> s.Explanation:
        """The CPU part of :meth:`explanation` (runs on the strategy pool)."""
        view = ctx.catalog.view
        memo_items = (row.pending.get("recommendations") or {}).get("items") or []
        memo = next((m for m in memo_items if m["item_id"] == item_id), None)
        reactions = reactions_of(state) or {}
        if not reactions:
            prof = ctx.strategy.profile(state)
            reactions = {i: ("liked", 0) for i in prof.liked_item_ids}
        positives = [
            (i, r, seq)
            for i, (r, seq) in reactions.items()
            if r in POSITIVE_REACTIONS and i != item_id and i in view
        ]
        target = view.embeddings[view.index_of(item_id)]
        because: list[s.NeighbourEvidence] = []
        if positives:
            vecs = view.embeddings[view.indices_of([p[0] for p in positives])]
            sims = vecs @ target
            preferred = set(memo["because_item_ids"]) if memo else set()
            order = sorted(
                range(len(positives)),
                key=lambda j: (positives[j][0] not in preferred, -float(sims[j]), positives[j][0]),
            )
            for j in order[:MAX_NEIGHBOURS]:
                pid, reaction, seq = positives[j]
                because.append(
                    s.NeighbourEvidence(
                        item=ctx.catalog.summary(pid),
                        similarity=round(max(-1.0, min(1.0, float(sims[j]))), 6),
                        reaction=reaction,
                        event_seq=seq if seq >= 1 else None,
                    )
                )
        prof = ctx.strategy.profile(state)
        facet: s.ExplanationFacet | None = None
        facet_id = memo.get("facet_id") if memo else None
        facets = {f.facet_id: f for f in prof.facets}
        if facet_id in facets:
            facet = s.ExplanationFacet(id=facet_id, label=facets[facet_id].label)
        elif prof.facets:
            best = max(
                (f for f in prof.facets if f.representative_item_ids),
                key=lambda f: float(
                    view.embeddings[view.indices_of(list(f.representative_item_ids))].mean(axis=0)
                    @ target
                ),
                default=None,
            )
            if best is not None:
                facet = s.ExplanationFacet(id=best.facet_id, label=best.label)
        if memo:
            reasoning = str(memo["reasoning"])
        elif because:
            shown = min(2, len(because))
            reasoning = (
                "Because you liked this piece."
                if shown == 1
                else f"Because you liked these {shown} pieces."
            )
        else:
            reasoning = "Nothing liked yet: this piece is not explained by your reactions so far."
        return s.Explanation(
            item=ctx.catalog.summary(item_id),
            strategy=s.StrategyName(ctx.name),
            state_version=row.version,
            score=memo.get("score") if memo else None,
            facet=facet,
            reasoning=reasoning,
            because=because,
            embedding=ctx.catalog.space,
            score_parts=memo.get("reasons") if memo else None,
        )

    # --------------------------------------------------------------------------- lab state

    async def lab_state(self, session_id: uuid.UUID, token: str | None) -> s.LabState:
        """Diagnostics, state size, last selection and latencies of the active strategy."""
        svc = self.service
        async with svc.hold(session_id, token):
            async with svc.engine.begin() as conn:
                ctx = await svc._ctx(conn, session_id, token)
                row = await svc._state_row(conn, ctx)
                state = await svc._decode(conn, ctx, row, repair=True)
                counts = await svc._counts(conn, ctx.session.id)
                samples = (await conn.execute(_LATENCY_ROWS, {"sid": ctx.session.id})).all()
                stats = (
                    await conn.execute(
                        _LATENCY_STATS, {"sid": ctx.session.id, "strategy": ctx.name}
                    )
                ).all()

            def diagnostics() -> dict[str, Any]:
                with svc.metrics.time_strategy(ctx.name, "diagnostics"):
                    return dict(ctx.strategy.diagnostics(state))

            summary = await svc.pool.run(diagnostics)
        last = row.pending.get("selection") or row.pending.get("last_selection")
        last_selection = (
            svc._selection_out(ctx, last, row.version, svc._progress(counts)) if last else None
        )
        recent = [
            s.LatencySample(
                call=(r.call if r.kind == "served" else "update"),
                strategy=s.StrategyName(r.strategy),
                ms=float(r.latency_ms),
                ts=r.ts,
            )
            for r in samples
            if r.strategy in s.StrategyName.__members__.values()
        ]
        by_call = {
            str(r.call): s.LatencyStat(
                count=int(r.n),
                p50_ms=round(float(r.p50), 3) if r.p50 is not None else None,
                p95_ms=round(float(r.p95), 3) if r.p95 is not None else None,
            )
            for r in stats
        }
        return s.LabState(
            session_id=str(ctx.session.id),
            strategy=s.StrategyName(ctx.name),
            available_strategies=[
                s.StrategyInfo(name=s.StrategyName(n), description=_description(n))
                for n in available()
                if n in s.StrategyName.__members__.values()
            ],
            embedding=ctx.catalog.space,
            state_version=row.version,
            schema_version=row.schema_version,
            state_size_bytes=len(json.dumps(row.state, separators=(",", ":")).encode()),
            state_summary=summary,
            last_selection=last_selection,
            recent_latencies=recent,
            latency_by_call=by_call,
        )

    # ---------------------------------------------------------------------- lab comparison

    def _names(self, req: s.LabCompareRequest) -> list[str]:
        registered = available()
        canonical = set(s.StrategyName.__members__.values())
        names = (
            [n.value for n in req.strategies]
            if req.strategies
            else [n for n in registered if n in canonical]
        )
        missing = [n for n in names if n not in registered]
        if missing:
            raise ProblemError(
                422,
                "validation",
                "Request validation failed",
                f"strategies not available: {', '.join(missing)}",
                errors=[
                    {"loc": ["body", "strategies"], "msg": "not available", "type": "value_error"}
                ],
            )
        return names

    def _compute(self, job: _CompareJob, name: str) -> tuple[_Computed, bool]:
        """Replay / catch up ``name``'s state to ``job.count`` and rank (runs in a thread).

        Uses only the cache snapshot in ``job`` (never the live cache): see the module docstring.
        """
        key = (job.sid, name, job.version, job.count, job.n, job.diversity)
        hit = job.cached_results.get(name)
        if hit is not None:
            return hit, True
        strategy: Strategy[Any] = self.service.strategy(name)
        if name == job.active and job.served_page is not None:
            served = _Computed(
                items=job.served_page,
                ids=tuple(i.item.id for i in job.served_page),
                replayed=0,
                replay_ms=0.0,
                recommend_ms=0.0,
                summary=dict(strategy.diagnostics(job.active_state)),
            )
            return served, False
        start = time.perf_counter()
        replayed = 0
        if name == job.active:
            state = job.active_state
        else:
            cached = job.cached_states.get(name)
            if cached is not None:
                tail = [e for e in job.rows if cached.event_count < e.seq <= job.count]
                state = catch_up(strategy, cached, tail)
            else:
                if job.after != 0:  # lab_compare fetches from seq 1 for any name without a state
                    raise RuntimeError(f"lab replay of {name} needs the whole log")
                tail = [e for e in job.rows if e.seq <= job.count]
                state = replay_log(strategy, job.catalog.view, job.seed, tail)
            if state.event_count != job.count:
                raise TastegraphMLError(
                    f"{name}: replayed to event {state.event_count}, expected {job.count}"
                )
            replayed = len(tail)
            self.cache.put_state((job.sid, name, job.version), state)
        replay_ms = (time.perf_counter() - start) * 1000
        start = time.perf_counter()
        # The same page rule as ``GET .../recommendations`` (QA3): draw max(n, 24) through the
        # same page builder (inactive mask, family cap), show the first n, so the Lab's entry
        # for a strategy is what that strategy would serve.
        page = recommend_page(
            strategy, state, max(job.n, RECS_PAGE_FLOOR), job.diversity, job.catalog
        )
        recs = page[: job.n]
        recommend_ms = (time.perf_counter() - start) * 1000
        self.service.metrics.strategy_duration.labels(strategy=name, call="lab_recommend").observe(
            recommend_ms / 1000
        )
        out = _Computed(
            items=self.scored_items(job.catalog, recs),
            ids=tuple(r.item_id for r in recs),
            replayed=replayed,
            replay_ms=round(replay_ms, 3),
            recommend_ms=round(recommend_ms, 3),
            summary=dict(strategy.diagnostics(state)),
        )
        self.cache.put_result(key, out)
        return out, False

    async def _run_job(
        self, job: _CompareJob, names: list[str]
    ) -> list[tuple[str, _Computed, bool]]:
        """Compute ``names`` on the Lab pool; shed with 503 when every slot is taken."""
        if all(n in job.cached_results for n in names):  # nothing to compute: no slot needed
            return [(n, *self._compute(job, n)) for n in names]
        if self._slots.locked():
            raise ProblemError(
                503,
                "unavailable",
                "Service temporarily unavailable",
                "Too many Lab comparisons are running; retry shortly.",
                headers={"Retry-After": "1"},
            )
        loop = asyncio.get_running_loop()
        async with self._slots:
            return await loop.run_in_executor(
                self._pool, lambda: [(n, *self._compute(job, n)) for n in names]
            )

    async def lab_compare(
        self, session_id: uuid.UUID, token: str | None, req: s.LabCompareRequest
    ) -> s.LabComparison:
        """What would each strategy recommend now? (read-only; see the module docstring)."""
        svc = self.service
        requested = self._names(req)
        diversity = quantize_diversity(req.diversity)
        async with svc.hold(session_id, token), svc.engine.begin() as conn:
            ctx = await svc._ctx(conn, session_id, token)
            row = await svc._state_row(conn, ctx)
            active_state = await svc._decode(conn, ctx, row, repair=True)
            count = active_state.event_count
            sid = str(ctx.session.id)
            version = ctx.catalog.model_version
            names = [ctx.name, *(n for n in requested if n != ctx.name)]
            # Review COR-03: the active entry is the page the user was served, when it is
            # memoised for this diversity and at least n items (else the page GET
            # .../recommendations would serve now: recommend on the stored state).
            memo = row.pending.get("recommendations")
            served_page = (
                svc._recs_out(ctx, memo, row.version, req.n).items
                if memo
                and memo["strategy"] == ctx.name
                and memo["n"] >= req.n
                and memo["diversity"] == diversity
                and all(ctx.catalog.servable(i["item_id"]) for i in memo["items"])
                else None
            )
            # Read the cache exactly once: _compute works on this snapshot only (P2-COR-01).
            cached_results: dict[str, _Computed] = {}
            cached_states: dict[str, StrategyState] = {}
            after = count
            for i, n in enumerate(names):
                if i == 0 and served_page is not None:
                    continue
                hit = self.cache.result((sid, n, version, count, req.n, diversity))
                if hit is not None:
                    cached_results[n] = hit
                    continue
                if i == 0:  # the active strategy ranks its stored state
                    continue
                cached = self.cache.state((sid, n, version))
                if cached is not None and cached.event_count <= count:
                    cached_states[n] = cached
                    after = min(after, cached.event_count)
                else:
                    after = 0
            rows = (
                (
                    await conn.execute(
                        _LOG_TAIL, {"sid": ctx.session.id, "after": after, "count": count}
                    )
                ).all()
                if after < count
                else []
            )
        job = _CompareJob(
            sid=sid,
            version=version,
            count=count,
            n=req.n,
            diversity=diversity,
            active=ctx.name,
            active_state=active_state,
            catalog=ctx.catalog,
            seed=ctx.session.seed,
            after=after,
            rows=[LoggedEvent(int(r.seq), event_from_dict(r.payload)) for r in rows],
            cached_states=cached_states,
            cached_results=cached_results,
            served_page=served_page,
        )
        try:
            computed = await self._run_job(job, names)
        except TastegraphMLError as exc:
            raise ProblemError(
                503,
                "unavailable",
                "Service temporarily unavailable",
                "The session log cannot be replayed into a requested strategy.",
            ) from exc
        active_ids = set(computed[0][1].ids)
        results = [
            s.StrategyComparison(
                strategy=s.StrategyName(n),
                active=n == ctx.name,
                items=c.items,
                overlap_with_active=(
                    round(len(active_ids & set(c.ids)) / len(c.ids), 6) if c.ids else 0.0
                ),
                replayed_events=0 if hit else c.replayed,
                replay_ms=0.0 if hit else c.replay_ms,
                recommend_ms=0.0 if hit else c.recommend_ms,
                cached=hit,
                state_summary=c.summary,
            )
            for n, c, hit in computed
            if n in requested
        ]
        return s.LabComparison(
            session_id=sid,
            active_strategy=s.StrategyName(ctx.name),
            event_count=count,
            n=req.n,
            diversity=diversity,
            results=results,
        )
