"""Protocol-contract property tests run against every registered strategy.

Covers: replay bit-for-bit (served events included), never re-showing seen / removed items,
``select_next`` / ``recommend`` changing only the RNG, serialization round-trip, seed
determinism, bounded finite scores, error behaviour and facet-edit no-ops.
"""

from __future__ import annotations

import json
import math
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from tastegraph_ml import registry
from tastegraph_ml.errors import InvalidUndoError, UnknownItemError
from tastegraph_ml.protocol import Strategy
from tastegraph_ml.replay import LoggedEvent, replay, serve_recommendations, serve_selection
from tastegraph_ml.serialization import JSONValue, event_from_dict, event_to_dict
from tastegraph_ml.testing import synthetic_catalog
from tastegraph_ml.types import (
    BoostFacetEvent,
    FeedEvent,
    FeedVerdict,
    GridEvent,
    InteractionEvent,
    InteractionMode,
    MuteFacetEvent,
    PairEvent,
    PairOutcome,
    RemoveItemEvent,
    SelectionSlot,
    SetExplorationEvent,
    SwipeEvent,
    SwipeVerdict,
    UndoEvent,
    UnmuteFacetEvent,
)

CATALOG = synthetic_catalog(n=36, dim=12, reduced_dim=4)
IDS = CATALOG.item_ids
item = st.sampled_from(IDS)
NAMES = ("random", "popularity", "rocchio_mmr", "bayes_bt", "multifacet", "hybrid")
STRATEGIES: dict[str, Strategy[Any]] = {name: registry.create(name) for name in NAMES}


@st.composite
def client_events(draw: st.DrawFn) -> InteractionEvent:  # noqa: PLR0911 (one per kind)
    """Evidence or edit events a client can send (``f0`` is rocchio's facet; ``f9`` unknown)."""
    choice = draw(st.integers(0, 8))
    if choice in (0, 8):
        return SwipeEvent(draw(item), draw(st.sampled_from(SwipeVerdict)))
    if choice == 1:
        left, right = draw(st.lists(item, min_size=2, max_size=2, unique=True))
        return PairEvent(left, right, draw(st.sampled_from(PairOutcome)))
    if choice == 2:
        shown = draw(st.lists(item, min_size=1, max_size=9, unique=True))
        return GridEvent(tuple(shown), tuple(draw(st.lists(st.sampled_from(shown), unique=True))))
    if choice == 3:
        return FeedEvent(draw(item), draw(st.sampled_from(FeedVerdict)))
    if choice == 4:
        return RemoveItemEvent(draw(item))
    if choice == 5:
        return SetExplorationEvent(draw(st.floats(0.0, 1.0)))
    facet = draw(st.sampled_from(["f0", "f9"]))
    if choice == 6:
        return MuteFacetEvent(facet) if draw(st.booleans()) else UnmuteFacetEvent(facet)
    return BoostFacetEvent(facet, draw(st.floats(0.25, 4.0)))


steps = st.one_of(
    st.tuples(st.just("select"), st.sampled_from(InteractionMode), st.integers(0, 4)),
    st.tuples(st.just("recommend"), st.integers(0, 6), st.floats(0.0, 1.0)),
    st.tuples(st.just("event"), client_events()),
    st.tuples(st.just("undo"), st.integers(0, 50)),
)


def simulate(
    name: str, seed: int, script: list[tuple[object, ...]]
) -> tuple[Any, list[LoggedEvent]]:
    """Drive a live session the way the API does; return (live state, persisted log)."""
    strategy = STRATEGIES[name]
    state = strategy.init_state(CATALOG, seed)
    log: list[LoggedEvent] = []

    def append(event: InteractionEvent) -> None:
        stored = event_from_dict(json.loads(json.dumps(event_to_dict(event))))
        log.append(LoggedEvent(state.event_count, stored))

    for step in script:
        match step:
            case ("select", mode, k):
                served = serve_selection(strategy, state, mode, k)  # type: ignore[arg-type]
                state = served.state
                append(served.event)
            case ("recommend", n, diversity):
                served_r = serve_recommendations(strategy, state, n, diversity)  # type: ignore[arg-type]
                state = served_r.state
                append(served_r.event)
            case ("event", event):
                state = strategy.update(state, event)  # type: ignore[arg-type]
                append(event)  # type: ignore[arg-type]
            case ("undo", pick):
                history = state.ledger.history
                if not history:
                    continue
                target = history[int(pick) % len(history)][0]  # type: ignore[call-overload]
                undo = UndoEvent(target)
                state = strategy.update(state, undo)
                append(undo)
    return state, log


def _dump(state: Any) -> str:
    return json.dumps(state.to_dict(), sort_keys=True)


def _without_rng(data: dict[str, JSONValue]) -> dict[str, JSONValue]:
    return {k: v for k, v in data.items() if k != "rng"}


@pytest.mark.parametrize("name", NAMES)
def test_registered(name: str) -> None:
    assert name in registry.available()
    assert STRATEGIES[name].name == name


@pytest.mark.parametrize("name", NAMES)
@settings(max_examples=150, deadline=None)
@given(seed=st.integers(0, 2**63), script=st.lists(steps, max_size=30))
def test_replay_is_bit_for_bit(name: str, seed: int, script: list[tuple[object, ...]]) -> None:
    """Replaying the full log (served included) reproduces the live state and its behaviour."""
    strategy = STRATEGIES[name]
    live, log = simulate(name, seed, script)
    replayed = replay(strategy, CATALOG, seed, log)
    assert _dump(replayed) == _dump(live)
    assert replayed.rng == live.rng
    for mode in InteractionMode:
        assert strategy.select_next(replayed, mode, 3)[0] == strategy.select_next(live, mode, 3)[0]
    assert strategy.recommend(replayed, 5, 0.4)[0] == strategy.recommend(live, 5, 0.4)[0]
    restored = registry.load_state(json.loads(json.dumps(live.to_dict())), CATALOG)
    assert restored == live
    assert strategy.profile(restored) == strategy.profile(live)
    assert strategy.diagnostics(restored) == strategy.diagnostics(live)


@pytest.mark.parametrize("name", NAMES)
@settings(max_examples=60, deadline=None)
@given(
    seed=st.integers(0, 2**32),
    script=st.lists(steps, max_size=20),
    mode=st.sampled_from(InteractionMode),
    k=st.integers(0, 12),
)
def test_selection_contract(
    name: str, seed: int, script: list[tuple[object, ...]], mode: InteractionMode, k: int
) -> None:
    """Never re-show seen / removed items; unique ids; size bounds; only the RNG changes."""
    strategy = STRATEGIES[name]
    state, _ = simulate(name, seed, script)
    before = state.to_dict()
    selection, after = strategy.select_next(state, mode, k)
    assert state.to_dict() == before  # input not mutated
    assert _without_rng(after.to_dict()) == _without_rng(before)
    ids = selection.item_ids
    assert len(set(ids)) == len(ids)
    assert not set(ids) & state.ledger.excluded
    pool = CATALOG.size - len(state.ledger.excluded)
    want = 2 * k if mode is InteractionMode.PAIR else k
    expected = min(want, pool - (pool % 2 if mode is InteractionMode.PAIR else 0))
    assert len(ids) == expected
    assert selection.mode is mode
    assert selection.strategy == name
    for it in selection.items:
        assert it.reasoning.strip()
        assert it.score is None or math.isfinite(it.score)
        if name == "rocchio_mmr":
            assert it.score is not None
            assert -1.0 <= it.score <= 1.0
            assert it.facet_id == "f0"


@pytest.mark.parametrize("name", NAMES)
@settings(max_examples=60, deadline=None)
@given(
    seed=st.integers(0, 2**32),
    script=st.lists(steps, max_size=20),
    n=st.integers(0, 40),
    diversity=st.floats(0.0, 1.0),
)
def test_recommend_contract(
    name: str, seed: int, script: list[tuple[object, ...]], n: int, diversity: float
) -> None:
    """At most n unique, never removed; finite bounded scores; only the RNG may change."""
    strategy = STRATEGIES[name]
    state, _ = simulate(name, seed, script)
    before = state.to_dict()
    recs, after = strategy.recommend(state, n, diversity)
    assert state.to_dict() == before
    assert _without_rng(after.to_dict()) == _without_rng(before)
    ids = [r.item_id for r in recs]
    assert len(ids) <= n
    assert len(set(ids)) == len(ids)
    assert not set(ids) & set(state.ledger.removed)
    for r in recs:
        assert math.isfinite(r.score)
        assert r.reasoning.strip()
        assert r.slot in (SelectionSlot.EXPLOIT, SelectionSlot.EXPLORE)
        assert set(r.because_item_ids) <= set(state.ledger.liked) | {
            c[0] for c in state.ledger.comparisons
        } | {c[1] for c in state.ledger.comparisons}
        if name != "random":
            assert -1.0 <= r.score <= 1.0


@pytest.mark.parametrize("name", NAMES)
@settings(max_examples=30, deadline=None)
@given(seed=st.integers(0, 2**32), script=st.lists(st.tuples(st.just("event"), client_events())))
def test_seed_determinism(name: str, seed: int, script: list[tuple[object, ...]]) -> None:
    """Equal seeds and events give equal states and selections; init is a pure function."""
    strategy = STRATEGIES[name]
    a, _ = simulate(name, seed, script)
    b, _ = simulate(name, seed, script)
    assert a == b
    for mode in InteractionMode:
        assert strategy.select_next(a, mode, 4) == strategy.select_next(b, mode, 4)
    assert strategy.init_state(CATALOG, seed) == strategy.init_state(CATALOG, seed)
    assert strategy.init_state(CATALOG, seed).event_count == 0


@pytest.mark.parametrize("name", NAMES)
def test_profile_and_diagnostics_are_json_and_pure(name: str) -> None:
    strategy = STRATEGIES[name]
    state = strategy.init_state(CATALOG, 3)
    for ev in (
        SwipeEvent(IDS[5], SwipeVerdict.LIKE),
        SwipeEvent(IDS[6], SwipeVerdict.DISLIKE),
        PairEvent(IDS[7], IDS[8], PairOutcome.LEFT),
    ):
        state = strategy.update(state, ev)
    diag = strategy.diagnostics(state)
    assert json.loads(json.dumps(diag)) == diag
    assert strategy.diagnostics(state) == diag
    prof = strategy.profile(state)
    assert prof == strategy.profile(state)
    assert prof.strategy == name
    assert prof.liked_item_ids == (IDS[5],)
    assert prof.disliked_item_ids == (IDS[6],)


@pytest.mark.parametrize("name", NAMES)
def test_errors(name: str) -> None:
    strategy = STRATEGIES[name]
    state = strategy.init_state(CATALOG, 0)
    with pytest.raises(UnknownItemError):
        strategy.update(state, SwipeEvent("nope", SwipeVerdict.LIKE))
    with pytest.raises(InvalidUndoError):
        strategy.update(state, UndoEvent(1))
    with pytest.raises(ValueError, match="k must be"):
        strategy.select_next(state, InteractionMode.SWIPE, -1)
    with pytest.raises(ValueError, match="n must be"):
        strategy.recommend(state, -1, 0.0)
    for bad in (-0.1, 1.5, float("nan"), True):
        with pytest.raises(ValueError, match="diversity"):
            strategy.recommend(state, 3, bad)


@pytest.mark.parametrize("name", NAMES)
def test_unknown_facet_edits_are_noops(name: str) -> None:
    strategy = STRATEGIES[name]
    state = strategy.update(strategy.init_state(CATALOG, 1), SwipeEvent(IDS[2], SwipeVerdict.LIKE))
    edited = state
    for ev in (MuteFacetEvent("f9"), BoostFacetEvent("f9", 3.0), UnmuteFacetEvent("f9")):
        edited = strategy.update(edited, ev)
    assert edited.event_count == state.event_count + 3
    assert strategy.profile(edited) == strategy.profile(state)
    assert strategy.recommend(edited, 8, 0.2)[0] == strategy.recommend(state, 8, 0.2)[0]


@pytest.mark.parametrize("name", NAMES)
def test_exhausted_pool(name: str) -> None:
    """When every item is seen, selections and (seen-excluding) recommendations are empty."""
    strategy = STRATEGIES[name]
    tiny = synthetic_catalog(n=5, dim=6, reduced_dim=2)
    state = strategy.init_state(tiny, 0)
    state = strategy.update(state, GridEvent(tiny.item_ids, tiny.item_ids[:2]))
    for mode in InteractionMode:
        assert strategy.select_next(state, mode, 3)[0].items == ()
    fresh = strategy.init_state(tiny, 0)
    sel, _ = strategy.select_next(fresh, InteractionMode.PAIR, 4)
    assert len(sel.items) == 4  # 5 items -> 2 pairs
