"""End-to-end protocol tests via the reference ``RandomStrategy``."""

from __future__ import annotations

import json
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from tastegraph_ml import registry
from tastegraph_ml.catalog import CatalogView
from tastegraph_ml.errors import (
    CatalogMismatchError,
    SerializationError,
    StateSchemaError,
    UnknownItemError,
    UnknownStrategyError,
)
from tastegraph_ml.ledger import InteractionLedger
from tastegraph_ml.protocol import Strategy
from tastegraph_ml.serialization import RngState, event_from_dict, event_to_dict
from tastegraph_ml.strategies.random_baseline import RandomState, RandomStrategy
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
    SetExplorationEvent,
    SwipeEvent,
    SwipeVerdict,
    UnmuteFacetEvent,
)

CATALOG = synthetic_catalog(n=30)
IDS = CATALOG.item_ids
item = st.sampled_from(IDS)


@st.composite
def catalog_events(draw: st.DrawFn) -> InteractionEvent:
    """Any non-facet event over CATALOG ids."""
    choice = draw(st.integers(0, 5))
    if choice == 0:
        return SwipeEvent(draw(item), draw(st.sampled_from(SwipeVerdict)))
    if choice == 1:
        left, right = draw(st.lists(item, min_size=2, max_size=2, unique=True))
        return PairEvent(left, right, draw(st.sampled_from(PairOutcome)))
    if choice == 2:
        shown = draw(st.lists(item, min_size=1, max_size=9, unique=True))
        picked = draw(st.lists(st.sampled_from(shown), unique=True))
        return GridEvent(tuple(shown), tuple(picked))
    if choice == 3:
        return FeedEvent(draw(item), draw(st.sampled_from(FeedVerdict)))
    if choice == 4:
        return RemoveItemEvent(draw(item))
    return SetExplorationEvent(draw(st.floats(0.0, 1.0)))


modes = st.sampled_from(InteractionMode)
strategy = RandomStrategy()


def run(seed: int, evs: list[InteractionEvent]) -> RandomState:
    state = strategy.init_state(CATALOG, seed)
    for ev in evs:
        state = strategy.update(state, ev)
    return state


def test_satisfies_protocol_and_registry() -> None:
    assert isinstance(strategy, Strategy)
    assert strategy.name == "random"
    assert "random" in registry.available()
    created = registry.create("random")
    assert isinstance(created, RandomStrategy)


# ------------------------------------------------------------------------- determinism


@settings(max_examples=60, deadline=None)
@given(
    seed=st.integers(0, 2**32),
    evs=st.lists(catalog_events(), max_size=12),
    mode=modes,
    k=st.integers(0, 6),
)
def test_same_seed_same_selections_and_no_mutation(
    seed: int, evs: list[InteractionEvent], mode: InteractionMode, k: int
) -> None:
    a = run(seed, evs)
    b = run(seed, evs)
    assert a == b
    before = json.dumps(a.to_dict(), sort_keys=True)
    sel1, a1 = strategy.select_next(a, mode, k)
    sel2, _ = strategy.select_next(a, mode, k)
    assert json.dumps(a.to_dict(), sort_keys=True) == before  # input state untouched
    assert sel1 == sel2  # same input state -> same output
    assert strategy.select_next(b, mode, k)[0] == sel1  # same seed + events -> same output
    if sel1.items:
        assert a1.rng != a.rng  # the RNG advanced in the returned state
    recs1, _ = strategy.recommend(a, k, 0.5)
    recs2, _ = strategy.recommend(a, k, 0.5)
    assert recs1 == recs2
    assert json.dumps(a.to_dict(), sort_keys=True) == before


@settings(max_examples=60, deadline=None)
@given(seed=st.integers(0, 2**32), evs=st.lists(catalog_events(), max_size=15), mode=modes)
def test_selection_excludes_seen_and_removed(
    seed: int, evs: list[InteractionEvent], mode: InteractionMode
) -> None:
    state = run(seed, evs)
    sel, _ = strategy.select_next(state, mode, 5)
    excluded = state.ledger.excluded
    assert not set(sel.item_ids) & excluded
    assert len(set(sel.item_ids)) == len(sel.item_ids)
    assert all(i.reasoning.startswith("random baseline") for i in sel.items)
    unseen = len(IDS) - len(excluded)
    want = 10 if mode is InteractionMode.PAIR else 5
    expected = min(want, unseen - (unseen % 2 if mode is InteractionMode.PAIR else 0))
    assert len(sel.items) == expected
    recs, _ = strategy.recommend(state, 50, 0.0)
    assert not {r.item_id for r in recs} & excluded
    assert len(recs) == unseen


def test_consecutive_selections_differ_and_rng_is_carried() -> None:
    state = strategy.init_state(CATALOG, 1)
    sel_a, state2 = strategy.select_next(state, InteractionMode.SWIPE, 5)
    sel_b, _ = strategy.select_next(state2, InteractionMode.SWIPE, 5)
    assert sel_a.item_ids != sel_b.item_ids
    different_seed = strategy.select_next(strategy.init_state(CATALOG, 2), "swipe", 5)[0]  # type: ignore[arg-type]
    assert different_seed.item_ids != sel_a.item_ids


def test_pool_exhaustion_returns_empty_selection() -> None:
    small = synthetic_catalog(n=3)
    state = strategy.init_state(small, 0)
    state = strategy.update(state, GridEvent(small.item_ids, ()))
    sel, _ = strategy.select_next(state, InteractionMode.GRID, 9)
    assert sel.items == ()
    pair_state = strategy.init_state(small, 0)
    sel, _ = strategy.select_next(pair_state, InteractionMode.PAIR, 5)
    assert len(sel.items) == 2  # 3 unseen items -> one full pair
    assert len(sel.pairs()) == 1


# ------------------------------------------------------------------------- persistence


@settings(max_examples=80, deadline=None)
@given(seed=st.integers(0, 2**63), evs=st.lists(catalog_events(), max_size=20))
def test_state_round_trip(seed: int, evs: list[InteractionEvent]) -> None:
    state = run(seed, evs)
    _, state = strategy.select_next(state, InteractionMode.SWIPE, 3)
    data = json.loads(json.dumps(state.to_dict()))
    assert data["schema_version"] == 1
    assert data["strategy"] == "random"
    restored = registry.load_state(data, CATALOG)
    assert isinstance(restored, RandomState)
    assert restored == state
    assert restored.schema_version == 1
    # behaviour (not just data) survives the round trip
    assert (
        strategy.select_next(restored, InteractionMode.PAIR, 2)[0]
        == strategy.select_next(state, InteractionMode.PAIR, 2)[0]
    )


@settings(max_examples=60, deadline=None)
@given(evs=st.lists(catalog_events(), max_size=20))
def test_event_log_replay_reproduces_state(evs: list[InteractionEvent]) -> None:
    """Persisting events and replaying them gives the same state (event-sourcing property)."""
    log = [json.dumps(event_to_dict(e)) for e in evs]
    replayed = run(5, [event_from_dict(json.loads(line)) for line in log])
    assert replayed == run(5, evs)


def test_load_state_rejects_bad_envelopes(catalog: CatalogView) -> None:
    state = strategy.init_state(CATALOG, 0)
    good = state.to_dict()
    with pytest.raises(CatalogMismatchError):
        registry.load_state(good, catalog)  # different catalog (40 items)
    with pytest.raises(StateSchemaError):
        registry.load_state(good | {"schema_version": 99}, CATALOG)
    with pytest.raises(StateSchemaError):
        registry.load_state({"payload": {}}, CATALOG)
    with pytest.raises(UnknownStrategyError):
        registry.load_state(good | {"strategy": "nope"}, CATALOG)
    with pytest.raises(StateSchemaError):
        RandomState.from_dict(good | {"strategy": "hybrid"}, CATALOG)
    with pytest.raises(SerializationError):
        RandomState.from_dict(good | {"payload": []}, CATALOG)
    with pytest.raises(SerializationError):
        RandomState.from_dict(good | {"payload": {"ledger": {}}}, CATALOG)
    with pytest.raises(SerializationError, match="seed"):
        RandomState.from_dict(good | {"seed": "-1"}, CATALOG)
    with pytest.raises(SerializationError, match="seed"):
        RandomState.from_dict(good | {"seed": "abc"}, CATALOG)


@pytest.mark.parametrize(
    "mutation",
    [
        {"liked": "a"},
        {"liked": [1]},
        {"comparisons": "x"},
        {"comparisons": [["a", "b"]]},
        {"comparisons": [["a", "b", "sideways"]]},
        {"interaction_count": -1},
        {"interaction_count": True},
        {"exploration": "high"},
        {"exploration": 3.0},
        {"event_count": -1},
        {"event_count": True},
        {"history": "x"},
        {"history": [[1]]},
        {"history": [[1, {"kind": "set_exploration", "value": 0.2}]]},  # seq > event_count
        {
            "event_count": 2,
            "history": [
                [2, {"kind": "set_exploration", "value": 0.2}],
                [1, {"kind": "set_exploration", "value": 0.3}],
            ],
        },
        {"event_count": 1, "history": [[True, {"kind": "set_exploration", "value": 0.2}]]},
        {"event_count": 1, "history": [[1, {"kind": "undo", "target_seq": 1}]]},
        {"event_count": 1, "history": [[1, {"kind": "teleport"}]]},
        {"undone": "x"},
        {"undone": [1]},  # seq > event_count
    ],
)
def test_ledger_from_dict_rejects_malformed(mutation: dict[str, Any]) -> None:
    data = InteractionLedger().to_dict() | mutation
    state = strategy.init_state(CATALOG, 0).to_dict() | {"payload": {"ledger": data}}
    with pytest.raises(SerializationError):
        RandomState.from_dict(state, CATALOG)


def test_state_equality_semantics() -> None:
    state = strategy.init_state(CATALOG, 0)
    assert state != "not a state"
    assert state.__eq__(object()) is NotImplemented
    with pytest.raises(TypeError):
        hash(state)


# ------------------------------------------------------------------------- update semantics


def test_update_semantics_through_profile() -> None:
    a, b, c, d, e = IDS[:5]
    state = strategy.init_state(CATALOG, 0)
    script: list[InteractionEvent] = [
        SwipeEvent(a, SwipeVerdict.LIKE),
        SwipeEvent(b, SwipeVerdict.DISLIKE),
        SwipeEvent(c, SwipeVerdict.SKIP),
        PairEvent(a, d, PairOutcome.LEFT),
        PairEvent(d, e, PairOutcome.BOTH),
        SwipeEvent(b, SwipeVerdict.LIKE),  # latest verdict wins
        FeedEvent(e, FeedVerdict.SAVE),
        FeedEvent(c, FeedVerdict.DISLIKE),
        SetExplorationEvent(0.9),
    ]
    for ev in script:
        state = strategy.update(state, ev)
    led = state.ledger
    assert led.liked == (a, d, b, e)  # ordered by most recent positive evidence
    assert led.disliked == (c,)
    assert led.skipped == ()
    assert led.saved == (e,)
    assert led.interaction_count == 8
    assert len(led.comparisons) == 2
    state = strategy.update(state, RemoveItemEvent(d))
    state = strategy.update(state, SwipeEvent(d, SwipeVerdict.LIKE))  # ignored: removed
    state = strategy.update(state, PairEvent(d, a, PairOutcome.RIGHT))  # ignored: removed
    prof = strategy.profile(state)
    assert prof.strategy == "random"
    assert prof.facets == ()
    assert prof.liked_item_ids == (a, b, e)
    assert prof.removed_item_ids == (d,)
    assert prof.exploration == 0.9
    assert prof.interaction_count == 10
    assert state.ledger.comparisons == ()
    state = strategy.update(state, PairEvent(a, b, PairOutcome.NEITHER))
    state = strategy.update(state, FeedEvent(e, FeedVerdict.DISLIKE))
    state = strategy.update(state, GridEvent((a, c), ()))
    assert state.ledger.disliked == (c, a, b, e)
    assert state.ledger.saved == ()


def test_update_rejects_unknown_ids_and_ignores_unknown_facets() -> None:
    state = strategy.init_state(CATALOG, 0)
    with pytest.raises(UnknownItemError):
        strategy.update(state, SwipeEvent("missing", SwipeVerdict.LIKE))
    with pytest.raises(UnknownItemError):
        strategy.update(state, GridEvent((IDS[0], "missing"), ()))
    # Facet ids are strategy-specific: unknown facets are no-ops by contract (never raise), but
    # the edit is still logged (event_count advances, history keeps it for undo).
    edits: tuple[InteractionEvent, ...] = (
        MuteFacetEvent("f0"),
        BoostFacetEvent("f0", 2.0),
        UnmuteFacetEvent("f0"),
    )
    for seq, ev in enumerate(edits, start=1):
        state = strategy.update(state, ev)
        assert state.event_count == seq
        assert state.ledger.history[-1] == (seq, ev)
    assert strategy.profile(state) == strategy.profile(strategy.init_state(CATALOG, 0))


def test_slots_and_diagnostics() -> None:
    state = strategy.init_state(CATALOG, 0)
    sel, state = strategy.select_next(state, InteractionMode.GRID, 4)
    assert all(i.slot == "explore" and i.facet_id is None for i in sel.items)
    recs, state = strategy.recommend(state, 3, 0.0)
    assert all(r.slot == "explore" for r in recs)
    state = strategy.update(state, SwipeEvent(IDS[0], SwipeVerdict.LIKE))
    diag = strategy.diagnostics(state)
    assert json.loads(json.dumps(diag)) == diag
    assert diag["liked"] == 1
    assert diag["unseen_pool"] == CATALOG.size - 1
    assert strategy.diagnostics(state) == diag  # deterministic, no RNG


@pytest.mark.parametrize("k", [-1, 1.5, True])
def test_bad_arguments(k: Any) -> None:
    state = strategy.init_state(CATALOG, 0)
    with pytest.raises(ValueError, match="k must"):
        strategy.select_next(state, InteractionMode.SWIPE, k)
    with pytest.raises(ValueError, match="n must"):
        strategy.recommend(state, k, 0.5)


@pytest.mark.parametrize("diversity", [-0.1, 1.1, float("nan"), True])
def test_bad_diversity(diversity: Any) -> None:
    with pytest.raises(ValueError, match="diversity"):
        strategy.recommend(strategy.init_state(CATALOG, 0), 3, diversity)


def test_bad_mode() -> None:
    with pytest.raises(ValueError):  # noqa: PT011 - enum error message
        strategy.select_next(strategy.init_state(CATALOG, 0), "carousel", 3)  # type: ignore[arg-type]


def test_init_state_rejects_bad_seed() -> None:
    with pytest.raises(ValueError, match="seed"):
        strategy.init_state(CATALOG, -3)


def test_recommend_reasoning_and_scores() -> None:
    recs, _ = strategy.recommend(strategy.init_state(CATALOG, 0), 4, 1.0)
    assert len(recs) == 4
    assert all(r.score == 0.0 and "random baseline" in r.reasoning for r in recs)


# ------------------------------------------------------------------------- registry


def test_registry_guards() -> None:
    with pytest.raises(ValueError, match="canonical"):
        registry.register("my_exp", RandomStrategy, RandomState)
    with pytest.raises(ValueError, match="already registered"):
        registry.register("random", RandomStrategy, RandomState)
    with pytest.raises(ValueError, match="does not match"):
        registry.register("hybrid", RandomStrategy, RandomState, replace=True)
    assert registry.create("hybrid").name == "hybrid"  # the failed replace changed nothing
    with pytest.raises(UnknownStrategyError):
        registry.create("not_a_strategy")
    assert registry.available() == registry.STRATEGY_NAMES  # all six are implemented


def test_registry_extra_names_listed_after_canonical() -> None:
    class ExpState(RandomState):
        STRATEGY = "zz_exp"

    try:
        registry.register("zz_exp", RandomStrategy, ExpState, allow_unknown=True)
        names = registry.available()
        assert names[0] == "random"
        assert names[-1] == "zz_exp"
    finally:
        registry.unregister("zz_exp")
    assert "zz_exp" not in registry.available()


def test_rng_is_a_snapshot_not_a_live_generator() -> None:
    state = strategy.init_state(CATALOG, 11)
    assert isinstance(state.rng, RngState)
    assert state.rng == RngState.from_seed(11)
    assert state.seed == 11
    assert state.to_dict()["seed"] == "11"  # big seeds survive JS / double-based parsers


def test_state_rejects_bad_seed_directly() -> None:
    with pytest.raises(ValueError, match="seed"):
        RandomState(catalog=CATALOG, seed=-1, rng=RngState.from_seed(0))
