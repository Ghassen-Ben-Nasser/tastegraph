"""Serve / log / replay: replaying the full log (served events included) is bit-for-bit."""

from __future__ import annotations

import json

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from tastegraph_ml import registry
from tastegraph_ml.errors import EventLogError, InvalidUndoError, UnknownItemError
from tastegraph_ml.ledger import DEFAULT_EXPLORATION
from tastegraph_ml.replay import (
    LoggedEvent,
    catch_up,
    replay,
    serve_recommendations,
    serve_selection,
)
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
    ServedCall,
    ServedEvent,
    SetExplorationEvent,
    SwipeEvent,
    SwipeVerdict,
    UndoEvent,
    UnmuteFacetEvent,
)

CATALOG = synthetic_catalog(n=30)
IDS = CATALOG.item_ids
item = st.sampled_from(IDS)
strategy = RandomStrategy()


@st.composite
def client_events(draw: st.DrawFn) -> InteractionEvent:  # noqa: PLR0911 (one per kind)
    """Evidence or edit events a client can send (facet ids are unknown to ``random``)."""
    choice = draw(st.integers(0, 7))
    if choice == 0:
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
    facet = draw(st.sampled_from(["f1", "f2"]))
    if choice == 6:
        return MuteFacetEvent(facet) if draw(st.booleans()) else UnmuteFacetEvent(facet)
    return BoostFacetEvent(facet, draw(st.floats(0.25, 4.0)))


# One session step: serve a selection, serve recommendations, send an event, or undo.
steps = st.one_of(
    st.tuples(st.just("select"), st.sampled_from(InteractionMode), st.integers(0, 4)),
    st.tuples(st.just("recommend"), st.integers(0, 6), st.floats(0.0, 1.0)),
    st.tuples(st.just("event"), client_events()),
    st.tuples(st.just("undo"), st.integers(0, 50)),
)


def simulate(seed: int, script: list[tuple[object, ...]]) -> tuple[RandomState, list[LoggedEvent]]:
    """Drive a live session the way the API does and return (live state, persisted log)."""
    state = strategy.init_state(CATALOG, seed)
    log: list[LoggedEvent] = []

    def append(event: InteractionEvent) -> None:
        # The API stores the JSON payload; decode it back as a replay would read it.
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


@settings(max_examples=120, deadline=None)
@given(seed=st.integers(0, 2**63), script=st.lists(steps, max_size=25))
def test_replay_of_full_log_is_bit_for_bit(seed: int, script: list[tuple[object, ...]]) -> None:
    """replay(events incl. served) == live state, RNG position included."""
    live, log = simulate(seed, script)
    replayed = replay(strategy, CATALOG, seed, log)
    assert json.dumps(replayed.to_dict(), sort_keys=True) == json.dumps(
        live.to_dict(), sort_keys=True
    )
    assert replayed.rng == live.rng
    assert replayed.event_count == len(log)
    # ... so the next selection is identical too
    assert (
        strategy.select_next(replayed, InteractionMode.SWIPE, 3)[0]
        == strategy.select_next(live, InteractionMode.SWIPE, 3)[0]
    )
    # and a persisted + restored live state continues identically
    restored = registry.load_state(json.loads(json.dumps(live.to_dict())), CATALOG)
    assert restored == replayed


@settings(max_examples=60, deadline=None)
@given(
    seed=st.integers(0, 2**32),
    script=st.lists(steps, max_size=20),
    split=st.integers(0, 20),
)
def test_catch_up_equals_full_replay(
    seed: int, script: list[tuple[object, ...]], split: int
) -> None:
    live, log = simulate(seed, script)
    cut = min(split, len(log))
    head = replay(strategy, CATALOG, seed, log[:cut])
    assert catch_up(strategy, head, log[cut:]) == live


def test_served_rekeys_rng_independently_of_draws() -> None:
    state = strategy.init_state(CATALOG, 4)
    sel, after_select = strategy.select_next(state, InteractionMode.PAIR, 2)
    event = ServedEvent(ServedCall.SELECT_NEXT, sel.mode, sel.strategy, sel.item_ids, 2)
    # select_next only changed the RNG, which served overwrites: both orders agree.
    assert strategy.update(after_select, event) == strategy.update(state, event)
    applied = strategy.update(state, event)
    assert applied.rng == RngState.for_served(4, 1)
    assert applied.ledger.seen == ()  # served is not evidence
    assert applied.ledger.interaction_count == 0
    served = serve_selection(strategy, state, InteractionMode.PAIR, 2)
    assert served.result == sel
    assert served.event == event
    assert served.state == applied


def test_serve_recommendations_logs_the_ranking() -> None:
    state = strategy.init_state(CATALOG, 2)
    served = serve_recommendations(strategy, state, 4, 0.3)
    assert served.event.call is ServedCall.RECOMMEND
    assert served.event.mode is InteractionMode.FEED
    assert served.event.item_ids == tuple(r.item_id for r in served.result)
    assert served.event.diversity == 0.3
    assert served.state.event_count == 1


def test_undo_retracts_the_target_event() -> None:
    a, b = IDS[:2]
    state = strategy.init_state(CATALOG, 0)
    for ev in (SwipeEvent(a, SwipeVerdict.LIKE), SwipeEvent(b, SwipeVerdict.DISLIKE)):
        state = strategy.update(state, ev)
    state = strategy.update(state, UndoEvent(2))
    led = state.ledger
    assert led.liked == (a,)
    assert led.disliked == ()
    assert b not in led.excluded  # the card can be shown again
    assert led.interaction_count == 1
    assert led.undone == (2,)
    assert state.event_count == 3
    assert [seq for seq, _ in led.history] == [1]


def test_undo_of_remove_restores_the_item_and_of_exploration_restores_default() -> None:
    a = IDS[0]
    state = strategy.init_state(CATALOG, 0)
    for ev in (
        SwipeEvent(a, SwipeVerdict.LIKE),
        RemoveItemEvent(a),
        SetExplorationEvent(0.9),
        UndoEvent(2),
        UndoEvent(3),
    ):
        state = strategy.update(state, ev)
    assert state.ledger.liked == (a,)
    assert state.ledger.removed == ()
    assert state.ledger.exploration == DEFAULT_EXPLORATION


def _apply(*events: InteractionEvent) -> RandomState:
    state = strategy.init_state(CATALOG, 0)
    for ev in events:
        state = strategy.update(state, ev)
    return state


@pytest.mark.parametrize(
    ("events", "match"),
    [
        ((UndoEvent(1),), "not an earlier event"),
        ((SwipeEvent(IDS[0], SwipeVerdict.LIKE), UndoEvent(5)), "not an earlier event"),
        ((SwipeEvent(IDS[0], SwipeVerdict.LIKE), UndoEvent(1), UndoEvent(2)), "cannot be undone"),
        ((SwipeEvent(IDS[0], SwipeVerdict.LIKE), UndoEvent(1), UndoEvent(1)), "already undone"),
        (
            (
                ServedEvent(ServedCall.SELECT_NEXT, InteractionMode.SWIPE, "random", (), 3),
                UndoEvent(1),
            ),
            "cannot be undone",
        ),
    ],
)
def test_invalid_undo_is_rejected(events: tuple[InteractionEvent, ...], match: str) -> None:
    with pytest.raises(InvalidUndoError, match=match):
        _apply(*events)


def test_log_from_another_strategy_replays_into_random() -> None:
    """A Lab switch replays any log: facet ids from multifacet are no-ops for random."""
    a = IDS[0]
    log = [
        LoggedEvent(1, SwipeEvent(a, SwipeVerdict.LIKE)),
        LoggedEvent(2, MuteFacetEvent("f1")),
        LoggedEvent(3, BoostFacetEvent("f1", 2.0)),
        LoggedEvent(
            4, ServedEvent(ServedCall.SELECT_NEXT, InteractionMode.PAIR, "multifacet", IDS[1:3], 1)
        ),
        LoggedEvent(5, UndoEvent(2)),
        LoggedEvent(6, UnmuteFacetEvent("f1")),
        LoggedEvent(7, SetExplorationEvent(0.8)),
    ]
    state = replay(strategy, CATALOG, 3, log)
    assert state.event_count == 7
    assert state.ledger.liked == (a,)
    assert state.ledger.exploration == 0.8
    assert state.rng == RngState.for_served(3, 4)  # stays at the last served re-key


def test_replay_rejects_gaps_and_unknown_items() -> None:
    with pytest.raises(EventLogError, match="expected 1"):
        replay(strategy, CATALOG, 0, [LoggedEvent(2, SetExplorationEvent(0.1))])
    with pytest.raises(UnknownItemError):
        replay(strategy, CATALOG, 0, [LoggedEvent(1, SwipeEvent("missing", SwipeVerdict.LIKE))])
    state = replay(strategy, CATALOG, 0, [LoggedEvent(1, SetExplorationEvent(0.1))])
    with pytest.raises(EventLogError, match="expected 2"):
        catch_up(strategy, state, [LoggedEvent(1, SetExplorationEvent(0.2))])


def test_empty_log_and_bad_seq() -> None:
    state = replay(strategy, CATALOG, 9, [])
    assert state == strategy.init_state(CATALOG, 9)
    assert state.event_count == 0
    with pytest.raises(ValueError, match="seq"):
        LoggedEvent(0, SetExplorationEvent(0.1))
