"""Round-trip and strictness tests for arrays, RNG state and events."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp

from tastegraph_ml.errors import SerializationError
from tastegraph_ml.serialization import (
    SUPPORTED_DTYPES,
    RngState,
    decode_array,
    encode_array,
    event_from_dict,
    event_to_dict,
    log_event_from_dict,
)
from tastegraph_ml.types import (
    EVENT_KINDS,
    BoostFacetEvent,
    FeedEvent,
    FeedVerdict,
    GridEvent,
    InteractionEvent,
    InteractionMode,
    LogEvent,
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

# ------------------------------------------------------------------------------ strategies

ids = st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789-_", min_size=1, max_size=12)
dwell = st.one_of(st.none(), st.integers(min_value=0, max_value=10**7))


@st.composite
def pair_events(draw: st.DrawFn) -> PairEvent:
    left, right = draw(st.lists(ids, min_size=2, max_size=2, unique=True))
    return PairEvent(left, right, draw(st.sampled_from(PairOutcome)), draw(dwell))


@st.composite
def grid_events(draw: st.DrawFn) -> GridEvent:
    shown = draw(st.lists(ids, min_size=1, max_size=9, unique=True))
    picked = draw(st.lists(st.sampled_from(shown), unique=True, max_size=len(shown)))
    return GridEvent(tuple(shown), tuple(picked), draw(dwell))


events: st.SearchStrategy[InteractionEvent] = st.one_of(
    st.builds(SwipeEvent, ids, st.sampled_from(SwipeVerdict), dwell),
    pair_events(),
    grid_events(),
    st.builds(FeedEvent, ids, st.sampled_from(FeedVerdict), dwell),
    st.builds(RemoveItemEvent, ids),
    st.builds(MuteFacetEvent, ids),
    st.builds(UnmuteFacetEvent, ids),
    st.builds(
        BoostFacetEvent,
        ids,
        st.floats(min_value=1e-6, max_value=1e6, allow_nan=False, allow_infinity=False),
    ),
    st.builds(SetExplorationEvent, st.floats(min_value=0.0, max_value=1.0)),
    st.builds(UndoEvent, st.integers(min_value=1, max_value=10**9)),
    st.builds(
        ServedEvent,
        call=st.just(ServedCall.SELECT_NEXT),
        mode=st.sampled_from([InteractionMode.SWIPE, InteractionMode.GRID, InteractionMode.FEED]),
        strategy=ids,
        item_ids=st.lists(ids, unique=True, max_size=9).map(tuple),
        k=st.integers(0, 48),
    ),
    st.builds(
        ServedEvent,
        call=st.just(ServedCall.RECOMMEND),
        mode=st.just(InteractionMode.FEED),
        strategy=ids,
        item_ids=st.lists(ids, unique=True, max_size=9).map(tuple),
        k=st.integers(0, 100),
        diversity=st.floats(0.0, 1.0),
    ),
)

# ------------------------------------------------------------------------------ arrays


@settings(max_examples=150, deadline=None)
@given(
    hnp.arrays(
        dtype=st.sampled_from(sorted(SUPPORTED_DTYPES)).map(np.dtype),
        shape=hnp.array_shapes(min_dims=0, max_dims=3, min_side=0, max_side=6),
    )
)
def test_array_round_trip(arr: np.ndarray[Any, Any]) -> None:
    enc = encode_array(arr)
    dec = decode_array(json.loads(json.dumps(enc)))
    assert dec.dtype == arr.dtype
    assert dec.shape == arr.shape
    np.testing.assert_array_equal(dec, arr)
    assert dec.flags.writeable


def test_array_big_endian_input_is_written_little_endian() -> None:
    arr = np.arange(4, dtype=">f4")
    enc = encode_array(arr)
    assert enc["b64"] == encode_array(np.arange(4, dtype="<f4"))["b64"]
    np.testing.assert_array_equal(decode_array(enc), np.arange(4, dtype=np.float32))


def test_array_non_contiguous_input() -> None:
    arr = np.arange(12, dtype=np.float32).reshape(3, 4)[:, ::2]
    np.testing.assert_array_equal(decode_array(encode_array(arr)), arr)


@pytest.mark.parametrize(
    "payload",
    [
        {"dtype": "object", "shape": [1], "b64": ""},
        {"dtype": "float32", "shape": [-1], "b64": ""},
        {"dtype": "float32", "shape": [True], "b64": ""},
        {"dtype": "float32", "shape": "3", "b64": ""},
        {"dtype": "float32", "shape": [2], "b64": "AAAA"},
        {"dtype": "float32", "shape": [1], "b64": "!!!!"},
        {"dtype": "float32", "shape": [1], "b64": 5},
        {"dtype": "float32", "shape": [100_000, 100_000], "b64": ""},
        {"dtype": "float32", "shape": [1]},
        {"dtype": "float32", "shape": [1], "b64": "", "extra": 1},
        "not a dict",
    ],
)
def test_array_decode_rejects_malformed(payload: Any) -> None:
    with pytest.raises(SerializationError):
        decode_array(payload)


def test_array_encode_rejects_unsupported_dtype() -> None:
    with pytest.raises(SerializationError):
        encode_array(np.array(["a"]))


# ------------------------------------------------------------------------------ RNG


@settings(max_examples=50, deadline=None)
@given(seed=st.integers(min_value=0, max_value=2**63), draws=st.integers(0, 5))
def test_rng_round_trip_continues_stream(seed: int, draws: int) -> None:
    gen = np.random.Generator(np.random.PCG64(seed))
    gen.integers(0, 2**31, size=draws)
    gen.random()  # exercise has_uint32 paths as well
    gen.integers(0, 2**31, dtype=np.uint32)
    snap = RngState.from_generator(gen)
    restored = RngState.from_dict(json.loads(json.dumps(snap.to_dict())))
    assert restored == snap
    np.testing.assert_array_equal(restored.generator().random(8), gen.random(8))


def test_rng_from_seed_matches_numpy() -> None:
    a = RngState.from_seed(42).generator().random(4)
    b = np.random.Generator(np.random.PCG64(42)).random(4)
    np.testing.assert_array_equal(a, b)


def test_rng_generator_does_not_alias_state() -> None:
    snap = RngState.from_seed(7)
    first = snap.generator().random(3)
    second = snap.generator().random(3)
    np.testing.assert_array_equal(first, second)


@pytest.mark.parametrize("seed", [-1, 1.5, True, "3"])
def test_rng_from_seed_rejects_bad_seed(seed: Any) -> None:
    with pytest.raises(ValueError, match="seed"):
        RngState.from_seed(seed)


def test_rng_from_generator_rejects_other_bit_generators() -> None:
    with pytest.raises(SerializationError, match="PCG64"):
        RngState.from_generator(np.random.Generator(np.random.MT19937(0)))


@pytest.mark.parametrize(
    "mutation",
    [
        {"bit_generator": "MT19937"},
        {"state": "abc"},
        {"state": True},
        {"state": str(2**128)},
        {"inc": "-1"},
        {"has_uint32": 2},
        {"uinteger": str(2**32)},
        {"state": None},
    ],
)
def test_rng_from_dict_rejects_malformed(mutation: dict[str, Any]) -> None:
    data = RngState.from_seed(1).to_dict() | mutation
    with pytest.raises(SerializationError):
        RngState.from_dict(data)


def test_rng_from_dict_accepts_plain_ints() -> None:
    snap = RngState.from_seed(3)
    data = snap.to_dict() | {"state": snap.state, "inc": snap.inc}
    assert RngState.from_dict(data) == snap


# ------------------------------------------------------------------------------ events


@settings(max_examples=300, deadline=None)
@given(events)
def test_event_round_trip(event: InteractionEvent) -> None:
    data = event_to_dict(event)
    assert data["kind"] == event.kind
    decoded = event_from_dict(json.loads(json.dumps(data)))
    assert decoded == event
    assert type(decoded) is type(event)


EXAMPLES: list[InteractionEvent] = [
    SwipeEvent("a", SwipeVerdict.LIKE, 120),
    SwipeEvent("a", SwipeVerdict.SKIP),
    PairEvent("a", "b", PairOutcome.BOTH),
    PairEvent("a", "b", PairOutcome.NEITHER, 900),
    GridEvent(("a", "b", "c"), ("b",)),
    GridEvent(("a",), ()),
    FeedEvent("a", FeedVerdict.SAVE),
    RemoveItemEvent("a"),
    MuteFacetEvent("f0"),
    UnmuteFacetEvent("f0"),
    BoostFacetEvent("f0", 2.0),
    SetExplorationEvent(0.25),
    UndoEvent(3),
    ServedEvent(ServedCall.SELECT_NEXT, InteractionMode.PAIR, "random", ("a", "b"), 1),
]


@pytest.mark.parametrize("event", EXAMPLES, ids=lambda e: e.kind)
def test_every_kind_round_trips(event: InteractionEvent) -> None:
    assert event_from_dict(event_to_dict(event)) == event


def test_every_kind_is_covered() -> None:
    assert {e.kind for e in EXAMPLES} == set(EVENT_KINDS)
    assert len(EVENT_KINDS) == len(set(EVENT_KINDS)) == 11


def test_undo_and_served_are_ordinary_update_inputs() -> None:
    undo = UndoEvent(3)
    data = event_to_dict(undo)
    assert data == {"kind": "undo", "target_seq": 3}
    decoded: LogEvent = log_event_from_dict(json.loads(json.dumps(data)))
    assert decoded == undo
    assert event_from_dict(data) == undo
    served = ServedEvent(ServedCall.RECOMMEND, InteractionMode.FEED, "random", ("a",), 5, 0.3)
    assert event_to_dict(served) == {
        "kind": "served",
        "call": "recommend",
        "mode": "feed",
        "strategy": "random",
        "item_ids": ["a"],
        "k": 5,
        "diversity": 0.3,
    }
    assert event_from_dict(json.loads(json.dumps(event_to_dict(served)))) == served


_SERVED = {
    "kind": "served",
    "call": "select_next",
    "mode": "swipe",
    "strategy": "random",
    "item_ids": ["a"],
    "k": 3,
    "diversity": None,
}


@pytest.mark.parametrize(
    "payload",
    [
        {"kind": "undo"},
        {"kind": "undo", "target_seq": 0},
        {"kind": "undo", "target_seq": "3"},
        {"kind": "undo", "target_seq": True},
        {"kind": "undo", "target_seq": 1, "extra": 1},
        {"kind": "unmute_facet", "facet_id": ""},
        {k: v for k, v in _SERVED.items() if k != "diversity"},
        _SERVED | {"call": "peek"},
        _SERVED | {"mode": "carousel"},
        _SERVED | {"strategy": ""},
        _SERVED | {"item_ids": ["a", "a"]},
        _SERVED | {"k": -1},
        _SERVED | {"k": True},
        _SERVED | {"diversity": 0.5},  # diversity only for recommend
        _SERVED | {"call": "recommend"},  # recommend needs diversity and mode feed
        _SERVED | {"call": "recommend", "diversity": 0.5},  # mode must be feed
        _SERVED | {"call": "recommend", "mode": "feed", "diversity": 2.0},
        _SERVED | {"call": "recommend", "mode": "feed", "diversity": "x"},
        _SERVED | {"mode": "pair", "item_ids": ["a", "b", "c"]},
    ],
)
def test_log_event_from_dict_rejects_malformed(payload: Any) -> None:
    with pytest.raises(SerializationError):
        log_event_from_dict(payload)


def test_rng_for_served_is_a_pure_function_of_seed_and_seq() -> None:
    assert RngState.for_served(5, 3) == RngState.for_served(5, 3)
    assert RngState.for_served(5, 3) != RngState.for_served(5, 4)
    assert RngState.for_served(5, 3) != RngState.for_served(6, 3)


def test_rng_derive_is_deterministic_and_distinct() -> None:
    a = RngState.derive(7, 1, 2)
    assert a == RngState.derive(7, 1, 2)
    assert a != RngState.derive(7, 1, 3)
    assert a != RngState.from_seed(7)
    with pytest.raises(ValueError, match="non-negative"):
        RngState.derive(7, -1)


def test_dwell_ms_is_optional_on_input() -> None:
    assert event_from_dict({"kind": "swipe", "item_id": "a", "verdict": "like"}) == SwipeEvent(
        "a", SwipeVerdict.LIKE
    )


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"kind": 3},
        {"kind": "teleport"},
        {"kind": "swipe", "item_id": "a"},
        {"kind": "swipe", "item_id": "a", "verdict": "love"},
        {"kind": "swipe", "item_id": "a", "verdict": "like", "dwell_ms": -1},
        {"kind": "swipe", "item_id": "a", "verdict": "like", "dwell_ms": 1.5},
        {"kind": "swipe", "item_id": "a", "verdict": "like", "dwell_ms": True},
        {"kind": "swipe", "item_id": 1, "verdict": "like"},
        {"kind": "swipe", "item_id": "", "verdict": "like"},
        {"kind": "swipe", "item_id": "a", "verdict": "like", "extra": 1},
        {"kind": "pair", "left_id": "a", "right_id": "a", "outcome": "left"},
        {"kind": "pair", "left_id": "a", "right_id": "b", "outcome": "up"},
        {"kind": "grid", "shown_ids": [], "picked_ids": []},
        {"kind": "grid", "shown_ids": ["a"], "picked_ids": ["b"]},
        {"kind": "grid", "shown_ids": ["a", "a"], "picked_ids": []},
        {"kind": "grid", "shown_ids": "ab", "picked_ids": []},
        {"kind": "grid", "shown_ids": [1], "picked_ids": []},
        {"kind": "feed", "item_id": "a", "verdict": "skip"},
        {"kind": "remove_item"},
        {"kind": "mute_facet", "facet_id": ""},
        {"kind": "boost_facet", "facet_id": "f", "factor": 0},
        {"kind": "boost_facet", "facet_id": "f", "factor": "2"},
        {"kind": "boost_facet", "facet_id": "f", "factor": float("inf")},
        {"kind": "set_exploration", "value": 1.5},
        {"kind": "set_exploration", "value": float("nan")},
        {"kind": "set_exploration", "value": False},
        "swipe",
    ],
)
def test_event_from_dict_rejects_malformed(payload: Any) -> None:
    with pytest.raises(SerializationError):
        event_from_dict(payload)
