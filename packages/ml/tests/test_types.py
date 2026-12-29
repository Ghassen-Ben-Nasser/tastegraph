"""Validation and helpers on the core value types."""

from __future__ import annotations

import dataclasses
from typing import Any

import pytest

from tastegraph_ml.types import (
    BoostFacetEvent,
    Facet,
    FeedEvent,
    GridEvent,
    InteractionMode,
    MuteFacetEvent,
    PairEvent,
    RemoveItemEvent,
    Scored,
    SelectedItem,
    Selection,
    SelectionSlot,
    ServedCall,
    ServedEvent,
    SetExplorationEvent,
    SwipeEvent,
    SwipeVerdict,
    TasteProfile,
    UndoEvent,
    UnmuteFacetEvent,
    event_item_ids,
    is_edit,
    is_evidence,
    is_facet_edit,
)


def test_events_are_frozen() -> None:
    ev = SwipeEvent("a", SwipeVerdict.LIKE)
    with pytest.raises(dataclasses.FrozenInstanceError):
        ev.item_id = "b"  # type: ignore[misc]


def test_string_enums_are_coerced() -> None:
    ev = SwipeEvent("a", "dislike")  # type: ignore[arg-type]
    assert ev.verdict is SwipeVerdict.DISLIKE
    assert GridEvent(["a", "b"], ["a"]).shown_ids == ("a", "b")  # type: ignore[arg-type]


def test_event_item_ids_and_is_edit() -> None:
    assert event_item_ids(SwipeEvent("a", SwipeVerdict.LIKE)) == ("a",)
    assert event_item_ids(FeedEvent("a", "save")) == ("a",)  # type: ignore[arg-type]
    assert event_item_ids(PairEvent("a", "b", "left")) == ("a", "b")  # type: ignore[arg-type]
    assert event_item_ids(GridEvent(("a", "b"), ())) == ("a", "b")
    assert event_item_ids(RemoveItemEvent("a")) == ("a",)
    assert event_item_ids(MuteFacetEvent("f")) == ()
    assert event_item_ids(SetExplorationEvent(0.1)) == ()
    assert is_edit(BoostFacetEvent("f", 2))
    assert is_edit(RemoveItemEvent("a"))
    assert not is_edit(SwipeEvent("a", SwipeVerdict.SKIP))
    assert is_edit(UnmuteFacetEvent("f"))
    assert event_item_ids(UnmuteFacetEvent("f")) == ()
    assert is_facet_edit(MuteFacetEvent("f"))
    assert is_facet_edit(UnmuteFacetEvent("f"))
    assert is_facet_edit(BoostFacetEvent("f", 2))
    assert not is_facet_edit(RemoveItemEvent("a"))
    served = ServedEvent(ServedCall.SELECT_NEXT, InteractionMode.PAIR, "random", ("a", "b"), 1)
    assert event_item_ids(served) == ("a", "b")
    assert event_item_ids(UndoEvent(1)) == ()
    for ev in (served, UndoEvent(1)):
        assert not is_edit(ev)
        assert not is_evidence(ev)
    assert is_evidence(PairEvent("a", "b", "both"))  # type: ignore[arg-type]
    assert not is_evidence(RemoveItemEvent("a"))


def test_slots_are_coerced_and_default() -> None:
    item = SelectedItem("a", "r", "coverage", facet_id="f1")  # type: ignore[arg-type]
    assert item.slot is SelectionSlot.COVERAGE
    assert item.facet_id == "f1"
    assert Scored("a", 1.0, "r").slot is SelectionSlot.EXPLOIT
    assert Scored("a", 1.0, "r", slot="explore").slot is SelectionSlot.EXPLORE  # type: ignore[arg-type]


def test_numeric_edit_values_are_floats() -> None:
    assert isinstance(BoostFacetEvent("f", 2).factor, float)
    assert isinstance(SetExplorationEvent(1).value, float)


def test_selection_pairs() -> None:
    items = tuple(SelectedItem(f"i{i}", "r", SelectionSlot.EXPLORE) for i in range(4))
    sel = Selection(InteractionMode.PAIR, "random", items)
    assert [(a.item_id, b.item_id) for a, b in sel.pairs()] == [("i0", "i1"), ("i2", "i3")]
    assert sel.item_ids == ("i0", "i1", "i2", "i3")
    with pytest.raises(ValueError, match="even"):
        Selection(InteractionMode.PAIR, "random", items[:3])
    with pytest.raises(ValueError, match="pair"):
        Selection(InteractionMode.SWIPE, "random", items).pairs()


@pytest.mark.parametrize(
    ("cls", "kwargs"),
    [
        (SelectedItem, {"item_id": "", "reasoning": "r", "slot": "explore"}),
        (SelectedItem, {"item_id": "a", "reasoning": " ", "slot": "explore"}),
        (SelectedItem, {"item_id": "a", "reasoning": "r", "slot": "nope"}),
        (SelectedItem, {"item_id": "a", "reasoning": "r", "slot": "exploit", "facet_id": ""}),
        (SelectedItem, {"item_id": "a", "reasoning": "r", "slot": "exploit", "score": 1e999}),
        (Scored, {"item_id": "a", "score": 1.0, "reasoning": "r", "slot": "coverage"}),
        (UndoEvent, {"target_seq": 0}),
        (UndoEvent, {"target_seq": True}),
        (UnmuteFacetEvent, {"facet_id": ""}),
        (Scored, {"item_id": "a", "score": float("nan"), "reasoning": "r"}),
        (
            Facet,
            {
                "facet_id": "f",
                "weight": 1.5,
                "confidence": 0.5,
                "supporting_interactions": 1,
                "representative_item_ids": (),
            },
        ),
        (
            Facet,
            {
                "facet_id": "f",
                "weight": 0.5,
                "confidence": -0.1,
                "supporting_interactions": 1,
                "representative_item_ids": (),
            },
        ),
        (
            Facet,
            {
                "facet_id": "f",
                "weight": 0.5,
                "confidence": 0.5,
                "supporting_interactions": -1,
                "representative_item_ids": (),
            },
        ),
        (
            Facet,
            {
                "facet_id": "f",
                "weight": 0.5,
                "confidence": 0.5,
                "supporting_interactions": 1,
                "representative_item_ids": (),
                "boost": 0.0,
            },
        ),
        (
            TasteProfile,
            {
                "strategy": "x",
                "facets": (),
                "liked_item_ids": (),
                "disliked_item_ids": (),
                "interaction_count": -1,
            },
        ),
        (
            TasteProfile,
            {
                "strategy": "x",
                "facets": (),
                "liked_item_ids": (),
                "disliked_item_ids": (),
                "exploration": 2.0,
            },
        ),
        (BoostFacetEvent, {"facet_id": "f", "factor": True}),
        (SetExplorationEvent, {"value": "0.5"}),
        (SwipeEvent, {"item_id": "a", "verdict": "like", "dwell_ms": -5}),
    ],
)
def test_output_type_validation(cls: Any, kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):  # noqa: PT011 - the message varies per field
        cls(**kwargs)


def test_valid_outputs_coerce_to_tuples() -> None:
    facet = Facet("f", 0.5, 0.5, 2, ["a"])  # type: ignore[arg-type]
    assert facet.representative_item_ids == ("a",)
    prof = TasteProfile("x", [facet], ["a"], [])  # type: ignore[arg-type]
    assert prof.facets == (facet,)
    assert prof.liked_item_ids == ("a",)
    scored = Scored("a", 1.0, "r", ["b"], tags=["wildcard"])  # type: ignore[arg-type]
    assert scored.because_item_ids == ("b",)
    assert scored.tags == ("wildcard",)
