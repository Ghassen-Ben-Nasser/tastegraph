"""Single-source-of-truth check: docs/api/openapi.yaml, tastegraph_ml and the DB schema agree.

``tastegraph_ml`` is the source of truth for event kinds, payload fields and enums; the OpenAPI
draft and the ``events`` CHECK constraints must list exactly the same values.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from tastegraph_api.db.models import (
    EDIT_KINDS,
    EVENT_KINDS,
    INTERACTION_KINDS,
    INTERACTION_MODES,
    SERVED_KINDS,
)
from tastegraph_ml import (
    EVENT_KINDS as ML_EVENT_KINDS,
)
from tastegraph_ml import (
    STRATEGY_NAMES,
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
    SelectedItem,
    SelectionSlot,
    ServedCall,
    ServedEvent,
    SetExplorationEvent,
    SwipeEvent,
    SwipeVerdict,
    UndoEvent,
    UnmuteFacetEvent,
    event_to_dict,
)
from tastegraph_ml.strategies.random_baseline import RandomStrategy
from tastegraph_ml.testing import synthetic_catalog

SPEC: dict[str, Any] = yaml.safe_load(
    (Path(__file__).resolve().parents[3] / "docs" / "api" / "openapi.yaml").read_text()
)
SCHEMAS: dict[str, Any] = SPEC["components"]["schemas"]


def _mapping(name: str) -> dict[str, str]:
    mapping: dict[str, str] = SCHEMAS[name]["discriminator"]["mapping"]
    return mapping


def _schema(ref: str) -> dict[str, Any]:
    schema: dict[str, Any] = SCHEMAS[ref.rsplit("/", 1)[-1]]
    return schema


def _param(path: str, method: str, name: str) -> dict[str, Any]:
    params: list[dict[str, Any]] = SPEC["paths"][path][method]["parameters"]
    return next(p for p in params if p.get("name") == name)


# ---------------------------------------------------------------------------- enums


def test_strategy_names_match_registry() -> None:
    assert tuple(SCHEMAS["StrategyName"]["enum"]) == STRATEGY_NAMES


def test_modes_and_slots_match_ml() -> None:
    assert SCHEMAS["InteractionMode"]["enum"] == [m.value for m in InteractionMode]
    assert tuple(SCHEMAS["InteractionMode"]["enum"]) == INTERACTION_MODES
    assert SCHEMAS["SelectionSlot"]["enum"] == [s.value for s in SelectionSlot]
    assert set(SCHEMAS["ScoredItem"]["properties"]["slot"]["enum"]) == {"exploit", "explore"}


def test_verdict_enums_match_ml() -> None:
    def enum(schema: str, field: str) -> list[str]:
        values: list[str] = SCHEMAS[schema]["properties"][field]["enum"]
        return values

    assert enum("SwipeEvent", "verdict") == [v.value for v in SwipeVerdict]
    assert enum("PairEvent", "outcome") == [v.value for v in PairOutcome]
    assert enum("FeedEvent", "verdict") == [v.value for v in FeedVerdict]
    assert enum("ServedEvent", "call") == [v.value for v in ServedCall]


def test_embedding_model_names_include_hybrid() -> None:
    assert SCHEMAS["EmbeddingModelName"]["enum"] == ["siglip2-base", "dinov2-base", "hybrid"]


# ---------------------------------------------------------------------------- event kinds


def test_every_event_kind_agrees_across_ml_openapi_and_db() -> None:
    assert tuple(SCHEMAS["LogEventKind"]["enum"]) == ML_EVENT_KINDS
    assert set(EVENT_KINDS) == set(ML_EVENT_KINDS)
    assert set(_mapping("InteractionEvent")) == set(INTERACTION_KINDS)
    assert set(_mapping("ProfileEdit")) == set(EDIT_KINDS)
    assert SERVED_KINDS == ("served",)
    assert SCHEMAS["ServedEvent"]["properties"]["kind"]["const"] == "served"
    assert SCHEMAS["ServedEvent"]["readOnly"] is True


EXAMPLES: list[InteractionEvent] = [
    SwipeEvent("B01", SwipeVerdict.LIKE, 1200),
    PairEvent("B01", "B02", PairOutcome.BOTH, 900),
    GridEvent(("B01", "B02"), ("B02",), 5000),
    FeedEvent("B01", FeedVerdict.SAVE, 30),
    RemoveItemEvent("B01"),
    MuteFacetEvent("f1"),
    UnmuteFacetEvent("f1"),
    BoostFacetEvent("f1", 2.0),
    SetExplorationEvent(0.4),
    UndoEvent(3),
    ServedEvent(ServedCall.RECOMMEND, InteractionMode.FEED, "random", ("B01",), 24, 0.3),
]


def _openapi_schema_for(kind: str) -> dict[str, Any]:
    for union in ("InteractionEvent", "ProfileEdit"):
        if kind in _mapping(union):
            return _schema(_mapping(union)[kind])
    assert kind == "served"
    return _schema("ServedEvent")


@pytest.mark.parametrize("event", EXAMPLES, ids=lambda e: e.kind)
def test_ml_payloads_match_openapi_schemas(event: InteractionEvent) -> None:
    """The JSON tastegraph_ml writes to ``events.payload`` has exactly the OpenAPI fields."""
    payload = event_to_dict(event)
    schema = _openapi_schema_for(event.kind)
    props = set(schema["properties"])
    required = set(schema["required"])
    assert schema["additionalProperties"] is False
    assert required <= set(payload) <= props
    # optional ML fields (dwell_ms) are exactly the optional OpenAPI fields
    assert props - required == {k for k in payload if k not in required}


def test_examples_cover_every_kind() -> None:
    assert {e.kind for e in EXAMPLES} == set(ML_EVENT_KINDS)


def test_selected_item_fields_match() -> None:
    ml_fields = set(SelectedItem.__dataclass_fields__) - {"tags"}  # tags are Lab-only extras
    api = set(SCHEMAS["SelectedItem"]["properties"])
    assert ml_fields - {"item_id"} == api - {"item"}  # the API expands item_id into item


# ---------------------------------------------------------------------------- pair k / progress


def test_pair_k_counts_pairs() -> None:
    """GET /next passes k to select_next unchanged; for pair mode k is a number of pairs."""
    strategy = RandomStrategy()
    state = strategy.init_state(synthetic_catalog(n=20), seed=0)
    for k in (1, 2, 3):
        selection, _ = strategy.select_next(state, InteractionMode.PAIR, k)
        assert len(selection.items) == 2 * k
    example = SCHEMAS["Selection"]["example"]
    assert example["k"] * 2 == len(example["items"])
    k_param = _param("/v1/sessions/{session_id}/next", "get", "k")
    assert "pair 1" in k_param["description"]
    assert "at most 3" in k_param["description"]


def test_stage_targets_are_exposed() -> None:
    assert "progress" in SCHEMAS["Selection"]["required"]
    assert "progress" in SCHEMAS["Session"]["required"]
    stages = SCHEMAS["StageProgress"]["example"]["stages"]
    assert [(s["mode"], s["target"]) for s in stages] == [("swipe", 10), ("pair", 12), ("grid", 1)]
