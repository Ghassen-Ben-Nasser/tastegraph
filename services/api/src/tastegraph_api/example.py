"""The example session behind the landing page's "See an example result" link.

Every visitor gets a **fresh session of their own** (clone per visitor): nothing is shared, so
nobody can change what the next visitor sees. The session is filled from a committed,
deterministic fixture (``example_fixture.json``, next to this module): a fixed session seed plus
a list of evidence events (swipes, pairs, one grid) on items of the served catalog.

The fixture goes through the same log as a person's reactions (ADR-0005 amendment 2026-12-31):

* each reaction is decoded with :func:`tastegraph_ml.event_from_dict`, like ``POST .../events``;
* before it, a ``served`` row records the card, pair or grid the example "showed" (the item ids
  of the reaction, ``call = select_next``), because a reaction always answers something served;
* both rows are applied with the strategy's own ``update`` in ``seq`` order and appended to
  ``events``, so ``replay`` of the session's log reproduces its state bit-for-bit and nothing
  here knows which strategy is active.

A reaction that names an item the loaded catalog cannot serve (missing or inactive) is skipped.
If fewer than :data:`MIN_APPLIED_SHARE` of the reactions are left, the example is refused with a
503 ``example-unavailable`` problem instead of a half-built session.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

from tastegraph_ml import (
    InteractionMode,
    SerializationError,
    ServedCall,
    ServedEvent,
    Strategy,
    StrategyState,
    event_from_dict,
)
from tastegraph_ml.catalog import CatalogView
from tastegraph_ml.types import GridEvent, InteractionEvent, PairEvent, SwipeEvent

__all__ = [
    "FIXTURE_PATH",
    "MAX_FIXTURE_REACTIONS",
    "MIN_APPLIED_SHARE",
    "ExampleFixture",
    "ExamplePlan",
    "build_log",
    "load_fixture",
    "plan",
]

FIXTURE_PATH = Path(__file__).with_name("example_fixture.json")
MAX_FIXTURE_REACTIONS = 120
"""Size cap: an example session logs two rows per reaction (``served`` + evidence)."""
MIN_APPLIED_SHARE = 0.8
"""Below this share of applicable reactions the example is refused (503), never half-built."""

type Reaction = SwipeEvent | PairEvent | GridEvent


@dataclass(frozen=True, slots=True)
class ExampleFixture:
    """The decoded fixture: id, the catalog it was made on, the session seed, the reactions."""

    id: str
    catalog: str
    seed: int
    reactions: tuple[Reaction, ...]


@dataclass(frozen=True, slots=True)
class ExamplePlan:
    """The reactions that can be applied to the loaded catalog, and how many were skipped."""

    reactions: tuple[Reaction, ...]
    skipped: int

    @property
    def applied(self) -> int:
        """Reactions that will be logged."""
        return len(self.reactions)


def _decode(raw: Any, path: Path) -> ExampleFixture:
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: the fixture must be a JSON object")
    fixture_id, catalog, seed, items = (raw.get(k) for k in ("id", "catalog", "seed", "reactions"))
    if not isinstance(fixture_id, str) or not fixture_id:
        raise ValueError(f"{path}: 'id' must be a non-empty string")
    if not isinstance(catalog, str):
        raise ValueError(f"{path}: 'catalog' must be a string")
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**53:
        raise ValueError(f"{path}: 'seed' must be an int in [0, 2**53)")
    if not isinstance(items, list) or not 0 < len(items) <= MAX_FIXTURE_REACTIONS:
        raise ValueError(f"{path}: 'reactions' must hold 1..{MAX_FIXTURE_REACTIONS} events")
    reactions: list[Reaction] = []
    for i, item in enumerate(items):
        try:
            event = event_from_dict(item)
        except (SerializationError, ValueError, TypeError) as exc:
            raise ValueError(f"{path}: reaction {i}: {exc}") from exc
        if not isinstance(event, SwipeEvent | PairEvent | GridEvent):
            raise ValueError(f"{path}: reaction {i}: only swipe, pair and grid events are allowed")
        reactions.append(event)
    return ExampleFixture(id=fixture_id, catalog=catalog, seed=seed, reactions=tuple(reactions))


def load_fixture(path: Path = FIXTURE_PATH) -> ExampleFixture:
    """Read and validate a fixture file (cached per path; raises ValueError if malformed)."""
    return _load_cached(path.resolve())


@cache
def _load_cached(path: Path) -> ExampleFixture:
    return _decode(json.loads(path.read_text(encoding="utf-8")), path)


def _item_ids(event: Reaction) -> tuple[str, ...]:
    if isinstance(event, SwipeEvent):
        return (event.item_id,)
    if isinstance(event, PairEvent):
        return (event.left_id, event.right_id)
    return event.shown_ids


def plan(fixture: ExampleFixture, servable: Callable[[str], bool]) -> ExamplePlan:
    """Keep the reactions whose every item is servable; count the rest as skipped."""
    kept = tuple(r for r in fixture.reactions if all(servable(i) for i in _item_ids(r)))
    return ExamplePlan(reactions=kept, skipped=len(fixture.reactions) - len(kept))


def served_for(event: Reaction, strategy: str) -> ServedEvent:
    """The ``served`` row that precedes ``event``: what the example showed before the answer."""
    ids = _item_ids(event)
    if isinstance(event, SwipeEvent):
        mode, k = InteractionMode.SWIPE, 1
    elif isinstance(event, PairEvent):
        mode, k = InteractionMode.PAIR, 1
    else:
        mode, k = InteractionMode.GRID, len(ids)
    return ServedEvent(call=ServedCall.SELECT_NEXT, mode=mode, strategy=strategy, item_ids=ids, k=k)


def build_log(
    strategy: Strategy[Any], view: CatalogView, seed: int, reactions: Sequence[Reaction]
) -> tuple[StrategyState, list[InteractionEvent]]:
    """Fold ``served`` + reaction for every reaction into ``init_state(view, seed)``.

    Returns the final state and the log in ``seq`` order (``log[i]`` has ``seq == i + 1``), so
    ``tastegraph_ml.replay(strategy, view, seed, log)`` gives the same state. Pure and
    deterministic: same strategy, catalog, seed and reactions give the same state.
    """
    state: StrategyState = strategy.init_state(view, seed)
    log: list[InteractionEvent] = []
    for reaction in reactions:
        for event in (served_for(reaction, strategy.name), reaction):
            state = strategy.update(state, event)
            log.append(event)
    return state, log
