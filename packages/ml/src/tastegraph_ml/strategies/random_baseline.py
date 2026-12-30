"""Baseline 0 — ``random``: uniform random selection and recommendation.

This is the reference implementation of :class:`~tastegraph_ml.protocol.Strategy`. It proves
the protocol works end to end (init -> select -> update -> recommend -> profile -> persist ->
restore) and gives the evaluation harness its floor: any strategy that does not beat
``random`` on the hidden-taste metrics has learned nothing.

Behaviour:

* ``select_next`` samples uniformly *without replacement* from items that have never been part
  of an interaction and were not removed. ``pair`` mode draws ``2k`` distinct items and pairs
  them in draw order.
* ``recommend`` samples up to ``n`` such unseen items uniformly; ``diversity`` is validated
  but has no effect, and every score is ``0.0`` (a random ranking has no meaningful score).
* ``profile`` has zero facets; facet edits are therefore no-ops (they are kept in the ledger
  history so that an ``undo`` can target them, per the protocol contract).
* ``undo`` is applied by the ledger (rebuild from the observation list without the target).
* ``served`` re-keys the RNG to ``RngState.for_served(seed, seq)``.
* Every selected item has slot ``explore`` (a uniform draw is pure exploration); every
  recommendation has slot ``explore`` too.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Any, ClassVar, Self

import numpy as np

from tastegraph_ml.catalog import CatalogView
from tastegraph_ml.ledger import InteractionLedger
from tastegraph_ml.score_parts import score_part_tags
from tastegraph_ml.serialization import JSONValue, RngState, StrategyState, require_keys
from tastegraph_ml.types import (
    InteractionEvent,
    InteractionMode,
    Scored,
    SelectedItem,
    Selection,
    SelectionSlot,
    ServedEvent,
    TasteProfile,
)

__all__ = ["RandomState", "RandomStrategy"]

_RANDOM_PARTS = score_part_tags({"random": 0.0})
"""The score is not meaningful: one part, ``random`` = 0."""

_NAME = "random"


@dataclass(frozen=True, kw_only=True, eq=False)
class RandomState(StrategyState):
    """State of :class:`RandomStrategy`: the shared ledger plus the RNG snapshot."""

    STRATEGY: ClassVar[str] = _NAME
    SCHEMA_VERSION: ClassVar[int] = 1

    ledger: InteractionLedger = field(default_factory=InteractionLedger)

    @property
    def event_count(self) -> int:
        """Number of log events applied (tracked by the ledger)."""
        return self.ledger.event_count

    def _payload(self) -> dict[str, JSONValue]:
        return {"ledger": self.ledger.to_dict()}

    @classmethod
    def _from_payload(
        cls, payload: Mapping[str, Any], *, catalog: CatalogView, seed: int, rng: RngState
    ) -> Self:
        require_keys(payload, {"ledger"}, what="random.payload")
        ledger = InteractionLedger.from_dict(payload["ledger"])
        return cls(catalog=catalog, seed=seed, rng=rng, ledger=ledger)


def _check_k(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative int, got {value!r}")


def _candidates(state: RandomState) -> np.ndarray[Any, np.dtype[np.int64]]:
    """Row indices of items never interacted with and not removed, in catalog order."""
    excluded = state.ledger.excluded
    ids = state.catalog.item_ids
    return np.fromiter((i for i, item in enumerate(ids) if item not in excluded), dtype=np.int64)


class RandomStrategy:
    """Uniform random baseline (strategy name ``"random"``). Stateless and thread-safe."""

    @property
    def name(self) -> str:
        """The registry name, ``"random"``."""
        return _NAME

    def init_state(self, catalog: CatalogView, seed: int) -> RandomState:
        """Create an empty state over ``catalog`` with ``PCG64(seed)``."""
        return RandomState(catalog=catalog, seed=seed, rng=RngState.from_seed(seed))

    def select_next(
        self, state: RandomState, mode: InteractionMode, k: int
    ) -> tuple[Selection, RandomState]:
        """Uniformly sample ``k`` unseen items (``2k`` for ``pair`` mode) without replacement.

        Returns fewer items when the unseen pool is exhausted (an even number in pair mode).
        """
        mode = InteractionMode(mode)
        _check_k("k", k)
        pool = _candidates(state)
        want = 2 * k if mode is InteractionMode.PAIR else k
        take = min(want, pool.size)
        if mode is InteractionMode.PAIR:
            take -= take % 2
        gen = state.rng.generator()
        chosen = gen.choice(pool, size=take, replace=False) if take else pool[:0]
        reason = f"random baseline: uniform sample from {pool.size} unseen items"
        items = tuple(
            SelectedItem(
                item_id=state.catalog.item_ids[int(i)],
                reasoning=reason,
                slot=SelectionSlot.EXPLORE,
            )
            for i in chosen
        )
        selection = Selection(mode=mode, strategy=_NAME, items=items)
        return selection, replace(state, rng=RngState.from_generator(gen))

    def update(self, state: RandomState, event: InteractionEvent) -> RandomState:
        """Record ``event`` in the ledger (facet edits are no-ops: the baseline has no facets).

        A ``served`` event also re-keys the RNG to ``RngState.for_served(seed, seq)``.
        """
        ledger = state.ledger.apply(event, state.catalog)
        if isinstance(event, ServedEvent):
            rng = RngState.for_served(state.seed, ledger.event_count)
            return replace(state, ledger=ledger, rng=rng)
        return replace(state, ledger=ledger)

    def recommend(
        self, state: RandomState, n: int, diversity: float
    ) -> tuple[list[Scored], RandomState]:
        """Return up to ``n`` uniformly sampled unseen items with score ``0.0``."""
        _check_k("n", n)
        if isinstance(diversity, bool) or not 0.0 <= float(diversity) <= 1.0:
            raise ValueError(f"diversity must be in [0, 1], got {diversity!r}")
        pool = _candidates(state)
        take = min(n, pool.size)
        gen = state.rng.generator()
        chosen = gen.choice(pool, size=take, replace=False) if take else pool[:0]
        reason = "random baseline: uniform sample of unseen items (score is not meaningful)"
        recs = [
            Scored(
                item_id=state.catalog.item_ids[int(i)],
                score=0.0,
                reasoning=reason,
                tags=_RANDOM_PARTS,
                slot=SelectionSlot.EXPLORE,
            )
            for i in chosen
        ]
        return recs, replace(state, rng=RngState.from_generator(gen))

    def profile(self, state: RandomState) -> TasteProfile:
        """Return the ledger summary with zero facets."""
        led = state.ledger
        return TasteProfile(
            strategy=_NAME,
            facets=(),
            liked_item_ids=led.liked,
            disliked_item_ids=led.disliked,
            removed_item_ids=led.removed,
            interaction_count=led.interaction_count,
            exploration=led.exploration,
            notes=("random baseline: no taste model, no facets",),
        )

    def diagnostics(self, state: RandomState) -> dict[str, JSONValue]:
        """Lab-mode summary: ledger counts only (the baseline has no model)."""
        led = state.ledger
        return {
            "model": "none (uniform random)",
            "interaction_count": led.interaction_count,
            "seen": len(led.seen),
            "liked": len(led.liked),
            "disliked": len(led.disliked),
            "removed": len(led.removed),
            "unseen_pool": state.catalog.size - len(led.excluded),
            "exploration": led.exploration,
            "event_count": led.event_count,
            "undone": len(led.undone),
        }
