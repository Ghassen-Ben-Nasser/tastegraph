"""A tiny deterministic two-facet strategy registered as ``multifacet`` for the API tests.

It reuses the random baseline for selection and the shared ledger, and adds what the API needs
to exercise multi-facet behaviour: two facets (``f1`` = liked items at even positions, ``f2`` =
odd positions, once two items are liked), mute / unmute / boost applied from the observation
list (unknown facet ids are no-ops, as the protocol requires), recommendations tagged with their
facet and additive score parts (``reasons``).

:func:`use_facet_double` swaps it into the registry under ``multifacet`` and restores the
previous registration afterwards, so the real strategy (once ``tastegraph_ml`` registers it) is
never affected outside the test.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import ClassVar

from tastegraph_ml import registry
from tastegraph_ml.serialization import JSONValue
from tastegraph_ml.strategies.random_baseline import RandomState, RandomStrategy
from tastegraph_ml.types import (
    BoostFacetEvent,
    Facet,
    MuteFacetEvent,
    Scored,
    SelectionSlot,
    TasteProfile,
    UnmuteFacetEvent,
)

NAME = "multifacet"


@dataclass(frozen=True, slots=True)
class ScoredWithParts(Scored):
    """A ``Scored`` that reports additive score parts (what ``Scored.reasons`` will carry)."""

    reasons: tuple[tuple[str, float], ...] = ()


@dataclass(frozen=True, kw_only=True, eq=False)
class FacetDoubleState(RandomState):
    """Same payload as the random baseline, registered under ``multifacet``."""

    STRATEGY: ClassVar[str] = NAME
    SCHEMA_VERSION: ClassVar[int] = 1


class FacetDoubleStrategy(RandomStrategy):
    """Two facets over the liked items; see the module docstring."""

    @property
    def name(self) -> str:
        """The registry name."""
        return NAME

    def init_state(self, catalog, seed):  # type: ignore[no-untyped-def]
        base = super().init_state(catalog, seed)
        return FacetDoubleState(catalog=catalog, seed=seed, rng=base.rng)

    def _edits(self, state: RandomState) -> tuple[set[str], dict[str, float]]:
        muted: set[str] = set()
        boost = {"f1": 1.0, "f2": 1.0}
        for _, event in state.ledger.history:
            if isinstance(event, MuteFacetEvent) and event.facet_id in boost:
                muted.add(event.facet_id)
            elif isinstance(event, UnmuteFacetEvent):
                muted.discard(event.facet_id)
            elif isinstance(event, BoostFacetEvent) and event.facet_id in boost:
                boost[event.facet_id] *= event.factor
        return muted, boost

    def _groups(self, state: RandomState) -> dict[str, tuple[str, ...]]:
        liked = state.ledger.liked
        if len(liked) < 2:
            return {}
        return {"f1": liked[0::2], "f2": liked[1::2]}

    def profile(self, state: RandomState) -> TasteProfile:
        """Two facets once two items are liked."""
        base = super().profile(state)
        muted, boost = self._edits(state)
        groups = self._groups(state)
        total = sum(len(v) for v in groups.values()) or 1
        facets = tuple(
            Facet(
                facet_id=fid,
                weight=len(items) / total,
                confidence=min(1.0, len(items) / 4),
                supporting_interactions=len(items),
                representative_item_ids=items[:3],
                muted=fid in muted,
                boost=boost[fid],
                label=f"test facet {fid}",
            )
            for fid, items in groups.items()
        )
        return replace(base, strategy=NAME, facets=facets)

    def recommend(self, state, n, diversity):  # type: ignore[no-untyped-def]
        recs, new_state = super().recommend(state, n, diversity)
        muted, _ = self._edits(state)
        facet_ids = [f for f in self._groups(state) if f not in muted] or [None]
        out = [
            ScoredWithParts(
                item_id=r.item_id,
                score=1.0 - i / max(1, len(recs)),
                reasoning=f"test double: rank {i + 1}",
                because_item_ids=state.ledger.liked[:2],
                facet_id=facet_ids[i % len(facet_ids)],
                slot=SelectionSlot.EXPLOIT,
                reasons=(("similarity", 0.75), ("exploration", 0.25)),
            )
            for i, r in enumerate(recs)
        ]
        return out, new_state

    def diagnostics(self, state: RandomState) -> dict[str, JSONValue]:
        """Facet count on top of the baseline's counters."""
        return {**super().diagnostics(state), "facets": len(self._groups(state))}


@contextmanager
def use_facet_double() -> Iterator[None]:
    """Register the double as ``multifacet`` for the duration of the block."""
    registry.available()  # make sure the built-ins are registered before we swap anything
    original = registry._REGISTRY.get(NAME)
    registry.register(NAME, FacetDoubleStrategy, FacetDoubleState, replace=True)
    try:
        yield
    finally:
        if original is not None:
            registry._REGISTRY[NAME] = original
        else:
            registry.unregister(NAME)
