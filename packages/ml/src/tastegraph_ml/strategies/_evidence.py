"""Observation rows of the Bayesian strategies, folded from the ledger's observation list.

Shared by ``bayes_bt``, ``multifacet`` and ``hybrid``; not part of the public API. The rules
follow the ADR-0004 evidence table (weights are the :class:`EvidenceWeights`):

========================  =========================================================================
Event                     Rows
========================  =========================================================================
swipe like / dislike      one **absolute** verdict ``(item, y = 1 / 0, c = 1)``. Absolute verdicts
                          are per item and the latest one wins (as in the ledger), so the
                          profile's liked / disliked lists and the posterior always agree
swipe skip                none; it clears the item's absolute verdict (ledger: latest wins)
feed like/dislike/save    absolute ``c = 1 / 1 / save_weight``
pair left / right         one **comparison** ``winner > loser`` with ``c = pair_weight``
pair both / neither       absolute ``y = 1 / 0`` on both items with ``c = weak_weight``
any pair                  dropped entirely if either item had been removed *before* it (the
                          ledger's rule, so ``ledger.liked`` and the positive rows agree)
grid                      picked: absolute ``y = 1``, ``c = 1``. With ``grid_pairwise`` and at
                          least one pick: a comparison ``picked > unpicked`` with
                          ``c = unpicked_weight / n_picked`` for every (picked, unpicked) pair
                          (ADR-0004's ablation alternative, normalized so each unpicked cell
                          carries ``unpicked_weight`` in total, as in the ADR table). With no
                          pick ("none of these"), or without
                          ``grid_pairwise``: every unpicked cell gets an **implicit** ``y = 0``
                          with ``c = unpicked_weight``, which never overrides an explicit verdict
                          (and is overridden by a later one)
remove_item               every row touching an item in ``ledger.removed`` is dropped, whenever
                          the evidence arrived (so "like, then remove" equals "never liked")
facet edits               collected in order for the strategy (mute / unmute / boost)
========================  =========================================================================

Rows are emitted in a canonical order (absolute verdicts by catalog row, comparisons by
``(winner, loser, weight)``), so the same *set* of evidence gives a bit-identical design matrix
regardless of the order it arrived in.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from tastegraph_ml.catalog import CatalogView
from tastegraph_ml.ledger import InteractionLedger
from tastegraph_ml.strategies._common import F64, I64
from tastegraph_ml.strategies._posterior import FeatureSpace
from tastegraph_ml.types import (
    BoostFacetEvent,
    FeedEvent,
    FeedVerdict,
    GridEvent,
    InteractionEvent,
    MuteFacetEvent,
    PairEvent,
    PairOutcome,
    RemoveItemEvent,
    SwipeEvent,
    SwipeVerdict,
    UnmuteFacetEvent,
)

__all__ = ["Comparison", "EvidenceWeights", "FoldedEvidence", "Verdict", "design", "fold"]


@dataclass(frozen=True, slots=True)
class EvidenceWeights:
    """Row weights ``c`` per event type (ADR-0004; all **Proposed**)."""

    pair_weight: float = 1.0
    weak_weight: float = 0.5
    unpicked_weight: float = 0.25
    save_weight: float = 1.5
    grid_pairwise: bool = True


@dataclass(frozen=True, slots=True)
class Verdict:
    """An absolute verdict on one catalog row.

    Attributes:
        row: Catalog row.
        y: 1 (positive) or 0 (negative).
        weight: Row weight ``c``.
        order: Index in ``ledger.history`` of the event that set it (later = more recent).
        explicit: False for an implicit unpicked-grid negative.
    """

    row: int
    y: int
    weight: float
    order: int
    explicit: bool = True


@dataclass(frozen=True, slots=True)
class Comparison:
    """A relative verdict ``winner > loser`` with weight ``weight`` set at history ``order``."""

    winner: int
    loser: int
    weight: float
    order: int


@dataclass(frozen=True, eq=False)
class FoldedEvidence:
    """Every observation row derivable from a ledger, plus the facet edits.

    Attributes:
        verdicts: Absolute verdicts in catalog-row order (one per row at most).
        comparisons: Relative verdicts in canonical ``(winner, loser, weight, order)`` order.
        facet_edits: ``(history index, event)`` of every mute / unmute / boost, in order.
        support: Number of history events that still contribute at least one row.
    """

    verdicts: tuple[Verdict, ...]
    comparisons: tuple[Comparison, ...]
    facet_edits: tuple[tuple[int, InteractionEvent], ...]
    support: int

    @property
    def positives(self) -> tuple[Verdict, ...]:
        """Positive verdicts, oldest first (by the history index of the verdict)."""
        return tuple(sorted((v for v in self.verdicts if v.y == 1), key=lambda v: v.order))

    @property
    def negatives(self) -> tuple[Verdict, ...]:
        """Negative verdicts in catalog-row order."""
        return tuple(v for v in self.verdicts if v.y == 0)

    @property
    def positive_rows(self) -> I64:
        """Rows with a positive verdict, ascending (equals ``ledger.liked`` as a set)."""
        return np.asarray([v.row for v in self.verdicts if v.y == 1], dtype=np.int64)

    @property
    def negative_rows(self) -> I64:
        """Rows with a negative verdict (explicit or implicit), ascending."""
        return np.asarray([v.row for v in self.verdicts if v.y == 0], dtype=np.int64)

    @property
    def mass(self) -> float:
        """Total row weight ``sum c`` (absolute + relative)."""
        return float(sum(v.weight for v in self.verdicts) + sum(c.weight for c in self.comparisons))

    @property
    def positive_mass(self) -> float:
        """Weight of the positive absolute verdicts."""
        return float(sum(v.weight for v in self.verdicts if v.y == 1))

    def facet_state(self, facet_id: str) -> tuple[bool, float]:
        """``(muted, boost)`` of ``facet_id`` after the edits (unknown ids: unmuted, 1.0)."""
        muted, boost = False, 1.0
        for _, ev in self.facet_edits:
            match ev:
                case MuteFacetEvent(facet_id=fid) if fid == facet_id:
                    muted = True
                case UnmuteFacetEvent(facet_id=fid) if fid == facet_id:
                    muted = False
                case BoostFacetEvent(facet_id=fid, factor=factor) if fid == facet_id:
                    boost *= factor
                case _:
                    pass
        return muted, boost


def fold(  # noqa: PLR0912, PLR0915 (one branch per event kind)
    ledger: InteractionLedger, catalog: CatalogView, weights: EvidenceWeights
) -> FoldedEvidence:
    """Fold ``ledger.history`` into rows (see the module docstring). Pure and deterministic."""
    removed = {catalog.index_of(i) for i in ledger.removed}
    removed_so_far: set[int] = set()  # the ledger drops a pair outright if an item was removed
    absolute: dict[int, Verdict] = {}
    comps: list[Comparison] = []
    edits: list[tuple[int, InteractionEvent]] = []

    def put(row: int, y: int, weight: float, order: int, *, explicit: bool = True) -> None:
        if row in removed:
            return
        if not explicit and row in absolute:
            return  # an implicit negative never overrides an earlier verdict
        absolute[row] = Verdict(row, y, weight, order, explicit)

    def compare(winner: int, loser: int, weight: float, order: int) -> None:
        if winner not in removed and loser not in removed:
            comps.append(Comparison(winner, loser, weight, order))

    for order, (_, ev) in enumerate(ledger.history):
        match ev:
            case SwipeEvent(item_id=item_id, verdict=verdict):
                row = catalog.index_of(item_id)
                if verdict is SwipeVerdict.SKIP:
                    absolute.pop(row, None)
                else:
                    put(row, int(verdict is SwipeVerdict.LIKE), 1.0, order)
            case FeedEvent(item_id=item_id, verdict=verdict):
                row = catalog.index_of(item_id)
                if verdict is FeedVerdict.DISLIKE:
                    put(row, 0, 1.0, order)
                else:
                    put(row, 1, weights.save_weight if verdict is FeedVerdict.SAVE else 1.0, order)
            case PairEvent(left_id=left_id, right_id=right_id, outcome=outcome):
                left, right = catalog.index_of(left_id), catalog.index_of(right_id)
                if left in removed_so_far or right in removed_so_far:
                    continue
                if outcome is PairOutcome.LEFT:
                    compare(left, right, weights.pair_weight, order)
                elif outcome is PairOutcome.RIGHT:
                    compare(right, left, weights.pair_weight, order)
                else:
                    y = int(outcome is PairOutcome.BOTH)
                    put(left, y, weights.weak_weight, order)
                    put(right, y, weights.weak_weight, order)
            case GridEvent(shown_ids=shown, picked_ids=picked):
                picked_rows = [catalog.index_of(i) for i in picked]
                picked_set = set(picked)
                unpicked_rows = [catalog.index_of(i) for i in shown if i not in picked_set]
                for row in picked_rows:
                    put(row, 1, 1.0, order)
                if weights.grid_pairwise and picked_rows:
                    # Normalized per grid (MLR-05): each unpicked cell carries unpicked_weight
                    # in total, split over the picks, as in the ADR-0004 table.
                    share = weights.unpicked_weight / len(picked_rows)
                    for winner in picked_rows:
                        for loser in unpicked_rows:
                            compare(winner, loser, share, order)
                else:
                    for row in unpicked_rows:
                        put(row, 0, weights.unpicked_weight, order, explicit=False)
            case MuteFacetEvent() | UnmuteFacetEvent() | BoostFacetEvent():
                edits.append((order, ev))
            case RemoveItemEvent(item_id=item_id):
                removed_so_far.add(catalog.index_of(item_id))
            case _:
                pass  # set_exploration (ledger)

    verdicts = tuple(absolute[r] for r in sorted(absolute))
    comparisons = tuple(sorted(comps, key=lambda c: (c.winner, c.loser, c.weight, c.order)))
    contributing = {v.order for v in verdicts} | {c.order for c in comparisons}
    return FoldedEvidence(
        verdicts=verdicts,
        comparisons=comparisons,
        facet_edits=tuple(edits),
        support=len(contributing),
    )


def design(
    space: FeatureSpace,
    verdicts: tuple[Verdict, ...] | list[Verdict],
    comparisons: tuple[Comparison, ...] | list[Comparison],
    verdict_weights: F64 | None = None,
) -> tuple[F64, F64, F64]:
    """Build ``(X, y, c)`` for :func:`~tastegraph_ml.strategies._posterior.fit_laplace`.

    Unary rows ``[z_i; 1]`` come first (in the order given), then pairwise rows
    ``[z_w - z_l; 0]`` with ``y = 1``. ``verdict_weights`` overrides the verdict weights (used by
    ``multifacet`` for responsibility-weighted negatives).
    """
    d = space.dim
    n_u, n_p = len(verdicts), len(comparisons)
    x = np.zeros((n_u + n_p, d + 1), dtype=np.float64)
    y = np.ones(n_u + n_p, dtype=np.float64)
    c = np.empty(n_u + n_p, dtype=np.float64)
    if n_u:
        rows = np.asarray([v.row for v in verdicts], dtype=np.int64)
        x[:n_u, :d] = space.z[rows]
        x[:n_u, d] = 1.0
        y[:n_u] = [v.y for v in verdicts]
        c[:n_u] = [v.weight for v in verdicts] if verdict_weights is None else verdict_weights
    if n_p:
        win = np.asarray([cp.winner for cp in comparisons], dtype=np.int64)
        lose = np.asarray([cp.loser for cp in comparisons], dtype=np.int64)
        x[n_u:, :d] = space.z[win] - space.z[lose]
        c[n_u:] = [cp.weight for cp in comparisons]
    return x, y, c
