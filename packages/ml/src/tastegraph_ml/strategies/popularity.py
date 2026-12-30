r"""Baseline 1 — ``popularity``: cluster-density prior blended with the centroid of likes.

Implements the definition in ADR-0004 (amendment 2026-12-29, "Definition of ``popularity``").
ABO has no sales, rating or traffic signal, so "popularity" is a **proxy**, and Lab mode / the
eval report must call it "density prior (cluster size) + centroid of likes".

Model
=====

1. **Density prior.** ``prior(i) = |cluster(i)| / max_k |cluster k|`` in ``(0, 1]``, from
   ``CatalogView.cluster_labels``. Items in dense regions of the embedding space ("what the
   catalog has most of") score high. Computed once per catalog view and cached.
2. **Before the first like** every ranking is by the prior alone, served as a **size-ordered
   round robin over clusters**: the most typical item (highest cosine to the cluster medoid;
   for a cluster without a listed medoid, the L2-normalized centroid stands in) of the
   largest cluster, then of the 2nd largest, ..., then every cluster's 2nd most typical item,
   and so on (ties by catalog order). This is the "best seller of each category, biggest
   category first" analogue. Ranking every item of the largest cluster first (the original
   tie-break) walked one cluster item by item and never escaped it without a like (review
   finding ML-1). ``score`` and ``prior`` are unchanged, so is the reasoning text.
3. **After at least one like**

   .. math::  \mathrm{score}(i) = (1-\beta)\,\cos(x_i, \hat c_+) + \beta\,\mathrm{prior}(i)

   where ``c+`` is the L2-normalized centroid of the ledger's ``liked`` embeddings (swipe /
   feed likes and saves, pair ``both``, grid picks) and ``beta = 0.2`` (**Proposed**). Dislikes and
   strict left/right outcomes are deliberately ignored: the baseline is pairwise-blind.

Selection
=========

``swipe`` / ``grid`` / ``feed`` serve the top unseen items by the current ranking; ``pair``
serves the top two unseen items of *different* clusters (the second-best overall if every
remaining item shares one cluster). Every slot is ``exploit`` except that one slot in ten is
``explore``: the slot whose global position (items already seen + position in this call) is
``== 9 (mod 10)`` gets a uniformly random unseen item. Using the global position makes the
1-in-10 rate hold even for ``k = 1`` swipe calls.

Recommendations
===============

Unseen, non-removed items ranked by the current score, re-ranked by plain MMR with
``lambda = 1 - diversity`` (Carbonell & Goldstein 1998), so ``diversity = 0`` is the pure ranking.
Each recommendation after the first like lists up to three nearest liked items.

The baseline has **no facets**: facet edits are no-ops (kept in the ledger history so that
``undo`` can target them); ``set_exploration`` is recorded but does not change the fixed
1-in-10 exploration rate.
"""

from __future__ import annotations

import math
import weakref
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, replace
from typing import Any, ClassVar, Self

import numpy as np

from tastegraph_ml.catalog import CatalogView
from tastegraph_ml.ledger import InteractionLedger
from tastegraph_ml.score_parts import score_part_tags
from tastegraph_ml.serialization import JSONValue, RngState, StrategyState, require_keys
from tastegraph_ml.strategies._common import (
    F64,
    I64,
    catalog_stats,
    check_count,
    check_diversity,
    excluded_mask,
    mmr,
    nearest_rows,
    params_from_dict,
)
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

__all__ = ["PopularityParams", "PopularityState", "PopularityStrategy", "density_prior"]

_NAME = "popularity"
_NEAREST_LIKES = 3


@dataclass(frozen=True, slots=True)
class PopularityParams:
    """Hyperparameters of :class:`PopularityStrategy` (**Proposed**; a baseline, never tuned).

    Attributes:
        beta: Weight of the density prior once the user has liked something (ADR-0004: 0.2).
        explore_every: Every ``explore_every``-th global slot is a uniform explore pick.
        shortlist: Head of the ranking that MMR considers.
    """

    beta: float = 0.2
    explore_every: int = 10
    shortlist: int = 200

    def __post_init__(self) -> None:
        if isinstance(self.beta, bool) or not isinstance(self.beta, int | float):
            raise ValueError(f"beta must be a number, got {self.beta!r}")
        if not (math.isfinite(self.beta) and 0.0 <= self.beta <= 1.0):
            raise ValueError(f"beta must be in [0, 1], got {self.beta!r}")
        object.__setattr__(self, "beta", float(self.beta))
        for name in ("explore_every", "shortlist"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be an int >= 1, got {value!r}")

    def to_dict(self) -> dict[str, JSONValue]:
        """Encode as a JSON-compatible dict."""
        return dict(asdict(self))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PopularityParams:
        """Decode :meth:`to_dict` output strictly."""
        values = params_from_dict(data, asdict(cls()), what="popularity.params")
        return cls(**values)  # type: ignore[arg-type]


@dataclass(frozen=True, eq=False)
class _Prior:
    prior: F64  # (N,) in (0, 1]
    order: I64  # all rows: (rank in cluster asc, prior desc, cos to medoid desc, row asc)


_PRIORS: weakref.WeakKeyDictionary[CatalogView, _Prior] = weakref.WeakKeyDictionary()


def _prior(catalog: CatalogView) -> _Prior:
    cached = _PRIORS.get(catalog)
    if cached is not None:
        return cached
    stats = catalog_stats(catalog)
    labels = catalog.cluster_labels
    x = catalog.embeddings
    prior = stats.cluster_size.astype(np.float64) / float(stats.largest_cluster)
    anchor = np.zeros(catalog.size, dtype=np.float64)
    for cluster in np.unique(labels).tolist():
        rows = np.flatnonzero(labels == cluster)
        medoid = stats.cluster_medoid.get(int(cluster))
        if medoid is not None:
            ref = x[medoid].astype(np.float64)
        else:
            ref = x[rows].astype(np.float64).mean(axis=0)
            norm = float(np.linalg.norm(ref))
            ref = ref / norm if norm > 1e-12 else ref
        anchor[rows] = x[rows].astype(np.float64) @ ref
    rows_all = np.arange(catalog.size, dtype=np.int64)
    # Rank of each item inside its cluster by typicality (0 = closest to the medoid).
    within = np.empty(catalog.size, dtype=np.int64)
    for cluster in np.unique(labels).tolist():
        rows = np.flatnonzero(labels == cluster)
        ranked = rows[np.lexsort((rows, -anchor[rows]))]
        within[ranked] = np.arange(ranked.size, dtype=np.int64)
    # Round robin: within-cluster rank first, then larger clusters, then typicality, then row.
    order = np.lexsort((rows_all, -anchor, -prior, within)).astype(np.int64)
    result = _Prior(prior=prior, order=order)
    _PRIORS[catalog] = result
    return result


def density_prior(catalog: CatalogView) -> F64:
    """Return the cluster-density prior ``|cluster(i)| / max_k |cluster k|`` (read-only copy)."""
    return _prior(catalog).prior.copy()


@dataclass(frozen=True, kw_only=True, eq=False)
class PopularityState(StrategyState):
    """State of :class:`PopularityStrategy`: the ledger, the frozen params and the RNG."""

    STRATEGY: ClassVar[str] = _NAME
    SCHEMA_VERSION: ClassVar[int] = 1

    ledger: InteractionLedger = field(default_factory=InteractionLedger)
    params: PopularityParams = field(default_factory=PopularityParams)

    @property
    def event_count(self) -> int:
        """Number of log events applied (tracked by the ledger)."""
        return self.ledger.event_count

    def _payload(self) -> dict[str, JSONValue]:
        return {"ledger": self.ledger.to_dict(), "params": self.params.to_dict()}

    @classmethod
    def _from_payload(
        cls, payload: Mapping[str, Any], *, catalog: CatalogView, seed: int, rng: RngState
    ) -> Self:
        require_keys(payload, {"ledger", "params"}, what="popularity.payload")
        ledger = InteractionLedger.from_dict(payload["ledger"])
        for item_id in (*ledger.seen, *ledger.removed, *ledger.liked):
            catalog.index_of(item_id)
        params = PopularityParams.from_dict(payload["params"])
        return cls(catalog=catalog, seed=seed, rng=rng, ledger=ledger, params=params)


@dataclass(frozen=True, eq=False)
class _Ranking:
    score: F64  # (N,)
    order: I64  # every row, best first
    liked_rows: I64
    centroid: F64 | None


def _ranking(state: PopularityState) -> _Ranking:
    cat = state.catalog
    pri = _prior(cat)
    liked = state.ledger.liked
    if not liked:
        empty = np.zeros(0, dtype=np.int64)
        return _Ranking(score=pri.prior, order=pri.order, liked_rows=empty, centroid=None)
    rows = np.asarray(sorted(cat.index_of(i) for i in liked), dtype=np.int64)
    mean = cat.embeddings[rows].astype(np.float64).mean(axis=0)
    norm = float(np.linalg.norm(mean))
    centroid = mean / norm if norm > 1e-12 else mean
    beta = state.params.beta
    cos = (cat.embeddings @ centroid.astype(np.float32)).astype(np.float64)
    score = (1.0 - beta) * cos + beta * pri.prior
    # Ties: the prior order (prior, cos to medoid, row) is the secondary key.
    rank_in_prior = np.empty(cat.size, dtype=np.int64)
    rank_in_prior[pri.order] = np.arange(cat.size, dtype=np.int64)
    order = np.lexsort((rank_in_prior, -score)).astype(np.int64)
    return _Ranking(score=score, order=order, liked_rows=rows, centroid=centroid)


def _reason(state: PopularityState, rk: _Ranking, row: int, prefix: str) -> str:
    cat = state.catalog
    cluster = int(cat.cluster_labels[row])
    size = int(catalog_stats(cat).cluster_size[row])
    prior = float(_prior(cat).prior[row])
    if rk.centroid is None:
        return (
            f"{prefix}: density prior {prior:.2f} (cluster {cluster} holds {size} items); "
            "popularity proxy, no likes yet"
        )
    cos = float(cat.embeddings[row].astype(np.float64) @ rk.centroid)
    return (
        f"{prefix}: cos {cos:.2f} to the centroid of your {rk.liked_rows.size} likes, blended "
        f"with density prior {prior:.2f} (beta {state.params.beta:g})"
    )


class PopularityStrategy:
    """Popularity-proxy baseline (name ``"popularity"``); see the module docstring."""

    def __init__(self, **params: Any) -> None:
        self.params = PopularityParams(**params)

    @property
    def name(self) -> str:
        """The registry name, ``"popularity"``."""
        return _NAME

    def init_state(self, catalog: CatalogView, seed: int) -> PopularityState:
        """Create an empty state over ``catalog`` with ``PCG64(seed)``."""
        return PopularityState(
            catalog=catalog, seed=seed, rng=RngState.from_seed(seed), params=self.params
        )

    def select_next(
        self, state: PopularityState, mode: InteractionMode, k: int
    ) -> tuple[Selection, PopularityState]:
        """Top unseen items by the current ranking (pairs: top two of different clusters)."""
        mode = InteractionMode(mode)
        check_count("k", k)
        cat = state.catalog
        rk = _ranking(state)
        available = ~excluded_mask(cat, state.ledger.excluded)
        gen = state.rng.generator()
        slot_base = len(state.ledger.seen)
        every = state.params.explore_every
        want = 2 * k if mode is InteractionMode.PAIR else k
        if mode is InteractionMode.PAIR:
            want = min(want, int(available.sum()) - int(available.sum()) % 2)
        labels = cat.cluster_labels
        out: list[SelectedItem] = []
        cursor = 0
        order = rk.order
        for j in range(want):
            if not available.any():
                break
            explore = (slot_base + j) % every == every - 1
            if explore:
                pool = np.flatnonzero(available)
                row = int(pool[int(gen.integers(pool.size))])
                reason = (
                    f"explore: uniform pick from {pool.size} unseen items "
                    f"(1 slot in {every} is random)"
                )
                slot = SelectionSlot.EXPLORE
            else:
                while not available[order[cursor]]:
                    cursor += 1
                row = int(order[cursor])
                if mode is InteractionMode.PAIR and j % 2 == 1:
                    left_cluster = int(labels[cat.index_of(out[-1].item_id)])
                    rest = order[cursor:]
                    ok = rest[available[rest] & (labels[rest] != left_cluster)]
                    if ok.size:
                        row = int(ok[0])
                reason = _reason(state, rk, row, "exploit")
                if mode is InteractionMode.PAIR and j % 2 == 1:
                    reason += "; best item from a different cluster than the other side"
                slot = SelectionSlot.EXPLOIT
            available[row] = False
            out.append(
                SelectedItem(
                    item_id=cat.item_ids[row],
                    reasoning=reason,
                    slot=slot,
                    score=float(rk.score[row]),
                )
            )
        selection = Selection(mode=mode, strategy=_NAME, items=tuple(out))
        return selection, replace(state, rng=RngState.from_generator(gen))

    def update(self, state: PopularityState, event: InteractionEvent) -> PopularityState:
        """Record ``event`` in the ledger (facet edits are no-ops: the baseline has no facets).

        A ``served`` event also re-keys the RNG to ``RngState.for_served(seed, seq)``.
        """
        ledger = state.ledger.apply(event, state.catalog)
        if isinstance(event, ServedEvent):
            rng = RngState.for_served(state.seed, ledger.event_count)
            return replace(state, ledger=ledger, rng=rng)
        return replace(state, ledger=ledger)

    def recommend(
        self, state: PopularityState, n: int, diversity: float
    ) -> tuple[list[Scored], PopularityState]:
        """Unseen items by the current score, MMR re-ranked with ``lambda = 1 - diversity``.

        Deterministic (no randomness), so the returned state is ``state`` itself.
        """
        check_count("n", n)
        lam = 1.0 - check_diversity(diversity)
        cat = state.catalog
        rk = _ranking(state)
        available = ~excluded_mask(cat, state.ledger.excluded)
        order = rk.order[available[rk.order]]
        picks = mmr(cat.embeddings, order, rk.score, n, lam, shortlist=state.params.shortlist)
        recs: list[Scored] = []
        for row in picks.tolist():
            near = nearest_rows(cat.embeddings, row, rk.liked_rows, _NEAREST_LIKES)
            reason = _reason(state, rk, row, "exploit")
            if lam < 1.0:
                reason += f"; MMR lambda={lam:.2f}"
            score = float(rk.score[row])
            prior_part = (
                score if rk.centroid is None else state.params.beta * float(_prior(cat).prior[row])
            )
            parts = {"similarity": score - prior_part, "popularity_prior": prior_part}
            recs.append(
                Scored(
                    item_id=cat.item_ids[row],
                    score=score,
                    reasoning=reason,
                    because_item_ids=tuple(cat.item_ids[r] for r, _ in near),
                    tags=score_part_tags(parts),
                )
            )
        return recs, state

    def profile(self, state: PopularityState) -> TasteProfile:
        """The ledger summary with zero facets."""
        led = state.ledger
        return TasteProfile(
            strategy=_NAME,
            facets=(),
            liked_item_ids=led.liked,
            disliked_item_ids=led.disliked,
            removed_item_ids=led.removed,
            interaction_count=led.interaction_count,
            exploration=led.exploration,
            notes=(
                "popularity proxy: density prior (cluster size) + centroid of likes; "
                "not real-world popularity",
                f"beta (prior weight after the first like) = {state.params.beta:g}",
            ),
        )

    def diagnostics(self, state: PopularityState) -> dict[str, JSONValue]:
        """Lab-mode summary: ranking mode, like count, prior statistics."""
        led = state.ledger
        cat = state.catalog
        stats = catalog_stats(cat)
        return {
            "model": "density prior (cluster size) + centroid of likes (popularity proxy)",
            "ranking": "prior only" if not led.liked else "centroid of likes + prior",
            "beta": state.params.beta,
            "explore_every": state.params.explore_every,
            "liked": len(led.liked),
            "disliked_ignored": len(led.disliked),
            "interaction_count": led.interaction_count,
            "seen": len(led.seen),
            "removed": len(led.removed),
            "unseen_pool": cat.size - len(led.excluded),
            "clusters": int(np.unique(cat.cluster_labels).size),
            "largest_cluster": stats.largest_cluster,
            "exploration": led.exploration,
            "event_count": led.event_count,
            "undone": len(led.undone),
        }
