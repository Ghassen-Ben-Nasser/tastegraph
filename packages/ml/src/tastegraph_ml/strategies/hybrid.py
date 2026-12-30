r"""Hybrid v2 — ``hybrid``: ``bayes_bt`` ranks, ``multifacet`` allocates (Phase 3).

Why a v2
========

The Phase 2 hybrid routed recommendations, the profile and most selections to ``multifacet``
(C), so on held-out users it behaved like C (G2 NDCG@24 within 0.002 of C) while ``bayes_bt``
(B) ranked clearly better and C recovered more of a multi-modal user's tastes. v2 keeps each
component where the evaluation found it strong:

* **ranking = B.** Every exploit recommendation is ordered by B's global Laplace posterior
  (posterior-mean utility, the same object ``bayes_bt`` ranks with), and its ``score`` is B's
  moderated ``P(like)``;
* **facets, profile and slots = C.** C's facets (online DP-means over the likes, the penalised
  split / merge, per-facet posteriors) decide *how many* slots each taste gets
  (``weight x confidence x boost``, 0 when muted) and *where* they come from: facet ``k``'s
  slots are filled from its **region**, the candidates whose nearest facet centroid is ``mu_k``.
  The profile and the editable facets are C's.

Recommendations (``recommend``)
===============================

* No like yet: ``rocchio_mmr`` ("Rocchio early", as in v1).
* Likes but no slot-holding facet yet: ``bayes_bt``'s own list (``rank_single``), no facet id.
* Otherwise ``round(n s_rec)`` Thompson wildcards from B's posterior (all slots if every facet
  is muted) and the exploit slots split across facets by largest remainder on C's allocation,
  interleaved by smooth weighted round-robin (:func:`~tastegraph_ml.strategies.multi_facet.
  fill_facet_slots`). Inside facet ``k``'s region the relevance is

  ``rel_k(i) = (1 - beta) mm(u_B(i)) + beta mm(u_k(i))``

  with ``mm`` the min-max normalisation over the region, ``u_B`` B's posterior-mean utility and
  ``u_k`` facet ``k``'s. ``beta`` = ``facet_blend`` (default **0.5**, chosen on the tuning split;
  0 = pure B ranking). The best remaining item by MMR (``lambda = 1 - diversity``) takes the slot.
* ``score_parts`` (``Scored.tags``): ``taste_match`` + ``uncertainty`` of B's ``P(like)``.

Selection (``select_next``)
===========================

=====================  ====================================================================
Call                   Routed to
=====================  ====================================================================
pair                   ``bayes_bt`` (max-EIG pairs on the global posterior), as in v1
swipe / grid / feed    ``multifacet`` when ``facet_selection`` (C's per-facet Thompson cards,
                       facet-split grids, new-facet wildcards), else ``bayes_bt``. Chosen on
                       the tuning split (see ADR-0004 amendment 2026-12-30, Phase 3)
=====================  ====================================================================

Selection items keep the sub-strategy's slot; their reasoning is prefixed with the stage
(``"[stage 2 - bayes_bt] ..."``) so Lab mode shows which component chose them. ``bayes_bt``'s
single facet ``f0`` is never exposed: its items carry no facet id, and facet edits reach only C.

Hyperparameters: the three sub-strategies' parameter sets plus ``facet_blend`` and
``facet_selection``, frozen into the state at ``init_state``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from functools import cached_property
from typing import Any, ClassVar, Self

import numpy as np

from tastegraph_ml.catalog import CatalogView
from tastegraph_ml.errors import SerializationError
from tastegraph_ml.labels import LabelVocabulary
from tastegraph_ml.ledger import InteractionLedger
from tastegraph_ml.score_parts import score_part_tags
from tastegraph_ml.serialization import JSONValue, RngState, StrategyState, require_keys
from tastegraph_ml.strategies._common import (
    F64,
    I64,
    check_count,
    check_diversity,
    nearest_rows,
    ranked,
)
from tastegraph_ml.strategies._picker import minmax
from tastegraph_ml.strategies.bayes_bt import (
    BayesBTStrategy,
    BayesParams,
    BayesState,
    ItemAttributes,
    explore_positions,
    in_coverage,
    mmr_relevance,
    posterior_diagnostics,
    rank_single,
    recommend_candidates,
    recommendation_share,
    temperature,
    thompson_wildcards,
)
from tastegraph_ml.strategies.multi_facet import (
    FacetSet,
    MultiFacetParams,
    MultiFacetState,
    MultiFacetStrategy,
    fill_facet_slots,
    largest_remainder,
)
from tastegraph_ml.strategies.rocchio_mmr import RocchioMMRStrategy, RocchioParams, RocchioState
from tastegraph_ml.types import (
    InteractionEvent,
    InteractionMode,
    Scored,
    SelectedItem,
    Selection,
    SelectionSlot,
    ServedEvent,
    TasteProfile,
    is_facet_edit,
)

__all__ = ["HybridParams", "HybridState", "HybridStrategy", "facet_regions"]

_NAME = "hybrid"
_NEAREST_LIKES = 3
_DEFAULT_BLEND = 0.5
"""Default ``facet_blend`` (tuning split, ADR-0004 amendment 2026-12-30, Phase 3)."""
_DEFAULT_FACET_SELECTION = True
"""Default ``facet_selection`` (same amendment)."""


@dataclass(frozen=True, slots=True)
class HybridParams:
    """The sub-strategies' hyperparameters (each validated by its own class) plus v2's own.

    Attributes:
        bayes: ``bayes_bt`` parameters (the ranking posterior and the pairs).
        multifacet: ``multifacet`` parameters (facets, slots, profile).
        rocchio: ``rocchio_mmr`` parameters (the no-like-yet list).
        facet_blend: ``beta`` in ``rel_k = (1 - beta) mm(u_B) + beta mm(u_k)`` (0 = B only).
        facet_selection: Swipe / grid / feed selections from ``multifacet`` (True) or
            ``bayes_bt`` (False).
    """

    bayes: BayesParams = field(default_factory=BayesParams)
    multifacet: MultiFacetParams = field(default_factory=MultiFacetParams)
    rocchio: RocchioParams = field(default_factory=RocchioParams)
    facet_blend: float = _DEFAULT_BLEND
    facet_selection: bool = _DEFAULT_FACET_SELECTION

    def __post_init__(self) -> None:
        fb = self.facet_blend
        if isinstance(fb, bool) or not isinstance(fb, int | float) or not 0.0 <= fb <= 1.0:
            raise ValueError(f"facet_blend must be a number in [0, 1], got {fb!r}")
        object.__setattr__(self, "facet_blend", float(fb))
        if not isinstance(self.facet_selection, bool):
            raise ValueError(f"facet_selection must be a bool, got {self.facet_selection!r}")

    def to_dict(self) -> dict[str, JSONValue]:
        """Encode as a JSON-compatible dict."""
        return {
            "bayes": self.bayes.to_dict(),
            "multifacet": self.multifacet.to_dict(),
            "rocchio": self.rocchio.to_dict(),
            "facet_blend": self.facet_blend,
            "facet_selection": self.facet_selection,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> HybridParams:
        """Decode :meth:`to_dict` output strictly.

        Raises:
            SerializationError: On bad keys or types.
        """
        if not isinstance(data, Mapping):
            raise SerializationError("hybrid.params: expected an object")
        require_keys(
            data,
            {"bayes", "multifacet", "rocchio", "facet_blend", "facet_selection"},
            what="hybrid.params",
        )
        blend = data["facet_blend"]
        if isinstance(blend, bool) or not isinstance(blend, int | float):
            raise SerializationError("hybrid.params.facet_blend: expected a number")
        if not isinstance(data["facet_selection"], bool):
            raise SerializationError("hybrid.params.facet_selection: expected a boolean")
        try:
            return cls(
                bayes=BayesParams.from_dict(data["bayes"]),
                multifacet=MultiFacetParams.from_dict(data["multifacet"]),
                rocchio=RocchioParams.from_dict(data["rocchio"]),
                facet_blend=float(blend),
                facet_selection=data["facet_selection"],
            )
        except ValueError as exc:
            raise SerializationError(f"hybrid.params: {exc}") from exc


@dataclass(frozen=True, kw_only=True, eq=False)
class HybridState(StrategyState):
    """State of :class:`HybridStrategy`: one ledger, the sub-parameters and the RNG."""

    STRATEGY: ClassVar[str] = _NAME
    SCHEMA_VERSION: ClassVar[int] = 3  # 2: min_facet_mass; 3: v2 (facet_blend, facet_selection,
    # multifacet facet_penalty)

    ledger: InteractionLedger = field(default_factory=InteractionLedger)
    params: HybridParams = field(default_factory=HybridParams)

    @property
    def event_count(self) -> int:
        """Number of log events applied (tracked by the ledger)."""
        return self.ledger.event_count

    @cached_property
    def _evidence_ledger(self) -> InteractionLedger:
        """The ledger without facet edits: hybrid facet ids belong to ``multifacet`` only, so a
        mute / boost must not reach ``bayes_bt``'s or ``rocchio_mmr``'s own facet ``f0``."""
        kept = tuple(obs for obs in self.ledger.history if not is_facet_edit(obs[1]))
        return replace(self.ledger, history=kept)

    @cached_property
    def bayes(self) -> BayesState:
        """The ``bayes_bt`` view of the ledger (same seed and RNG; no facet edits)."""
        return BayesState(
            catalog=self.catalog,
            seed=self.seed,
            rng=self.rng,
            ledger=self._evidence_ledger,
            params=self.params.bayes,
        )

    @cached_property
    def multifacet(self) -> MultiFacetState:
        """The ``multifacet`` view of the ledger (same seed and RNG)."""
        return MultiFacetState(
            catalog=self.catalog,
            seed=self.seed,
            rng=self.rng,
            ledger=self.ledger,
            params=self.params.multifacet,
        )

    @cached_property
    def rocchio(self) -> RocchioState:
        """The ``rocchio_mmr`` view of the ledger (same seed and RNG; no facet edits)."""
        return RocchioState(
            catalog=self.catalog,
            seed=self.seed,
            rng=self.rng,
            ledger=self._evidence_ledger,
            params=self.params.rocchio,
        )

    @property
    def stage(self) -> str:
        """``"1 coverage"`` until the coverage exit, then ``"2-3 active + facets"``."""
        if in_coverage(self.multifacet.evidence, self.params.multifacet.coverage_mass):
            return "1 coverage"
        return "2-3 active pairs + facets"

    def _payload(self) -> dict[str, JSONValue]:
        return {"ledger": self.ledger.to_dict(), "params": self.params.to_dict()}

    @classmethod
    def _from_payload(
        cls, payload: Mapping[str, Any], *, catalog: CatalogView, seed: int, rng: RngState
    ) -> Self:
        require_keys(payload, {"ledger", "params"}, what="hybrid.payload")
        ledger = InteractionLedger.from_dict(payload["ledger"])
        for item_id in (*ledger.seen, *ledger.removed):
            catalog.index_of(item_id)
        params = HybridParams.from_dict(payload["params"])
        return cls(catalog=catalog, seed=seed, rng=rng, ledger=ledger, params=params)


def _tagged(items: tuple[SelectedItem, ...], tag: str) -> tuple[SelectedItem, ...]:
    return tuple(replace(it, reasoning=f"{tag} {it.reasoning}") for it in items)


class HybridStrategy:
    """Hybrid v2: ``bayes_bt`` ranks, ``multifacet`` allocates (name ``"hybrid"``).

    Args:
        bayes: Keyword arguments for :class:`BayesParams`.
        multifacet: Keyword arguments for :class:`MultiFacetParams`.
        rocchio: Keyword arguments for :class:`RocchioParams`.
        facet_blend: ``beta`` of the in-region relevance (0 = ``bayes_bt`` only).
        facet_selection: Swipe / grid / feed from ``multifacet`` (True) or ``bayes_bt``.
        item_attributes: Optional item metadata for facet labels.
        label_vocabulary: Optional zero-shot text-probe vocabulary for facet labels.
    """

    def __init__(
        self,
        bayes: Mapping[str, Any] | None = None,
        multifacet: Mapping[str, Any] | None = None,
        rocchio: Mapping[str, Any] | None = None,
        *,
        facet_blend: float = _DEFAULT_BLEND,
        facet_selection: bool = _DEFAULT_FACET_SELECTION,
        item_attributes: ItemAttributes | None = None,
        label_vocabulary: LabelVocabulary | None = None,
    ) -> None:
        self.params = HybridParams(
            bayes=BayesParams(**dict(bayes or {})),
            multifacet=MultiFacetParams(**dict(multifacet or {})),
            rocchio=RocchioParams(**dict(rocchio or {})),
            facet_blend=facet_blend,
            facet_selection=facet_selection,
        )
        self._bayes = BayesBTStrategy(
            item_attributes=item_attributes, label_vocabulary=label_vocabulary
        )
        self._multifacet = MultiFacetStrategy(
            item_attributes=item_attributes, label_vocabulary=label_vocabulary
        )
        self._rocchio = RocchioMMRStrategy()

    @property
    def name(self) -> str:
        """The registry name, ``"hybrid"``."""
        return _NAME

    def init_state(self, catalog: CatalogView, seed: int) -> HybridState:
        """Create an empty state over ``catalog`` with ``PCG64(seed)``."""
        return HybridState(
            catalog=catalog, seed=seed, rng=RngState.from_seed(seed), params=self.params
        )

    def select_next(
        self, state: HybridState, mode: InteractionMode, k: int
    ) -> tuple[Selection, HybridState]:
        """Pairs from B; swipe / grid / feed from C or B (``facet_selection``)."""
        mode = InteractionMode(mode)
        check_count("k", k)
        coverage = state.stage.startswith("1")
        if mode is InteractionMode.PAIR or not state.params.facet_selection:
            sel, sub_b = self._bayes.select_next(state.bayes, mode, k)
            if coverage:
                tag = "[stage 1 coverage - bayes_bt]"
            elif mode is InteractionMode.PAIR:
                tag = "[stage 2 - bayes_bt]"
            elif mode is InteractionMode.GRID:
                tag = "[stage 3 - bayes_bt]"
            else:
                tag = "[bayes_bt]"
            # B's single facet f0 is not a hybrid facet: B's items are chosen for no facet.
            items = tuple(replace(it, facet_id=None) for it in _tagged(sel.items, tag))
            rng = sub_b.rng
        else:
            sel_c, sub_c = self._multifacet.select_next(state.multifacet, mode, k)
            if mode is InteractionMode.FEED:
                tag = "[multifacet]"
            elif coverage:
                tag = "[stage 1 coverage - multifacet]"
            elif mode is InteractionMode.GRID:
                tag = "[stage 3 - multifacet]"
            else:
                tag = "[multifacet]"
            items = _tagged(sel_c.items, tag)
            rng = sub_c.rng
        return Selection(mode=mode, strategy=_NAME, items=items), replace(state, rng=rng)

    def update(self, state: HybridState, event: InteractionEvent) -> HybridState:
        """Record ``event`` in the shared ledger (``served`` re-keys the RNG)."""
        ledger = state.ledger.apply(event, state.catalog)
        if isinstance(event, ServedEvent):
            rng = RngState.for_served(state.seed, ledger.event_count)
            return replace(state, ledger=ledger, rng=rng)
        return replace(state, ledger=ledger)

    def recommend(
        self, state: HybridState, n: int, diversity: float
    ) -> tuple[list[Scored], HybridState]:
        """B-ranked recommendations in C's facet slots; Rocchio before the first like."""
        check_count("n", n)
        lam = 1.0 - check_diversity(diversity)
        sub = state.multifacet
        if not sub.evidence.positives:
            recs, _ = self._rocchio.recommend(state.rocchio, n, diversity)
            tagged = [
                replace(r, reasoning=f"[rocchio_mmr, no likes yet] {r.reasoning}", facet_id=None)
                for r in recs
            ]
            return tagged, state  # rocchio_mmr uses no randomness
        gen = state.rng.generator()
        recs = self._rank(state, n, lam, gen)
        return recs, replace(state, rng=RngState.from_generator(gen))

    def _rank(
        self, state: HybridState, n: int, lam: float, gen: np.random.Generator
    ) -> list[Scored]:
        """The v2 list: B's posterior ranks inside C's facet regions (module docstring)."""
        sub = state.multifacet
        fs = sub.facets
        cat = state.catalog
        post = state.bayes.posterior
        pc = state.params.multifacet
        ledger = sub.ledger
        if not fs.facets:
            share = recommendation_share(state.params.bayes, ledger.exploration, False, 1.0)
            return rank_single(
                cat,
                state.bayes.ledger,
                state.bayes.evidence,
                post,
                state.params.bayes,
                n=n,
                lam=lam,
                share=share,
                gen=gen,
                facet_id=None,
                tag="[bayes_bt, no facet yet] ",
            )
        candidates = recommend_candidates(cat, ledger, sub.evidence, pc.exclude_seen)
        total = min(n, candidates.size)
        if fs.active:
            share = recommendation_share(pc, ledger.exploration, False, 1.0)
            n_explore = min(total, round(total * share))
        else:
            n_explore = total
        counts = largest_remainder(fs.allocation, total - n_explore)
        u_b = post.utility().astype(np.float64)
        heads, rels = facet_regions(
            cat, fs, candidates, u_b, blend=state.params.facet_blend, shortlist=pc.shortlist
        )
        chosen, taken = fill_facet_slots(cat, heads, rels, counts, lam)
        pool = ranked(u_b, candidates)
        pool = pool[~taken[pool]]
        # Review RV3-03: exploit slots come only from active facets' regions, so they can run
        # short (muted large facets, a large ``n``). The shortfall is topped up with wildcards
        # (as when every facet is muted), so the list is ``min(n, candidates)`` long. With no
        # shortfall this is ``n_explore``: unchanged lists and RNG draws.
        n_wild = total - len(chosen)
        wild = thompson_wildcards(
            cat,
            post,
            pool,
            liked_rows=sub.evidence.positive_rows,
            count=n_wild,
            gen=gen,
            tau=temperature(pc, ledger.exploration),
        )
        rows = np.asarray([r for r, _ in chosen] + [r for r, _ in wild], dtype=np.int64)
        probs = post.like_probability(rows) if rows.size else np.zeros(0)
        prob_of = {int(r): float(q) for r, q in zip(rows, probs, strict=True)}
        parts = post.score_parts(rows)
        positions = explore_positions(len(chosen) + len(wild), len(wild))
        chosen_iter = iter(chosen)
        wild_iter = iter(wild)
        alloc = fs.allocation
        out: list[Scored] = []
        for pos in range(len(chosen) + len(wild)):
            if pos in positions:
                row, reason = next(wild_iter)
                out.append(
                    Scored(
                        item_id=cat.item_ids[row],
                        score=prob_of[row],
                        reasoning=f"[hybrid: bayes_bt wildcard] {reason}; "
                        f"P(like) {prob_of[row]:.2f}",
                        tags=score_part_tags(parts[row]),
                        slot=SelectionSlot.EXPLORE,
                    )
                )
                continue
            row, j = next(chosen_iter)
            f = fs.facets[j]
            label = self._multifacet.label(sub, f)
            name = f"facet {f.facet_id}" + (f" ({label})" if label else "")
            near = nearest_rows(cat.embeddings, row, f.members, _NEAREST_LIKES)
            plural = "s" if len(near) > 1 else ""
            reason = (
                f"[hybrid: bayes_bt ranks, multifacet slots] {name}, "
                f"{alloc[j] / alloc.sum():.0%} of slots: ranked by the bayes_bt posterior among "
                f"the pieces closest to this facet; because you liked {len(near)} similar "
                f"piece{plural} in it (nearest cos {near[0][1]:.2f}); P(like) {prob_of[row]:.2f}"
            )
            if lam < 1.0:
                reason += f"; MMR lambda={lam:.2f}"
            out.append(
                Scored(
                    item_id=cat.item_ids[row],
                    score=prob_of[row],
                    reasoning=reason,
                    because_item_ids=tuple(cat.item_ids[r] for r, _ in near),
                    facet_id=f.facet_id,
                    tags=score_part_tags(parts[row]),
                    slot=SelectionSlot.EXPLOIT,
                )
            )
        return out

    def profile(self, state: HybridState) -> TasteProfile:
        """C's multi-facet profile, labelled ``hybrid``."""
        prof = self._multifacet.profile(state.multifacet, strategy=_NAME)
        selection = "multifacet" if state.params.facet_selection else "bayes_bt"
        notes = (
            "hybrid v2: recommendations ranked by the bayes_bt posterior inside each facet's "
            "region; facets, their share of slots and this profile come from multifacet",
            f"selections: pairs from bayes_bt (max expected information), swipes / grid / feed "
            f"from {selection}",
            *prof.notes,
        )
        return replace(prof, notes=notes)

    def diagnostics(self, state: HybridState) -> dict[str, JSONValue]:
        """Stage plus the ``bayes_bt`` and ``multifacet`` summaries (no RNG)."""
        b = posterior_diagnostics(state.bayes, state.params.bayes)
        c = self._multifacet.diagnostics(state.multifacet)
        sel = "multifacet" if state.params.facet_selection else "bayes_bt"
        if not state.multifacet.evidence.positives:
            rec = "rocchio_mmr"
        elif state.multifacet.facets.facets:
            rec = "bayes_bt ranking in multifacet facet slots"
        else:
            rec = "bayes_bt"
        return {
            "model": "hybrid v2: bayes_bt ranks, multifacet facets allocate the slots",
            "stage": state.stage,
            "facet_blend": state.params.facet_blend,
            "routing": {
                "swipe": sel,
                "pair": "bayes_bt",
                "grid": sel,
                "feed": sel,
                "recommend": rec,
            },
            "bayes": b,
            "multifacet": {k: v for k, v in c.items() if k != "model"},
        }


def facet_regions(
    catalog: CatalogView,
    facets: FacetSet,
    candidates: I64,
    utility: F64,
    *,
    blend: float,
    shortlist: int,
) -> tuple[list[I64], list[F64]]:
    """Per facet: its region's head ranked by ``rel_k`` and the MMR relevance over that head.

    A candidate belongs to the region of its nearest facet centroid (cosine; ties to the older
    facet, muted facets included, so a muted taste's region gives no slots to the others).
    ``rel_k = (1 - blend) mm(utility) + blend mm(u_k)``, min-max over the region; the head is
    the top ``shortlist`` of the region (ties: lower row first).
    """
    k = len(facets.facets)
    if candidates.size == 0:
        return [np.zeros(0, dtype=np.int64)] * k, [np.zeros(catalog.size)] * k
    cents = np.vstack([f.centroid for f in facets.facets])
    owner = np.argmax(catalog.embeddings[candidates].astype(np.float64) @ cents.T, axis=1)
    heads: list[I64] = []
    rels: list[F64] = []
    for j, f in enumerate(facets.facets):
        region = candidates[owner == j]
        rel = np.zeros(catalog.size)
        if region.size:
            score = (1.0 - blend) * minmax(utility[region])
            if blend > 0.0:
                u_k = f.posterior.utility().astype(np.float64)
                score = score + blend * minmax(u_k[region])
            rel[region] = score
        order = ranked(rel, region)
        heads.append(order[:shortlist])
        rels.append(mmr_relevance(rel, order, shortlist))
    return heads, rels
