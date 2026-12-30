r"""Hybrid — ``hybrid``: coverage, then B's active pairs, then C's facets (the brief's hybrid).

How it composes the other strategies
====================================

The hybrid keeps **one** ledger (the observation list) and derives three read-only views of it,
each a pure function of the same history:

* a ``rocchio_mmr`` state (:class:`~tastegraph_ml.strategies.rocchio_mmr.RocchioState`),
* a ``bayes_bt`` state (:class:`~tastegraph_ml.strategies.bayes_bt.BayesState`, the global
  Laplace posterior), and
* a ``multifacet`` state (:class:`~tastegraph_ml.strategies.multi_facet.MultiFacetState`, the
  facets and their per-facet posteriors),

all sharing the hybrid's seed and RNG. Each call is routed to one of them:

=====================  ====================================================================
Call                   Routed to / why
=====================  ====================================================================
``select_next`` swipe  ``multifacet``. Stage 1 is the shared coverage rule (k-medoids
                       medoids, farthest first) until the evidence mass reaches
                       ``coverage_mass`` with at least one like; after that C's per-facet
                       Thompson cards and new-facet wildcards
``select_next`` pair   ``bayes_bt``: Stage 2 is active learning on the *global* posterior
                       (max-EIG pairs, BALD). One likelihood absorbs swipes, pairs,
                       both / neither and grid picks; the global posterior is the best
                       calibrated object to query, while C's facet posteriors each see only a
                       slice of the evidence
``select_next`` grid   ``multifacet``: Stage 3 splits the cells across facets (exploit) plus
                       an uncertainty cell and wildcards
``select_next`` feed   ``multifacet``
``recommend``          ``multifacet`` once at least one facet exists (facet-interleaved slots
                       with MMR and wildcards); before the first like, ``rocchio_mmr`` ("Rocchio
                       early"): with only dislikes, a centroid-minus-dislikes ranking is a
                       sturdier cold start than a posterior fitted to negatives alone
``profile``            ``multifacet`` (multiple editable facets; ``strategy = "hybrid"``)
facet edits            ``multifacet`` facet ids (``rocchio_mmr``'s ``f0`` / ``bayes_bt``'s
                       ``f0`` are not exposed, so editing ``f0`` is a no-op)
``diagnostics``        stage + the B summary + the C summary
=====================  ====================================================================

Why this composition: Stage 1 needs breadth, which a coverage rule gives without a model;
Stage 2 needs informative questions, which needs a posterior with calibrated uncertainty (B);
recommendations and the profile need to keep distinct aesthetics apart, which is C's job. The
eval harness decides whether it actually wins (the brief: "expected winner, but prove it").

The selection items keep the sub-strategy's slot and facet id; their reasoning is prefixed with
the stage (``"[stage 2 - bayes_bt] ..."``) so Lab mode shows which component chose them.

Hyperparameters are the three sub-strategies' parameter sets, frozen into the state at
``init_state``. ``bayes`` and ``multifacet`` share the evidence weights; by default they are the
defaults of the two strategies.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from functools import cached_property
from typing import Any, ClassVar, Self

from tastegraph_ml.catalog import CatalogView
from tastegraph_ml.errors import SerializationError
from tastegraph_ml.labels import LabelVocabulary
from tastegraph_ml.ledger import InteractionLedger
from tastegraph_ml.serialization import JSONValue, RngState, StrategyState, require_keys
from tastegraph_ml.strategies._common import check_count, check_diversity
from tastegraph_ml.strategies.bayes_bt import (
    BayesBTStrategy,
    BayesParams,
    BayesState,
    ItemAttributes,
    in_coverage,
    posterior_diagnostics,
)
from tastegraph_ml.strategies.multi_facet import (
    MultiFacetParams,
    MultiFacetState,
    MultiFacetStrategy,
)
from tastegraph_ml.strategies.rocchio_mmr import RocchioMMRStrategy, RocchioParams, RocchioState
from tastegraph_ml.types import (
    InteractionEvent,
    InteractionMode,
    Scored,
    SelectedItem,
    Selection,
    ServedEvent,
    TasteProfile,
    is_facet_edit,
)

__all__ = ["HybridParams", "HybridState", "HybridStrategy"]

_NAME = "hybrid"


@dataclass(frozen=True, slots=True)
class HybridParams:
    """The sub-strategies' hyperparameters (each validated by its own class)."""

    bayes: BayesParams = field(default_factory=BayesParams)
    multifacet: MultiFacetParams = field(default_factory=MultiFacetParams)
    rocchio: RocchioParams = field(default_factory=RocchioParams)

    def to_dict(self) -> dict[str, JSONValue]:
        """Encode as a JSON-compatible dict."""
        return {
            "bayes": self.bayes.to_dict(),
            "multifacet": self.multifacet.to_dict(),
            "rocchio": self.rocchio.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> HybridParams:
        """Decode :meth:`to_dict` output strictly.

        Raises:
            SerializationError: On bad keys or types.
        """
        if not isinstance(data, Mapping):
            raise SerializationError("hybrid.params: expected an object")
        require_keys(data, {"bayes", "multifacet", "rocchio"}, what="hybrid.params")
        return cls(
            bayes=BayesParams.from_dict(data["bayes"]),
            multifacet=MultiFacetParams.from_dict(data["multifacet"]),
            rocchio=RocchioParams.from_dict(data["rocchio"]),
        )


@dataclass(frozen=True, kw_only=True, eq=False)
class HybridState(StrategyState):
    """State of :class:`HybridStrategy`: one ledger, the sub-parameters and the RNG."""

    STRATEGY: ClassVar[str] = _NAME
    SCHEMA_VERSION: ClassVar[int] = 2  # 2: multifacet params gained min_facet_mass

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
    """Coverage -> B's EIG pairs -> C's facets (name ``"hybrid"``).

    Args:
        bayes: Keyword arguments for :class:`BayesParams`.
        multifacet: Keyword arguments for :class:`MultiFacetParams`.
        rocchio: Keyword arguments for :class:`RocchioParams`.
        item_attributes: Optional item metadata for facet labels.
        label_vocabulary: Optional zero-shot text-probe vocabulary for facet labels.
    """

    def __init__(
        self,
        bayes: Mapping[str, Any] | None = None,
        multifacet: Mapping[str, Any] | None = None,
        rocchio: Mapping[str, Any] | None = None,
        item_attributes: ItemAttributes | None = None,
        label_vocabulary: LabelVocabulary | None = None,
    ) -> None:
        self.params = HybridParams(
            bayes=BayesParams(**dict(bayes or {})),
            multifacet=MultiFacetParams(**dict(multifacet or {})),
            rocchio=RocchioParams(**dict(rocchio or {})),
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
        """Route to C (swipe / grid / feed) or B (pair); see the module docstring."""
        mode = InteractionMode(mode)
        check_count("k", k)
        coverage = state.stage.startswith("1")
        if mode is InteractionMode.PAIR:
            sel, sub_b = self._bayes.select_next(state.bayes, mode, k)
            tag = "[stage 1 coverage - bayes_bt]" if coverage else "[stage 2 - bayes_bt]"
            # B's single facet f0 is not a hybrid facet: the pair is chosen for no facet.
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
        """C's facet-interleaved recommendations; Rocchio before the first like."""
        check_count("n", n)
        lam = 1.0 - check_diversity(diversity)
        sub = state.multifacet
        # Before the first like: Rocchio. After it, C's ranking, which itself falls back to the
        # global posterior while no cluster holds slots yet (MLR-04 candidates).
        if not sub.evidence.positives:
            recs, _ = self._rocchio.recommend(state.rocchio, n, diversity)
            tagged = [
                replace(r, reasoning=f"[rocchio_mmr, no likes yet] {r.reasoning}", facet_id=None)
                for r in recs
            ]
            return tagged, state  # rocchio_mmr uses no randomness
        gen = state.rng.generator()
        recs = self._multifacet.rank(sub, n, lam, gen, tag="[multifacet] ")
        return recs, replace(state, rng=RngState.from_generator(gen))

    def profile(self, state: HybridState) -> TasteProfile:
        """C's multi-facet profile, labelled ``hybrid``."""
        prof = self._multifacet.profile(state.multifacet, strategy=_NAME)
        notes = (
            "hybrid: Stage 1 coverage, Stage 2 bayes_bt EIG pairs on the global posterior, "
            "Stage 3 + recommendations from multifacet facets",
            *prof.notes,
        )
        return replace(prof, notes=notes)

    def diagnostics(self, state: HybridState) -> dict[str, JSONValue]:
        """Stage plus the ``bayes_bt`` and ``multifacet`` summaries (no RNG)."""
        b = posterior_diagnostics(state.bayes, state.params.bayes)
        c = self._multifacet.diagnostics(state.multifacet)
        return {
            "model": "hybrid: coverage -> bayes_bt EIG pairs -> multifacet facets",
            "stage": state.stage,
            "routing": {
                "swipe": "multifacet",
                "pair": "bayes_bt",
                "grid": "multifacet",
                "feed": "multifacet",
                "recommend": "multifacet" if state.multifacet.evidence.positives else "rocchio_mmr",
            },
            "bayes": b,
            "multifacet": {k: v for k, v in c.items() if k != "model"},
        }
