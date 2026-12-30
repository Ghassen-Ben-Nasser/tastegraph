r"""Strategy A — ``rocchio_mmr``: a Rocchio taste vector with MMR-diversified recommendations.

The model (Rocchio 1971)
========================

The user's taste is one vector ``q`` in the **served embedding space** (``CatalogView.embeddings``,
L2-normalized rows ``x_i``). Every piece of evidence gives an item a signed weight ``w_i``
(positive = like-ish, negative = dislike-ish; see the evidence table below), and

.. math::

    q \;=\; \frac{\alpha\,\kappa\,q_0 \;+\; \beta \sum_{w_i>0} w_i\,x_i
              \;-\; \gamma \sum_{w_i<0} |w_i|\,x_i
              \;+\; c \sum_{(w,l)} (x_w - x_l)}{\kappa + \sum_i |w_i| + c\,P}

where ``q_0`` is the L2-normalized catalog centroid (the "average item", the prior query),
``kappa`` (``prior_mass``) is its pseudo-evidence mass, and the last term holds the ``P``
strict left/right pair outcomes (winner ``w``, loser ``l``), each with weight ``c``
(``pair_weight_total``, the Bradley-Terry row weight of ADR-0004). A pair is **relative**
evidence: it moves ``q`` along the difference ``x_w - x_l`` and is applied symmetrically,
outside ``beta`` / ``gamma``, so it never counts as a like of the winner (review finding ML-2).

Without pairs, writing ``W+``/``W-`` for the positive / negative evidence mass and ``m+``/``m-``
for the weighted means of the liked / disliked embeddings, this is exactly Rocchio's three terms
(pairs add ``c P / Z`` times the mean difference vector, and ``c P`` to ``Z``)

.. math::

    q = \alpha' q_0 + \beta' \,m_+ - \gamma' \,m_-, \qquad
    \alpha' = \tfrac{\alpha\kappa}{Z},\
    \beta' = \tfrac{\beta W_+}{Z},\
    \gamma' = \tfrac{\gamma W_-}{Z},\
    Z = \kappa + W_+ + W_-

i.e. ``q = alpha*q0 + beta*mean(liked) - gamma*mean(disliked)`` with each group's coefficient
scaled by its share of the evidence. Two reasons for the shared normalizer instead of the textbook
per-group ``1/|D_r|``:

1. **The prior fades.** ``q0`` acts like ``kappa`` pseudo-observations: it decides the ranking
   before any evidence and is outweighed after a few swipes.
2. **Monotonicity is guaranteed.** With a shared normalizer, one new like of ``x`` changes the
   direction of ``q`` by ``+c*x`` (``c > 0``), and ``cos(q + c x, x)`` is non-decreasing in
   ``c``. So every like rotates ``q`` toward the item and every dislike away from it. With
   per-group means that is false: a like moves ``m+`` toward ``x`` but ``q`` toward
   ``alpha q0 - gamma m- + beta x``, which can point away from ``x``. The property tests check it.

Because ``q`` is a weighted sum over a *set* of items, it is invariant to the order of the
evidence, as long as no item receives two conflicting absolute verdicts (then the latest wins,
like the ledger). Sums run over items in catalog order, so equal evidence gives bit-equal
``q``.

Why the embedding space and not the PCA space
---------------------------------------------

Rocchio ranks by cosine to ``q``, and the served embeddings are L2-normalized for exactly that
(ADR-0002). Exact numpy scoring of ``N x D`` is cheap: ADR-0003 measured p95 0.80 ms at
10kx768. ``CatalogView.reduced`` (PCA) exists to condition model B's posterior; truncating it
for a mean-vector method would only lose information. Mean-centering the space (which would
remove the shared "is a product photo" component) is not implemented and was never ablated.

How each event becomes evidence (ADR-0004 weights)
--------------------------------------------------

A like that replaces an earlier save (``1.5 -> 1.0``) is a downgrade of that item's weight.

==========================  ===================================================================
Event                       Signed weight(s); effective influence relative to a like = weight
                            x ``beta`` (positive) or x ``gamma`` (negative) with the defaults
                            ``beta = 1``, ``gamma = 0.25``
==========================  ===================================================================
swipe like / dislike        ``+1`` / ``-1`` (effective ``1`` / ``-0.25``; absolute: the latest
                            absolute verdict on an item replaces the earlier one, as in the
                            ledger)
swipe skip                  none; the item's absolute verdict is cleared (ledger: latest
                            verdict wins) and it is never re-shown
pair left / right           ``c * (x_w - x_l)`` with ``c = pair_weight_total = 1.0`` (the BT
                            row's weight), added to ``q`` outside ``beta`` / ``gamma``. Relative
                            only: the winner is *not* a like (no ``because`` links, no
                            representative, no "liked cluster", no exit from coverage), the
                            loser is not a dislike, and the items' absolute verdicts are kept
pair both / neither         ``+0.5`` / ``-0.5`` on each item (absolute; effective ``0.5`` /
                            ``-0.125``)
grid picked / unpicked      ``+1`` / ``-0.25`` (effective ``1`` / ``-0.0625``); an implicit
                            unpicked negative never overrides an explicit verdict, and any
                            later explicit verdict overrides it
feed like / dislike / save  ``+1`` / ``-1`` / ``+1.5`` (effective ``1`` / ``-0.25`` / ``1.5``)
remove_item                 every weight touching the item is dropped (pairs included); later
                            evidence on it is ignored, so "like then remove" equals "remove"
mute / unmute / boost       facet ``f0`` only (other ids are no-ops); see "Edits"
set_exploration             ledger only (exploration share, see below)
undo                        the ledger drops the target from ``history``; the evidence is
                            re-derived from what remains (exact)
served                      no evidence; re-keys the RNG
==========================  ===================================================================

The evidence is re-derived from ``InteractionLedger.history`` (the observation list) on first
use after every update, so ``remove_item`` and ``undo`` are exact by construction.

Selection (``select_next``)
===========================

* **Coverage (stage 1).** While the evidence mass is below ``coverage_mass`` (6 swipes'
  worth) or nothing is liked yet, swipe and pair selections are coverage picks: the medoid
  of an *unvisited* k-medoids cluster (``CatalogView.medoid_indices``; a cluster is visited
  once any of its items was shown). The first pick is random; after that the medoid farthest
  from everything shown wins (max cosine to the shown set is smallest). Once every cluster is
  visited it falls back to greedy farthest-point (k-center) traversal over all unseen items
  (Gonzalez 1985), a 2-approximation for max-min dispersion. It is not a DPP MAP (that
  maximizes a log-det volume, a different objective); both merely prefer items far from those
  already chosen.
* **Exploit / explore.** Afterwards each slot is an *explore* slot with probability
  ``s = explore_min + (explore_max - explore_min)*exploration``, divided by the facet boost
  (1 when the facet is muted). Explore slots use the coverage rule above ("explore: medoid of
  unvisited cluster 12"). Exploit slots take the unseen item with the best cosine to ``q``,
  MMR-penalized against items already in the same batch (``batch_lambda``).
* **Pair.** Coverage phase: two coverage picks. Otherwise the left item is the top unseen
  candidate and the right is a *near-competitor*: the shortlist item maximizing
  ``cos(q, b) - pair_penalty*cos(a, b)`` (close in taste score, different in look), so the
  answer says which direction the user prefers. With probability ``s`` the competitor is an
  explore pick instead. Left/right order is randomized (position bias). The competitor's slot
  is ``uncertainty`` for the protocol, but for ``rocchio_mmr`` it is a heuristic proxy: the
  method has no posterior, so it is not an expected-information-gain pick like model B's.
* **Grid.** ``round(k*s)`` explore cells (at least one when ``k >= 2`` and ``s > 0``), the rest
  exploit cells chosen by MMR with ``grid_lambda``; cells are shuffled. In the coverage phase
  every cell is a coverage pick.
* **Feed.** Like swipe, without the coverage phase.

Seen or removed items (``InteractionLedger.excluded``) are never selected.

Recommendations (``recommend``)
===============================

Score ``rel_i = cos(x_i, q)``. Candidates exclude removed items, items with negative net weight,
and (with ``exclude_seen``, the default) every item already seen. Exploit slots are chosen by
MMR (Carbonell & Goldstein 1998) with ``lambda = 1 - diversity`` over a ``shortlist`` of the top
candidates; ``diversity = 0`` therefore returns the pure relevance ranking. A share
``rec_explore_max*exploration / boost`` of the slots (all of them when the facet is muted) are
**wildcards**: the best-scoring item of a cluster that has no likes yet, one per cluster
(if every cluster has a like: the items least similar to any like among the top ``shortlist``
candidates), interleaved at evenly spaced positions. Each exploit item carries
``because_item_ids``: up to three liked items nearest to it.

Profile, confidence and edits
=============================

One facet, ``f0`` (the taste vector), with weight 1. Its representatives are the liked items
closest to ``q``. ``supporting_interactions`` counts the evidence events that still contribute
weight. **Confidence** is ``E / (E + confidence_half_mass)`` where ``E = Σ|w_i|`` is the
evidence mass: 0 with no evidence, 0.5 after 8 full-weight swipes (Proposed default; it
measures how much evidence there is, not whether it is consistent). Edits:
``mute_facet("f0")`` turns every selection and recommendation slot into exploration;
``unmute_facet`` reverses it; ``boost_facet`` multiplies the boost, which divides the
exploration share ("more of this"); ``set_exploration`` sets the slider. All edits live in the
ledger history, so ``undo`` reverses them exactly.

Hyperparameters are frozen into the state at ``init_state`` (and persisted), so a stored
session keeps behaving the same even if the defaults change later. All defaults are
**Proposed** and are tuned on tuning users only in Phase 2 (ADR-0007).

References:
    Rocchio, J. J. (1971). Relevance feedback in information retrieval. In G. Salton (ed.),
    *The SMART Retrieval System*, 313-323. Prentice-Hall.
    Carbonell, J. & Goldstein, J. (1998). The use of MMR, diversity-based reranking for
    reordering documents and producing summaries. *Proc. SIGIR 1998*, 335-336.
    Kulesza, A. & Taskar, B. (2012). Determinantal point processes for machine learning.
    *Foundations and Trends in Machine Learning* 5(2-3), 123-286.
    Gonzalez, T. F. (1985). Clustering to minimize the maximum intercluster distance.
    *Theoretical Computer Science* 38, 293-306.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, fields, replace
from functools import cached_property
from typing import Any, ClassVar, Self

import numpy as np

from tastegraph_ml.catalog import CatalogView
from tastegraph_ml.ledger import InteractionLedger
from tastegraph_ml.score_parts import score_part_tags
from tastegraph_ml.serialization import JSONValue, RngState, StrategyState, require_keys
from tastegraph_ml.strategies._common import (
    F32,
    F64,
    I64,
    catalog_stats,
    check_count,
    check_diversity,
    excluded_mask,
    mmr,
    nearest_rows,
    params_from_dict,
    ranked,
)
from tastegraph_ml.types import (
    BoostFacetEvent,
    Facet,
    FeedEvent,
    FeedVerdict,
    GridEvent,
    InteractionEvent,
    InteractionMode,
    MuteFacetEvent,
    PairEvent,
    PairOutcome,
    RemoveItemEvent,
    Scored,
    SelectedItem,
    Selection,
    SelectionSlot,
    ServedEvent,
    SwipeEvent,
    SwipeVerdict,
    TasteProfile,
    UnmuteFacetEvent,
)

__all__ = [
    "FACET_ID",
    "RocchioMMRStrategy",
    "RocchioParams",
    "RocchioState",
    "TasteEvidence",
    "derive_evidence",
]

_NAME = "rocchio_mmr"
FACET_ID = "f0"
"""The single facet id of this strategy (the taste vector)."""

_NEAREST_LIKES = 3
_REPRESENTATIVES = 4


def _finite(name: str, value: float, lo: float, hi: float = math.inf) -> None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{name} must be a number, got {value!r}")
    if not (math.isfinite(value) and lo <= value <= hi):
        raise ValueError(f"{name} must be in [{lo}, {hi}], got {value!r}")


@dataclass(frozen=True, slots=True)
class RocchioParams:
    """Hyperparameters of :class:`RocchioMMRStrategy` (all **Proposed**; none tuned yet).

    Review P4-ML-03: A was never tuned in Phases 2-3 (only the shared exploration default was
    applied to it). The Phase 5 tuning grid (ADR-0007 amendment 2026-12-30, Phase 5) gives A the
    same budget as B / hybrid: ``gamma``, ``prior_mass``, ``pair_weight_total``, the evidence
    weights and its own exploration value.

    Attributes:
        alpha: Weight of the prior query ``q0`` (catalog centroid).
        beta: Weight of positive evidence.
        gamma: Weight of negative evidence (classic Rocchio keeps it well below ``beta``).
        prior_mass: ``kappa``, the pseudo-evidence mass of ``q0`` (> 0).
        pair_weight_total: Weight ``c`` of one left/right outcome's difference vector
            ``x_w - x_l`` (ADR-0004's Bradley-Terry row weight).
        weak_weight: Weight of each item in a pair ``both`` / ``neither``.
        unpicked_weight: Weight of the implicit negative on an unpicked grid cell.
        save_weight: Weight of a feed ``save``.
        coverage_mass: Evidence mass below which swipe / pair stay in the coverage phase.
        confidence_half_mass: Evidence mass at which the facet confidence reaches 0.5.
        explore_min: Selection explore share at exploration 0.
        explore_max: Selection explore share at exploration 1.
        rec_explore_max: Recommendation wildcard share at exploration 1.
        batch_lambda: MMR lambda between exploit cards of one swipe / feed batch.
        grid_lambda: MMR lambda between exploit cells of one grid.
        pair_penalty: Similarity penalty that makes the pair competitor differ from the top item.
        shortlist: Head of the relevance ranking that MMR / competitor search consider.
        exclude_seen: Exclude already-seen items from recommendations.
    """

    alpha: float = 1.0
    beta: float = 1.0
    gamma: float = 0.25
    prior_mass: float = 1.0
    pair_weight_total: float = 1.0
    weak_weight: float = 0.5
    unpicked_weight: float = 0.25
    save_weight: float = 1.5
    coverage_mass: float = 6.0
    confidence_half_mass: float = 8.0
    explore_min: float = 0.1
    explore_max: float = 0.5
    rec_explore_max: float = 0.3
    batch_lambda: float = 0.8
    grid_lambda: float = 0.7
    pair_penalty: float = 0.5
    shortlist: int = 200
    exclude_seen: bool = True

    def __post_init__(self) -> None:
        for name in ("alpha", "beta", "gamma", "coverage_mass", "pair_penalty"):
            _finite(name, getattr(self, name), 0.0)
        for name in (
            "prior_mass",
            "pair_weight_total",
            "weak_weight",
            "unpicked_weight",
            "save_weight",
            "confidence_half_mass",
        ):
            _finite(name, getattr(self, name), 1e-9)
        for name in ("explore_min", "explore_max", "rec_explore_max", "batch_lambda"):
            _finite(name, getattr(self, name), 0.0, 1.0)
        _finite("grid_lambda", self.grid_lambda, 0.0, 1.0)
        if self.explore_min > self.explore_max:
            raise ValueError("explore_min must be <= explore_max")
        if self.beta <= 0.0:
            raise ValueError("beta must be > 0")
        if isinstance(self.shortlist, bool) or not isinstance(self.shortlist, int):
            raise ValueError("shortlist must be an int")
        if self.shortlist < 1:
            raise ValueError("shortlist must be >= 1")
        if not isinstance(self.exclude_seen, bool):
            raise ValueError("exclude_seen must be a bool")
        for f in fields(self):
            value = getattr(self, f.name)
            if f.type == "float" and not isinstance(value, bool):
                object.__setattr__(self, f.name, float(value))

    def to_dict(self) -> dict[str, JSONValue]:
        """Encode as a JSON-compatible dict."""
        return dict(asdict(self))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RocchioParams:
        """Decode :meth:`to_dict` output strictly.

        Raises:
            SerializationError: On bad keys or types.
        """
        defaults = asdict(cls())
        return cls(**params_from_dict(data, defaults, what="rocchio_mmr.params"))  # type: ignore[arg-type]


@dataclass(frozen=True, eq=False)
class TasteEvidence:
    """Evidence derived from a ledger: signed net weights per item and the taste vector.

    Attributes:
        rows: Catalog rows with a non-zero net weight, ascending.
        weights: Signed net weight per row of ``rows``.
        support: Evidence events that still contribute at least one weight.
        comparisons: Left/right pair outcomes that still contribute.
        muted: Whether facet ``f0`` is muted.
        boost: Multiplicative boost of facet ``f0``.
        taste: The taste vector ``q`` (``float64``, ``(D,)``; see the module docstring).
        positive_mass: ``W+`` (absolute verdicts only).
        negative_mass: ``W-`` (absolute verdicts only).
        pair_mass: ``c * P``, the mass of the strict left/right outcomes.
    """

    rows: I64
    weights: F64
    support: int
    comparisons: int
    muted: bool
    boost: float
    taste: F64
    positive_mass: float
    negative_mass: float
    pair_mass: float = 0.0
    components: tuple[tuple[str, F64], ...] = ()
    """The terms of ``taste`` (``prior``, ``likes``, ``dislikes``, ``pairs``), each already divided
    by the shared normalizer, so they add up to ``taste`` (score parts, P2-COR-05)."""

    def score_parts(self, x_row: F32) -> dict[str, float]:
        """``x . q_term / ||q||`` per term of ``q``: additive parts of ``x . unit_taste``."""
        norm = float(np.linalg.norm(self.taste))
        if norm < 1e-12:
            return {name: 0.0 for name, _ in self.components}
        xv = x_row.astype(np.float64)
        return {name: float(xv @ vec) / norm for name, vec in self.components}

    @property
    def mass(self) -> float:
        """Total evidence mass ``E = W+ + W- + c P``."""
        return self.positive_mass + self.negative_mass + self.pair_mass

    @property
    def positive_rows(self) -> I64:
        """Rows with a positive absolute weight (what ``ledger.liked`` means; no pair winners)."""
        return self.rows[self.weights > 0]

    @cached_property
    def unit_taste(self) -> F32:
        """``q / ||q||`` as ``float32`` (zeros if ``q`` vanishes)."""
        norm = float(np.linalg.norm(self.taste))
        if norm < 1e-12:
            return np.zeros(self.taste.shape, dtype=np.float32)
        return (self.taste / norm).astype(np.float32)


def derive_evidence(  # noqa: PLR0912, PLR0915 (one branch per event kind)
    ledger: InteractionLedger, catalog: CatalogView, params: RocchioParams
) -> TasteEvidence:
    """Fold ``ledger.history`` into signed item weights and the taste vector ``q``.

    Pure and deterministic; see the module docstring for the weight of each event.
    """
    p = params
    absolute: dict[int, tuple[float, bool, int]] = {}  # row -> (weight, explicit, event no.)
    pairs: list[tuple[int, int, int]] = []  # (winner, loser, event no.)
    removed: set[int] = set()
    muted = False
    boost = 1.0

    def put(row: int, weight: float, event_no: int, *, explicit: bool = True) -> None:
        if row in removed:
            return
        if not explicit and row in absolute:
            return  # an implicit negative never overrides an earlier verdict
        absolute[row] = (weight, explicit, event_no)

    for no, (_, ev) in enumerate(ledger.history):
        match ev:
            case SwipeEvent(item_id=item_id, verdict=verdict):
                row = catalog.index_of(item_id)
                if verdict is SwipeVerdict.SKIP:
                    absolute.pop(row, None)
                else:
                    put(row, 1.0 if verdict is SwipeVerdict.LIKE else -1.0, no)
            case FeedEvent(item_id=item_id, verdict=verdict):
                weight = {
                    FeedVerdict.LIKE: 1.0,
                    FeedVerdict.DISLIKE: -1.0,
                    FeedVerdict.SAVE: p.save_weight,
                }[verdict]
                put(catalog.index_of(item_id), weight, no)
            case PairEvent(left_id=left_id, right_id=right_id, outcome=outcome):
                left, right = catalog.index_of(left_id), catalog.index_of(right_id)
                if left in removed or right in removed:
                    continue
                if outcome is PairOutcome.LEFT:
                    pairs.append((left, right, no))
                elif outcome is PairOutcome.RIGHT:
                    pairs.append((right, left, no))
                else:
                    sign = 1.0 if outcome is PairOutcome.BOTH else -1.0
                    put(left, sign * p.weak_weight, no)
                    put(right, sign * p.weak_weight, no)
            case GridEvent(shown_ids=shown, picked_ids=picked):
                picked_set = set(picked)
                for item_id in shown:
                    row = catalog.index_of(item_id)
                    if item_id in picked_set:
                        put(row, 1.0, no)
                    else:
                        put(row, -p.unpicked_weight, no, explicit=False)
            case RemoveItemEvent(item_id=item_id):
                row = catalog.index_of(item_id)
                removed.add(row)
                absolute.pop(row, None)
                pairs = [t for t in pairs if row not in (t[0], t[1])]
            case MuteFacetEvent(facet_id=fid) if fid == FACET_ID:
                muted = True
            case UnmuteFacetEvent(facet_id=fid) if fid == FACET_ID:
                muted = False
            case BoostFacetEvent(facet_id=fid, factor=factor) if fid == FACET_ID:
                boost *= factor
            case _:
                pass  # set_exploration (ledger) and facet edits naming another facet

    net: dict[int, float] = {}
    contributing: set[int] = set()
    for row, (weight, _, no) in absolute.items():
        net[row] = net.get(row, 0.0) + weight
        contributing.add(no)
    # Strict pairs: relative evidence along x_w - x_l, kept out of the per-item weights.
    x = catalog.embeddings
    pair_vec = np.zeros(x.shape[1], dtype=np.float64)
    for winner, loser, no in sorted(pairs, key=lambda t: t[2]):
        pair_vec += p.pair_weight_total * (
            x[winner].astype(np.float64) - x[loser].astype(np.float64)
        )
        contributing.add(no)
    pair_mass = p.pair_weight_total * len(pairs)
    rows = np.asarray(sorted(r for r, w in net.items() if w != 0.0), dtype=np.int64)
    weights = np.asarray([net[int(r)] for r in rows], dtype=np.float64)

    pos = weights > 0
    w_pos = float(weights[pos].sum()) if rows.size else 0.0
    w_neg = float(-weights[~pos].sum()) if rows.size else 0.0
    coef = np.where(pos, p.beta * weights, p.gamma * weights)
    denom = p.prior_mass + w_pos + w_neg + pair_mass
    prior_vec = p.alpha * p.prior_mass * catalog_stats(catalog).centroid.astype(np.float64)
    like_vec = np.zeros(x.shape[1], dtype=np.float64)
    dislike_vec = np.zeros(x.shape[1], dtype=np.float64)
    if rows.size:
        emb = catalog.embeddings[rows].astype(np.float64)
        like_vec = coef[pos] @ emb[pos]
        dislike_vec = coef[~pos] @ emb[~pos]
    raw = prior_vec + pair_vec
    if rows.size:
        raw = raw + coef @ catalog.embeddings[rows].astype(np.float64)
    taste = raw / denom
    components = (
        ("prior", prior_vec / denom),
        ("likes", like_vec / denom),
        ("dislikes", dislike_vec / denom),
        ("pairs", pair_vec / denom),
    )
    return TasteEvidence(
        rows=rows,
        weights=weights,
        support=len(contributing),
        comparisons=len(pairs),
        muted=muted,
        boost=boost,
        taste=taste,
        positive_mass=w_pos,
        negative_mass=w_neg,
        pair_mass=pair_mass,
        components=components,
    )


@dataclass(frozen=True, kw_only=True, eq=False)
class RocchioState(StrategyState):
    """State of :class:`RocchioMMRStrategy`: the ledger, the frozen hyperparameters, the RNG.

    The taste evidence is derived from the ledger on first access (:attr:`evidence`) and is
    not serialized: the ledger's observation list is the single source of truth.
    """

    STRATEGY: ClassVar[str] = _NAME
    SCHEMA_VERSION: ClassVar[int] = 2
    """2: pair evidence is a difference vector (``pair_weight_total``); v1 snapshots are
    rebuilt from the event log by the API (ADR-0005 decision 1)."""

    ledger: InteractionLedger = field(default_factory=InteractionLedger)
    params: RocchioParams = field(default_factory=RocchioParams)

    @property
    def event_count(self) -> int:
        """Number of log events applied (tracked by the ledger)."""
        return self.ledger.event_count

    @cached_property
    def evidence(self) -> TasteEvidence:
        """The derived evidence and taste vector (computed once per state object)."""
        return derive_evidence(self.ledger, self.catalog, self.params)

    def _payload(self) -> dict[str, JSONValue]:
        return {"ledger": self.ledger.to_dict(), "params": self.params.to_dict()}

    @classmethod
    def _from_payload(
        cls, payload: Mapping[str, Any], *, catalog: CatalogView, seed: int, rng: RngState
    ) -> Self:
        require_keys(payload, {"ledger", "params"}, what="rocchio_mmr.payload")
        ledger = InteractionLedger.from_dict(payload["ledger"])
        for item_id in (*ledger.seen, *ledger.removed):
            catalog.index_of(item_id)
        params = RocchioParams.from_dict(payload["params"])
        return cls(catalog=catalog, seed=seed, rng=rng, ledger=ledger, params=params)


def _in_coverage(ev: TasteEvidence, p: RocchioParams) -> bool:
    return ev.mass < p.coverage_mass or ev.positive_mass == 0.0


def _selection_share(state: RocchioState, ev: TasteEvidence) -> float:
    if ev.muted:
        return 1.0
    p = state.params
    share = p.explore_min + (p.explore_max - p.explore_min) * state.ledger.exploration
    return min(1.0, share / ev.boost)


def _recommendation_share(state: RocchioState, ev: TasteEvidence) -> float:
    if ev.muted:
        return 1.0
    return min(1.0, state.params.rec_explore_max * state.ledger.exploration / ev.boost)


class _Picker:
    """Mutable helper for one ``select_next`` call (never stored in a state)."""

    def __init__(self, state: RocchioState, ev: TasteEvidence) -> None:
        cat = state.catalog
        self.x: F32 = cat.embeddings
        self.labels = cat.cluster_labels
        self.stats = catalog_stats(cat)
        self.params = state.params
        excluded = excluded_mask(cat, state.ledger.excluded)
        self.available = ~excluded
        self.anchors: I64 = np.flatnonzero(excluded)
        self.visited: set[int] = {int(c) for c in self.labels[self.anchors]}
        self.rel: F32 = self.x @ ev.unit_taste
        self.positives = ev.positive_rows
        self.batch: list[int] = []
        self._anchor_sim: F32 | None = None
        self._order: I64 | None = None

    @property
    def remaining(self) -> int:
        return int(self.available.sum())

    def anchor_sim(self) -> F32:
        """Max cosine of every row to the shown set (seen, removed and this batch)."""
        if self._anchor_sim is None:
            if self.anchors.size:
                self._anchor_sim = (self.x @ self.x[self.anchors].T).max(axis=1)
            else:
                self._anchor_sim = np.full(self.x.shape[0], -np.inf, dtype=np.float32)
            for row in self.batch:
                np.maximum(self._anchor_sim, self.x @ self.x[row], out=self._anchor_sim)
        return self._anchor_sim

    def take(self, row: int) -> int:
        self.available[row] = False
        self.visited.add(int(self.labels[row]))
        self.batch.append(row)
        if self._anchor_sim is not None:
            np.maximum(self._anchor_sim, self.x @ self.x[row], out=self._anchor_sim)
        return row

    def head(self) -> I64:
        """The best still-available rows by relevance (at most ``shortlist``)."""
        if self._order is None:
            self._order = ranked(self.rel, np.flatnonzero(self.available))
        order = self._order
        return order[self.available[order]][: self.params.shortlist]

    def coverage(self, gen: np.random.Generator, prefix: str) -> tuple[int, str] | None:
        """Medoid of an unvisited cluster (farthest first), else the farthest unseen item."""
        has_anchor = bool(self.anchors.size or self.batch)
        medoids = self.stats.medoids
        cand = medoids[self.available[medoids]] if medoids.size else medoids
        if cand.size:
            cand = cand[[int(self.labels[m]) not in self.visited for m in cand]]
        if cand.size:
            if has_anchor:
                sims = self.anchor_sim()[cand]
                j = int(np.argmin(sims))
                tail = f"farthest from everything shown (max cos {float(sims[j]):.2f})"
            else:
                j = int(gen.integers(cand.size))
                tail = "random starting cluster"
            row = int(cand[j])
            cluster = int(self.labels[row])
            size = int(self.stats.cluster_size[row])
            reason = f"{prefix}: medoid of unvisited cluster {cluster} ({size} items), {tail}"
            return self.take(row), reason
        pool = np.flatnonzero(self.available)
        if pool.size == 0:
            return None
        if has_anchor:
            sims = self.anchor_sim()[pool]
            j = int(np.argmin(sims))
            reason = (
                f"{prefix}: farthest unseen item from everything shown "
                f"(max cos {float(sims[j]):.2f}); every cluster already visited"
            )
        else:
            j = int(gen.integers(pool.size))
            reason = f"{prefix}: random starting item (no clusters to cover)"
        return self.take(int(pool[j])), reason

    def exploit(self, lam: float) -> tuple[int, str] | None:
        """Best unseen item by cosine to ``q``, MMR-penalized against this batch."""
        head = self.head()
        if head.size == 0:
            return None
        rel = self.rel[head].astype(np.float64)
        diversified = bool(self.batch) and lam < 1.0
        if diversified:
            sim = (self.x[head] @ self.x[np.asarray(self.batch)].T).max(axis=1)
            j = int(np.argmax(lam * rel - (1.0 - lam) * sim))
        else:
            j = 0
        row = int(head[j])
        reason = f"exploit: cos {float(rel[j]):.2f} to your taste vector"
        near = nearest_rows(self.x, row, self.positives, 1)
        if near:
            reason += f"; nearest like at cos {near[0][1]:.2f}"
        if diversified:
            reason += f"; MMR lambda={lam:.2f} against this batch"
        return self.take(row), reason

    def competitor(self, top: int) -> tuple[int, str] | None:
        """A near-competitor of ``top``: high taste score, low similarity to ``top``."""
        head = self.head()
        if head.size == 0:
            return None
        sim = self.x[head] @ self.x[top]
        rel = self.rel[head].astype(np.float64)
        j = int(np.argmax(rel - self.params.pair_penalty * sim))
        row = int(head[j])
        reason = (
            f"uncertainty: near-competitor (cos {float(rel[j]):.2f} to your taste vs "
            f"{float(self.rel[top]):.2f}, only {float(sim[j]):.2f} similar to the other "
            "item): which direction do you prefer?"
        )
        return self.take(row), reason


def _must(pick: tuple[int, str] | None) -> tuple[int, str]:
    if pick is None:  # pragma: no cover (callers check the pool size first)
        raise RuntimeError("candidate pool exhausted unexpectedly")
    return pick


def _item(
    pick: tuple[int, str] | None, slot: SelectionSlot, state: RocchioState, rel: F32
) -> SelectedItem:
    row, reason = _must(pick)
    return SelectedItem(
        item_id=state.catalog.item_ids[row],
        reasoning=reason,
        slot=slot,
        score=float(np.clip(rel[row], -1.0, 1.0)),
        facet_id=FACET_ID,
    )


class RocchioMMRStrategy:
    """Strategy A: Rocchio taste vector + MMR re-ranking (name ``"rocchio_mmr"``).

    Stateless configuration: the keyword arguments build :class:`RocchioParams`, which
    :meth:`init_state` freezes into the state. Every other method reads the state's params.
    """

    def __init__(self, **params: Any) -> None:
        self.params = RocchioParams(**params)

    @property
    def name(self) -> str:
        """The registry name, ``"rocchio_mmr"``."""
        return _NAME

    def init_state(self, catalog: CatalogView, seed: int) -> RocchioState:
        """Create an empty state over ``catalog`` with ``PCG64(seed)``."""
        return RocchioState(
            catalog=catalog, seed=seed, rng=RngState.from_seed(seed), params=self.params
        )

    # ------------------------------------------------------------------------------ select

    def select_next(
        self, state: RocchioState, mode: InteractionMode, k: int
    ) -> tuple[Selection, RocchioState]:
        """Choose ``k`` cards / cells / pairs (see the module docstring for the rules)."""
        mode = InteractionMode(mode)
        check_count("k", k)
        ev = state.evidence
        picker = _Picker(state, ev)
        gen = state.rng.generator()
        if mode is InteractionMode.PAIR:
            items = self._pairs(state, ev, picker, gen, k)
        elif mode is InteractionMode.GRID:
            items = self._grid(state, ev, picker, gen, k)
        else:
            items = self._cards(state, ev, picker, gen, k, coverage=mode is InteractionMode.SWIPE)
        selection = Selection(mode=mode, strategy=_NAME, items=tuple(items))
        return selection, replace(state, rng=RngState.from_generator(gen))

    def _cards(
        self,
        state: RocchioState,
        ev: TasteEvidence,
        picker: _Picker,
        gen: np.random.Generator,
        k: int,
        *,
        coverage: bool,
    ) -> list[SelectedItem]:
        share = _selection_share(state, ev)
        in_coverage = coverage and _in_coverage(ev, state.params)
        out: list[SelectedItem] = []
        for _ in range(k):
            explore = gen.random() < share
            if in_coverage:
                pick, slot = picker.coverage(gen, "coverage"), SelectionSlot.COVERAGE
            elif explore:
                pick, slot = picker.coverage(gen, "explore"), SelectionSlot.EXPLORE
            else:
                pick, slot = picker.exploit(state.params.batch_lambda), SelectionSlot.EXPLOIT
            if pick is None:
                break
            out.append(_item(pick, slot, state, picker.rel))
        return out

    def _pairs(
        self,
        state: RocchioState,
        ev: TasteEvidence,
        picker: _Picker,
        gen: np.random.Generator,
        k: int,
    ) -> list[SelectedItem]:
        share = _selection_share(state, ev)
        in_coverage = _in_coverage(ev, state.params)
        out: list[SelectedItem] = []
        for _ in range(k):
            if picker.remaining < 2:
                break
            explore = gen.random() < share
            if in_coverage:
                a = picker.coverage(gen, "coverage")
                b = picker.coverage(gen, "coverage")
                slots = (SelectionSlot.COVERAGE, SelectionSlot.COVERAGE)
            elif ev.muted:
                a = picker.coverage(gen, "explore")
                b = picker.coverage(gen, "explore")
                slots = (SelectionSlot.EXPLORE, SelectionSlot.EXPLORE)
            else:
                top = _must(picker.exploit(1.0))  # remaining >= 2
                a = (top[0], top[1].replace("exploit:", "exploit: top candidate,", 1))
                if explore:
                    b = picker.coverage(gen, "explore")
                    slots = (SelectionSlot.EXPLOIT, SelectionSlot.EXPLORE)
                else:
                    b = picker.competitor(top[0])
                    slots = (SelectionSlot.EXPLOIT, SelectionSlot.UNCERTAINTY)
            pair = [_item(a, slots[0], state, picker.rel), _item(b, slots[1], state, picker.rel)]
            if gen.random() < 0.5:
                pair.reverse()  # randomize left/right against position bias
            out.extend(pair)
        return out

    def _grid(
        self,
        state: RocchioState,
        ev: TasteEvidence,
        picker: _Picker,
        gen: np.random.Generator,
        k: int,
    ) -> list[SelectedItem]:
        k = min(k, picker.remaining)
        if k == 0:
            return []
        out: list[SelectedItem] = []
        if _in_coverage(ev, state.params):
            for _ in range(k):
                pick = picker.coverage(gen, "coverage")
                out.append(_item(pick, SelectionSlot.COVERAGE, state, picker.rel))
        else:
            share = _selection_share(state, ev)
            if k == 1:
                n_explore = int(gen.random() < share)
            else:
                n_explore = min(k, round(k * share))
                if share > 0.0:
                    n_explore = max(1, n_explore)
            for _ in range(k - n_explore):
                pick = picker.exploit(state.params.grid_lambda)
                out.append(_item(pick, SelectionSlot.EXPLOIT, state, picker.rel))
            for _ in range(n_explore):
                pick = picker.coverage(gen, "explore")
                out.append(_item(pick, SelectionSlot.EXPLORE, state, picker.rel))
        order = gen.permutation(len(out))
        return [out[int(i)] for i in order]

    # ------------------------------------------------------------------------------ update

    def update(self, state: RocchioState, event: InteractionEvent) -> RocchioState:
        """Record ``event`` in the ledger; the evidence is re-derived lazily from its history.

        A ``served`` event also re-keys the RNG to ``RngState.for_served(seed, seq)``.
        """
        ledger = state.ledger.apply(event, state.catalog)
        if isinstance(event, ServedEvent):
            rng = RngState.for_served(state.seed, ledger.event_count)
            return replace(state, ledger=ledger, rng=rng)
        return replace(state, ledger=ledger)

    # ------------------------------------------------------------------------------ recommend

    def recommend(
        self, state: RocchioState, n: int, diversity: float
    ) -> tuple[list[Scored], RocchioState]:
        """Rank up to ``n`` items by cosine to ``q`` with MMR (lambda = 1 - diversity) + wildcards.

        Deterministic (uses no randomness), so the returned state is ``state`` itself.
        """
        check_count("n", n)
        lam = 1.0 - check_diversity(diversity)
        ev = state.evidence
        cat = state.catalog
        p = state.params
        x = cat.embeddings
        rel: F32 = x @ ev.unit_taste
        blocked = excluded_mask(cat, state.ledger.removed)
        blocked |= excluded_mask(cat, state.ledger.disliked)
        if ev.rows.size:
            blocked[ev.rows[ev.weights < 0]] = True
        if p.exclude_seen:
            blocked |= excluded_mask(cat, state.ledger.seen)
        order = ranked(rel, np.flatnonzero(~blocked))
        total = min(n, order.size)
        share = _recommendation_share(state, ev)
        n_explore = total if ev.muted else min(total, round(total * share))
        exploit = mmr(x, order, rel, total - n_explore, lam, shortlist=p.shortlist)
        explore = self._wildcards(state, ev, order, exploit, n_explore)
        positions = _explore_positions(len(exploit) + len(explore), len(explore))
        positives = ev.positive_rows
        exploit_iter = iter(exploit.tolist())
        explore_iter = iter(explore)
        recs: list[Scored] = []
        for pos in range(len(exploit) + len(explore)):
            if pos in positions:
                row, reason = next(explore_iter)
                recs.append(
                    self._scored(
                        state, row, rel=rel, reason=reason, because=(), slot=SelectionSlot.EXPLORE
                    )
                )
                continue
            row = next(exploit_iter)
            near = nearest_rows(x, row, positives, _NEAREST_LIKES)
            if near:
                reason = (
                    f"because you liked {len(near)} similar piece{'s' if len(near) > 1 else ''} "
                    f"(nearest cos {near[0][1]:.2f}); cos {float(rel[row]):.2f} to your taste "
                    "vector"
                )
            else:
                reason = (
                    f"no likes yet: cos {float(rel[row]):.2f} to the prior "
                    "(catalog centroid, minus any dislikes)"
                )
            if lam < 1.0:
                reason += f"; MMR lambda={lam:.2f}"
            because = tuple(cat.item_ids[r] for r, _ in near)
            recs.append(
                self._scored(
                    state, row, rel=rel, reason=reason, because=because, slot=SelectionSlot.EXPLOIT
                )
            )
        return recs, state

    @staticmethod
    def _scored(
        state: RocchioState,
        row: int,
        *,
        rel: F32,
        reason: str,
        because: tuple[str, ...],
        slot: SelectionSlot,
    ) -> Scored:
        return Scored(
            item_id=state.catalog.item_ids[row],
            score=float(np.clip(rel[row], -1.0, 1.0)),
            reasoning=reason,
            because_item_ids=because,
            # Review COR-06: a wildcard is not part of the taste facet (as in bayes_bt), so a
            # muted f0 no longer leaves every explore slot tagged with the muted facet.
            facet_id=None if slot is SelectionSlot.EXPLORE else FACET_ID,
            tags=score_part_tags(state.evidence.score_parts(state.catalog.embeddings[row])),
            slot=slot,
        )

    @staticmethod
    def _wildcards(
        state: RocchioState, ev: TasteEvidence, order: I64, exploit: I64, count: int
    ) -> list[tuple[int, str]]:
        """Best item of each cluster without likes (ranked), then the items farthest from likes."""
        if count <= 0:
            return []
        cat = state.catalog
        labels = cat.cluster_labels
        taken = np.zeros(cat.size, dtype=np.bool_)
        taken[exploit] = True
        pool = order[~taken[order]]
        liked_clusters = {int(c) for c in labels[ev.positive_rows]}
        _, first = np.unique(labels[pool], return_index=True)
        firsts = pool[np.sort(first)]
        out: list[tuple[int, str]] = []
        for row in firsts.tolist():
            if len(out) == count:
                return out
            cluster = int(labels[row])
            if cluster in liked_clusters:
                continue
            taken[row] = True
            reason = (
                f"wildcard: best match in cluster {cluster}, where you have no likes yet "
                f"(cos {float(cat.embeddings[row] @ ev.unit_taste):.2f} to your taste vector)"
            )
            out.append((row, reason))
        head = state.params.shortlist
        rest = pool[~taken[pool]][:head]
        positives = ev.positive_rows
        if positives.size and rest.size:
            # The least like-your-likes items among the top candidates: different, still plausible.
            sims = (cat.embeddings[rest] @ cat.embeddings[positives].T).max(axis=1)
            idx = np.argsort(sims, kind="stable")
            for j in idx[: count - len(out)].tolist():
                out.append(
                    (
                        int(rest[j]),
                        f"wildcard: far from your likes (max cos {float(sims[j]):.2f} to any "
                        f"like) among your top {head} matches",
                    )
                )
        else:
            for row in rest[: count - len(out)].tolist():
                out.append((int(row), "wildcard: next-best unseen item (every cluster covered)"))
        return out

    # ------------------------------------------------------------------------------ profile

    def profile(self, state: RocchioState) -> TasteProfile:
        """One facet (``f0``, the taste vector) plus the ledger summary."""
        ev = state.evidence
        led = state.ledger
        cat = state.catalog
        positives = ev.positive_rows
        reps: tuple[str, ...] = ()
        if positives.size:
            sims = cat.embeddings[positives] @ ev.unit_taste
            order = np.argsort(-sims, kind="stable")[:_REPRESENTATIVES]
            reps = tuple(cat.item_ids[int(positives[j])] for j in order)
        confidence = ev.mass / (ev.mass + state.params.confidence_half_mass)
        facet = Facet(
            facet_id=FACET_ID,
            weight=1.0,
            confidence=float(min(1.0, max(0.0, confidence))),
            supporting_interactions=ev.support,
            representative_item_ids=reps,
            muted=ev.muted,
            boost=ev.boost,
        )
        phase = "coverage" if _in_coverage(ev, state.params) else "exploit/explore"
        return TasteProfile(
            strategy=_NAME,
            facets=(facet,),
            liked_item_ids=led.liked,
            disliked_item_ids=led.disliked,
            removed_item_ids=led.removed,
            interaction_count=led.interaction_count,
            exploration=led.exploration,
            notes=(
                f"single facet: Rocchio taste vector in {cat.embedding_model} space (D={cat.dim})",
                f"selection phase: {phase}",
                f"confidence = E / (E + {state.params.confidence_half_mass:g}), "
                f"evidence mass E = {ev.mass:.2f}",
            ),
        )

    def diagnostics(self, state: RocchioState) -> dict[str, JSONValue]:
        """Lab-mode summary: taste-vector norm, evidence counts and exploration values."""
        ev = state.evidence
        led = state.ledger
        p = state.params
        centroid = catalog_stats(state.catalog).centroid
        norm = float(np.linalg.norm(ev.taste))
        cos_prior = float(ev.taste @ centroid / norm) if norm > 1e-12 else 0.0
        unseen = state.catalog.size - len(led.excluded)
        visited = {int(state.catalog.cluster_labels[state.catalog.index_of(i)]) for i in led.seen}
        n_clusters = int(np.unique(state.catalog.cluster_labels).size)
        return {
            "model": "Rocchio taste vector + MMR",
            "space": f"{state.catalog.embedding_model} embeddings (D={state.catalog.dim})",
            "taste_vector_norm": round(norm, 6),
            "cos_taste_to_prior": round(cos_prior, 6),
            "phase": "coverage" if _in_coverage(ev, p) else "exploit/explore",
            "evidence_mass": round(ev.mass, 6),
            "positive_mass": round(ev.positive_mass, 6),
            "negative_mass": round(ev.negative_mass, 6),
            "positive_items": int((ev.weights > 0).sum()),
            "negative_items": int((ev.weights < 0).sum()),
            "pair_comparisons": ev.comparisons,
            "supporting_events": ev.support,
            "interaction_count": led.interaction_count,
            "skipped": len(led.skipped),
            "removed": len(led.removed),
            "unseen_pool": unseen,
            "clusters_visited": f"{len(visited)}/{n_clusters}",
            "exploration": led.exploration,
            "selection_explore_share": round(_selection_share(state, ev), 6),
            "recommendation_explore_share": round(_recommendation_share(state, ev), 6),
            "facet_muted": ev.muted,
            "facet_boost": ev.boost,
            "alpha": p.alpha,
            "beta": p.beta,
            "gamma": p.gamma,
            "event_count": led.event_count,
            "undone": len(led.undone),
        }


def _explore_positions(total: int, count: int) -> set[int]:
    """Evenly spaced wildcard positions: ``(j + 1)*total // (count + 1)`` (all if count = total)."""
    if count >= total:
        return set(range(total))
    return {(j + 1) * total // (count + 1) for j in range(count)}
