r"""Strategy B — ``bayes_bt``: Bayesian Bradley-Terry / logistic preference model (ADR-0004).

Model
=====

Taste is a weight vector ``w`` over the catalog's centered, rescaled PCA coordinates ``z_i``
(``d`` = the catalog's PCA dimension, 64 by default in the pipeline) plus a bias ``b``:

* a like / dislike is a unary logistic observation ``p(like | i) = sigma(w^T z_i + b)``; the
  learned bias ``b`` is the neutral anchor (the user's like threshold);
* a left / right answer is a Bradley-Terry observation ``p(a > b) = sigma(w^T (z_a - z_b))``
  (Bradley & Terry 1952);
* "both" / "neither" are two unary rows at weight 0.5; a grid pick is a unary like plus
  ``picked > unpicked`` rows at weight 0.25 ("none of these": weak unary negatives); a feed
  save is a like at weight 1.5 (full table: :mod:`tastegraph_ml.strategies._evidence`).

Prior ``theta = [w; b] ~ N(0, diag(sigma_w^2 I, sigma_b^2))`` (diagonal-loaded). The posterior
is the Laplace approximation ``N(theta_hat, H^{-1})`` (MacKay 1992), refitted by Newton/IRLS
(at most ``newton_steps`` = 5 steps, Armijo backtracking) from the **full observation list**
after every update, which makes it order-invariant, exactly editable (``remove_item``,
``undo``) and a pure function of the ledger. The full ``(d+1) x (d+1)`` Hessian Cholesky factor
is kept (d = 64: 4 225 doubles, 33.8 kB; d = 128: 132 kB) and derived lazily, never persisted:
refitting is cheaper than decoding it (see the ADR-0004 implementation notes). Math details:
:mod:`tastegraph_ml.strategies._posterior`.

Selection (``select_next``)
===========================

* **Stage-1 coverage.** While the evidence mass is below ``coverage_mass`` or nothing is liked,
  swipe / pair / grid selections are coverage picks (medoids of unvisited k-medoids clusters,
  farthest first; the same rule as ``rocchio_mmr``).
* **Exploration share.** ``s = explore_min + (explore_max - explore_min) * exploration``,
  divided by the facet boost, and 1 while the facet is muted.
* **Swipe / feed.** Each card is an *explore* card with probability ``s``: the most uncertain
  medoid of an unvisited cluster (largest posterior sd of its utility), else the most uncertain
  unseen item. Otherwise it is an *exploit* card chosen by **Thompson sampling** (Thompson 1933;
  Russo et al. 2018): draw ``theta~ = theta_hat + tau L^{-T} eps`` and take the best unseen item
  by ``z^T w~``, MMR-penalized against the cards already in this batch. The temperature is
  ``tau = tau_min + (tau_max - tau_min) * exploration``.
* **Pair (Stage 2).** Active learning by **expected information gain** (BALD, Houlsby et al.
  2011): over a shortlist of ``pair_shortlist`` unseen items -- the top ``(1 - s)`` share by
  posterior-mean utility (pairs among plausible favourites narrow the taste) and the top ``s``
  share by posterior utility variance (exploration) -- every pair ``(a, b)`` is scored by the
  mutual information between the answer and ``theta``,
  ``I = h(E[sigma(f)]) - E[h(sigma(f))]``, ``f = w^T (z_a - z_b) ~ N(m, s^2)``, evaluated by
  Gauss-Hermite quadrature (``eig_nodes`` nodes; ``I >= 0`` by Jensen). The max-EIG pair is
  shown (slot ``uncertainty``, score = EIG in bits), left/right randomized.
* **Grid (Stage 3).** ``round(k * s)`` explore cells (at least one when ``k >= 2``), the rest
  exploit cells, each from its own Thompson draw with an MMR penalty (``grid_lambda``) against
  the cells already chosen, so the grid is diverse without hand-tuned slots. Shuffled.

Seen or removed items are never selected.

Recommendations (``recommend``)
===============================

Exploit slots are ranked by the posterior-mean utility ``z^T w_hat`` (plus ``rec_ucb`` times its
posterior sd, 0 by default), which keeps the page stable across refreshes, and re-ranked by MMR
(Carbonell & Goldstein 1998) with ``lambda = 1 - diversity`` on the min-max-normalized utility of
the ``shortlist`` head. A share ``rec_explore_max * exploration / boost`` of the slots (all of
them when the facet is muted) are **Thompson wildcards**: the best item under a posterior draw
among clusters with no likes yet (anywhere if every cluster has a like). The reported score is
the moderated predictive ``P(like) = sigma(kappa(s^2)(z^T w_hat + b_hat))`` in [0, 1]. Each
exploit item lists up to three nearest liked items (cosine in the served embedding space) as
``because_item_ids``.

Profile
=======

One facet ``f0``: the posterior-mean direction ``u = w_hat / ||w_hat||``. Its representatives are
the liked items with the highest posterior-mean utility. **Confidence** is
``1 - (u^T Sigma_w u) / sigma_w^2``: the share of the prior variance along the taste direction
that the evidence removed (0 without evidence, -> 1 as evidence accumulates). The label is the
dominant category (and optional attributes) of the representatives -- a label only, never used
to rank. Mute / unmute / boost of ``f0`` follow ADR-0004 (mute = exploration only).

Diagnostics report the posterior mean norm, bias, Newton steps and gradient norm, trace /
log-det / entropy of the covariance, its top variances, the effective evidence ``sum c``, and
the EIG of the last answered pair under the posterior *before* that answer.

All hyperparameters are **Proposed** defaults, frozen into the state at ``init_state`` and tuned
on tuning users only (ADR-0007).

References:
    Bradley, R. A. & Terry, M. E. (1952). Rank analysis of incomplete block designs: I. The
    method of paired comparisons. *Biometrika* 39(3/4), 324-345.
    MacKay, D. J. C. (1992). The evidence framework applied to classification networks.
    *Neural Computation* 4(5), 720-736.
    Houlsby, N., Huszar, F., Ghahramani, Z. & Lengyel, M. (2011). Bayesian active learning for
    classification and preference learning. arXiv:1112.5745.
    Thompson, W. R. (1933). On the likelihood that one unknown probability exceeds another in
    view of the evidence of two samples. *Biometrika* 25(3/4), 285-294.
    Russo, D., Van Roy, B., Kazerouni, A., Osband, I. & Wen, Z. (2018). A tutorial on Thompson
    sampling. *Foundations and Trends in Machine Learning* 11(1), 1-96.
    Carbonell, J. & Goldstein, J. (1998). The use of MMR, diversity-based reranking for
    reordering documents and producing summaries. *Proc. SIGIR 1998*, 335-336.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields, replace
from functools import cached_property
from typing import Any, ClassVar, Self

import numpy as np

from tastegraph_ml.catalog import CatalogView
from tastegraph_ml.labels import LabelVocabulary
from tastegraph_ml.ledger import InteractionLedger
from tastegraph_ml.score_parts import score_part_tags
from tastegraph_ml.serialization import JSONValue, RngState, StrategyState, require_keys
from tastegraph_ml.strategies._common import (
    F64,
    I64,
    check_count,
    check_diversity,
    excluded_mask,
    mmr,
    nearest_rows,
    params_from_dict,
    ranked,
)
from tastegraph_ml.strategies._evidence import (
    EvidenceWeights,
    FoldedEvidence,
    design,
    fold,
)
from tastegraph_ml.strategies._picker import Picker, minmax
from tastegraph_ml.strategies._posterior import (
    Posterior,
    feature_space,
    fit_laplace,
    prior_precision,
)
from tastegraph_ml.types import (
    Facet,
    InteractionEvent,
    InteractionMode,
    Scored,
    SelectedItem,
    Selection,
    SelectionSlot,
    ServedEvent,
    TasteProfile,
)

__all__ = [
    "FACET_ID",
    "BayesBTStrategy",
    "BayesParams",
    "BayesState",
    "ItemAttributes",
    "because_reason",
    "explore_positions",
    "facet_label",
    "fit_posterior",
    "grid_explore_count",
    "in_coverage",
    "mean_ranking",
    "mmr_relevance",
    "posterior_diagnostics",
    "rank_single",
    "recommend_candidates",
    "recommendation_share",
    "selection_share",
    "temperature",
    "thompson_wildcards",
]

_NAME = "bayes_bt"
FACET_ID = "f0"
"""The single facet id of this strategy (the posterior-mean taste direction)."""

_NEAREST_LIKES = 3
_REPRESENTATIVES = 4

type ItemAttributes = Mapping[str, Mapping[str, str]]
"""Optional catalog metadata per item id (e.g. ``{"material": "walnut"}``), for facet labels."""


def _check_number(name: str, value: object, lo: float, hi: float = math.inf) -> None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{name} must be a number, got {value!r}")
    if not (math.isfinite(value) and lo <= value <= hi):
        raise ValueError(f"{name} must be in [{lo}, {hi}], got {value!r}")


def _check_int(name: str, value: object, lo: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < lo:
        raise ValueError(f"{name} must be an int >= {lo}, got {value!r}")


@dataclass(frozen=True, slots=True)
class BayesParams:
    """Hyperparameters of :class:`BayesBTStrategy`.

    Checked on the tuning split (ADR-0004 amendments 2026-12-30) and left at their defaults:
    the evidence weights (``weights_x2``), ``grid_pairwise`` (``grid_unary``) and the PCA
    dimension. The shared exploration default (0.3, ``tastegraph_ml.ledger``) was chosen there.
    ``prior_var_w`` (review P4-ML-04: never tuned, B is over-confident) and the temperatures are
    still **Proposed**; ``prior_var_w`` is in the Phase 5 tuning grid (ADR-0007 amendment
    2026-12-30, Phase 5).

    Attributes:
        prior_var_w: ``sigma_w^2``, prior variance of each taste weight (= of an average
            item's utility, since features are rescaled to unit RMS norm).
        prior_var_b: ``sigma_b^2``, prior variance of the bias (like threshold).
        jitter: Diagonal loading ``epsilon`` of the prior precision.
        newton_steps: Newton/IRLS step cap (ADR-0004: 5).
        grad_tol: Gradient-norm stopping tolerance.
        pair_weight: Row weight of a left / right answer.
        weak_weight: Row weight of each item of a both / neither answer.
        unpicked_weight: Row weight of each ``picked > unpicked`` grid row (or of an implicit
            unpicked negative when nothing was picked).
        save_weight: Row weight of a feed save.
        grid_pairwise: Grid unpicked cells as ``picked > unpicked`` rows (True) or as weak
            unary negatives (False, ADR-0004's original table).
        coverage_mass: Evidence mass below which selections stay in Stage-1 coverage.
        explore_min: Selection explore share at exploration 0.
        explore_max: Selection explore share at exploration 1.
        rec_explore_max: Recommendation wildcard share at exploration 1.
        tau_min: Thompson temperature at exploration 0.
        tau_max: Thompson temperature at exploration 1.
        rec_ucb: Optional UCB bonus (posterior sd multiplier) in the recommendation ranking.
        pair_shortlist: Items considered for EIG pair selection (``M``; ``M (M-1) / 2`` pairs).
        eig_nodes: Gauss-Hermite nodes for the EIG expectations.
        batch_lambda: MMR lambda between exploit cards of one swipe / feed batch.
        grid_lambda: MMR lambda between exploit cells of one grid.
        shortlist: Head of a ranking that MMR considers.
        exclude_seen: Exclude already-seen items from recommendations.
    """

    prior_var_w: float = 4.0
    prior_var_b: float = 1.0
    jitter: float = 1e-6
    newton_steps: int = 5
    grad_tol: float = 1e-8
    pair_weight: float = 1.0
    weak_weight: float = 0.5
    unpicked_weight: float = 0.25
    save_weight: float = 1.5
    grid_pairwise: bool = True
    coverage_mass: float = 6.0
    explore_min: float = 0.1
    explore_max: float = 0.5
    rec_explore_max: float = 0.3
    tau_min: float = 0.5
    tau_max: float = 1.5
    rec_ucb: float = 0.0
    pair_shortlist: int = 48
    eig_nodes: int = 32
    batch_lambda: float = 0.8
    grid_lambda: float = 0.7
    shortlist: int = 200
    exclude_seen: bool = True

    def __post_init__(self) -> None:
        for name in ("prior_var_w", "prior_var_b", "pair_weight", "weak_weight"):
            _check_number(name, getattr(self, name), 1e-9)
        for name in ("unpicked_weight", "save_weight", "grad_tol"):
            _check_number(name, getattr(self, name), 1e-12)
        for name in ("jitter", "coverage_mass", "rec_ucb", "tau_min", "tau_max"):
            _check_number(name, getattr(self, name), 0.0)
        for name in ("explore_min", "explore_max", "rec_explore_max", "batch_lambda"):
            _check_number(name, getattr(self, name), 0.0, 1.0)
        _check_number("grid_lambda", self.grid_lambda, 0.0, 1.0)
        if self.explore_min > self.explore_max:
            raise ValueError("explore_min must be <= explore_max")
        if self.tau_min > self.tau_max:
            raise ValueError("tau_min must be <= tau_max")
        _check_int("newton_steps", self.newton_steps, 1)
        _check_int("pair_shortlist", self.pair_shortlist, 2)
        _check_int("eig_nodes", self.eig_nodes, 2)
        _check_int("shortlist", self.shortlist, 1)
        for name in ("grid_pairwise", "exclude_seen"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be a bool")
        for f in fields(self):
            value = getattr(self, f.name)
            if f.type == "float" and not isinstance(value, bool):
                object.__setattr__(self, f.name, float(value))

    @property
    def weights(self) -> EvidenceWeights:
        """The evidence row weights."""
        return EvidenceWeights(
            pair_weight=self.pair_weight,
            weak_weight=self.weak_weight,
            unpicked_weight=self.unpicked_weight,
            save_weight=self.save_weight,
            grid_pairwise=self.grid_pairwise,
        )

    def to_dict(self) -> dict[str, JSONValue]:
        """Encode as a JSON-compatible dict."""
        return dict(asdict(self))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Self:
        """Decode :meth:`to_dict` output strictly.

        Raises:
            SerializationError: On bad keys or types.
        """
        defaults = asdict(cls())
        return cls(**params_from_dict(data, defaults, what=f"{cls.__name__}"))  # type: ignore[arg-type]


def fit_posterior(
    catalog: CatalogView,
    params: BayesParams,
    evidence: FoldedEvidence,
    *,
    drop_comparison: int | None = None,
) -> Posterior:
    """Fit the Laplace posterior to every row of ``evidence``.

    ``drop_comparison`` leaves out the comparison at that index (diagnostics: the posterior
    before an answer).
    """
    space = feature_space(catalog)
    comps = list(evidence.comparisons)
    if drop_comparison is not None:
        del comps[drop_comparison]
    x, y, c = design(space, evidence.verdicts, comps)
    prior = prior_precision(space.dim, params.prior_var_w, params.prior_var_b, params.jitter)
    fit = fit_laplace(x, y, c, prior, max_steps=params.newton_steps, tol=params.grad_tol)
    return Posterior(fit=fit, space=space, prior=prior)


def facet_label(
    catalog: CatalogView,
    rows: Sequence[int],
    attributes: ItemAttributes | None,
    vocabulary: LabelVocabulary | None = None,
) -> str | None:
    """Best-guess words for a set of items: zero-shot text probes, else attributes / categories.

    With a ``vocabulary`` (:class:`~tastegraph_ml.labels.LabelVocabulary`, UX2-03) the label is
    the aesthetic phrases closest to the items' mean image vector, when one clears the
    vocabulary's margin. Otherwise (no vocabulary, or no phrase clears it): an attribute value
    (e.g. ``material: walnut``) is used if at least half of ``rows`` share
    it; categories are listed if they cover at least 30% (at most two). ``None`` for no rows.
    Catalog slugs read as words (``media_console`` -> ``media console``). A label only: never
    used to rank.
    """
    if not rows:
        return None
    if vocabulary is not None:
        probed = vocabulary.label([catalog.item_ids[r] for r in rows])
        if probed:
            return probed
    words: list[str] = []
    if attributes:
        keys = sorted({k for r in rows for k in attributes.get(catalog.item_ids[r], {})})
        for key in keys:
            values = Counter(
                attributes.get(catalog.item_ids[r], {}).get(key)
                for r in rows
                if attributes.get(catalog.item_ids[r], {}).get(key)
            )
            if values:
                value, count = min(values.items(), key=lambda kv: (-kv[1], str(kv[0])))
                if value and count * 2 >= len(rows):
                    words.append(str(value))
    cats = Counter(catalog.categories[r] for r in rows)
    ranked_cats = sorted(cats.items(), key=lambda kv: (-kv[1], kv[0]))
    words += [c for c, n in ranked_cats[:2] if n * 10 >= 3 * len(rows)] or [ranked_cats[0][0]]
    return " · ".join(dict.fromkeys(w.replace("_", " ") for w in words))


@dataclass(frozen=True, kw_only=True, eq=False)
class BayesState(StrategyState):
    """State of :class:`BayesBTStrategy`: the ledger, the frozen hyperparameters, the RNG.

    The observation rows (:attr:`evidence`) and the posterior (:attr:`posterior`) are derived
    from the ledger on first access and are not serialized: the ledger's observation list is
    the single source of truth.
    """

    STRATEGY: ClassVar[str] = _NAME
    SCHEMA_VERSION: ClassVar[int] = 1

    ledger: InteractionLedger = field(default_factory=InteractionLedger)
    params: BayesParams = field(default_factory=BayesParams)

    @property
    def event_count(self) -> int:
        """Number of log events applied (tracked by the ledger)."""
        return self.ledger.event_count

    @cached_property
    def evidence(self) -> FoldedEvidence:
        """Observation rows folded from the ledger history."""
        return fold(self.ledger, self.catalog, self.params.weights)

    @cached_property
    def posterior(self) -> Posterior:
        """The Laplace posterior over ``[w; b]`` (refitted from the full observation list)."""
        return fit_posterior(self.catalog, self.params, self.evidence)

    @cached_property
    def facet(self) -> tuple[bool, float]:
        """``(muted, boost)`` of facet ``f0``."""
        return self.evidence.facet_state(FACET_ID)

    def _payload(self) -> dict[str, JSONValue]:
        return {"ledger": self.ledger.to_dict(), "params": self.params.to_dict()}

    @classmethod
    def _from_payload(
        cls, payload: Mapping[str, Any], *, catalog: CatalogView, seed: int, rng: RngState
    ) -> Self:
        require_keys(payload, {"ledger", "params"}, what=f"{cls.STRATEGY}.payload")
        ledger = InteractionLedger.from_dict(payload["ledger"])
        for item_id in (*ledger.seen, *ledger.removed):
            catalog.index_of(item_id)
        params = BayesParams.from_dict(payload["params"])
        return cls(catalog=catalog, seed=seed, rng=rng, ledger=ledger, params=params)


# ---------------------------------------------------------------------------- shared rules


def in_coverage(evidence: FoldedEvidence, coverage_mass: float) -> bool:
    """Stage-1 coverage until the evidence mass reaches ``coverage_mass`` and something is liked."""
    return evidence.mass < coverage_mass or evidence.positive_mass == 0.0


def selection_share(params: BayesParams, exploration: float, muted: bool, boost: float) -> float:
    """Selection explore share ``(min + (max - min) * exploration) / boost``; 1 if muted."""
    if muted:
        return 1.0
    share = params.explore_min + (params.explore_max - params.explore_min) * exploration
    return min(1.0, share / boost)


def recommendation_share(
    params: BayesParams, exploration: float, muted: bool, boost: float
) -> float:
    """Wildcard share of recommendation slots: ``rec_explore_max * exploration / boost``."""
    if muted:
        return 1.0
    return min(1.0, params.rec_explore_max * exploration / boost)


def temperature(params: BayesParams, exploration: float) -> float:
    """Thompson temperature ``tau = tau_min + (tau_max - tau_min) * exploration``."""
    return params.tau_min + (params.tau_max - params.tau_min) * exploration


def explore_positions(total: int, count: int) -> set[int]:
    """Evenly spaced wildcard positions ``(j + 1) * total // (count + 1)`` (all if equal)."""
    if count >= total:
        return set(range(total))
    return {(j + 1) * total // (count + 1) for j in range(count)}


def grid_explore_count(k: int, share: float, gen: np.random.Generator) -> int:
    """``round(k * share)`` explore cells, at least one when ``k >= 2`` and ``share > 0``."""
    if k == 1:
        return int(gen.random() < share)
    n = min(k, round(k * share))
    return max(1, n) if share > 0.0 else n


def recommend_candidates(
    catalog: CatalogView, ledger: InteractionLedger, evidence: FoldedEvidence, exclude_seen: bool
) -> I64:
    """Rows a recommendation may contain: not removed, not disliked, no net-negative verdict."""
    blocked = excluded_mask(catalog, ledger.removed)
    blocked |= excluded_mask(catalog, ledger.disliked)
    neg = evidence.negative_rows
    if neg.size:
        blocked[neg] = True
    if exclude_seen:
        blocked |= excluded_mask(catalog, ledger.seen)
    out: I64 = np.flatnonzero(~blocked)
    return out


def thompson_wildcards(
    catalog: CatalogView,
    post: Posterior,
    pool: I64,
    *,
    liked_rows: I64,
    count: int,
    gen: np.random.Generator,
    tau: float,
) -> list[tuple[int, str]]:
    """``count`` wildcards: per Thompson draw, the best ``pool`` row in a cluster with no likes.

    Falls back to the whole pool once no such row remains. Each pick removes its row.
    """
    out: list[tuple[int, str]] = []
    if count <= 0 or pool.size == 0:
        return out
    labels = catalog.cluster_labels
    liked_clusters = {int(c) for c in labels[liked_rows]}
    remaining = np.zeros(catalog.size, dtype=np.bool_)
    remaining[pool] = True
    for _ in range(count):
        if not remaining.any():
            break
        theta = post.draw(gen, tau)
        u = post.utility(theta[: post.dim])
        fresh = remaining & ~np.isin(labels, list(liked_clusters))
        mask = fresh if fresh.any() else remaining
        cand = np.flatnonzero(mask)
        row = int(cand[int(np.argmax(u[cand]))])
        remaining[row] = False
        cluster = int(labels[row])
        where = "a cluster you have no likes in yet" if fresh.any() else "anywhere"
        out.append(
            (
                row,
                f"wildcard: best match under a plausible taste sampled from your posterior "
                f"(Thompson draw, tau={tau:.2f}) in {where} (cluster {cluster})",
            )
        )
        liked_clusters.add(cluster)  # one wildcard per cluster while possible
    return out


def because_reason(catalog: CatalogView, row: int, positives: I64) -> tuple[tuple[str, ...], str]:
    """Up to three nearest liked items and the matching "because you liked" phrase."""
    near = nearest_rows(catalog.embeddings, row, positives, _NEAREST_LIKES)
    if not near:
        return (), "no likes yet"
    plural = "s" if len(near) > 1 else ""
    return (
        tuple(catalog.item_ids[r] for r, _ in near),
        f"because you liked {len(near)} similar piece{plural} (nearest cos {near[0][1]:.2f})",
    )


def mean_ranking(post: Posterior, candidates: I64, ucb: float) -> tuple[F64, I64]:
    """Relevance ``z^T w_hat (+ ucb * sd)`` for every row and the candidates ranked by it."""
    rel = post.utility().astype(np.float64)
    if ucb > 0.0 and candidates.size:
        rel = rel.copy()
        rel[candidates] += ucb * np.sqrt(post.utility_var(candidates))
    return rel, ranked(rel, candidates)


def mmr_relevance(rel: F64, order: I64, shortlist: int) -> F64:
    """Min-max-normalize ``rel`` over the ``shortlist`` head of ``order`` (for MMR, cf. cosines)."""
    head = order[:shortlist]
    out = np.zeros_like(rel)
    if head.size:
        out[head] = minmax(rel[head])
    return out


# ---------------------------------------------------------------------------- strategy


def _item(
    catalog: CatalogView,
    row: int,
    reason: str,
    *,
    slot: SelectionSlot,
    score: float | None,
    facet_id: str | None,
) -> SelectedItem:
    return SelectedItem(
        item_id=catalog.item_ids[row],
        reasoning=reason,
        slot=slot,
        score=score,
        facet_id=facet_id,
    )


class BayesBTStrategy:
    """Strategy B: Bayesian Bradley-Terry / logistic model (name ``"bayes_bt"``).

    Stateless configuration: keyword arguments build :class:`BayesParams` (frozen into the
    state at :meth:`init_state`); ``item_attributes`` and ``label_vocabulary`` (zero-shot text
    probes, :mod:`tastegraph_ml.labels`) optionally name facets; neither ever ranks.
    """

    def __init__(
        self,
        item_attributes: ItemAttributes | None = None,
        label_vocabulary: LabelVocabulary | None = None,
        **params: Any,
    ) -> None:
        self.params = BayesParams(**params)
        self.item_attributes = item_attributes
        self.label_vocabulary = label_vocabulary

    @property
    def name(self) -> str:
        """The registry name, ``"bayes_bt"``."""
        return _NAME

    def init_state(self, catalog: CatalogView, seed: int) -> BayesState:
        """Create an empty state over ``catalog`` with ``PCG64(seed)``."""
        return BayesState(
            catalog=catalog, seed=seed, rng=RngState.from_seed(seed), params=self.params
        )

    # ------------------------------------------------------------------------------ select

    def select_next(
        self, state: BayesState, mode: InteractionMode, k: int
    ) -> tuple[Selection, BayesState]:
        """Choose ``k`` cards / cells / pairs (see the module docstring for the rules)."""
        mode = InteractionMode(mode)
        check_count("k", k)
        p = state.params
        muted, boost = state.facet
        share = selection_share(p, state.ledger.exploration, muted, boost)
        coverage = in_coverage(state.evidence, p.coverage_mass)
        picker = Picker(state.catalog, state.ledger, p.shortlist)
        gen = state.rng.generator()
        if mode is InteractionMode.PAIR:
            items = self._pairs(state, picker, gen, k, share=share, coverage=coverage)
        elif mode is InteractionMode.GRID:
            items = self._grid(state, picker, gen, k, share=share, coverage=coverage)
        else:
            cov = coverage and mode is InteractionMode.SWIPE
            items = self._cards(state, picker, gen, k, share=share, coverage=cov)
        selection = Selection(mode=mode, strategy=_NAME, items=tuple(items))
        return selection, replace(state, rng=RngState.from_generator(gen))

    def _exploit(
        self,
        state: BayesState,
        picker: Picker,
        gen: np.random.Generator,
        lam: float,
    ) -> SelectedItem | None:
        post = state.posterior
        tau = temperature(state.params, state.ledger.exploration)
        theta = post.draw(gen, tau)
        label = f"exploit: Thompson draw (tau={tau:.2f})"
        pick = picker.thompson(post.utility(theta[: post.dim]), lam, label)
        if pick is None:
            return None
        row, reason, _ = pick
        prob = float(post.like_probability(np.asarray([row], dtype=np.int64))[0])
        return _item(
            state.catalog,
            row,
            f"{reason}; posterior P(like) {prob:.2f}",
            slot=SelectionSlot.EXPLOIT,
            score=prob,
            facet_id=FACET_ID,
        )

    def _explore(self, state: BayesState, picker: Picker) -> SelectedItem | None:
        post = state.posterior
        pick = picker.uncertain(post, "explore")
        if pick is None:
            return None
        row, reason = pick
        prob = float(post.like_probability(np.asarray([row], dtype=np.int64))[0])
        return _item(
            state.catalog, row, reason, slot=SelectionSlot.EXPLORE, score=prob, facet_id=None
        )

    def _coverage(
        self, state: BayesState, picker: Picker, gen: np.random.Generator
    ) -> SelectedItem | None:
        pick = picker.coverage(gen, "coverage")
        if pick is None:
            return None
        row, reason = pick
        prob = float(state.posterior.like_probability(np.asarray([row], dtype=np.int64))[0])
        return _item(
            state.catalog, row, reason, slot=SelectionSlot.COVERAGE, score=prob, facet_id=None
        )

    def _cards(
        self,
        state: BayesState,
        picker: Picker,
        gen: np.random.Generator,
        k: int,
        *,
        share: float,
        coverage: bool,
    ) -> list[SelectedItem]:
        out: list[SelectedItem] = []
        for _ in range(k):
            explore = gen.random() < share
            if coverage:
                it = self._coverage(state, picker, gen)
            elif explore:
                it = self._explore(state, picker)
            else:
                it = self._exploit(state, picker, gen, state.params.batch_lambda)
            if it is None:
                break
            out.append(it)
        return out

    def _pairs(
        self,
        state: BayesState,
        picker: Picker,
        gen: np.random.Generator,
        k: int,
        *,
        share: float,
        coverage: bool,
    ) -> list[SelectedItem]:
        out: list[SelectedItem] = []
        p = state.params
        cat = state.catalog
        for _ in range(k):
            if picker.remaining < 2:
                break
            if coverage:
                a = self._coverage(state, picker, gen)
                b = self._coverage(state, picker, gen)
                pair = [a, b]
            else:
                res = picker.eig_pair(state.posterior, share, p.pair_shortlist, p.eig_nodes)
                if res is None:  # pragma: no cover (remaining >= 2 was checked)
                    break
                ra, rb, eig, mean, sd, n_pairs = res
                prob = 1.0 / (1.0 + math.exp(-mean / math.sqrt(1.0 + math.pi * sd * sd / 8.0)))
                reason = (
                    f"uncertainty: max expected information gain {eig:.3f} bits over "
                    f"{n_pairs} candidate pairs (predicted P(this > other) {{p:.2f}}, utility "
                    f"difference {mean:+.2f} +/- {sd:.2f})"
                )
                slot = SelectionSlot.UNCERTAINTY
                pair = [
                    _item(cat, ra, reason.format(p=prob), slot=slot, score=eig, facet_id=FACET_ID),
                    _item(
                        cat, rb, reason.format(p=1 - prob), slot=slot, score=eig, facet_id=FACET_ID
                    ),
                ]
            items = [it for it in pair if it is not None]
            if len(items) < 2:  # pragma: no cover (remaining >= 2 was checked)
                break
            if gen.random() < 0.5:
                items.reverse()  # randomize left/right against position bias
            out.extend(items)
        return out

    def _grid(
        self,
        state: BayesState,
        picker: Picker,
        gen: np.random.Generator,
        k: int,
        *,
        share: float,
        coverage: bool,
    ) -> list[SelectedItem]:
        k = min(k, picker.remaining)
        if k == 0:
            return []
        out: list[SelectedItem] = []
        if coverage:
            for _ in range(k):
                it = self._coverage(state, picker, gen)
                if it is not None:
                    out.append(it)
        else:
            n_explore = grid_explore_count(k, share, gen)
            for _ in range(k - n_explore):
                it = self._exploit(state, picker, gen, state.params.grid_lambda)
                if it is not None:
                    out.append(it)
            for _ in range(n_explore):
                it = self._explore(state, picker)
                if it is not None:
                    out.append(it)
        order = gen.permutation(len(out))
        return [out[int(i)] for i in order]

    # ------------------------------------------------------------------------------ update

    def update(self, state: BayesState, event: InteractionEvent) -> BayesState:
        """Record ``event`` in the ledger; rows and posterior are re-derived lazily from it.

        A ``served`` event also re-keys the RNG to ``RngState.for_served(seed, seq)``.
        """
        ledger = state.ledger.apply(event, state.catalog)
        if isinstance(event, ServedEvent):
            rng = RngState.for_served(state.seed, ledger.event_count)
            return replace(state, ledger=ledger, rng=rng)
        return replace(state, ledger=ledger)

    # ------------------------------------------------------------------------------ recommend

    def recommend(
        self, state: BayesState, n: int, diversity: float
    ) -> tuple[list[Scored], BayesState]:
        """Posterior-mean ranking with MMR (lambda = 1 - diversity) plus Thompson wildcards."""
        check_count("n", n)
        lam = 1.0 - check_diversity(diversity)
        p = state.params
        muted, boost = state.facet
        share = recommendation_share(p, state.ledger.exploration, muted, boost)
        gen = state.rng.generator()
        recs = rank_single(
            state.catalog,
            state.ledger,
            state.evidence,
            state.posterior,
            p,
            n=n,
            lam=lam,
            share=share,
            gen=gen,
            facet_id=FACET_ID,
        )
        return recs, replace(state, rng=RngState.from_generator(gen))

    # ------------------------------------------------------------------------------ profile

    def profile(self, state: BayesState) -> TasteProfile:
        """One facet (``f0``, the posterior-mean direction) plus the ledger summary."""
        post = state.posterior
        led = state.ledger
        cat = state.catalog
        ev = state.evidence
        positives = ev.positive_rows
        reps: list[int] = []
        if positives.size:
            u = post.utility()[positives]
            reps = [int(positives[j]) for j in np.argsort(-u, kind="stable")[:_REPRESENTATIVES]]
        muted, boost = state.facet
        facet = Facet(
            facet_id=FACET_ID,
            weight=1.0,
            confidence=post.facet_confidence(),
            supporting_interactions=ev.support,
            representative_item_ids=tuple(cat.item_ids[r] for r in reps),
            muted=muted,
            boost=boost,
            # QA3: labelled from the facet's members (all likes), like multifacet's facets.
            label=facet_label(
                cat, [int(r) for r in positives], self.item_attributes, self.label_vocabulary
            ),
        )
        phase = "coverage" if in_coverage(ev, state.params.coverage_mass) else "active learning"
        spread = liked_cluster_count(cat, positives)
        notes = [
            f"single facet: Bayesian logistic / Bradley-Terry posterior in PCA space "
            f"(d={post.dim}) of {cat.embedding_model}",
            f"selection phase: {phase}",
            "confidence = 1 - posterior variance / prior variance along the taste direction",
            "labels are our best guess at words for what you picked; they never rank items",
        ]
        if spread >= 2:  # one cluster is already a single look
            # Review UX4-04 (decision: show B's single taste honestly, ADR-0004 amendment
            # 2026-12-30, Phase 5): mixed likes are averaged into one direction.
            notes.append(
                f"one overall taste: your likes span {spread} catalog clusters, and this model "
                "keeps a single taste direction, so they are averaged into one; the "
                "multi-facet model keeps separate looks"
            )
        return TasteProfile(
            strategy=_NAME,
            facets=(facet,),
            liked_item_ids=led.liked,
            disliked_item_ids=led.disliked,
            removed_item_ids=led.removed,
            interaction_count=led.interaction_count,
            exploration=led.exploration,
            notes=tuple(notes),
        )

    def diagnostics(self, state: BayesState) -> dict[str, JSONValue]:
        """Lab-mode summary of the posterior (no RNG)."""
        return {
            "model": "Bayesian Bradley-Terry / logistic, Laplace posterior",
            **posterior_diagnostics(state, state.params),
        }


def rank_single(
    catalog: CatalogView,
    ledger: InteractionLedger,
    evidence: FoldedEvidence,
    post: Posterior,
    p: BayesParams,
    *,
    n: int,
    lam: float,
    share: float,
    gen: np.random.Generator,
    facet_id: str | None,
    tag: str = "",
) -> list[Scored]:
    """Recommendations from one posterior: mean ranking + MMR + Thompson wildcards."""
    candidates = recommend_candidates(catalog, ledger, evidence, p.exclude_seen)
    rel, order = mean_ranking(post, candidates, p.rec_ucb)
    total = min(n, order.size)
    n_explore = min(total, round(total * share))
    exploit = mmr(
        catalog.embeddings,
        order,
        mmr_relevance(rel, order, p.shortlist),
        total - n_explore,
        lam,
        shortlist=p.shortlist,
    )
    taken = np.zeros(catalog.size, dtype=np.bool_)
    taken[exploit] = True
    pool = order[~taken[order]]
    tau = temperature(p, ledger.exploration)
    wild = thompson_wildcards(
        catalog, post, pool, liked_rows=evidence.positive_rows, count=n_explore, gen=gen, tau=tau
    )
    rows = [int(r) for r in exploit] + [r for r, _ in wild]
    probs = post.like_probability(np.asarray(rows, dtype=np.int64)) if rows else np.zeros(0)
    prob_of = {r: float(pr) for r, pr in zip(rows, probs, strict=True)}
    parts = post.score_parts(np.asarray(rows, dtype=np.int64))
    positions = explore_positions(len(exploit) + len(wild), len(wild))
    exploit_iter = iter(int(r) for r in exploit)
    wild_iter = iter(wild)
    positives = evidence.positive_rows
    out: list[Scored] = []
    for pos in range(len(exploit) + len(wild)):
        if pos in positions:
            row, reason = next(wild_iter)
            out.append(
                Scored(
                    item_id=catalog.item_ids[row],
                    score=prob_of[row],
                    reasoning=f"{tag}{reason}; posterior P(like) {prob_of[row]:.2f}",
                    facet_id=None,
                    tags=score_part_tags(parts[row]),
                    slot=SelectionSlot.EXPLORE,
                )
            )
            continue
        row = next(exploit_iter)
        because, phrase = because_reason(catalog, row, positives)
        reason = f"{tag}{phrase}; posterior P(like) {prob_of[row]:.2f}"
        if lam < 1.0:
            reason += f"; MMR lambda={lam:.2f}"
        out.append(
            Scored(
                item_id=catalog.item_ids[row],
                score=prob_of[row],
                reasoning=reason,
                because_item_ids=because,
                facet_id=facet_id,
                tags=score_part_tags(parts[row]),
                slot=SelectionSlot.EXPLOIT,
            )
        )
    return out


def liked_cluster_count(catalog: CatalogView, positives: I64) -> int:
    """Distinct k-medoids clusters (``CatalogView.cluster_labels``) among the positive rows."""
    if positives.size == 0:
        return 0
    return int(np.unique(catalog.cluster_labels[positives]).size)


def posterior_diagnostics(state: BayesState, p: BayesParams) -> dict[str, JSONValue]:
    """Posterior summary shared by ``bayes_bt`` and ``hybrid`` (no RNG)."""
    post = state.posterior
    ev = state.evidence
    led = state.ledger
    fit = post.fit
    cov = post.w_covariance
    top_var = np.sort(np.linalg.eigvalsh(cov))[::-1][:3]
    last_eig: float | None = None
    if ev.comparisons:
        last = max(range(len(ev.comparisons)), key=lambda i: ev.comparisons[i].order)
        before = fit_posterior(state.catalog, p, ev, drop_comparison=last)
        cp = ev.comparisons[last]
        eig, _, _ = before.pair_eig(np.asarray([cp.winner, cp.loser], dtype=np.int64), p.eig_nodes)
        last_eig = round(float(eig[0, 1]), 6)
    muted, boost = state.facet
    return {
        "space": f"PCA d={post.dim} of {state.catalog.embedding_model}",
        "phase": "coverage" if in_coverage(ev, p.coverage_mass) else "active learning",
        "posterior_mean_norm": round(float(np.linalg.norm(post.w)), 6),
        "bias": round(post.b, 6),
        "newton_steps": fit.steps,
        "grad_norm": float(f"{fit.grad_norm:.3e}"),
        "converged": fit.grad_norm < 1e-6,
        "unary_rows": len(ev.verdicts),
        "pairwise_rows": len(ev.comparisons),
        "effective_evidence": round(fit.evidence, 6),
        "posterior_trace": round(float(np.trace(cov)), 6),
        "posterior_logdet": round(post.logdet_covariance(), 6),
        "posterior_entropy_nats": round(post.entropy_nats(), 6),
        "top_variances": [round(float(v), 6) for v in top_var],
        "prior_var_w": p.prior_var_w,
        "facet_confidence": round(post.facet_confidence(), 6),
        "last_answered_pair_eig_bits": last_eig,
        "supporting_events": ev.support,
        # Review UX4-04: how many catalog clusters the single taste direction averages over.
        "liked_clusters": liked_cluster_count(state.catalog, ev.positive_rows),
        "interaction_count": led.interaction_count,
        "removed": len(led.removed),
        "unseen_pool": state.catalog.size - len(led.excluded),
        "exploration": led.exploration,
        "thompson_temperature": round(temperature(p, led.exploration), 6),
        "selection_explore_share": round(selection_share(p, led.exploration, muted, boost), 6),
        "recommendation_explore_share": round(
            recommendation_share(p, led.exploration, muted, boost), 6
        ),
        "facet_muted": muted,
        "facet_boost": boost,
        "event_count": led.event_count,
        "undone": len(led.undone),
    }
