r"""Strategy C — ``multifacet``: a mixture of taste facets, each with its own Bayesian posterior.

Strategies A and B learn one taste direction, so a designer who loves both "mid-century walnut"
and "brutalist concrete" gets the average of the two (the "beige problem"). C keeps ``K``
**facets**, one per distinct aesthetic in the positive evidence.

Facets: online DP-means over the likes
======================================

Positive verdicts (likes, saves, grid picks, "both"; :mod:`~tastegraph_ml.strategies._evidence`)
are processed **in the order they were given** (the history position of each item's latest
positive verdict), in the served embedding space (L2-normalized ``x_i``, cosine similarity):

* the first like founds cluster 1;
* each later like joins the cluster whose centroid ``mu_k`` (the normalized weighted sum of its
  members) is most similar, if ``cos(x, mu_k) >= tau_birth`` (or once ``4 x max_facets``
  clusters exist);
* otherwise it founds a new cluster.

This is the sequential DP-means rule (Kulis & Jordan 2012), the small-variance limit of a
Dirichlet-process (Chinese-restaurant-process) mixture: with unit vectors,
``||x - mu||^2 = 2 - 2 cos``, so the birth threshold is the DP-means penalty
``lambda = 2 (1 - tau_birth)`` on opening a cluster. ``tau_birth`` adapts to the catalog: it is
the ``birth_quantile`` (default 0.75) quantile of the cosine between 4,096 random item pairs
(a fixed, seeded sample), i.e. a like opens a new cluster unless it is closer to an existing
one than three quarters of random catalog pairs are to each other. No Lloyd refinement is run.

Growth alone over-segments noisy users (MLR-04: every stray like founded a facet and took
slots). Two penalties on small or redundant clusters follow the online pass:

* **merge**: clusters whose centroids have drifted to ``cos >= tau_merge`` are merged (most
  similar pair first, repeatedly); the merged cluster keeps the *older* founder, so its id
  survives. ``tau_merge`` is the ``merge_quantile`` (default 0.95) random-pair cosine: a
  centroid averages its members and shares the catalog's common direction, so centroids of
  distinct tastes are far more similar than single items, and merging at ``tau_birth``
  collapsed multi-modal users to one facet (tuning split, 2026-12-30);
* **prune**: only a cluster whose member weight reaches ``min_facet_mass`` (default 2.0, i.e.
  two likes) and whose like share in its region reaches ``min_like_share`` (default 0.0, i.e.
  off: on the tuning split it removed true facets as often as noise ones) becomes a **facet**
  that holds recommendation slots, at most ``max_facets`` of them (the heaviest). Lighter
  clusters stay *candidates*: their likes still feed the global
  posterior (and the wildcards), and they become facets once enough evidence arrives.

**Stable facet ids.** A facet's id is ``"f" + blake2b(founder item id)[:8 hex]``: a function of
the item that founded it, not of positions or sequence numbers. Consequences, all tested:

* appending evidence never renames an existing facet; a facet only disappears by merging into
  an older one (whose id it then shares in effect) or, at the ``max_facets`` cap, by being
  outweighed;
* ``remove_item`` of a non-founder, or ``undo`` of an unrelated event, keeps every id;
* removing the founder (or retracting its like) dissolves that facet; its members are
  re-clustered and may found a facet with a new id (edits on the old id then become no-ops,
  as for any unknown facet);
* "remove x" gives exactly the facets of a session that never liked x (ids included).

Per-facet posterior
===================

Each facet ``k`` has its own Laplace posterior (the model of ``bayes_bt``, same prior, in PCA
space) fitted to: its members as unary likes; **every** negative verdict as a unary dislike with
weight ``c * r_k(x)``, where ``r_k = softmax_j(cos(x, mu_j) / T)`` is the dislike's
responsibility for facet ``k`` (``T`` = ``responsibility_temp``); and the left/right / grid
comparisons whose winner is closest to ``mu_k``. A global posterior over all rows (exactly
``bayes_bt``'s) serves cold start (no facet yet) and the wildcards.

* **mass** ``m_k`` = member weight + assigned comparison weight;
* **confidence** ``c_k = 1 - (u_k^T Sigma_k u_k) / sigma_w^2`` along the facet's posterior-mean
  direction ``u_k`` (as in ``bayes_bt``);
* **weight** (``Facet.weight``, the share of recommendation slots before user edits)
  ``m_k c_k / sum_j m_j c_j`` -- the brief's "facet weight x confidence";
* **allocation** ``a_k = weight_k * boost_k`` (0 when muted).

Selection (``select_next``)
===========================

Stage-1 coverage and the exploration share ``s`` are those of ``bayes_bt``.

* **Swipe / feed.** Each card is a wildcard with probability ``s`` (the medoid of an unvisited
  cluster: a region that could found a new facet; no facet id); otherwise an exploit card for a
  facet drawn with probability ``a_k / sum a``: the best unseen item under a Thompson draw from
  that facet's posterior (facet id set).
* **Pair.** With at least two unmuted facets and probability ``cross_pair_prob``: a
  **cross-facet** pair (the best unseen match of each of the two facets with the largest
  allocation: "which aesthetic do you weigh more?"). Otherwise a **within-facet** max-EIG pair
  (BALD, as in ``bayes_bt``) under the posterior of a facet drawn with probability
  ``proportional to a_k (1 - c_k)`` (the facets that are both wanted and uncertain).
* **Grid.** ``n_e = round(k s)`` explore cells (at least one): when ``n_e >= 2`` one of them is an
  *uncertainty* cell for the least confident unmuted facet (a hot Thompson draw at ``tau_max``),
  the rest are wildcards. The exploit cells are split across facets by largest remainder on
  ``a_k``, each from its own Thompson draw with an MMR penalty against the grid. Shuffled.

Recommendations (``recommend``)
===============================

``round(n s_rec)`` wildcard slots (all if every facet is muted), as in ``bayes_bt``. The exploit
slots are split across unmuted facets by largest remainder on ``a_k`` and **interleaved** by
smooth weighted round-robin (each facet appears at evenly spread positions). Each facet's next
item is its best remaining candidate by MMR (Carbonell & Goldstein 1998) with
``lambda = 1 - diversity``, on its min-max-normalized posterior-mean utility, penalized by the
cosine to every item already on the page. Scores are the facet's moderated ``P(like)``;
``because_item_ids`` are the nearest likes *of that facet*. A muted facet gets no slots; a boost
raises its share. With no facet yet, C ranks by the global posterior (``bayes_bt``'s ranking).

Profile
=======

One :class:`~tastegraph_ml.types.Facet` per facet in founding order, with its representatives
(members closest to the centroid), confidence, weight, support and a label: with a
``label_vocabulary``, the aesthetic phrases nearest the representatives' mean image vector
(zero-shot text probes, :mod:`tastegraph_ml.labels`); otherwise the dominant categories (and,
if the strategy was given ``item_attributes``, majority attribute values). Labels never rank
anything.

Tuned on the tuning split (ADR-0004 amendments 2026-12-30): ``merge_quantile = 0.95``,
``min_facet_mass = 2`` and ``min_like_share = 0`` (C's merge / prune), and ``facet_penalty = 0``
(the Phase 3 stage-2 rule kept the penalty off). The evidence weights, ``grid_pairwise`` and the
shared exploration default (0.3, ``tastegraph_ml.ledger``) were checked by the same study and
left unchanged. Everything else (priors, ``birth_quantile``, temperatures, shortlists) is still a
**Proposed** default; the Phase 5 tuning grid is pre-registered in ADR-0007 (amendment
2026-12-30, Phase 5).

References:
    Kulis, B. & Jordan, M. I. (2012). Revisiting k-means: new algorithms via Bayesian
    nonparametrics. *Proc. ICML 2012*.
    Aldous, D. J. (1985). Exchangeability and related topics. *Ecole d'Ete de Probabilites de
    Saint-Flour XIII*, LNM 1117 (the Chinese restaurant process).
    Bradley & Terry (1952); MacKay (1992); Houlsby et al. (2011); Thompson (1933); Russo et al.
    (2018); Carbonell & Goldstein (1998): see :mod:`tastegraph_ml.strategies.bayes_bt`.
"""

from __future__ import annotations

import hashlib
import math
import weakref
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from functools import cached_property
from typing import Any, ClassVar, Self

import numpy as np
from numpy.typing import NDArray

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
    nearest_rows,
    ranked,
)
from tastegraph_ml.strategies._evidence import (
    Comparison,
    FoldedEvidence,
    Verdict,
    design,
    fold,
)
from tastegraph_ml.strategies._picker import Picker, top_rows
from tastegraph_ml.strategies._posterior import (
    Posterior,
    feature_space,
    fit_laplace,
    prior_precision,
)
from tastegraph_ml.strategies.bayes_bt import (
    BayesParams,
    ItemAttributes,
    explore_positions,
    facet_label,
    fit_posterior,
    grid_explore_count,
    in_coverage,
    mmr_relevance,
    rank_single,
    recommend_candidates,
    recommendation_share,
    selection_share,
    temperature,
    thompson_wildcards,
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
    "FacetModel",
    "FacetSet",
    "MultiFacetParams",
    "MultiFacetState",
    "MultiFacetStrategy",
    "birth_threshold",
    "derive_facets",
    "facet_id_for",
    "fill_facet_slots",
    "largest_remainder",
    "penalised_split_merge",
    "smooth_round_robin",
    "ward_cost",
]

_NAME = "multifacet"
_REPRESENTATIVES = 4
_NEAREST_LIKES = 3
_THRESHOLD_PAIRS = 4096
_GROUP_FACTOR = 4  # clusters tracked (candidates included) = 4 x max_facets


@dataclass(frozen=True, slots=True)
class MultiFacetParams(BayesParams):
    """Hyperparameters of :class:`MultiFacetStrategy`: those of ``bayes_bt`` plus the facets'.

    Attributes:
        birth_quantile: Quantile of the random-pair cosine used as the birth threshold.
        merge_quantile: Quantile of the random-pair cosine above which two cluster centroids are
            merged (``>= birth_quantile``; a centroid averages its members, so centroids of
            distinct tastes are more similar than single items and need a higher bar).
        max_facets: Cap on the number of slot-holding facets ``K``.
        min_facet_mass: Member weight a cluster needs before it becomes a slot-holding facet;
            lighter clusters stay candidates (their likes still feed the global posterior).
        min_like_share: Minimum share of likes among the verdicts in a cluster's region for it
            to hold slots (a region the user mostly rejects is noise).
        responsibility_temp: Softmax temperature ``T`` of dislike responsibilities.
        cross_pair_prob: Probability of a cross-facet pair when two facets are active.
        facet_penalty: Penalised split / merge (Phase 3, MLR-04 residual): the cost of one more
            cluster in the DP-means objective ``sum_k sum_{i in k} w_i ||x_i - m_k||^2 +
            lambda K``, in units of the birth penalty ``2 (1 - tau_birth)``. ``0`` turns the pass
            off (the Phase 2 behaviour).
    """

    birth_quantile: float = 0.75
    merge_quantile: float = 0.95
    max_facets: int = 5
    min_facet_mass: float = 2.0
    min_like_share: float = 0.0
    responsibility_temp: float = 0.1
    cross_pair_prob: float = 0.3
    facet_penalty: float = 0.0

    def __post_init__(self) -> None:
        fp = self.facet_penalty
        if isinstance(fp, bool) or not isinstance(fp, int | float) or not (0.0 <= fp < math.inf):
            raise ValueError(f"facet_penalty must be a number >= 0, got {fp!r}")
        BayesParams.__post_init__(self)
        for name in ("birth_quantile", "merge_quantile", "cross_pair_prob", "min_like_share"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int | float):
                raise ValueError(f"{name} must be a number, got {value!r}")
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1], got {value!r}")
        t = self.responsibility_temp
        if isinstance(t, bool) or not isinstance(t, int | float) or not (0.0 < t < math.inf):
            raise ValueError(f"responsibility_temp must be > 0, got {t!r}")
        m = self.max_facets
        if isinstance(m, bool) or not isinstance(m, int) or m < 1:
            raise ValueError(f"max_facets must be an int >= 1, got {m!r}")
        mm = self.min_facet_mass
        if isinstance(mm, bool) or not isinstance(mm, int | float) or not (0.0 <= mm < math.inf):
            raise ValueError(f"min_facet_mass must be a number >= 0, got {mm!r}")
        if self.merge_quantile < self.birth_quantile:
            raise ValueError(
                f"merge_quantile ({self.merge_quantile!r}) must be >= birth_quantile "
                f"({self.birth_quantile!r})"
            )
        for name in (
            "birth_quantile",
            "merge_quantile",
            "cross_pair_prob",
            "responsibility_temp",
            "min_facet_mass",
            "min_like_share",
            "facet_penalty",
        ):
            object.__setattr__(self, name, float(getattr(self, name)))


_THRESHOLDS: weakref.WeakKeyDictionary[CatalogView, dict[float, float]] = (
    weakref.WeakKeyDictionary()
)


def birth_threshold(catalog: CatalogView, quantile: float) -> float:
    """The ``quantile`` of ``cos(x_i, x_j)`` over a fixed sample of random item pairs.

    Deterministic: the pairs come from ``PCG64(0)``; cached per catalog view and quantile.
    """
    per = _THRESHOLDS.setdefault(catalog, {})
    if quantile in per:
        return per[quantile]
    n = catalog.size
    if n < 2:
        value = 0.0
    else:
        gen = np.random.default_rng(0)
        i = gen.integers(0, n, _THRESHOLD_PAIRS)
        j = (i + gen.integers(1, n, _THRESHOLD_PAIRS)) % n  # j != i
        x = catalog.embeddings
        sims = np.einsum("ij,ij->i", x[i].astype(np.float64), x[j].astype(np.float64))
        value = float(np.quantile(sims, quantile))
    per[quantile] = value
    return value


def facet_id_for(item_id: str) -> str:
    """Stable facet id from the founding item: ``"f" + blake2b(item_id, 4 bytes).hex()``."""
    return "f" + hashlib.blake2b(item_id.encode(), digest_size=4).hexdigest()


def largest_remainder(weights: F64, total: int) -> list[int]:
    """Split ``total`` slots proportionally to ``weights`` (Hamilton; ties -> lower index)."""
    s = float(weights.sum())
    if total <= 0 or s <= 0.0:
        return [0] * weights.size
    exact = weights / s * total
    base = np.floor(exact).astype(np.int64)
    rest = total - int(base.sum())
    order = np.argsort(-(exact - base), kind="stable")
    for j in order[:rest]:
        base[int(j)] += 1
    return [int(b) for b in base]


def smooth_round_robin(counts: list[int]) -> list[int]:
    """Interleave ``counts[j]`` copies of each ``j`` evenly (smooth weighted round-robin)."""
    total = sum(counts)
    current = [0] * len(counts)
    out: list[int] = []
    for _ in range(total):
        for j, c in enumerate(counts):
            current[j] += c
        best = max(range(len(counts)), key=lambda j: (current[j], -j))
        out.append(best)
        current[best] -= total
    return out


@dataclass(frozen=True, eq=False)
class FacetModel:
    """One facet: members, centroid, assigned comparisons and its own posterior.

    Attributes:
        facet_id: Stable id (:func:`facet_id_for` of the founder).
        founder: Catalog row of the founding like.
        members: Rows of the member likes (founding order).
        member_weights: Row weight of each member.
        centroid: Normalized weighted sum of the member embeddings (``(D,)``).
        comparisons: Comparisons whose winner is closest to this facet.
        posterior: The facet's Laplace posterior.
        mass: Member weight + comparison weight.
        support: Number of history events contributing to the facet.
        muted: User mute state.
        boost: User boost.
    """

    facet_id: str
    founder: int
    members: I64
    member_weights: F64
    centroid: F64
    comparisons: tuple[Comparison, ...]
    posterior: Posterior
    mass: float
    support: int
    muted: bool
    boost: float

    @cached_property
    def confidence(self) -> float:
        """Posterior confidence along the facet's taste direction (see ``bayes_bt``)."""
        return self.posterior.facet_confidence()


@dataclass(frozen=True, eq=False)
class FacetSet:
    """All facets of a state plus the global posterior."""

    facets: tuple[FacetModel, ...]
    global_posterior: Posterior
    threshold: float
    candidates: int = 0

    @cached_property
    def weights(self) -> F64:
        """``Facet.weight``: ``m_k c_k / sum_j m_j c_j`` (mass share if all confidences are 0)."""
        if not self.facets:
            return np.zeros(0)
        mass = np.asarray([f.mass for f in self.facets], dtype=np.float64)
        raw = mass * np.asarray([f.confidence for f in self.facets], dtype=np.float64)
        if float(raw.sum()) <= 0.0:
            raw = mass
        out: F64 = raw / float(raw.sum())
        return out

    @cached_property
    def allocation(self) -> F64:
        """``a_k = weight_k * boost_k``, 0 for muted facets."""
        if not self.facets:
            return np.zeros(0)
        boost = np.asarray([0.0 if f.muted else f.boost for f in self.facets], dtype=np.float64)
        out: F64 = self.weights * boost
        return out

    @property
    def active(self) -> bool:
        """True if at least one facet is unmuted."""
        return bool(self.facets) and float(self.allocation.sum()) > 0.0

    def get(self, facet_id: str) -> FacetModel | None:
        """The facet with ``facet_id`` (None if unknown)."""
        return next((f for f in self.facets if f.facet_id == facet_id), None)


type _Group = tuple[int, list[Verdict], F64]
"""``(founder row, members in founding order, weighted sum of member embeddings)``."""


def _cos(total: F64, xv: F64) -> float:
    norm = float(np.linalg.norm(total))
    return float(xv @ total) / norm if norm > 1e-12 else -1.0


def _cluster(
    catalog: CatalogView, positives: tuple[Verdict, ...], threshold: float, max_groups: int
) -> list[_Group]:
    """Online DP-means over ``positives``: ``[(founder, members, weighted sum)]``, founding order.

    At ``max_groups`` clusters (candidates included) a far like joins its nearest cluster.
    """
    x = catalog.embeddings
    groups: list[_Group] = []
    for v in positives:
        xv = x[v.row].astype(np.float64)
        if groups:
            sims = [_cos(total, xv) for _, _, total in groups]
            j = int(np.argmax(sims))
            if sims[j] >= threshold or len(groups) >= max_groups:
                founder, members, total = groups[j]
                members.append(v)
                groups[j] = (founder, members, total + v.weight * xv)
                continue
        groups.append((v.row, [v], v.weight * xv))
    return groups


def _merge(groups: list[_Group], threshold: float) -> list[_Group]:
    """Merge clusters whose centroids drifted to ``cos >= threshold`` (most similar pair first).

    The merged cluster keeps the **older** founder (so its facet id survives) and its members
    stay in founding (history) order. Deterministic; a no-op when no pair is that close.
    """
    out = list(groups)
    while len(out) > 1:
        cents = np.vstack([t / max(float(np.linalg.norm(t)), 1e-12) for *_, t in out])
        sims = cents @ cents.T
        np.fill_diagonal(sims, -np.inf)
        i, j = np.unravel_index(int(np.argmax(sims)), sims.shape)
        if float(sims[i, j]) < threshold:
            break
        a, b = (int(i), int(j)) if i < j else (int(j), int(i))  # a is the older cluster
        founder, members, total = out[a]
        merged = sorted([*members, *out[b][1]], key=lambda v: v.order)
        out[a] = (founder, merged, total + out[b][2])
        del out[b]
    return out


_SPLIT_ITERATIONS = 10
_PENALTY_ROUNDS = 50


def _sse(rows: F64, weights: F64) -> float:
    """Weighted within-cluster sum of squares ``sum_i w_i ||x_i - m||^2`` (``m``: weighted mean)."""
    total = float(weights.sum())
    if total <= 0.0:
        return 0.0
    mean = weights @ rows / total
    return float(weights @ np.sum((rows - mean) ** 2, axis=1))


def _two_means(rows: F64, weights: F64, seeds: tuple[int, int]) -> NDArray[np.bool_]:
    """Deterministic weighted 2-means: a boolean mask of the members on the second seed's side.

    Seeds are row indices; Lloyd iterations stop at convergence or after ``_SPLIT_ITERATIONS``.
    Ties go to the first side.
    """
    centres = rows[list(seeds)].copy()
    side = np.zeros(rows.shape[0], dtype=np.bool_)
    for _ in range(_SPLIT_ITERATIONS):
        d0 = np.sum((rows - centres[0]) ** 2, axis=1)
        d1 = np.sum((rows - centres[1]) ** 2, axis=1)
        new = d1 < d0
        if not new.any() or new.all():
            return new
        if np.array_equal(new, side):
            break
        side = new
        for j, mask in enumerate((~side, side)):
            centres[j] = weights[mask] @ rows[mask] / float(weights[mask].sum())
    return side


def _founder_key(group: _Group, established: frozenset[int]) -> tuple[bool, int]:
    """Sort key of a founder: established founders (facet ids already handed out) first, then
    the earlier founding verdict (review RV3-04)."""
    founder, members, _ = group
    return founder not in established, min(v.order for v in members if v.row == founder)


def _try_split(
    catalog: CatalogView, group: _Group, lam: float, established: frozenset[int] = frozenset()
) -> tuple[_Group, _Group] | None:
    """Split ``group`` in two when that lowers ``SSE + lambda K`` (SSE drop > ``lambda``).

    The founder's side keeps the founder (so its facet id survives); the other side is founded
    by its oldest ``established`` founder if it holds one (review RV3-04: an earlier merge may
    have absorbed it), else by its earliest member in history order. Seeds: the founder and the
    member farthest from it.
    """
    founder, members, _ = group
    if len(members) < 2:
        return None
    x = catalog.embeddings
    rows = np.vstack([x[v.row].astype(np.float64) for v in members])
    weights = np.asarray([v.weight for v in members], dtype=np.float64)
    first = next(k for k, v in enumerate(members) if v.row == founder)
    far = int(np.argmax(np.sum((rows - rows[first]) ** 2, axis=1)))
    if far == first:
        return None
    side = _two_means(rows, weights, (first, far))
    if not side.any() or side.all():
        return None
    gain = _sse(rows, weights) - _sse(rows[~side], weights[~side]) - _sse(rows[side], weights[side])
    if gain <= lam:
        return None
    if side[first]:
        side = ~side
    keep = [v for v, s in zip(members, side, strict=True) if not s]
    move = [v for v, s in zip(members, side, strict=True) if s]
    total_keep: F64 = weights[~side] @ rows[~side]
    total_move: F64 = weights[side] @ rows[side]
    held = [v for v in move if v.row in established]
    new_founder = min(held or move, key=lambda v: v.order).row
    return (founder, keep, total_keep), (new_founder, move, total_move)


def ward_cost(a: _Group, b: _Group) -> float:
    """SSE increase when ``a`` and ``b`` merge (Ward): ``W_a W_b / (W_a + W_b) ||m_a - m_b||^2``."""
    wa = sum(v.weight for v in a[1])
    wb = sum(v.weight for v in b[1])
    if wa <= 0.0 or wb <= 0.0:
        return 0.0
    diff = a[2] / wa - b[2] / wb
    return float(wa * wb / (wa + wb) * float(diff @ diff))


def _split_pass(
    catalog: CatalogView,
    groups: list[_Group],
    lam: float,
    max_groups: int,
    established: frozenset[int] = frozenset(),
) -> tuple[list[_Group], bool]:
    """Split every cluster (and its parts) while profitable; ``(groups, changed)``."""
    out: list[_Group] = []
    queue = list(groups)
    changed = False
    while queue:
        g = queue.pop(0)
        fits = len(out) + len(queue) + 1 < max_groups
        parts = _try_split(catalog, g, lam, established) if fits else None
        if parts is None:
            out.append(g)
        else:
            queue[0:0] = list(parts)
            changed = True
    return out, changed


def _merge_pass(
    groups: list[_Group], lam: float, established: frozenset[int] = frozenset()
) -> tuple[list[_Group], bool]:
    """Merge the cheapest pair while its Ward cost is below ``lambda``; ``(groups, changed)``.

    The merged cluster keeps the founder that sorts first by :func:`_founder_key` (an
    established founder, then the older one) and takes that cluster's place in the list. List
    position is not founding order once a split part has been inserted (review RV3-04).
    """
    out = list(groups)
    changed = False
    while len(out) > 1:
        cost, i, j = min(
            (ward_cost(out[a], out[b]), a, b)
            for a in range(len(out))
            for b in range(a + 1, len(out))
        )
        if cost >= lam:
            break
        if _founder_key(out[j], established) < _founder_key(out[i], established):
            i, j = j, i
        founder, members, total = out[i]
        merged = sorted([*members, *out[j][1]], key=lambda v: v.order)
        out[i] = (founder, merged, total + out[j][2])
        del out[j]
        changed = True
    return out, changed


def penalised_split_merge(
    catalog: CatalogView, groups: list[_Group], lam: float, max_groups: int
) -> list[_Group]:
    """Lower the DP-means objective ``SSE + lambda K`` by splits and merges (MLR-04 residual).

    * **Split:** a cluster splits in two (deterministic 2-means) when the SSE drop exceeds
      ``lambda``; repeated on the parts, at most ``max_groups`` clusters in all.
    * **Merge:** the pair with the smallest Ward cost merges while that cost is below ``lambda``;
      an input founder beats a split part's new founder, then the older founder survives.

    Facet ids are therefore stable (review RV3-04): a cluster holding input founders is always
    founded by the oldest of them, so a mute or boost keyed by its facet id is not lost.

    Split and merge passes alternate until neither changes anything (at most
    ``_PENALTY_ROUNDS`` rounds). Every accepted move lowers the objective by a positive amount,
    so the passes cannot cycle. A split part is placed right after its parent.
    """
    out = list(groups)
    established = frozenset(g[0] for g in groups)
    for _ in range(_PENALTY_ROUNDS):
        out, split = _split_pass(catalog, out, lam, max_groups, established)
        out, merged = _merge_pass(out, lam, established)
        if not (split or merged):
            break
    return out


def _slot_holders(
    catalog: CatalogView,
    groups: list[_Group],
    negatives: tuple[Verdict, ...],
    threshold: float,
    params: MultiFacetParams,
) -> list[_Group]:
    """Clusters that hold recommendation slots (at most ``max_facets``, in founding order).

    A cluster qualifies when its member weight ``m`` reaches ``min_facet_mass`` and its like
    share ``m / (m + n)`` reaches ``min_like_share``, where ``n`` is the weight of the negative
    verdicts whose nearest cluster it is and that lie within ``tau_birth`` of its centroid (a
    region the user mostly rejects is noise, not a taste). The heaviest qualify first (ties to
    the older).
    """
    if not groups:
        return []
    mass = np.asarray([sum(v.weight for v in g[1]) for g in groups], dtype=np.float64)
    neg = np.zeros(len(groups))
    if negatives:
        cents = np.vstack([t / max(float(np.linalg.norm(t)), 1e-12) for *_, t in groups])
        rows = np.asarray([v.row for v in negatives], dtype=np.int64)
        sims = catalog.embeddings[rows].astype(np.float64) @ cents.T
        near = np.argmax(sims, axis=1)
        for i, v in enumerate(negatives):
            if sims[i, near[i]] >= threshold:
                neg[near[i]] += v.weight
    share = mass / np.maximum(mass + neg, 1e-12)
    eligible = [
        k
        for k in range(len(groups))
        if mass[k] >= params.min_facet_mass - 1e-12 and share[k] >= params.min_like_share - 1e-12
    ]
    keep = sorted(eligible, key=lambda k: (-mass[k], k))[: params.max_facets]
    return [groups[k] for k in sorted(keep)]


def derive_facets(
    catalog: CatalogView, params: MultiFacetParams, evidence: FoldedEvidence
) -> FacetSet:
    """Facets, per-facet posteriors and the global posterior (see the module docstring)."""
    threshold = birth_threshold(catalog, params.birth_quantile)
    max_groups = _GROUP_FACTOR * params.max_facets
    clusters = _merge(
        _cluster(catalog, evidence.positives, threshold, max_groups),
        birth_threshold(catalog, params.merge_quantile),
    )
    if params.facet_penalty > 0.0:
        lam = params.facet_penalty * 2.0 * (1.0 - threshold)
        clusters = penalised_split_merge(catalog, clusters, lam, max_groups)
    groups = _slot_holders(catalog, clusters, evidence.negatives, threshold, params)
    global_post = fit_posterior(catalog, params, evidence)
    if not groups:
        return FacetSet(
            facets=(), global_posterior=global_post, threshold=threshold, candidates=len(clusters)
        )
    x = catalog.embeddings
    centroids = np.vstack(
        [total / max(float(np.linalg.norm(total)), 1e-12) for *_, total in groups]
    )
    negatives = evidence.negatives
    if negatives:
        neg_x = x[np.asarray([v.row for v in negatives], dtype=np.int64)].astype(np.float64)
        logits = (neg_x @ centroids.T) / params.responsibility_temp
        logits -= logits.max(axis=1, keepdims=True)
        resp = np.exp(logits)
        resp /= resp.sum(axis=1, keepdims=True)
    else:
        resp = np.zeros((0, len(groups)))
    owner: dict[int, list[Comparison]] = {k: [] for k in range(len(groups))}
    for cp in evidence.comparisons:
        owner[int(np.argmax(centroids @ x[cp.winner].astype(np.float64)))].append(cp)
    space = feature_space(catalog)
    prior = prior_precision(space.dim, params.prior_var_w, params.prior_var_b, params.jitter)
    facets: list[FacetModel] = []
    for k, (founder, members, _) in enumerate(groups):
        rows = [(v.row, v, v.weight) for v in members]
        rows += [
            (v.row, v, v.weight * float(resp[i, k]))
            for i, v in enumerate(negatives)
            if v.weight * float(resp[i, k]) > 1e-9
        ]
        rows.sort(key=lambda t: t[0])  # canonical row order: bit-identical design matrices
        comps = owner[k]
        xm, ym, cm = design(
            space,
            [t[1] for t in rows],
            comps,
            np.asarray([t[2] for t in rows], dtype=np.float64),
        )
        fit = fit_laplace(xm, ym, cm, prior, max_steps=params.newton_steps, tol=params.grad_tol)
        facet_id = facet_id_for(catalog.item_ids[founder])
        muted, boost = evidence.facet_state(facet_id)
        weights = np.asarray([v.weight for v in members], dtype=np.float64)
        orders = {v.order for v in members} | {cp.order for cp in comps}
        facets.append(
            FacetModel(
                facet_id=facet_id,
                founder=founder,
                members=np.asarray([v.row for v in members], dtype=np.int64),
                member_weights=weights,
                centroid=centroids[k],
                comparisons=tuple(comps),
                posterior=Posterior(fit=fit, space=space, prior=prior),
                mass=float(weights.sum()) + float(sum(cp.weight for cp in comps)),
                support=len(orders),
                muted=muted,
                boost=boost,
            )
        )
    return FacetSet(
        facets=tuple(facets),
        global_posterior=global_post,
        threshold=threshold,
        candidates=len(clusters) - len(facets),
    )


@dataclass(frozen=True, kw_only=True, eq=False)
class MultiFacetState(StrategyState):
    """State of :class:`MultiFacetStrategy`: the ledger, the frozen hyperparameters, the RNG.

    Facets and posteriors are derived from the ledger on first access; nothing derived is
    serialized.
    """

    STRATEGY: ClassVar[str] = _NAME
    SCHEMA_VERSION: ClassVar[int] = 3  # 2: min_facet_mass (MLR-04); 3: facet_penalty

    ledger: InteractionLedger = field(default_factory=InteractionLedger)
    params: MultiFacetParams = field(default_factory=MultiFacetParams)

    @property
    def event_count(self) -> int:
        """Number of log events applied (tracked by the ledger)."""
        return self.ledger.event_count

    @cached_property
    def evidence(self) -> FoldedEvidence:
        """Observation rows folded from the ledger history."""
        return fold(self.ledger, self.catalog, self.params.weights)

    @cached_property
    def facets(self) -> FacetSet:
        """The derived facets (see :func:`derive_facets`)."""
        return derive_facets(self.catalog, self.params, self.evidence)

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
        params = MultiFacetParams.from_dict(payload["params"])
        return cls(catalog=catalog, seed=seed, rng=rng, ledger=ledger, params=params)


def _pick_index(weights: F64, u: float) -> int:
    """Index ``j`` with ``cumsum(weights)[j-1] <= u * sum < cumsum[j]`` (inverse CDF)."""
    cum = np.cumsum(weights)
    idx = int(np.searchsorted(cum, u * float(cum[-1]), side="right"))
    return min(idx, int(weights.size) - 1)


class MultiFacetStrategy:
    """Strategy C: multi-facet mixture with per-facet posteriors (name ``"multifacet"``).

    Keyword arguments build :class:`MultiFacetParams` (frozen into the state at
    :meth:`init_state`); ``item_attributes`` and ``label_vocabulary`` (zero-shot text probes)
    optionally name facets (labels only; they never rank).
    """

    def __init__(
        self,
        item_attributes: ItemAttributes | None = None,
        label_vocabulary: LabelVocabulary | None = None,
        **params: Any,
    ) -> None:
        self.params = MultiFacetParams(**params)
        self.item_attributes = item_attributes
        self.label_vocabulary = label_vocabulary

    @property
    def name(self) -> str:
        """The registry name, ``"multifacet"``."""
        return _NAME

    def init_state(self, catalog: CatalogView, seed: int) -> MultiFacetState:
        """Create an empty state over ``catalog`` with ``PCG64(seed)``."""
        return MultiFacetState(
            catalog=catalog, seed=seed, rng=RngState.from_seed(seed), params=self.params
        )

    def label(self, state: MultiFacetState, facet: FacetModel) -> str | None:
        """Best-guess words for ``facet`` (a label only), from all of its member likes.

        QA3 (facet names across strategies): every strategy labels a facet from the facet's own
        members with the shared :func:`facet_label`, so ``bayes_bt``'s single facet (all
        likes) and a ``multifacet`` / ``hybrid`` facet holding the same likes get the same name.
        """
        return facet_label(
            state.catalog,
            [int(r) for r in facet.members],
            self.item_attributes,
            self.label_vocabulary,
        )

    # ------------------------------------------------------------------------------ select

    def select_next(
        self, state: MultiFacetState, mode: InteractionMode, k: int
    ) -> tuple[Selection, MultiFacetState]:
        """Choose ``k`` cards / cells / pairs (see the module docstring for the rules)."""
        mode = InteractionMode(mode)
        check_count("k", k)
        p = state.params
        fs = state.facets
        share = selection_share(p, state.ledger.exploration, not fs.active and bool(fs.facets), 1.0)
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

    def _describe(self, state: MultiFacetState, facet: FacetModel) -> str:
        label = self.label(state, facet)
        return f"facet {facet.facet_id}" + (f" ({label})" if label else "")

    def _exploit(
        self,
        state: MultiFacetState,
        picker: Picker,
        gen: np.random.Generator,
        facet: FacetModel | None,
        *,
        lam: float,
        tau: float | None = None,
        slot: SelectionSlot = SelectionSlot.EXPLOIT,
    ) -> SelectedItem | None:
        post = state.facets.global_posterior if facet is None else facet.posterior
        tau = temperature(state.params, state.ledger.exploration) if tau is None else tau
        theta = post.draw(gen, tau)
        if facet is None:
            label = f"exploit: Thompson draw from the global posterior (tau={tau:.2f})"
        else:
            what = "uncertainty: hot" if slot is SelectionSlot.UNCERTAINTY else "exploit:"
            label = (
                f"{what} Thompson draw (tau={tau:.2f}) for {self._describe(state, facet)}, "
                f"confidence {facet.confidence:.2f},"
            )
        pick = picker.thompson(post.utility(theta[: post.dim]), lam, label)
        if pick is None:
            return None
        row, reason, _ = pick
        prob = float(post.like_probability(np.asarray([row], dtype=np.int64))[0])
        return SelectedItem(
            item_id=state.catalog.item_ids[row],
            reasoning=f"{reason}; P(like) {prob:.2f}",
            slot=slot,
            score=prob,
            facet_id=None if facet is None else facet.facet_id,
        )

    @staticmethod
    def _wildcard(
        state: MultiFacetState, picker: Picker, gen: np.random.Generator, prefix: str
    ) -> SelectedItem | None:
        pick = picker.coverage(gen, prefix)
        if pick is None:
            return None
        row, reason = pick
        post = state.facets.global_posterior
        prob = float(post.like_probability(np.asarray([row], dtype=np.int64))[0])
        slot = SelectionSlot.COVERAGE if prefix == "coverage" else SelectionSlot.EXPLORE
        suffix = "" if prefix == "coverage" else " (could become a new facet)"
        return SelectedItem(
            item_id=state.catalog.item_ids[row],
            reasoning=reason + suffix,
            slot=slot,
            score=prob,
        )

    def _draw_facet(self, state: MultiFacetState, gen: np.random.Generator) -> FacetModel | None:
        fs = state.facets
        u = gen.random()
        if not fs.facets:
            return None
        return fs.facets[_pick_index(fs.allocation, u)]

    def _cards(
        self,
        state: MultiFacetState,
        picker: Picker,
        gen: np.random.Generator,
        k: int,
        *,
        share: float,
        coverage: bool,
    ) -> list[SelectedItem]:
        out: list[SelectedItem] = []
        fs = state.facets
        for _ in range(k):
            explore = gen.random() < share
            if coverage:
                it = self._wildcard(state, picker, gen, "coverage")
            elif explore or (fs.facets and not fs.active):
                it = self._wildcard(state, picker, gen, "explore")
            else:
                facet = self._draw_facet(state, gen)
                it = self._exploit(state, picker, gen, facet, lam=state.params.batch_lambda)
            if it is None:
                break
            out.append(it)
        return out

    def _pairs(
        self,
        state: MultiFacetState,
        picker: Picker,
        gen: np.random.Generator,
        k: int,
        *,
        share: float,
        coverage: bool,
    ) -> list[SelectedItem]:
        out: list[SelectedItem] = []
        p = state.params
        fs = state.facets
        cat = state.catalog
        unmuted = [j for j, f in enumerate(fs.facets) if not f.muted]
        for _ in range(k):
            if picker.remaining < 2:
                break
            cross_coin = gen.random()
            facet_coin = gen.random()
            items: list[SelectedItem | None]
            if coverage:
                items = [
                    self._wildcard(state, picker, gen, "coverage"),
                    self._wildcard(state, picker, gen, "coverage"),
                ]
            elif len(unmuted) >= 2 and cross_coin < p.cross_pair_prob:
                items = self._cross_pair(state, picker)
            else:
                facet: FacetModel | None = None
                if unmuted:
                    need = np.asarray(
                        [
                            fs.allocation[j] * (1.0 - fs.facets[j].confidence) + 1e-12
                            for j in unmuted
                        ]
                    )
                    facet = fs.facets[unmuted[_pick_index(need, facet_coin)]]
                post = fs.global_posterior if facet is None else facet.posterior
                res = picker.eig_pair(post, share, p.pair_shortlist, p.eig_nodes)
                if res is None:  # pragma: no cover (remaining >= 2 was checked)
                    break
                ra, rb, eig, mean, sd, n_pairs = res
                prob = 1.0 / (1.0 + math.exp(-mean / math.sqrt(1.0 + math.pi * sd * sd / 8.0)))
                target = "the global posterior" if facet is None else self._describe(state, facet)
                conf = "" if facet is None else f", confidence {facet.confidence:.2f}"
                reason = (
                    f"uncertainty: refine {target}{conf}: max expected information gain "
                    f"{eig:.3f} bits over {n_pairs} candidate pairs (predicted P(this > other) "
                    "{p:.2f})"
                )
                fid = None if facet is None else facet.facet_id
                items = [
                    SelectedItem(
                        item_id=cat.item_ids[ra],
                        reasoning=reason.format(p=prob),
                        slot=SelectionSlot.UNCERTAINTY,
                        score=eig,
                        facet_id=fid,
                    ),
                    SelectedItem(
                        item_id=cat.item_ids[rb],
                        reasoning=reason.format(p=1.0 - prob),
                        slot=SelectionSlot.UNCERTAINTY,
                        score=eig,
                        facet_id=fid,
                    ),
                ]
            pair = [it for it in items if it is not None]
            if len(pair) < 2:  # pragma: no cover (remaining >= 2 was checked)
                break
            if gen.random() < 0.5:
                pair.reverse()
            out.extend(pair)
        return out

    def _cross_pair(self, state: MultiFacetState, picker: Picker) -> list[SelectedItem | None]:
        """Best unseen match of each of the two facets with the largest allocation."""
        fs = state.facets
        order = np.argsort(-fs.allocation, kind="stable")[:2]
        fa, fb = fs.facets[int(order[0])], fs.facets[int(order[1])]
        out: list[SelectedItem | None] = []
        for mine, other in ((fa, fb), (fb, fa)):
            head = top_rows(mine.posterior.utility(), picker.available, 1)
            if head.size == 0:  # pragma: no cover (remaining >= 2 was checked)
                return [None]
            row = picker.take(int(head[0]))
            prob = float(mine.posterior.like_probability(np.asarray([row], dtype=np.int64))[0])
            out.append(
                SelectedItem(
                    item_id=state.catalog.item_ids[row],
                    reasoning=(
                        f"uncertainty: chosen to resolve how much you weigh "
                        f"{self._describe(state, mine)} against {self._describe(state, other)}: "
                        f"this is the best unseen match of the first (P(like) {prob:.2f})"
                    ),
                    slot=SelectionSlot.UNCERTAINTY,
                    score=prob,
                    facet_id=mine.facet_id,
                )
            )
        return out

    def _grid(
        self,
        state: MultiFacetState,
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
        out: list[SelectedItem | None] = []
        fs = state.facets
        p = state.params
        if coverage:
            out = [self._wildcard(state, picker, gen, "coverage") for _ in range(k)]
        else:
            n_explore = grid_explore_count(k, share, gen)
            if fs.facets and not fs.active:
                n_explore = k
            n_exploit = k - n_explore
            if fs.active:
                counts = largest_remainder(fs.allocation, n_exploit)
                for j, count in enumerate(counts):
                    for _ in range(count):
                        out.append(
                            self._exploit(state, picker, gen, fs.facets[j], lam=p.grid_lambda)
                        )
            else:
                out += [
                    self._exploit(state, picker, gen, None, lam=p.grid_lambda)
                    for _ in range(n_exploit)
                ]
            unmuted = [f for f in fs.facets if not f.muted]
            if n_explore >= 2 and unmuted:
                weakest = min(unmuted, key=lambda f: f.confidence)
                out.append(
                    self._exploit(
                        state,
                        picker,
                        gen,
                        weakest,
                        lam=p.grid_lambda,
                        tau=p.tau_max,
                        slot=SelectionSlot.UNCERTAINTY,
                    )
                )
                n_explore -= 1
            out += [self._wildcard(state, picker, gen, "explore") for _ in range(n_explore)]
        cells = [it for it in out if it is not None]
        order = gen.permutation(len(cells))
        return [cells[int(i)] for i in order]

    # ------------------------------------------------------------------------------ update

    def update(self, state: MultiFacetState, event: InteractionEvent) -> MultiFacetState:
        """Record ``event`` in the ledger; facets are re-derived lazily from its history.

        A ``served`` event also re-keys the RNG to ``RngState.for_served(seed, seq)``.
        """
        ledger = state.ledger.apply(event, state.catalog)
        if isinstance(event, ServedEvent):
            rng = RngState.for_served(state.seed, ledger.event_count)
            return replace(state, ledger=ledger, rng=rng)
        return replace(state, ledger=ledger)

    # ------------------------------------------------------------------------------ recommend

    def recommend(
        self, state: MultiFacetState, n: int, diversity: float
    ) -> tuple[list[Scored], MultiFacetState]:
        """Facet-interleaved recommendations with MMR plus Thompson wildcards."""
        check_count("n", n)
        lam = 1.0 - check_diversity(diversity)
        gen = state.rng.generator()
        recs = self.rank(state, n, lam, gen)
        return recs, replace(state, rng=RngState.from_generator(gen))

    def rank(
        self, state: MultiFacetState, n: int, lam: float, gen: np.random.Generator, tag: str = ""
    ) -> list[Scored]:
        """The recommendation list (shared with ``hybrid``)."""
        p = state.params
        fs = state.facets
        cat = state.catalog
        ledger = state.ledger
        if not fs.facets:
            share = recommendation_share(p, ledger.exploration, False, 1.0)
            return rank_single(
                cat,
                ledger,
                state.evidence,
                fs.global_posterior,
                p,
                n=n,
                lam=lam,
                share=share,
                gen=gen,
                facet_id=None,
                tag=tag,
            )
        candidates = recommend_candidates(cat, ledger, state.evidence, p.exclude_seen)
        total = min(n, candidates.size)
        if fs.active:
            share = recommendation_share(p, ledger.exploration, False, 1.0)
            n_explore = min(total, round(total * share))
        else:
            n_explore = total
        n_exploit = total - n_explore
        counts = largest_remainder(fs.allocation, n_exploit)
        chosen, taken = _facet_slots(state, candidates, counts, lam)
        pool = ranked(fs.global_posterior.utility().astype(np.float64), candidates)
        pool = pool[~taken[pool]]
        tau = temperature(p, ledger.exploration)
        liked = state.evidence.positive_rows
        wild = thompson_wildcards(
            cat, fs.global_posterior, pool, liked_rows=liked, count=n_explore, gen=gen, tau=tau
        )
        positions = explore_positions(len(chosen) + len(wild), len(wild))
        chosen_iter = iter(chosen)
        wild_iter = iter(wild)
        out: list[Scored] = []
        for pos in range(len(chosen) + len(wild)):
            if pos in positions:
                row, reason = next(wild_iter)
                one = np.asarray([row], dtype=np.int64)
                prob = float(fs.global_posterior.like_probability(one)[0])
                out.append(
                    Scored(
                        item_id=cat.item_ids[row],
                        score=prob,
                        reasoning=f"{tag}{reason}; P(like) {prob:.2f}",
                        tags=score_part_tags(fs.global_posterior.score_parts(one)[row]),
                        slot=SelectionSlot.EXPLORE,
                    )
                )
                continue
            row, j = next(chosen_iter)
            f = fs.facets[j]
            one = np.asarray([row], dtype=np.int64)
            prob = float(f.posterior.like_probability(one)[0])
            near = nearest_rows(cat.embeddings, row, f.members, _NEAREST_LIKES)
            plural = "s" if len(near) > 1 else ""
            reason = (
                f"{tag}{self._describe(state, f)}, {fs.allocation[j] / fs.allocation.sum():.0%} "
                f"of slots: because you liked {len(near)} similar piece{plural} in this facet "
                f"(nearest cos {near[0][1]:.2f}); P(like) {prob:.2f}"
            )
            if lam < 1.0:
                reason += f"; MMR lambda={lam:.2f}"
            out.append(
                Scored(
                    item_id=cat.item_ids[row],
                    score=prob,
                    reasoning=reason,
                    because_item_ids=tuple(cat.item_ids[r] for r, _ in near),
                    facet_id=f.facet_id,
                    tags=score_part_tags(f.posterior.score_parts(one)[row]),
                    slot=SelectionSlot.EXPLOIT,
                )
            )
        return out

    # ------------------------------------------------------------------------------ profile

    def profile(self, state: MultiFacetState, strategy: str = _NAME) -> TasteProfile:
        """One facet per detected aesthetic, in founding order."""
        fs = state.facets
        led = state.ledger
        cat = state.catalog
        facets = tuple(
            Facet(
                facet_id=f.facet_id,
                weight=float(min(1.0, max(0.0, fs.weights[j]))),
                confidence=f.confidence,
                supporting_interactions=f.support,
                representative_item_ids=tuple(cat.item_ids[r] for r in _representatives(cat, f)),
                muted=f.muted,
                boost=f.boost,
                label=self.label(state, f),
            )
            for j, f in enumerate(fs.facets)
        )
        phase = (
            "coverage"
            if in_coverage(state.evidence, state.params.coverage_mass)
            else ("facet refinement")
        )
        return TasteProfile(
            strategy=strategy,
            facets=facets,
            liked_item_ids=led.liked,
            disliked_item_ids=led.disliked,
            removed_item_ids=led.removed,
            interaction_count=led.interaction_count,
            exploration=led.exploration,
            notes=(
                f"{len(facets)} facet(s) by online DP-means over your likes in "
                f"{cat.embedding_model} space (birth below cos {fs.threshold:.3f}, at most "
                f"{state.params.max_facets})",
                "each facet has its own Bayesian posterior; weight = evidence x confidence",
                f"selection phase: {phase}",
                "labels are our best guess at words for what you picked; they never rank items",
            ),
        )

    def diagnostics(self, state: MultiFacetState) -> dict[str, JSONValue]:
        """Lab-mode summary: K, the birth threshold and a row per facet (no RNG)."""
        fs = state.facets
        led = state.ledger
        p = state.params
        post = fs.global_posterior
        rows: list[JSONValue] = [
            {
                "id": f.facet_id,
                "label": self.label(state, f),
                "members": int(f.members.size),
                "comparisons": len(f.comparisons),
                "mass": round(f.mass, 6),
                "weight": round(float(fs.weights[j]), 6),
                "allocation": round(float(fs.allocation[j]), 6),
                "confidence": round(f.confidence, 6),
                "posterior_mean_norm": round(float(np.linalg.norm(f.posterior.w)), 6),
                "newton_steps": f.posterior.fit.steps,
                "muted": f.muted,
                "boost": f.boost,
            }
            for j, f in enumerate(fs.facets)
        ]
        return {
            "model": "multi-facet mixture (online DP-means) with per-facet Laplace posteriors",
            "space": f"facets in {state.catalog.embedding_model} embeddings, posteriors in PCA "
            f"d={post.dim}",
            "phase": "coverage" if in_coverage(state.evidence, p.coverage_mass) else "facets",
            "facet_count": len(fs.facets),
            "candidate_clusters": fs.candidates,
            "max_facets": p.max_facets,
            "min_facet_mass": p.min_facet_mass,
            "min_like_share": p.min_like_share,
            "merge_quantile": p.merge_quantile,
            "facet_penalty": p.facet_penalty,
            "birth_threshold_cos": round(fs.threshold, 6),
            "birth_quantile": p.birth_quantile,
            "facets": rows,
            "global_posterior_mean_norm": round(float(np.linalg.norm(post.w)), 6),
            "global_confidence": round(post.facet_confidence(), 6),
            "global_entropy_nats": round(post.entropy_nats(), 6),
            "unary_rows": len(state.evidence.verdicts),
            "pairwise_rows": len(state.evidence.comparisons),
            "supporting_events": state.evidence.support,
            "interaction_count": led.interaction_count,
            "removed": len(led.removed),
            "unseen_pool": state.catalog.size - len(led.excluded),
            "exploration": led.exploration,
            "event_count": led.event_count,
            "undone": len(led.undone),
        }


def _facet_slots(
    state: MultiFacetState, candidates: I64, counts: list[int], lam: float
) -> tuple[list[tuple[int, int]], NDArray[np.bool_]]:
    """Fill the exploit slots: ``counts[j]`` per facet, interleaved by smooth round-robin.

    Each facet ranks every candidate by its own posterior-mean utility; see
    :func:`fill_facet_slots`. Returns ``[(row, facet index)]`` and the taken mask.
    """
    p = state.params
    heads: list[I64] = []
    rels: list[F64] = []
    for f in state.facets.facets:
        u = f.posterior.utility().astype(np.float64)
        order = ranked(u, candidates)
        heads.append(order[: p.shortlist])
        rels.append(mmr_relevance(u, order, p.shortlist))
    return fill_facet_slots(state.catalog, heads, rels, counts, lam)


def fill_facet_slots(
    catalog: CatalogView, heads: list[I64], rels: list[F64], counts: list[int], lam: float
) -> tuple[list[tuple[int, int]], NDArray[np.bool_]]:
    """Fill ``counts[j]`` slots per facet ``j`` from its ranked ``heads[j]``, interleaved.

    Slots are visited in smooth weighted round-robin order. Each takes its facet's best remaining
    head row by MMR: ``lam * rels[j][row]`` (relevance, normalized over the head) minus
    ``(1 - lam)`` times the max cosine to everything already chosen. An exhausted facet's slot
    goes to the next facet that still has rows. Shared by ``multifacet`` (heads ranked by each
    facet's posterior) and ``hybrid`` (heads ranked by ``bayes_bt``'s posterior inside each
    facet's region). Returns ``[(row, facet index)]`` and the taken mask.
    """
    x = catalog.embeddings
    taken = np.zeros(catalog.size, dtype=np.bool_)
    # Similarities are only ever read on the facet heads, so they are kept for the union of the
    # heads (at most K * shortlist rows) instead of the whole catalog: one |pool| x D GEMV per
    # slot rather than N x D.
    pool = np.unique(np.concatenate(heads)) if heads else np.zeros(0, dtype=np.int64)
    pos = np.full(catalog.size, -1, dtype=np.int64)
    pos[pool] = np.arange(pool.size)
    x_pool = x[pool]
    max_sim = np.full(pool.size, -np.inf)
    chosen: list[tuple[int, int]] = []
    for slot_facet in smooth_round_robin(counts):
        others = [q for q in range(len(heads)) if q != slot_facet and counts[q] > 0]
        pick: tuple[int, int] | None = None
        for j in (slot_facet, *others):
            head = heads[j][~taken[heads[j]]]
            if head.size:
                sim = max_sim[pos[head]]
                penalty = np.where(np.isfinite(sim), sim, 0.0)
                objective = lam * rels[j][head] - (1.0 - lam) * penalty
                pick = (int(head[int(np.argmax(objective))]), j)
                break
        if pick is None:
            break
        taken[pick[0]] = True
        chosen.append(pick)
        np.maximum(max_sim, (x_pool @ x[pick[0]]).astype(np.float64), out=max_sim)
    return chosen, taken


def _representatives(catalog: CatalogView, facet: FacetModel) -> list[int]:
    """Up to four members closest to the facet centroid (ties: founding order)."""
    sims = catalog.embeddings[facet.members].astype(np.float64) @ facet.centroid
    order = np.argsort(-sims, kind="stable")[:_REPRESENTATIVES]
    return [int(facet.members[j]) for j in order]
