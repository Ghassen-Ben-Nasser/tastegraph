"""Recommendation, facet-recovery and calibration metrics (pure numpy / scipy).

All ranking metrics take catalog *row indices* in rank order and per-row ground-truth arrays.
A ranking shorter than ``k`` is padded with misses (a strategy that returns fewer items than
asked is not rewarded for it).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment

__all__ = [
    "FacetRecovery",
    "calibration",
    "catalog_coverage",
    "category_adjusted_precision_at_k",
    "category_codes",
    "category_means",
    "dcg_at_k",
    "expected_tiered_ndcg_precision",
    "expected_tiered_values",
    "facet_precision_matrix",
    "facet_recovery",
    "interactions_to_threshold",
    "intra_list_distance",
    "linear_cka",
    "linear_probe",
    "mean_utility_at_k",
    "ndcg_at_k",
    "pairwise_accuracy",
    "precision_at_k",
]

F64 = NDArray[np.float64]


def dcg_at_k(ranked: Sequence[int], gains: F64, k: int) -> float:
    """``sum_{r<k} gain(ranked[r]) / log2(r + 2)``."""
    top = np.asarray(list(ranked)[:k], dtype=np.int64)
    if top.size == 0:
        return 0.0
    g = gains[top]
    return float(np.sum(g / np.log2(np.arange(top.size) + 2.0)))


def ndcg_at_k(
    ranked: Sequence[int], gains: F64, k: int, available: NDArray[np.bool_] | None = None
) -> float:
    """NDCG@k with graded gains; 0 when no (available) item has a positive gain.

    ``available`` restricts the *ideal* ranking to items the strategy may still recommend
    (the harness passes "not yet seen in this session", because every strategy excludes seen
    items from recommendations by product design); ``None`` = the whole catalog.
    """
    pool = gains if available is None else gains[available]
    ideal = np.sort(pool)[::-1][:k]
    idcg = float(np.sum(ideal / np.log2(np.arange(ideal.size) + 2.0)))
    return dcg_at_k(ranked, gains, k) / idcg if idcg > 0 else 0.0


def precision_at_k(ranked: Sequence[int], relevant: NDArray[np.bool_], k: int) -> float:
    """Fraction of the first ``k`` slots holding a relevant item (missing slots are misses)."""
    top = list(ranked)[:k]
    return float(sum(bool(relevant[r]) for r in top)) / k


def mean_utility_at_k(ranked: Sequence[int], utility: F64, k: int) -> float:
    """Mean hidden utility of the first ``k`` items (NaN for an empty ranking)."""
    top = np.asarray(list(ranked)[:k], dtype=np.int64)
    return float(utility[top].mean()) if top.size else float("nan")


def intra_list_distance(ranked: Sequence[int], emb: NDArray[np.floating], k: int) -> float:
    """Mean pairwise cosine distance ``1 - cos`` among the first ``k`` items (unit rows)."""
    top = np.asarray(list(ranked)[:k], dtype=np.int64)
    m = top.size
    if m < 2:
        return 0.0
    x = np.asarray(emb[top], dtype=np.float64)
    sims = x @ x.T
    iu = np.triu_indices(m, 1)
    return float(np.mean(1.0 - sims[iu]))


def catalog_coverage(lists: Sequence[Sequence[int]], n_items: int) -> float:
    """Fraction of the catalog that appears in at least one list."""
    seen: set[int] = set()
    for lst in lists:
        seen.update(int(r) for r in lst)
    return len(seen) / n_items if n_items else 0.0


def pairwise_accuracy(
    ranked: Sequence[int], utility: F64, pairs: NDArray[np.int64], pool: int
) -> float:
    """Fraction of held-out pairs ``(i, j)`` (with ``u_i != u_j``) ordered correctly by rank.

    Items ranked within the first ``pool`` get their rank as score; unranked items tie below
    all ranked ones. Ties count 0.5 (an AUC-style estimate).
    """
    if pairs.size == 0:
        return float("nan")
    score = np.full(utility.shape[0], -float(pool) - 1.0)
    top = np.asarray(list(ranked)[:pool], dtype=np.int64)
    score[top] = -np.arange(top.size, dtype=np.float64)
    i, j = pairs[:, 0], pairs[:, 1]
    du = utility[i] - utility[j]
    ds = score[i] - score[j]
    correct = np.where(ds == 0, 0.5, (np.sign(ds) == np.sign(du)).astype(np.float64))
    return float(correct.mean())


def pairwise_accuracy_detail(
    ranked: Sequence[int], utility: F64, pairs: NDArray[np.int64], pool: int
) -> dict[str, float | None]:
    """:func:`pairwise_accuracy` plus the share of tied pairs and the ranked-only accuracy.

    ``tie_fraction``: pairs whose items get the same score (both unranked); ``ranked_only``:
    accuracy over the pairs whose two items are both in the top ``pool`` (None if none). The
    plain accuracy is "rank-``pool``, ties 0.5" (MLR-11), not a full-catalog AUC.
    """
    if pairs.size == 0:
        return {"accuracy": float("nan"), "tie_fraction": None, "ranked_only": None}
    in_top = np.zeros(utility.shape[0], dtype=np.bool_)
    in_top[np.asarray(list(ranked)[:pool], dtype=np.int64)] = True
    i, j = pairs[:, 0], pairs[:, 1]
    both = in_top[i] & in_top[j]
    ties = ~in_top[i] & ~in_top[j]
    ranked_only = pairwise_accuracy(ranked, utility, pairs[both], pool) if both.any() else None
    return {
        "accuracy": pairwise_accuracy(ranked, utility, pairs, pool),
        "tie_fraction": float(ties.mean()),
        "ranked_only": ranked_only,
    }


# ----------------------------------------------------------- category confound (P4-ML-02)


def category_codes(categories: Sequence[str]) -> NDArray[np.int64]:
    """Integer code per item (codes follow the sorted category names)."""
    _, inverse = np.unique(np.asarray(list(categories), dtype=object), return_inverse=True)
    return np.asarray(inverse, dtype=np.int64).reshape(-1)


def category_means(
    codes: NDArray[np.int64], values: F64, available: NDArray[np.bool_] | None = None
) -> F64:
    """Per-category mean of ``values`` over ``available`` items (0 for a category with none).

    Indexed by category code: ``out[c] = mean(values[i] for available i with codes[i] == c)``.
    """
    n_cat = int(codes.max()) + 1 if codes.size else 0
    mask = np.ones(codes.shape[0], dtype=np.bool_) if available is None else available
    total = np.bincount(codes[mask], weights=values[mask], minlength=n_cat)
    count = np.bincount(codes[mask], minlength=n_cat).astype(np.float64)
    return np.divide(total, count, out=np.zeros(n_cat, dtype=np.float64), where=count > 0)


def category_adjusted_precision_at_k(
    ranked: Sequence[int],
    relevant: NDArray[np.bool_],
    codes: NDArray[np.int64],
    k: int,
    available: NDArray[np.bool_] | None = None,
) -> float:
    """Within-category precision lift: ``(1/k) sum_{r<k} [rel(i_r) - q(cat(i_r))]``.

    ``q(c)`` is the fraction of relevant items among the ``available`` items of category ``c``
    (the precision of a uniformly random pick from that category). 0 means the list is no
    better than choosing its categories and then picking at random inside them; the excess is
    what the strategy learned *beyond* category. Missing slots count 0 (as in
    :func:`precision_at_k`).
    """
    q = category_means(codes, relevant.astype(np.float64), available)
    top = np.asarray(list(ranked)[:k], dtype=np.int64)
    if top.size == 0:
        return 0.0
    lift = relevant[top].astype(np.float64) - q[codes[top]]
    return float(lift.sum()) / k


def expected_tiered_values(score: F64, values: F64, available: NDArray[np.bool_], k: int) -> F64:
    """Expected ``values`` at ranks ``0..k-1`` when ``available`` items are ranked by ``score``.

    Items are sorted by descending ``score``; items with equal scores (a tier) are in uniformly
    random order, so every rank inside a tier has the tier's mean value in expectation. Returns
    at most ``min(k, available.sum())`` entries.
    """
    rows = np.flatnonzero(available)
    if rows.size == 0 or k <= 0:
        return np.zeros(0, dtype=np.float64)
    s = score[rows]
    v = values[rows]
    tiers, inverse = np.unique(-s, return_inverse=True)  # ascending -score = descending score
    inverse = inverse.reshape(-1)
    sizes = np.bincount(inverse, minlength=tiers.size)
    means = np.bincount(inverse, weights=v, minlength=tiers.size) / sizes
    out = np.repeat(means, sizes)[:k]
    return np.asarray(out, dtype=np.float64)


def expected_tiered_ndcg_precision(
    *,
    score_gain: F64,
    score_rel: F64,
    gains: F64,
    relevant: NDArray[np.bool_],
    available: NDArray[np.bool_],
    k: int,
) -> tuple[float, float]:
    """Expected ``(NDCG@k, P@k)`` of two tiered rankings of the ``available`` items.

    NDCG uses the ranking by ``score_gain`` and precision the ranking by ``score_rel`` (each
    the best ranking of its kind for its metric). The ideal DCG is over ``available`` items, as
    in :func:`ndcg_at_k`; ``E[NDCG] = E[DCG] / IDCG`` because the ideal is fixed.
    """
    eg = expected_tiered_values(score_gain, gains, available, k)
    ideal = np.sort(gains[available])[::-1][:k]
    idcg = float(np.sum(ideal / np.log2(np.arange(ideal.size) + 2.0)))
    edcg = float(np.sum(eg / np.log2(np.arange(eg.size) + 2.0)))
    er = expected_tiered_values(score_rel, relevant.astype(np.float64), available, k)
    return (edcg / idcg if idcg > 0 else 0.0), float(er.sum()) / k


def facet_precision_matrix(
    facet_lists: Sequence[Sequence[int]], mode_relevant: Sequence[NDArray[np.bool_]], n: int
) -> F64:
    """``prec[f, m] = |top_n(f) ∩ R_m| / n`` (short facet lists padded with misses)."""
    prec = np.zeros((len(facet_lists), len(mode_relevant)), dtype=np.float64)
    for f, lst in enumerate(facet_lists):
        top = list(lst)[:n]
        for m, rel in enumerate(mode_relevant):
            prec[f, m] = sum(bool(rel[r]) for r in top) / n
    return prec


@dataclass(frozen=True)
class FacetRecovery:
    """Result of Hungarian facet-to-mode matching.

    Attributes:
        recovered_fraction: Modes matched with precision ``>= theta`` / number of modes.
        mean_matched_precision: Mean matched precision over modes (unmatched modes count 0).
        assignment: ``(facet_index, mode_index, precision)`` per matched pair.
    """

    recovered_fraction: float
    mean_matched_precision: float
    assignment: tuple[tuple[int, int, float], ...]


def facet_recovery(prec: F64, theta: float) -> FacetRecovery:
    """Match facets to modes maximizing total precision (Kuhn's Hungarian method)."""
    n_modes = prec.shape[1]
    if n_modes == 0:
        raise ValueError("facet recovery needs at least one mode")
    if prec.shape[0] == 0:
        return FacetRecovery(0.0, 0.0, ())
    rows, cols = linear_sum_assignment(prec, maximize=True)
    assignment = tuple((int(r), int(c), float(prec[r, c])) for r, c in zip(rows, cols, strict=True))
    recovered = sum(1 for _, _, p in assignment if p >= theta)
    return FacetRecovery(
        recovered_fraction=recovered / n_modes,
        mean_matched_precision=sum(p for _, _, p in assignment) / n_modes,
        assignment=assignment,
    )


def interactions_to_threshold(
    budgets: Sequence[int], values: Sequence[float], threshold: float
) -> int | None:
    """First budget at which ``value >= threshold``; ``None`` if never reached (censored)."""
    for b, v in zip(budgets, values, strict=True):
        if v >= threshold:
            return int(b)
    return None


def calibration(
    confidence: Sequence[float],
    outcome: Sequence[bool],
    bins: int,
    targets: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Reliability diagram and expected calibration error (equal-width bins on ``[0, 1]``).

    ``ECE = sum_b (n_b / n) |mean_conf_b - accuracy_b|``. With ``targets`` (true probabilities,
    e.g. a simulated user's ``P(like)``) they replace the 0/1 ``outcome`` (MLR-12).
    """
    conf = np.clip(np.asarray(confidence, dtype=np.float64), 0.0, 1.0)
    out = np.asarray(outcome if targets is None else targets, dtype=np.float64)
    if out.shape != conf.shape:
        raise ValueError("confidence and outcome / targets must have the same length")
    if conf.size == 0:
        return {"n": 0, "ece": None, "bins": []}
    idx = np.minimum((conf * bins).astype(np.int64), bins - 1)
    table = []
    ece = 0.0
    for b in range(bins):
        mask = idx == b
        nb = int(mask.sum())
        if not nb:
            continue
        mc, acc = float(conf[mask].mean()), float(out[mask].mean())
        ece += nb / conf.size * abs(mc - acc)
        table.append(
            {"lo": b / bins, "hi": (b + 1) / bins, "n": nb, "confidence": mc, "accuracy": acc}
        )
    return {"n": int(conf.size), "ece": ece, "bins": table}


def linear_cka(x: NDArray[np.floating], y: NDArray[np.floating]) -> float:
    """Linear CKA (Kornblith et al. 2019) between two row-aligned representations."""
    a = np.asarray(x, dtype=np.float64)
    b = np.asarray(y, dtype=np.float64)
    a = a - a.mean(axis=0)
    b = b - b.mean(axis=0)
    hsic = np.linalg.norm(a.T @ b) ** 2
    denom = np.linalg.norm(a.T @ a) * np.linalg.norm(b.T @ b)
    return float(hsic / denom) if denom > 0 else 0.0


def linear_probe(
    x: NDArray[np.floating],
    labels: Sequence[str | None],
    *,
    min_class: int = 30,
    folds: int = 5,
    ridge: float = 1.0,
    seed: int = 0,
) -> dict[str, Any] | None:
    """K-fold accuracy of a one-vs-rest ridge classifier predicting ``labels`` from ``x``.

    ADR-0007 threat 2: is an attribute visible in an embedding at all? Items whose label is
    missing, or whose class has fewer than ``min_class`` items, are left out. The classifier is
    closed-form ridge regression on one-hot targets (features centred on the training fold, a
    fixed ``ridge``; nothing is tuned). Returns accuracy, balanced accuracy (mean per-class
    recall) and the majority-class baseline, or ``None`` with fewer than two classes.
    """
    a = np.asarray(x, dtype=np.float64)
    if a.ndim != 2 or a.shape[0] != len(labels):
        raise ValueError("x must be (N, D) with one label per row")
    counts: dict[str, int] = {}
    for lab in labels:
        if lab:
            counts[lab] = counts.get(lab, 0) + 1
    classes = sorted(c for c, n in counts.items() if n >= min_class)
    if len(classes) < 2:
        return None
    cidx = {c: i for i, c in enumerate(classes)}
    rows = np.array([i for i, lab in enumerate(labels) if lab in cidx], dtype=np.int64)
    y = np.array([cidx[str(labels[i])] for i in rows], dtype=np.int64)
    perm = np.random.default_rng(seed).permutation(rows.size)
    rows, y = rows[perm], y[perm]
    fold_of = np.arange(rows.size) % folds
    pred = np.empty(rows.size, dtype=np.int64)
    major = np.empty(rows.size, dtype=np.int64)
    k = len(classes)
    for f in range(folds):
        te, tr = fold_of == f, fold_of != f
        xt = a[rows[tr]]
        mu = xt.mean(axis=0)
        xt = xt - mu
        onehot = np.eye(k)[y[tr]]
        w = np.linalg.solve(
            xt.T @ xt + ridge * np.eye(a.shape[1]), xt.T @ (onehot - onehot.mean(0))
        )
        pred[te] = np.argmax((a[rows[te]] - mu) @ w, axis=1)
        major[te] = int(np.bincount(y[tr], minlength=k).argmax())
    recall = [float(np.mean(pred[y == c] == c)) for c in range(k)]
    return {
        "n": int(rows.size),
        "classes": classes,
        "accuracy": float(np.mean(pred == y)),
        "balanced_accuracy": float(np.mean(recall)),
        "majority_accuracy": float(np.mean(major == y)),
        "chance_balanced_accuracy": 1.0 / k,
    }
