"""Helpers shared by the embedding-space strategies (``rocchio_mmr``, ``popularity``).

Nothing here is part of the public API. Everything is deterministic: functions that need
randomness take an explicit ``numpy.random.Generator`` drawn from the state's RNG snapshot.

Contents:

* argument validation that matches :class:`~tastegraph_ml.strategies.random_baseline`;
* :class:`CatalogStats`, per-catalog constants (catalog centroid, cluster sizes, medoid per
  cluster), computed once per :class:`~tastegraph_ml.catalog.CatalogView` and cached in a
  :class:`weakref.WeakKeyDictionary` (views are immutable, so the cache can never go stale);
* :func:`ranked`, a stable descending sort (ties broken by catalog order);
* :func:`mmr`, Maximal Marginal Relevance re-ranking (Carbonell & Goldstein 1998);
* :func:`nearest_rows`, the "because you liked" neighbour lookup.
"""

from __future__ import annotations

import math
import weakref
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from tastegraph_ml.catalog import CatalogView
from tastegraph_ml.errors import SerializationError

__all__ = [
    "F32",
    "F64",
    "I64",
    "CatalogStats",
    "catalog_stats",
    "check_count",
    "check_diversity",
    "excluded_mask",
    "mmr",
    "nearest_rows",
    "params_from_dict",
    "ranked",
]

type F32 = NDArray[np.float32]
type F64 = NDArray[np.float64]
type I64 = NDArray[np.int64]


def check_count(name: str, value: int) -> None:
    """Raise ``ValueError`` unless ``value`` is a non-negative int (bools rejected)."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative int, got {value!r}")


def check_diversity(diversity: float) -> float:
    """Validate the ``recommend`` diversity argument and return it as a float in [0, 1]."""
    if isinstance(diversity, bool) or not isinstance(diversity, int | float):
        raise ValueError(f"diversity must be in [0, 1], got {diversity!r}")
    value = float(diversity)
    if not 0.0 <= value <= 1.0:  # also rejects NaN
        raise ValueError(f"diversity must be in [0, 1], got {diversity!r}")
    return value


@dataclass(frozen=True, eq=False)
class CatalogStats:
    """Constants derived once from a :class:`CatalogView`.

    Attributes:
        centroid: L2-normalized mean embedding (``float64``, shape ``(D,)``); zeros if the mean
            is the zero vector.
        cluster_size: ``(N,)`` size of each item's cluster.
        largest_cluster: Size of the largest cluster.
        cluster_medoid: Cluster label -> row index of its medoid (from ``medoid_indices``; the
            first listed medoid wins if a cluster has several).
        medoids: ``medoid_indices`` as an ``int64`` array (listing order).
    """

    centroid: F64
    cluster_size: I64
    largest_cluster: int
    cluster_medoid: Mapping[int, int]
    medoids: I64


_STATS: weakref.WeakKeyDictionary[CatalogView, CatalogStats] = weakref.WeakKeyDictionary()


def catalog_stats(catalog: CatalogView) -> CatalogStats:
    """Return (and cache) the :class:`CatalogStats` of ``catalog``."""
    cached = _STATS.get(catalog)
    if cached is not None:
        return cached
    mean = catalog.embeddings.astype(np.float64).mean(axis=0)
    norm = float(np.linalg.norm(mean))
    centroid = mean / norm if norm > 1e-12 else np.zeros_like(mean)
    labels = catalog.cluster_labels
    counts = np.bincount(labels)
    sizes = counts[labels].astype(np.int64)
    cluster_medoid: dict[int, int] = {}
    for m in catalog.medoid_indices.tolist():
        cluster_medoid.setdefault(int(labels[m]), int(m))
    stats = CatalogStats(
        centroid=centroid,
        cluster_size=sizes,
        largest_cluster=int(counts.max()),
        cluster_medoid=cluster_medoid,
        medoids=np.asarray(catalog.medoid_indices, dtype=np.int64),
    )
    _STATS[catalog] = stats
    return stats


def excluded_mask(catalog: CatalogView, item_ids: Iterable[str]) -> NDArray[np.bool_]:
    """Return an ``(N,)`` mask that is True for the rows of ``item_ids``."""
    mask = np.zeros(catalog.size, dtype=np.bool_)
    idx = [catalog.index_of(i) for i in item_ids]
    if idx:
        mask[np.asarray(idx, dtype=np.int64)] = True
    return mask


def ranked(score: NDArray[Any], candidates: I64) -> I64:
    """Return ``candidates`` sorted by ``score`` descending; ties keep catalog order.

    ``candidates`` must be in ascending catalog order (``np.flatnonzero`` output) for the tie
    rule to hold; the sort is stable.
    """
    order = np.argsort(-score[candidates], kind="stable")
    out: I64 = candidates[order]
    return out


def mmr(
    embeddings: F32,
    order: I64,
    relevance: NDArray[Any],
    n: int,
    lam: float,
    *,
    shortlist: int,
    selected: I64 | None = None,
) -> I64:
    """Maximal Marginal Relevance re-ranking (Carbonell & Goldstein 1998).

    Greedily picks, from the first ``shortlist`` rows of ``order``,

        argmax_i  lam * rel(i) - (1 - lam) * max_{j in S} cos(x_i, x_j)

    where ``S`` holds the items picked so far (plus ``selected``, items already placed by the
    caller); for an empty ``S`` the penalty is 0. ``lam == 1`` (diversity 0) returns
    ``order[:n]`` exactly, i.e. the pure relevance ranking. Ties go to the earlier row of
    ``order`` (``np.argmax`` returns the first maximum), so the result is deterministic.

    Args:
        embeddings: ``(N, D)`` unit-norm rows.
        order: Candidate rows ranked by relevance (best first).
        relevance: ``(N,)`` relevance per catalog row.
        n: Number of items to return.
        lam: Trade-off in ``[0, 1]``; 1 = relevance only.
        shortlist: Size of the head of ``order`` that MMR considers (cost control).
        selected: Rows already chosen by the caller (they only add to the penalty).
    """
    n = min(n, order.size)
    if n <= 0:
        return order[:0]
    if lam >= 1.0:
        return order[:n]
    pool = order[: max(shortlist, n)]
    xs = embeddings[pool]
    rel = relevance[pool].astype(np.float64)
    max_sim = np.full(pool.size, -np.inf)
    if selected is not None and selected.size:
        max_sim = (xs @ embeddings[selected].T).max(axis=1).astype(np.float64)
    taken = np.zeros(pool.size, dtype=np.bool_)
    out: list[int] = []
    for _ in range(n):
        penalty = np.where(np.isfinite(max_sim), max_sim, 0.0)
        objective = lam * rel - (1.0 - lam) * penalty
        objective[taken] = -np.inf
        j = int(np.argmax(objective))
        taken[j] = True
        out.append(int(pool[j]))
        max_sim = np.maximum(max_sim, (xs @ xs[j]).astype(np.float64))
    return np.asarray(out, dtype=np.int64)


def nearest_rows(embeddings: F32, row: int, among: I64, limit: int) -> list[tuple[int, float]]:
    """Return up to ``limit`` ``(row, cosine)`` of ``among`` closest to ``row`` (best first).

    Ties keep the order of ``among``.
    """
    if among.size == 0 or limit <= 0:
        return []
    sims = embeddings[among] @ embeddings[row]
    order = np.argsort(-sims, kind="stable")[:limit]
    return [(int(among[j]), float(sims[j])) for j in order]


def params_from_dict(
    data: Mapping[str, Any], defaults: Mapping[str, float | int | bool], *, what: str
) -> dict[str, float | int | bool]:
    """Decode a strategy's persisted hyperparameters strictly (exact keys, matching types).

    Raises:
        SerializationError: On missing / unexpected keys, wrong types or non-finite numbers.
    """
    if not isinstance(data, Mapping):
        raise SerializationError(f"{what}: expected an object")
    missing = set(defaults) - set(data)
    extra = set(data) - set(defaults)
    if missing or extra:
        raise SerializationError(
            f"{what}: missing keys {sorted(missing)}, unexpected keys {sorted(extra)}"
        )
    out: dict[str, float | int | bool] = {}
    for key, default in defaults.items():
        value = data[key]
        if isinstance(default, bool):
            if not isinstance(value, bool):
                raise SerializationError(f"{what}.{key}: expected a boolean")
            out[key] = value
        elif isinstance(default, int):
            if isinstance(value, bool) or not isinstance(value, int):
                raise SerializationError(f"{what}.{key}: expected an integer")
            out[key] = value
        else:
            if isinstance(value, bool) or not isinstance(value, int | float):
                raise SerializationError(f"{what}.{key}: expected a number")
            if not math.isfinite(value):
                raise SerializationError(f"{what}.{key}: must be finite")
            out[key] = float(value)
    return out
