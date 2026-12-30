"""Per-call selection helper shared by ``bayes_bt``, ``multifacet`` and ``hybrid``.

Not part of the public API. A :class:`Picker` is a mutable scratchpad that lives for one
``select_next`` call (it is never stored in a state). It tracks which rows are still available
(not seen, not removed, not already picked in this call) and offers the slot primitives:

* :meth:`Picker.coverage` -- Stage-1 coverage: the medoid of an unvisited k-medoids cluster
  farthest (in the served embedding space) from everything shown, then greedy farthest-point
  traversal (Gonzalez 1985) once every cluster was visited. Same rule as ``rocchio_mmr``.
* :meth:`Picker.thompson` -- an exploit pick for one Thompson draw: the best available row by the
  drawn utility, MMR-penalized (Carbonell & Goldstein 1998) against this call's earlier picks.
* :meth:`Picker.uncertain` -- an explore pick: among the medoids of unvisited clusters (typical
  items of regions not yet shown), the one with the largest posterior utility variance; without
  unvisited medoids, the available row with the largest variance.
* :meth:`Picker.eig_pair` -- the max-expected-information-gain pair over a shortlist that mixes
  the top posterior-mean rows with the top posterior-variance rows (see ``bayes_bt``).
"""

from __future__ import annotations

import numpy as np

from tastegraph_ml.catalog import CatalogView
from tastegraph_ml.ledger import InteractionLedger
from tastegraph_ml.strategies._common import F32, F64, I64, catalog_stats, excluded_mask
from tastegraph_ml.strategies._posterior import Posterior

__all__ = ["Picker", "minmax", "top_rows"]


def top_rows(score: F32 | F64, mask: np.ndarray, k: int) -> I64:
    """The ``k`` rows of ``mask`` with the largest ``score``, best first (ties: lower row)."""
    cand = np.flatnonzero(mask)
    if cand.size == 0 or k <= 0:
        return cand[:0]
    vals = score[cand].astype(np.float64)
    if cand.size > k:
        part = np.argpartition(-vals, k - 1)[:k]
        cand, vals = cand[np.sort(part)], vals[np.sort(part)]
    order = np.argsort(-vals, kind="stable")
    out: I64 = cand[order]
    return out


def minmax(values: F64) -> F64:
    """Rescale to [0, 1] (all ones if constant)."""
    if values.size == 0:
        return values
    lo, hi = float(values.min()), float(values.max())
    if hi - lo < 1e-12:
        return np.ones_like(values)
    out: F64 = (values - lo) / (hi - lo)
    return out


class Picker:
    """Mutable helper for one ``select_next`` call."""

    def __init__(self, catalog: CatalogView, ledger: InteractionLedger, shortlist: int) -> None:
        self.catalog = catalog
        self.x: F32 = catalog.embeddings
        self.labels = catalog.cluster_labels
        self.stats = catalog_stats(catalog)
        self.shortlist = shortlist
        excluded = excluded_mask(catalog, ledger.excluded)
        self.available = ~excluded
        self.anchors: I64 = np.flatnonzero(excluded)
        self.visited: set[int] = {int(c) for c in self.labels[self.anchors]}
        self.batch: list[int] = []
        self._anchor_sim: F32 | None = None

    @property
    def remaining(self) -> int:
        """Rows still available."""
        return int(self.available.sum())

    def take(self, row: int) -> int:
        """Mark ``row`` as picked in this call and return it."""
        self.available[row] = False
        self.visited.add(int(self.labels[row]))
        self.batch.append(row)
        if self._anchor_sim is not None:
            np.maximum(self._anchor_sim, self.x @ self.x[row], out=self._anchor_sim)
        return row

    def _anchor_similarity(self) -> F32:
        if self._anchor_sim is None:
            if self.anchors.size:
                self._anchor_sim = (self.x @ self.x[self.anchors].T).max(axis=1)
            else:
                self._anchor_sim = np.full(self.x.shape[0], -np.inf, dtype=np.float32)
            for row in self.batch:
                np.maximum(self._anchor_sim, self.x @ self.x[row], out=self._anchor_sim)
        return self._anchor_sim

    def unvisited_medoids(self) -> I64:
        """Available medoids whose cluster has not been shown yet."""
        medoids = self.stats.medoids
        if medoids.size == 0:
            return medoids
        cand = medoids[self.available[medoids]]
        keep = [int(self.labels[m]) not in self.visited for m in cand]
        out: I64 = cand[np.asarray(keep, dtype=np.bool_)] if cand.size else cand
        return out

    def _similarity_to_shown(self, rows: I64) -> F32:
        """Max cosine of ``rows`` to the shown set (seen, removed and this batch)."""
        if self._anchor_sim is not None:
            out: F32 = self._anchor_sim[rows]
            return out
        shown = np.concatenate([self.anchors, np.asarray(self.batch, dtype=np.int64)])
        sims: F32 = (self.x[rows] @ self.x[shown].T).max(axis=1)
        return sims

    def coverage(self, gen: np.random.Generator, prefix: str) -> tuple[int, str] | None:
        """Medoid of an unvisited cluster (farthest first), else the farthest unseen row."""
        has_anchor = bool(self.anchors.size or self.batch)
        cand = self.unvisited_medoids()
        if cand.size:
            if has_anchor:
                # Only the candidate medoids need their distance to the shown set (M x |shown|),
                # not the whole catalog (N x |shown|).
                sims = self._similarity_to_shown(cand)
                j = int(np.argmin(sims))
                tail = f"farthest from everything shown (max cos {float(sims[j]):.2f})"
            else:
                j = int(gen.integers(cand.size))
                tail = "random starting cluster"
            row = int(cand[j])
            size = int(self.stats.cluster_size[row])
            cluster = int(self.labels[row])
            return self.take(row), (
                f"{prefix}: medoid of unvisited cluster {cluster} ({size} items), {tail}"
            )
        pool = np.flatnonzero(self.available)
        if pool.size == 0:
            return None
        if has_anchor:
            sims = self._anchor_similarity()[pool]
            j = int(np.argmin(sims))
            reason = (
                f"{prefix}: farthest unseen item from everything shown "
                f"(max cos {float(sims[j]):.2f}); every cluster already visited"
            )
        else:
            j = int(gen.integers(pool.size))
            reason = f"{prefix}: random starting item (no clusters to cover)"
        return self.take(int(pool[j])), reason

    def thompson(self, utility: F32 | F64, lam: float, label: str) -> tuple[int, str, int] | None:
        """Best available row by ``utility`` (one Thompson draw), MMR-penalized vs this batch.

        Returns ``(row, reason, rank)`` where ``rank`` is the row's 1-based rank by ``utility``
        among the available rows considered.
        """
        head = top_rows(utility, self.available, self.shortlist)
        if head.size == 0:
            return None
        diversified = bool(self.batch) and lam < 1.0
        if diversified:
            rel = minmax(utility[head].astype(np.float64))
            sim = (self.x[head] @ self.x[np.asarray(self.batch)].T).max(axis=1)
            j = int(np.argmax(lam * rel - (1.0 - lam) * sim.astype(np.float64)))
        else:
            j = 0
        row = int(head[j])
        reason = f"{label} ranks it #{j + 1} of the unseen items"
        if diversified:
            reason += f" after MMR lambda={lam:.2f} against this batch"
        return self.take(row), reason, j + 1

    def uncertain(self, post: Posterior, prefix: str) -> tuple[int, str] | None:
        """Explore pick: the most uncertain unvisited medoid, else the most uncertain row."""
        cand = self.unvisited_medoids()
        where = "unvisited-cluster medoid"
        if cand.size == 0:
            cand = np.flatnonzero(self.available)
            where = "unseen item"
        if cand.size == 0:
            return None
        sd = np.sqrt(post.utility_var(cand))
        j = int(np.argmax(sd))
        row = int(cand[j])
        cluster = int(self.labels[row])
        return self.take(row), (
            f"{prefix}: most uncertain {where} (posterior sd {float(sd[j]):.2f} on its "
            f"utility; cluster {cluster})"
        )

    def eig_pair(
        self,
        post: Posterior,
        share: float,
        size: int,
        nodes: int,
        mean_utility: F32 | None = None,
    ) -> tuple[int, int, float, float, float, int] | None:
        """Max-EIG pair over a shortlist of ``size`` rows (see ``bayes_bt``).

        ``round(size * share)`` rows are the top posterior-variance rows (exploration), the rest
        the top posterior-mean rows. Returns ``(a, b, eig_bits, mean, sd, n_pairs)`` with ``mean``
        and ``sd`` of ``w^T (z_a - z_b)``; both rows are marked taken.
        """
        if self.remaining < 2:
            return None
        u = post.utility() if mean_utility is None else mean_utility
        n_var = min(size, round(size * share))
        n_mean = size - n_var
        head = top_rows(u, self.available, n_mean)
        mask = self.available.copy()
        mask[head] = False
        pool = np.flatnonzero(mask)
        tail = pool[:0]
        if n_var and pool.size:
            var = post.utility_var(pool)
            tail = pool[top_rows(var, np.ones(pool.size, dtype=np.bool_), n_var)]
        if head.size + tail.size < 2:  # e.g. size * share rounds everything to one side
            tail = pool[top_rows(u[pool], np.ones(pool.size, dtype=np.bool_), 2 - head.size)]
        cand = np.concatenate([head, tail]).astype(np.int64)
        eig, mean, var = post.pair_eig(cand, nodes)
        upper = np.triu(np.ones_like(eig, dtype=np.bool_), k=1)
        flat = np.where(upper, eig, -np.inf)
        a_idx, b_idx = np.unravel_index(int(np.argmax(flat)), flat.shape)
        a, b = int(cand[a_idx]), int(cand[b_idx])
        n_pairs = cand.size * (cand.size - 1) // 2
        self.take(a)
        self.take(b)
        return (
            a,
            b,
            float(eig[a_idx, b_idx]),
            float(mean[a_idx, b_idx]),
            float(np.sqrt(var[a_idx, b_idx])),
            n_pairs,
        )
