"""Deterministic, category-balanced sampling.

``allocate`` splits a budget across groups in proportion to weights (largest-remainder
rounding), never giving a group more than it has, and hands any shortfall to the groups that
still have spare items (repeated proportional water-filling). ``balanced_sample`` then picks
each group's quota with a seeded permutation of the group's rows sorted by id, so the result
depends only on (rows, weights, n, seed) and not on input order.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping, Sequence

import numpy as np


def allocate(counts: Mapping[str, int], weights: Mapping[str, float], n: int) -> dict[str, int]:
    """Quota per group: sums to ``min(n, sum(counts))``; ``quota[g] <= counts[g]``."""
    groups = sorted(g for g in counts if counts[g] > 0)
    quota = dict.fromkeys(groups, 0)
    remaining = min(n, sum(counts[g] for g in groups))
    while remaining > 0:
        open_groups = [g for g in groups if quota[g] < counts[g]]
        w = np.array([max(float(weights.get(g, 0.0)), 0.0) for g in open_groups])
        if w.sum() <= 0:
            w = np.ones(len(open_groups))
        share = remaining * w / w.sum()
        base = np.floor(share).astype(int)
        # Largest remainder; ties broken by group name (sorted order) for determinism.
        order = sorted(
            range(len(open_groups)), key=lambda i: (-(share[i] - base[i]), open_groups[i])
        )
        for i in order[: remaining - int(base.sum())]:
            base[i] += 1
        given = 0
        for g, b in zip(open_groups, base, strict=True):
            take = min(int(b), counts[g] - quota[g])
            quota[g] += take
            given += take
        remaining -= given
        if given == 0:  # pragma: no cover - cannot happen while an open group exists
            break
    return quota


def _group_seed(seed: int, group: str) -> int:
    digest = hashlib.sha256(f"{seed}:{group}".encode()).digest()
    return int.from_bytes(digest[:8], "little")


def balanced_sample[T](
    rows: Sequence[T],
    *,
    group_of: Callable[[T], str],
    id_of: Callable[[T], str],
    weights: Mapping[str, float],
    n: int,
    seed: int,
) -> list[T]:
    """Pick ``min(n, len(rows))`` rows, balanced across groups by ``weights``; sorted by id."""
    by_group: dict[str, list[T]] = {}
    for r in rows:
        by_group.setdefault(group_of(r), []).append(r)
    quota = allocate({g: len(v) for g, v in by_group.items()}, weights, n)
    out: list[T] = []
    for g, group_rows in by_group.items():
        members = sorted(group_rows, key=id_of)
        rng = np.random.default_rng(_group_seed(seed, g))
        perm = rng.permutation(len(members))
        out.extend(members[i] for i in perm[: quota.get(g, 0)])
    return sorted(out, key=id_of)
