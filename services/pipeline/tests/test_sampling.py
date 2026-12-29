from __future__ import annotations

import random

from hypothesis import given, settings
from hypothesis import strategies as st

from tastegraph_pipeline.sampling import allocate, balanced_sample


def test_allocate_proportional() -> None:
    q = allocate({"a": 100, "b": 100}, {"a": 3, "b": 1}, 40)
    assert q == {"a": 30, "b": 10}


def test_allocate_redistributes_shortfall() -> None:
    q = allocate({"a": 5, "b": 100}, {"a": 1, "b": 1}, 40)
    assert q == {"a": 5, "b": 35}


@settings(max_examples=200, deadline=None)
@given(
    counts=st.dictionaries(st.sampled_from("abcdefg"), st.integers(0, 50), min_size=1),
    weights=st.dictionaries(st.sampled_from("abcdefg"), st.floats(0, 10)),
    n=st.integers(0, 400),
)
def test_allocate_invariants(counts: dict[str, int], weights: dict[str, float], n: int) -> None:
    q = allocate(counts, weights, n)
    assert sum(q.values()) == min(n, sum(counts.values()))
    assert all(0 <= q[g] <= counts[g] for g in q)


def _rows() -> list[dict[str, str]]:
    return [
        {"id": f"{g}{i:03d}", "g": g} for g, k in (("x", 50), ("y", 30), ("z", 5)) for i in range(k)
    ]


def test_balanced_sample_deterministic_and_order_invariant() -> None:
    rows = _rows()
    kw = {
        "group_of": lambda r: r["g"],
        "id_of": lambda r: r["id"],
        "weights": {"x": 1, "y": 1, "z": 1},
        "n": 30,
    }
    a = balanced_sample(rows, seed=7, **kw)
    shuffled = rows[:]
    random.Random(1).shuffle(shuffled)
    b = balanced_sample(shuffled, seed=7, **kw)
    assert a == b
    assert [r["id"] for r in a] == sorted(r["id"] for r in a)
    counts = {g: sum(1 for r in a if r["g"] == g) for g in "xyz"}
    assert counts == {"x": 13, "y": 12, "z": 5}  # z exhausted, shortfall shared
    c = balanced_sample(rows, seed=8, **kw)
    assert {r["id"] for r in c} != {r["id"] for r in a}


def test_balanced_sample_more_than_available() -> None:
    rows = _rows()
    out = balanced_sample(
        rows, group_of=lambda r: r["g"], id_of=lambda r: r["id"], weights={}, n=10_000, seed=0
    )
    assert len(out) == len(rows)
