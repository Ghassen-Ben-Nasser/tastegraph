"""C's penalised split / merge (Phase 3, MLR-04 residual): coordinate descent on SSE + lambda K.

Properties checked against brute-force arithmetic, so a wrong Ward formula, a split accepted at
a gain <= lambda, a merge accepted at a cost >= lambda, a lost member or a renamed founder
fails a test.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from tastegraph_ml import registry
from tastegraph_ml.catalog import CatalogView
from tastegraph_ml.errors import SerializationError
from tastegraph_ml.strategies._evidence import Verdict
from tastegraph_ml.strategies.multi_facet import (
    MultiFacetParams,
    MultiFacetState,
    MultiFacetStrategy,
    _try_split,
    birth_threshold,
    derive_facets,
    facet_id_for,
    penalised_split_merge,
    ward_cost,
)
from tastegraph_ml.types import InteractionEvent, SwipeEvent, SwipeVerdict

type Group = tuple[int, list[Verdict], np.ndarray]


def _catalog(points: np.ndarray, seed: int = 0) -> CatalogView:
    n, dim = points.shape
    emb = (points / np.linalg.norm(points, axis=1, keepdims=True)).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    rng = np.random.default_rng(seed)
    return CatalogView.from_arrays(
        item_ids=[f"p{i:03d}" for i in range(n)],
        embeddings=emb,
        reduced=np.ascontiguousarray(emb[:, : min(6, dim)]),
        umap_xy=rng.standard_normal((n, 2)).astype(np.float32),
        cluster_labels=np.arange(n) % 4,
        medoid_indices=np.arange(4),
        categories=["chair"] * n,
        embedding_model="synthetic/penalty",
        embedding_model_version="v1",
        projection_version="p1",
    )


def _two_blobs(per: int = 6, dim: int = 12, spread: float = 0.05, seed: int = 0) -> CatalogView:
    rng = np.random.default_rng(seed)
    a = np.zeros(dim)
    a[0] = 1.0
    b = np.zeros(dim)
    b[1] = 1.0
    filler = rng.standard_normal((40, dim))
    pts = np.vstack(
        [
            a + spread * rng.standard_normal((per, dim)),
            b + spread * rng.standard_normal((per, dim)),
            filler,
        ]
    )
    return _catalog(pts, seed)


def _group(cat: CatalogView, rows: list[int], weights: list[float] | None = None) -> Group:
    w = weights or [1.0] * len(rows)
    pairs = list(zip(rows, w, strict=True))
    members = [Verdict(row=r, y=1, weight=wt, order=k) for k, (r, wt) in enumerate(pairs)]
    total = sum(wt * cat.embeddings[r].astype(np.float64) for r, wt in zip(rows, w, strict=True))
    return rows[0], members, np.asarray(total)


def _sse(cat: CatalogView, g: Group) -> float:
    x = np.vstack([cat.embeddings[v.row].astype(np.float64) for v in g[1]])
    w = np.asarray([v.weight for v in g[1]])
    mean = w @ x / w.sum()
    return float(w @ ((x - mean) ** 2).sum(axis=1))


def _objective(cat: CatalogView, groups: list[Group], lam: float) -> float:
    return sum(_sse(cat, g) for g in groups) + lam * len(groups)


CAT = _two_blobs()


@settings(max_examples=60, deadline=None)
@given(
    rows_a=st.lists(st.integers(0, 51), min_size=1, max_size=6, unique=True),
    rows_b=st.lists(st.integers(0, 51), min_size=1, max_size=6, unique=True),
    wa=st.floats(0.25, 3.0),
    wb=st.floats(0.25, 3.0),
)
def test_ward_cost_is_the_sse_increase(
    rows_a: list[int], rows_b: list[int], wa: float, wb: float
) -> None:
    ga = _group(CAT, rows_a, [wa] * len(rows_a))
    gb = _group(CAT, rows_b, [wb] * len(rows_b))
    merged_members = [*ga[1], *gb[1]]
    merged = (ga[0], merged_members, ga[2] + gb[2])
    expected = _sse(CAT, merged) - _sse(CAT, ga) - _sse(CAT, gb)
    assert ward_cost(ga, gb) == pytest.approx(expected, abs=1e-9)
    assert ward_cost(ga, gb) == pytest.approx(ward_cost(gb, ga), abs=1e-12)


@settings(max_examples=60, deadline=None)
@given(
    sizes=st.lists(st.integers(1, 5), min_size=1, max_size=4),
    lam=st.floats(0.01, 3.0),
    seed=st.integers(0, 10_000),
)
def test_penalised_pass_is_a_local_optimum_that_never_worsens_the_objective(
    sizes: list[int], lam: float, seed: int
) -> None:
    rng = np.random.default_rng(seed)
    rows = rng.permutation(52)
    groups: list[Group] = []
    start = 0
    for size in sizes:
        groups.append(_group(CAT, [int(r) for r in rows[start : start + size]]))
        start += size
    out = penalised_split_merge(CAT, groups, lam, max_groups=20)
    # members are partitioned: nothing lost, nothing duplicated
    before = sorted(v.row for g in groups for v in g[1])
    after = sorted(v.row for g in out for v in g[1])
    assert before == after
    # every cluster's founder is one of its members; members keep history order
    for founder, members, total in out:
        assert founder in {v.row for v in members}
        assert [v.order for v in members] == sorted(v.order for v in members) or len(
            {v.order for v in members}
        ) < len(members)
        recomputed = sum(v.weight * CAT.embeddings[v.row].astype(np.float64) for v in members)
        assert np.allclose(total, recomputed, atol=1e-9)
    # the objective never gets worse
    assert _objective(CAT, out, lam) <= _objective(CAT, groups, lam) + 1e-9
    # no merge is still profitable, and no split the pass would try is profitable
    for i in range(len(out)):
        for j in range(i + 1, len(out)):
            assert ward_cost(out[i], out[j]) >= lam - 1e-12
        assert _try_split(CAT, out[i], lam) is None
    # Review RV3-04 (the old check here was tautological): facet ids are stable. A cluster
    # that holds input founders is founded by one of them (these groups' history orders
    # overlap, so "oldest" is checked in the interleaved-history test below).
    _assert_founders_stable(groups, out, oldest=False)


def _assert_founders_stable(groups: list[Group], out: list[Group], *, oldest: bool = True) -> None:
    order = {g[0]: min(v.order for v in g[1] if v.row == g[0]) for g in groups}
    for founder, members, _ in out:
        held = [r for r in order if r in {v.row for v in members}]
        if held:
            assert founder in held
            if oldest:
                assert founder == min(held, key=order.__getitem__)


def _ordered_groups(cat: CatalogView, spec: list[list[tuple[int, int]]]) -> list[Group]:
    """Groups of ``(row, order)`` members; the first member founds the group."""
    out: list[Group] = []
    for members in spec:
        vs = [Verdict(row=r, y=1, weight=1.0, order=o) for r, o in members]
        vs.sort(key=lambda v: v.order)
        total = sum(cat.embeddings[r].astype(np.float64) for r, _ in members)
        out.append((members[0][0], vs, np.asarray(total)))
    return out


def test_merge_after_split_keeps_the_older_input_founder() -> None:
    """Review RV3-04 repro: a split part (founded late) merging with an older group no longer
    replaces that group's founder, so B's facet id (row 8) survives."""
    a = [(0, 0), (1, 2), (6, 3), (7, 4), (2, 5)]
    b = [(8, 1), (9, 6)]
    groups = _ordered_groups(CAT, [a, b])
    out = penalised_split_merge(CAT, groups, 0.05, 20)
    founders = {g[0] for g in out}
    assert {0, 8} <= founders
    holder = next(g for g in out if 8 in {v.row for v in g[1]})
    assert holder[0] == 8
    _assert_founders_stable(groups, out)


@settings(max_examples=80, deadline=None)
@given(
    sizes=st.lists(st.integers(1, 5), min_size=2, max_size=4),
    lam=st.floats(0.01, 1.0),
    seed=st.integers(0, 10_000),
)
def test_founders_are_stable_with_interleaved_history(
    sizes: list[int], lam: float, seed: int
) -> None:
    rng = np.random.default_rng(seed)
    rows = rng.permutation(52)
    orders = rng.permutation(sum(sizes))
    spec: list[list[tuple[int, int]]] = []
    start = 0
    for size in sizes:
        members = [(int(rows[k]), int(orders[k])) for k in range(start, start + size)]
        members.sort(key=lambda m: m[1])
        spec.append(members)
        start += size
    groups = _ordered_groups(CAT, spec)
    out = penalised_split_merge(CAT, groups, lam, max_groups=20)
    _assert_founders_stable(groups, out)


def test_split_and_merge_thresholds_are_strict() -> None:
    g = _group(CAT, [0, 1, 2, 6, 7, 8])  # three from each blob, founded in blob A
    parts = _try_split(CAT, g, 1e-6)
    assert parts is not None
    keep, move = parts
    keep_side = keep[1]
    move_side = move[1]
    gain = _sse(CAT, g) - _sse(CAT, keep) - _sse(CAT, move)
    assert _try_split(CAT, g, gain - 1e-9) is not None
    assert _try_split(CAT, g, gain) is None  # a split needs gain > lambda
    assert keep[0] == 0  # the founder's side keeps the founder
    assert {v.row for v in keep_side} == {0, 1, 2}
    assert {v.row for v in move_side} == {6, 7, 8}
    assert move[0] == 6  # earliest member of the moved side founds it
    cost = ward_cost(keep, move)
    assert cost == pytest.approx(gain, abs=1e-9)  # re-merging costs exactly the split's gain
    assert len(penalised_split_merge(CAT, [keep, move], cost + 1e-9, 20)) == 1
    assert len(penalised_split_merge(CAT, [keep, move], cost - 1e-9, 20)) == 2


def test_huge_penalty_merges_everything_and_tiny_penalty_respects_max_groups() -> None:
    groups = [_group(CAT, [r]) for r in (0, 6, 12, 20)]
    assert len(penalised_split_merge(CAT, groups, 1e6, 20)) == 1
    one = [_group(CAT, list(range(12)))]
    assert len(penalised_split_merge(CAT, one, 1e-9, 3)) == 3
    assert len(penalised_split_merge(CAT, one, 1e-9, 50)) == 12


def test_singletons_never_split() -> None:
    assert _try_split(CAT, _group(CAT, [5]), 0.0) is None
    dup = _group(CAT, [5, 5])  # identical points: nothing to separate
    assert _try_split(CAT, dup, 0.0) is None


# ----------------------------------------------------------------------- inside the strategy


def _likes(rows: list[int]) -> list[InteractionEvent]:
    return [SwipeEvent(CAT.item_ids[r], SwipeVerdict.LIKE) for r in rows]


def _state(strategy: MultiFacetStrategy, events: list[InteractionEvent]) -> MultiFacetState:
    state = strategy.init_state(CAT, 0)
    for ev in events:
        state = strategy.update(state, ev)
    return state


def test_penalty_splits_a_chained_cluster_into_two_facets() -> None:
    # birth_quantile 0 puts every like in one online cluster (threshold = min random cosine),
    # merge off: only the penalised pass can separate the two blobs.
    base = {"birth_quantile": 0.0, "merge_quantile": 1.0, "min_facet_mass": 2.0}
    events = _likes([0, 6, 1, 7, 2, 8])
    off = _state(MultiFacetStrategy(**base), events)
    on = _state(MultiFacetStrategy(**base, facet_penalty=0.2), events)
    assert len(off.facets.facets) == 1
    assert len(on.facets.facets) == 2
    ids = {f.facet_id for f in on.facets.facets}
    assert ids == {facet_id_for(CAT.item_ids[0]), facet_id_for(CAT.item_ids[6])}
    blobs = [{int(r) for r in f.members} for f in on.facets.facets]
    assert {0, 1, 2} in blobs
    assert {6, 7, 8} in blobs
    # lambda is facet_penalty x 2 (1 - tau_birth): a penalty above the split's gain keeps one
    tau = birth_threshold(CAT, 0.0)
    g = _group(CAT, [0, 6, 1, 7, 2, 8])
    parts = _try_split(CAT, g, 0.0)
    assert parts is not None
    gain = _sse(CAT, g) - _sse(CAT, parts[0]) - _sse(CAT, parts[1])
    high = gain / (2.0 * (1.0 - tau)) * 1.01
    assert len(_state(MultiFacetStrategy(**base, facet_penalty=high), events).facets.facets) == 1


def test_penalty_off_is_the_phase_2_behaviour() -> None:
    events = _likes([0, 6, 1, 13, 7, 30, 2, 8])
    a = derive_facets(CAT, MultiFacetParams(), _state(MultiFacetStrategy(), events).evidence)
    b = derive_facets(
        CAT, MultiFacetParams(facet_penalty=0.0), _state(MultiFacetStrategy(), events).evidence
    )
    assert [f.facet_id for f in a.facets] == [f.facet_id for f in b.facets]
    assert [list(f.members) for f in a.facets] == [list(f.members) for f in b.facets]


@pytest.mark.parametrize("bad", [-0.1, float("inf"), float("nan"), True, "1"])
def test_facet_penalty_validation(bad: object) -> None:
    with pytest.raises(ValueError, match="facet_penalty"):
        MultiFacetParams(facet_penalty=bad)  # type: ignore[arg-type]


def test_facet_penalty_is_persisted_and_strict() -> None:
    strategy = MultiFacetStrategy(facet_penalty=1.5)
    state = _state(strategy, _likes([0, 6, 1, 7]))
    data = json.loads(json.dumps(state.to_dict()))
    assert data["schema_version"] == 3
    assert data["payload"]["params"]["facet_penalty"] == 1.5
    restored = registry.load_state(data, CAT)
    assert isinstance(restored, MultiFacetState)
    assert restored.params.facet_penalty == 1.5
    del data["payload"]["params"]["facet_penalty"]
    with pytest.raises(SerializationError):
        registry.load_state(data, CAT)
    diag = strategy.diagnostics(state)
    assert diag["facet_penalty"] == 1.5


def test_founder_side_keeps_the_founder_even_if_2_means_flips_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tastegraph_ml.strategies import multi_facet  # noqa: PLC0415

    g = _group(CAT, [0, 1, 2, 6, 7, 8])

    def flipped(rows: np.ndarray, weights: np.ndarray, seeds: tuple[int, int]) -> np.ndarray:
        side = np.zeros(rows.shape[0], dtype=np.bool_)
        side[:3] = True  # the founder (row 0) lands on the "second seed" side
        return side

    monkeypatch.setattr(multi_facet, "_two_means", flipped)
    parts = _try_split(CAT, g, 1e-6)
    assert parts is not None
    keep, move = parts
    assert keep[0] == 0
    assert {v.row for v in keep[1]} == {0, 1, 2}
    assert move[0] == 6
