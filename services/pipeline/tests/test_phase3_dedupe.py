"""Phase 3, UX2-17-dup-visible: the strict near-duplicate cosine is 0.96 (contact sheets).

A pair of different brands and titles, far apart in pHash, is a duplicate exactly when its
SigLIP 2 cosine reaches ``COSINE_STRICT``. Reverting the threshold to 0.98 (or moving it to
0.95) fails these tests.
"""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from tastegraph_pipeline import dedupe
from tastegraph_pipeline.dedupe import COSINE_STRICT, duplicate_matrix, resolve_duplicates
from tastegraph_pipeline.normalize import variant_key

_FAR_PHASH = np.array([0, (1 << 64) - 1], dtype=np.uint64)  # Hamming 64: the pHash rule never fires


def _pair(cosine: float) -> np.ndarray:
    a = np.zeros(8)
    a[0] = 1.0
    b = np.zeros(8)
    b[[0, 1]] = [cosine, np.sqrt(1.0 - cosine**2)]
    return np.stack([a, b]).astype(np.float64)


def test_threshold_value_is_the_contact_sheet_choice() -> None:
    assert COSINE_STRICT == 0.96
    assert dedupe.CODE_VERSION.startswith("dedupe/v5+")


@pytest.mark.parametrize(
    ("cosine", "expected"),
    [(0.975, True), (0.965, True), (0.9605, True), (0.9595, False), (0.955, False), (0.93, False)],
)
def test_strict_rule_fires_from_096(cosine: float, expected: bool) -> None:
    keys = [variant_key("Rivet", "Lounge Chair"), variant_key("Stone & Beam", "Sofa")]
    dup, reason, _ = duplicate_matrix(_pair(cosine), _FAR_PHASH, keys)
    assert bool(dup[0, 1]) is expected
    assert int(reason[0, 1]) == (1 if expected else 0)


@settings(max_examples=60, deadline=None)
@given(cosine=st.floats(min_value=0.80, max_value=0.999))
def test_strict_rule_is_a_cosine_cut(cosine: float) -> None:
    keys = [variant_key("A", "One"), variant_key("B", "Two")]
    vecs = _pair(cosine)
    dup, _, sim = duplicate_matrix(vecs, _FAR_PHASH, keys)
    # the matrix is float32, and so is the comparison (NEP 50: the threshold is cast to it)
    assert bool(dup[0, 1]) is bool(sim[0, 1] >= np.float32(COSINE_STRICT))


def test_resolve_keeps_the_white_leader_and_drops_the_096_twin() -> None:
    vecs = _pair(0.965)
    kept, removed, counts = resolve_duplicates(
        ["B0WHITE", "B1TINTED"],
        vecs,
        _FAR_PHASH,
        [0.1, 0.0],
        variant_keys=[variant_key("A", "One"), variant_key("B", "Two")],
        white=[True, False],
    )
    assert kept == ["B0WHITE"]
    assert [r["item_id"] for r in removed] == ["B1TINTED"]
    assert removed[0]["reason"] == "near_duplicate"
    assert counts["near_duplicate"] == 1
