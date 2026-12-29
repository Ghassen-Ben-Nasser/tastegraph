"""CatalogView validation."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from tastegraph_ml.catalog import CatalogView
from tastegraph_ml.errors import CatalogValidationError, UnknownItemError


def _kwargs(n: int = 6, dim: int = 8) -> dict[str, Any]:
    rng = np.random.default_rng(1)
    emb = rng.standard_normal((n, dim)).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    return {
        "item_ids": [f"i{i}" for i in range(n)],
        "embeddings": emb,
        "reduced": emb[:, :3].copy(),
        "umap_xy": np.zeros((n, 2), dtype=np.float32),
        "cluster_labels": np.zeros(n, dtype=np.int64),
        "medoid_indices": np.array([0, 1]),
        "categories": ["chair"] * n,
        "embedding_model": "m",
        "embedding_model_version": "1",
        "projection_version": "p1",
    }


def test_valid_catalog_properties() -> None:
    cat = CatalogView.from_arrays(**_kwargs())
    assert cat.size == 6
    assert cat.dim == 8
    assert cat.reduced_dim == 3
    assert "i3" in cat
    assert "nope" not in cat
    assert 5 not in cat
    assert cat.index_of("i3") == 3
    assert list(cat.indices_of(["i2", "i0"])) == [2, 0]
    with pytest.raises(UnknownItemError):
        cat.index_of("nope")


def test_arrays_are_read_only_copies() -> None:
    kw = _kwargs()
    cat = CatalogView.from_arrays(**kw)
    kw["embeddings"][0, 0] = 99.0  # mutating the source must not affect the view
    assert cat.embeddings[0, 0] != 99.0
    with pytest.raises(ValueError, match="read-only"):
        cat.embeddings[0, 0] = 1.0


def test_fingerprint_depends_on_ids_and_version() -> None:
    a = CatalogView.from_arrays(**_kwargs())
    b = CatalogView.from_arrays(**_kwargs())
    assert a.fingerprint == b.fingerprint
    kw = _kwargs()
    kw["embedding_model_version"] = "2"
    assert CatalogView.from_arrays(**kw).fingerprint != a.fingerprint
    kw = _kwargs()
    kw["item_ids"] = [f"j{i}" for i in range(6)]
    assert CatalogView.from_arrays(**kw).fingerprint != a.fingerprint
    kw = _kwargs()
    kw["projection_version"] = "p2"
    assert CatalogView.from_arrays(**kw).fingerprint != a.fingerprint


def test_fingerprint_depends_on_pca_basis() -> None:
    # Same shapes, ids and versions but a re-fitted PCA basis must not match (bayes_bt stores
    # its posterior in PCA coordinates).
    a = CatalogView.from_arrays(**_kwargs())
    kw = _kwargs()
    kw["reduced"] = -kw["reduced"]
    assert CatalogView.from_arrays(**kw).fingerprint != a.fingerprint


@settings(max_examples=50, deadline=None)
@given(
    row=st.integers(min_value=0, max_value=5),
    scale=st.one_of(
        st.floats(min_value=0.0, max_value=0.99),
        st.floats(min_value=1.01, max_value=100.0),
    ),
)
def test_rejects_non_normalized_vectors(row: int, scale: float) -> None:
    kw = _kwargs()
    emb = kw["embeddings"].copy()
    emb[row] *= np.float32(scale)
    kw["embeddings"] = emb
    with pytest.raises(CatalogValidationError, match="L2-normalized"):
        CatalogView.from_arrays(**kw)


def test_accepts_float32_roundoff_within_tolerance() -> None:
    kw = _kwargs()
    kw["embeddings"] = kw["embeddings"] * np.float32(1.0 + 5e-4)
    CatalogView.from_arrays(**kw)


def _mutate(key: str, value: Any) -> dict[str, Any]:
    kw = _kwargs()
    kw[key] = value
    return kw


@pytest.mark.parametrize(
    ("kw", "match"),
    [
        (_mutate("embeddings", _kwargs()["embeddings"].astype(np.float64)), "float32"),
        (_mutate("embeddings", np.ones(6, dtype=np.float32)), "2-D"),
        (_mutate("embeddings", np.full((6, 8), np.nan, dtype=np.float32)), "non-finite"),
        (_mutate("embeddings", _kwargs(n=5)["embeddings"]), "shape"),
        (_mutate("reduced", np.zeros((6, 9), dtype=np.float32)), "reduced"),
        (_mutate("umap_xy", np.zeros((6, 3), dtype=np.float32)), "umap_xy"),
        (_mutate("cluster_labels", np.zeros(5, dtype=np.int64)), "cluster_labels"),
        (_mutate("cluster_labels", np.full(6, -1)), ">= 0"),
        (_mutate("cluster_labels", np.zeros(6, dtype=np.float32)), "integer"),
        (_mutate("cluster_labels", np.zeros((6, 1), dtype=np.int64)), "1-D"),
        (_mutate("medoid_indices", np.array([0, 6])), "out of range"),
        (_mutate("medoid_indices", np.array([1, 1])), "unique"),
        (_mutate("item_ids", ["a"] * 6), "unique"),
        (_mutate("item_ids", [""] + [f"i{i}" for i in range(5)]), "non-empty"),
        (_mutate("categories", ["chair"] * 5), "categories"),
        (_mutate("categories", [""] * 6), "categories"),
        (_mutate("embedding_model", ""), "embedding_model"),
        (_mutate("projection_version", ""), "projection_version"),
        (_mutate("norm_tolerance", 0.0), "norm_tolerance"),
    ],
)
def test_validation_errors(kw: dict[str, Any], match: str) -> None:
    with pytest.raises(CatalogValidationError, match=match):
        CatalogView.from_arrays(**kw)


def test_empty_catalog_rejected() -> None:
    with pytest.raises(CatalogValidationError, match="at least one"):
        CatalogView.from_arrays(**_kwargs(n=0))
