"""Catalog loading from Postgres (ADR-0003): the loaded view equals the seeded one."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from tastegraph_api.catalog_store import CatalogStore
from tastegraph_api.schemas import EmbeddingModelName
from tastegraph_ml.testing import synthetic_catalog

pytestmark = pytest.mark.anyio

CATALOG_N = 60


async def test_loaded_view_is_the_seeded_catalog(api: Any) -> None:
    loaded = api.runtime.catalogs.get(EmbeddingModelName.SIGLIP2_BASE)
    assert loaded is not None
    expected = synthetic_catalog(n=CATALOG_N)
    view = loaded.view
    assert view.item_ids == expected.item_ids
    assert view.projection_version == expected.projection_version
    np.testing.assert_array_equal(view.embeddings, expected.embeddings)
    np.testing.assert_array_equal(view.reduced, expected.reduced)
    np.testing.assert_array_equal(view.umap_xy, expected.umap_xy)
    np.testing.assert_array_equal(view.cluster_labels, expected.cluster_labels)
    np.testing.assert_array_equal(view.medoid_indices, expected.medoid_indices)
    assert view.categories == expected.categories
    # same fingerprint => states built by the eval harness load in the API and vice versa
    assert view.fingerprint == expected.fingerprint
    assert loaded.space.dim == 16
    summary = loaded.summary("item-0003")
    assert summary.title.startswith("Synthetic")
    assert summary.image.url.endswith("/img/item-0003/256.webp")


async def test_unknown_model_is_reported_not_raised(api: Any) -> None:
    store = CatalogStore({"dinov2-base": "not/seeded"}, "http://m", retry_s=0)
    assert await store.ensure_loaded(api.runtime.engine) is False
    assert store.last_error is not None
    assert "not/seeded" in store.last_error
    assert store.get(EmbeddingModelName.DINOV2_BASE) is None


async def test_ensure_loaded_is_throttled(api: Any) -> None:
    store = CatalogStore({"dinov2-base": "not/seeded"}, "http://m", retry_s=3600)
    await store.ensure_loaded(api.runtime.engine)
    store.last_error = None
    await store.ensure_loaded(api.runtime.engine)
    assert store.last_error is None  # no second attempt inside the retry window
