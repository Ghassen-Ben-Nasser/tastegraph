"""Test helpers shared by this package, the eval harness and the API tests.

Only synthetic data: nothing here reads the real catalog.
"""

from __future__ import annotations

import numpy as np

from tastegraph_ml.catalog import CatalogView

__all__ = ["synthetic_catalog"]

_CATEGORIES = ("chair", "table", "sofa", "lamp")


def synthetic_catalog(
    n: int = 40, dim: int = 16, reduced_dim: int = 4, seed: int = 0
) -> CatalogView:
    """Return a valid catalog of ``n`` random unit vectors in ``dim`` dimensions.

    ``reduced`` is the first ``reduced_dim`` coordinates (not a real PCA), clusters are
    ``i % 4`` and the medoids are the first four rows. Deterministic given ``seed``.
    """
    rng = np.random.default_rng(seed)
    emb = rng.standard_normal((n, dim)).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    return CatalogView.from_arrays(
        item_ids=[f"item-{i:04d}" for i in range(n)],
        embeddings=emb,
        reduced=np.ascontiguousarray(emb[:, :reduced_dim]),
        umap_xy=rng.standard_normal((n, 2)).astype(np.float32),
        cluster_labels=np.arange(n) % 4,
        medoid_indices=np.arange(min(4, n)),
        categories=[_CATEGORIES[i % 4] for i in range(n)],
        embedding_model="synthetic/random-unit",
        embedding_model_version="v1",
        projection_version="synthetic-p1",
    )
