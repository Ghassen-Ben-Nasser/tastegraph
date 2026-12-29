"""Stage 5 — project: per embedding model, over the cleaned catalog,

* **PCA** (``d = 64`` default): centred SVD; stores mean, components (d x D), explained
  variance and ratio, and the per-item coordinates ``(x - mean) @ components.T`` (float32).
  This is ``CatalogView.reduced``.
* **UMAP 2-D** (umap-learn, cosine metric, fixed ``random_state`` -> deterministic,
  single-threaded), rescaled to the unit square (aspect preserved). ``CatalogView.umap_xy``.
* **k-medoids** (``k = 48`` default) on cosine distance: k-medoids++ seeding followed by
  alternating (Voronoi-iteration) updates until assignments stop changing. Implemented in
  numpy because scikit-learn-extra has no Python 3.12 wheels. ``CatalogView.cluster_labels``
  and ``medoid_indices`` (the onboarding coverage set).

All three share one ``projection_version`` (``pv1-<stage key[:12]>``), which is part of the
``CatalogView`` fingerprint. Output (``<derived>/project/<key>/``): ``<model>.npz`` and
``manifest.json``.
"""

from __future__ import annotations

import sys
import time
from typing import Any

import numpy as np

from tastegraph_pipeline.cache import StageDir, code_digest, stage_dir, stage_key
from tastegraph_pipeline.config import Paths
from tastegraph_pipeline.dedupe import load_kept
from tastegraph_pipeline.embed import load_embeddings

STAGE = "project"
CODE_VERSION_BASE = "project/v1"
CODE_VERSION = CODE_VERSION_BASE + "+" + code_digest(sys.modules[__name__])
DEFAULT_PCA_DIM = 64
DEFAULT_K = 48
# compatibility_layout pins the umap-learn 0.5.x layout pipeline (the default changes in a
# future release, which would silently change every 2-D map).
UMAP_PARAMS = {"n_neighbors": 15, "min_dist": 0.1, "metric": "cosine", "compatibility_layout": True}


def fit_pca(x: np.ndarray, d: int) -> dict[str, np.ndarray]:
    x64 = np.asarray(x, dtype=np.float64)
    d = min(d, x64.shape[0] - 1, x64.shape[1])
    mean = x64.mean(axis=0)
    xc = x64 - mean
    _, s, vt = np.linalg.svd(xc, full_matrices=False)
    # Deterministic sign: largest-|loading| entry of each component is positive.
    signs = np.sign(vt[np.arange(vt.shape[0]), np.abs(vt).argmax(axis=1)])
    signs[signs == 0] = 1.0
    vt = vt * signs[:, None]
    var = s**2 / (x64.shape[0] - 1)
    comps = vt[:d]
    return {
        "mean": mean.astype(np.float32),
        "components": comps.astype(np.float32),
        "explained_variance": var[:d].astype(np.float32),
        "explained_variance_ratio": (var[:d] / var.sum()).astype(np.float32),
        "coords": (xc @ comps.T).astype(np.float32),
    }


def fit_umap(x: np.ndarray, seed: int) -> np.ndarray:
    import umap

    reducer = umap.UMAP(  # type: ignore[attr-defined,no-untyped-call]
        n_components=2, random_state=seed, n_jobs=1, **UMAP_PARAMS
    )
    xy = np.asarray(
        reducer.fit_transform(  # type: ignore[no-untyped-call]
            np.asarray(x, dtype=np.float32)
        ),
        dtype=np.float64,
    )
    return unit_square(xy)


def unit_square(xy: np.ndarray) -> np.ndarray:
    """Translate/scale into [0, 1]^2, preserving aspect (longest side spans [0, 1])."""
    lo = xy.min(axis=0)
    span = float((xy.max(axis=0) - lo).max()) or 1.0
    return np.asarray((xy - lo) / span, dtype=np.float32)


def kmedoids(
    dist: np.ndarray, k: int, seed: int, max_iter: int = 100
) -> tuple[np.ndarray, np.ndarray, float, int]:
    """Alternating k-medoids on a precomputed distance matrix.

    Returns ``(medoid indices sorted ascending, labels into that order, total cost, iterations)``.
    Deterministic given ``seed``.
    """
    n = dist.shape[0]
    k = min(k, n)
    rng = np.random.default_rng(seed)
    medoids = [int(rng.integers(n))]
    closest = dist[medoids[0]].copy()
    for _ in range(1, k):  # k-medoids++ seeding
        w = closest**2
        if w.sum() <= 0:
            remaining = np.setdiff1d(np.arange(n), medoids)
            nxt = int(remaining[0])
        else:
            nxt = int(rng.choice(n, p=w / w.sum()))
        medoids.append(nxt)
        closest = np.minimum(closest, dist[nxt])
    med = np.array(medoids)
    labels = dist[:, med].argmin(axis=1)
    it = 0
    for it in range(1, max_iter + 1):  # noqa: B007
        new_med = med.copy()
        for c in range(k):
            members = np.flatnonzero(labels == c)
            if members.size == 0:
                continue
            sub = dist[np.ix_(members, members)]
            new_med[c] = members[sub.sum(axis=1).argmin()]
        new_labels = dist[:, new_med].argmin(axis=1)
        if np.array_equal(new_med, med) and np.array_equal(new_labels, labels):
            break
        med, labels = new_med, new_labels
    order = np.argsort(med)
    remap = np.empty(k, dtype=np.int64)
    remap[order] = np.arange(k)
    med_sorted = med[order]
    labels = remap[labels]
    cost = float(dist[np.arange(n), med_sorted[labels]].sum())
    return med_sorted.astype(np.int64), labels.astype(np.int64), cost, it


def run(
    paths: Paths,
    embed_sd: StageDir,
    dedupe_sd: StageDir,
    *,
    pca_dim: int = DEFAULT_PCA_DIM,
    k: int = DEFAULT_K,
    seed: int = 0,
    force: bool = False,
) -> StageDir:
    models = [m["name"] for m in embed_sd.manifest()["models"]]
    params = {"pca_dim": pca_dim, "k": k, "seed": seed, "umap": UMAP_PARAMS, "models": models}
    inputs = {"embed": embed_sd.key, "dedupe": dedupe_sd.key}
    key = stage_key(STAGE, CODE_VERSION, params, inputs)
    sd = stage_dir(paths.derived_dir, STAGE, key)
    if sd.complete and not force:
        return sd
    sd.prepare()
    projection_version = f"pv1-{key[:12]}"
    kept = load_kept(dedupe_sd)
    out: list[dict[str, Any]] = []
    for model in models:
        ids, vecs = load_embeddings(embed_sd, model)
        pos = {i: n for n, i in enumerate(ids)}
        x = vecs[[pos[i] for i in kept]]
        t0 = time.perf_counter()
        pca = fit_pca(x, pca_dim)
        t_pca = time.perf_counter() - t0
        t0 = time.perf_counter()
        xy = fit_umap(x, seed)
        t_umap = time.perf_counter() - t0
        t0 = time.perf_counter()
        dist = np.clip(1.0 - x.astype(np.float64) @ x.astype(np.float64).T, 0.0, 2.0)
        medoids, labels, cost, iters = kmedoids(dist, k, seed)
        t_km = time.perf_counter() - t0
        arrays: dict[str, np.ndarray] = {
            "item_ids": np.array(kept),
            "umap_xy": xy,
            "cluster_labels": labels,
            "medoid_indices": medoids,
            **{f"pca_{n}": v for n, v in pca.items()},
        }
        np.savez(sd.path / f"{model}.npz", **arrays)  # type: ignore[arg-type]
        sizes = np.bincount(labels, minlength=len(medoids))
        out.append(
            {
                "model": model,
                "n_items": len(kept),
                "pca_dim": int(pca["components"].shape[0]),
                "pca_explained_variance_ratio_sum": round(
                    float(pca["explained_variance_ratio"].sum()), 4
                ),
                "kmedoids_k": len(medoids),
                "kmedoids_iterations": iters,
                "kmedoids_mean_cosine_distance": round(cost / len(kept), 4),
                "cluster_size": {
                    "min": int(sizes.min()),
                    "median": float(np.median(sizes)),
                    "max": int(sizes.max()),
                },
                "seconds": {
                    "pca": round(t_pca, 2),
                    "umap": round(t_umap, 2),
                    "kmedoids": round(t_km, 2),
                },
            }
        )
    sd.finish(
        {
            "code_version": CODE_VERSION,
            "params": params,
            "inputs": inputs,
            "projection_version": projection_version,
            "models": out,
        }
    )
    return sd


def load_projection(sd: StageDir, model: str) -> dict[str, np.ndarray]:
    with np.load(sd.path / f"{model}.npz") as z:
        return {k: z[k] for k in z.files}


def projection_meta(sd: StageDir) -> dict[str, Any]:
    return sd.manifest()
