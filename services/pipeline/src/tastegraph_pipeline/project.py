"""Stage 5 — project: per embedding model, over the cleaned catalog,

* **PCA** (``d = 64`` default): centred SVD; stores mean, components (d x D), explained
  variance and ratio, and the per-item coordinates ``(x - mean) @ components.T`` (float32).
  This is ``CatalogView.reduced``.
* **UMAP 2-D** (umap-learn, cosine metric, fixed ``random_state`` -> deterministic,
  single-threaded), rescaled to the unit square (aspect preserved). ``CatalogView.umap_xy``.
* **k-medoids** (``k = 48`` default) on cosine distance: k-medoids++ seeding followed by
  alternating (Voronoi-iteration) updates until assignments stop changing. Implemented in
  numpy because scikit-learn-extra has no Python 3.12 wheels. ``CatalogView.cluster_labels``
  and ``medoid_indices`` (the onboarding coverage set). Only ``studio_white`` items (dedupe
  photo tag, review UX-09) that are not near-duplicated (dedupe ``medoid_exclusions.json``:
  another kept item of the same design family or model line, or a nearest kept neighbour at
  cosine >= 0.95; Phase 5, UX4-01) may become medoids; every item is still assigned to a
  cluster.
* **Cluster summaries** for the UI (catalog map tooltips, facet names): per cluster its size,
  medoid, UMAP centroid, the top category / material / colour / style values with counts and
  shares, and a short human-readable ``label`` built from the dominant values.

Only *served* spaces are projected (SigLIP 2, DINOv2, hybrid); the held-out CLIP space never
is. All share one ``projection_version`` (``pv2-<stage key[:12]>``), which is part of the
``CatalogView`` fingerprint. Output (``<derived>/project/<key>/``): ``<model>.npz``,
``clusters_<model>.json`` and ``manifest.json``.
"""

from __future__ import annotations

import collections
import json
import sys
import time
from typing import Any

import numpy as np

from tastegraph_pipeline.cache import StageDir, code_digest, stage_dir, stage_key
from tastegraph_pipeline.config import Paths
from tastegraph_pipeline.dedupe import load_kept, load_medoid_exclusions, load_photo
from tastegraph_pipeline.embed import load_embeddings, served_spaces
from tastegraph_pipeline.ingest import load_items

STAGE = "project"
CODE_VERSION_BASE = "project/v3"
CODE_VERSION = CODE_VERSION_BASE + "+" + code_digest(sys.modules[__name__])
DEFAULT_PCA_DIM = 64
DEFAULT_K = 48
# compatibility_layout pins the umap-learn 0.5.x layout pipeline (the default changes in a
# future release, which would silently change every 2-D map).
MEDOID_PHOTO_KINDS = ("studio_white",)
"""Photo kinds that may become onboarding medoids (UX-09)."""
UMAP_PARAMS = {"n_neighbors": 15, "min_dist": 0.1, "metric": "cosine", "compatibility_layout": True}


def medoid_eligibility(
    kept: list[str], photo: dict[str, dict[str, Any]], excluded: dict[str, str]
) -> np.ndarray:
    """Boolean mask over ``kept``: a studio-white shot that the dedupe stage did not flag as
    near-duplicated (UX-09, UX4-01)."""
    return np.array(
        [
            photo.get(i, {}).get("photo_kind", "studio_white") in MEDOID_PHOTO_KINDS
            and i not in excluded
            for i in kept
        ],
        dtype=bool,
    )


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
    dist: np.ndarray,
    k: int,
    seed: int,
    max_iter: int = 100,
    eligible: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, float, int]:
    """Alternating k-medoids on a precomputed distance matrix.

    ``eligible`` (boolean, optional) restricts which items may become medoids; all items are
    still assigned. Returns ``(medoid indices sorted ascending, labels into that order, total
    cost, iterations)``. Deterministic given ``seed``.
    """
    n = dist.shape[0]
    elig = np.ones(n, dtype=bool) if eligible is None else np.asarray(eligible, dtype=bool)
    if not elig.any():
        elig = np.ones(n, dtype=bool)
    k = min(k, int(elig.sum()))
    rng = np.random.default_rng(seed)
    pool = np.flatnonzero(elig)
    medoids = [int(pool[rng.integers(pool.size)])]
    closest = dist[medoids[0]].copy()
    for _ in range(1, k):  # k-medoids++ seeding (eligible items only)
        w = closest**2 * elig
        w[medoids] = 0.0
        if w.sum() <= 0:
            remaining = np.setdiff1d(pool, medoids)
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
            cand = members[elig[members]]
            if cand.size == 0:
                continue
            sub = dist[np.ix_(cand, members)]
            new_med[c] = cand[sub.sum(axis=1).argmin()]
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


SUMMARY_FIELDS = ("category", "material", "color", "style")
LABEL_MIN_SHARE = 0.4
"""A value names a cluster in its ``label`` when at least this share of its members have it."""


def _pretty(field: str, value: str) -> str:
    v = value.replace("_", " ")
    return v if field != "style" else v.replace("mid century", "mid-century")


def cluster_summaries(
    labels: np.ndarray,
    medoids: np.ndarray,
    xy: np.ndarray,
    ids: list[str],
    attrs: dict[str, dict[str, Any]],
    *,
    top_n: int = 3,
) -> list[dict[str, Any]]:
    """Human-readable cluster descriptions (catalog map tooltips, facet names).

    ``top`` lists the most common values of each field among the members that *have* the field
    (``coverage`` = that share of members), so a sparse attribute such as style is described
    by the items that carry it. ``label`` joins the dominant style, colour, material and
    category (each only if its share of *all* members is >= ``LABEL_MIN_SHARE``; the category
    always appears), e.g. ``"mid-century · wood · chair"``.
    """
    out: list[dict[str, Any]] = []
    for c, m in enumerate(medoids):
        members = np.flatnonzero(labels == c)
        size = int(members.size)
        top: dict[str, list[dict[str, Any]]] = {}
        coverage: dict[str, float] = {}
        words: list[str] = []
        for field in SUMMARY_FIELDS:
            vals = [attrs[ids[i]].get(field) for i in members]
            present = [v for v in vals if v]
            coverage[field] = round(len(present) / max(size, 1), 4)
            counts = collections.Counter(present).most_common(top_n)
            top[field] = [
                {"value": v, "n": n, "share": round(n / max(size, 1), 4)} for v, n in counts
            ]
        for field in ("style", "color", "material"):
            if top[field] and top[field][0]["share"] >= LABEL_MIN_SHARE:
                words.append(_pretty(field, top[field][0]["value"]))
        if top["category"]:
            words.append(_pretty("category", top["category"][0]["value"]))
        cx, cy = (xy[members].mean(axis=0) if size else xy[int(m)]).tolist()
        out.append(
            {
                "cluster": c,
                "size": size,
                "medoid_item_id": ids[int(m)],
                "umap_centroid": [round(float(cx), 5), round(float(cy), 5)],
                "label": " · ".join(words),
                "top": top,
                "coverage": coverage,
            }
        )
    return out


def run(
    paths: Paths,
    embed_sd: StageDir,
    dedupe_sd: StageDir,
    ingest_sd: StageDir,
    *,
    pca_dim: int = DEFAULT_PCA_DIM,
    k: int = DEFAULT_K,
    seed: int = 0,
    force: bool = False,
) -> StageDir:
    models = served_spaces(embed_sd)
    params = {
        "pca_dim": pca_dim,
        "k": k,
        "seed": seed,
        "umap": UMAP_PARAMS,
        "models": models,
        "medoid_photo_kinds": list(MEDOID_PHOTO_KINDS),
        "label_min_share": LABEL_MIN_SHARE,
    }
    inputs = {"embed": embed_sd.key, "dedupe": dedupe_sd.key, "ingest": ingest_sd.key}
    key = stage_key(STAGE, CODE_VERSION, params, inputs)
    sd = stage_dir(paths.derived_dir, STAGE, key)
    if sd.complete and not force:
        return sd
    sd.prepare()
    projection_version = f"pv2-{key[:12]}"
    kept = load_kept(dedupe_sd)
    photo = load_photo(dedupe_sd)
    excluded = load_medoid_exclusions(dedupe_sd)
    eligible = medoid_eligibility(kept, photo, excluded)
    kept_set = set(kept)
    attrs = {r["item_id"]: r for r in load_items(ingest_sd) if r["item_id"] in kept_set}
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
        medoids, labels, cost, iters = kmedoids(dist, k, seed, eligible=eligible)
        t_km = time.perf_counter() - t0
        del dist
        clusters = cluster_summaries(labels, medoids, xy, kept, attrs)
        (sd.path / f"clusters_{model}.json").write_text(
            json.dumps(clusters, ensure_ascii=False), encoding="utf-8"
        )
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
                "kmedoids_eligible_items": int(eligible.sum()),
                "kmedoids_excluded_near_duplicates": len(excluded),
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


def load_clusters(sd: StageDir, model: str) -> list[dict[str, Any]]:
    p = sd.path / f"clusters_{model}.json"
    if not p.is_file():
        return []
    data: list[dict[str, Any]] = json.loads(p.read_text(encoding="utf-8"))
    return data


def load_projection(sd: StageDir, model: str) -> dict[str, np.ndarray]:
    with np.load(sd.path / f"{model}.npz") as z:
        return {k: z[k] for k in z.files}


def projection_meta(sd: StageDir) -> dict[str, Any]:
    return sd.manifest()
