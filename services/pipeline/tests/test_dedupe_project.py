from __future__ import annotations

import io

import numpy as np

from tastegraph_pipeline import dedupe, images, ingest, project
from tastegraph_pipeline.config import Paths
from tastegraph_pipeline.dedupe import (
    duplicate_matrix,
    hamming_matrix,
    resolve_duplicates,
)
from tastegraph_pipeline.images import decode, phash64
from tastegraph_pipeline.project import fit_pca, kmedoids, unit_square
from tastegraph_pipeline.testing import fake_embed_stage, jpeg_bytes, product_image


def _unit(v: np.ndarray) -> np.ndarray:
    return (v / np.linalg.norm(v, axis=-1, keepdims=True)).astype(np.float32)


def test_hamming_matrix() -> None:
    h = hamming_matrix(np.array([0, 1, 3, (1 << 64) - 1], dtype=np.uint64))
    assert h[0, 1] == 1
    assert h[0, 2] == 2
    assert h[0, 3] == 64
    assert (np.diag(h) == 0).all()


def test_duplicate_rules_on_synthetic_images() -> None:
    """Re-encoded copy -> duplicate (pHash close + cosine high); a colour variant with the same
    silhouette -> pHash close but cosine below threshold -> kept; distinct -> kept."""
    base = product_image(5)
    copy = decode(jpeg_bytes(base, quality=55) + b"")
    other = product_image(6)
    hashes = np.array(
        [phash64(base), phash64(copy), phash64(other), phash64(base)], dtype=np.uint64
    )
    rng = np.random.default_rng(0)
    v0 = rng.standard_normal(16)
    vecs = _unit(
        np.stack(
            [
                v0,
                v0 + 0.01 * rng.standard_normal(16),
                rng.standard_normal(16),
                v0 + 0.6 * rng.standard_normal(16),
            ]
        )
    )
    dup, _, _ = duplicate_matrix(vecs, hashes)
    iu, ju = np.nonzero(np.triu(dup, k=1))
    assert list(zip(iu.tolist(), ju.tolist(), strict=True)) == [(0, 1)]
    # cosine alone above the strict threshold is a duplicate even with distant hashes
    strict, reason, _ = duplicate_matrix(
        vecs[[0, 1]], np.array([0, (1 << 64) - 1], dtype=np.uint64)
    )
    assert strict[0, 1]
    assert reason[0, 1] == 1


def test_resolution_keeps_lowest_score() -> None:
    v = _unit(np.array([[1, 0, 0], [1, 0.001, 0], [0, 1, 0]], dtype=np.float64))
    ph = np.array([1, 1, 99], dtype=np.uint64)
    kept, removed, n_pairs = resolve_duplicates(["a", "b", "c"], v, ph, [0.5, 0.1, 0.0])
    assert n_pairs["all"] == 1
    assert kept == ["b", "c"]  # b has the lower non-product score
    assert removed[0]["item_id"] == "a"
    assert removed[0]["kept"] == "b"


def test_kmedoids_recovers_clusters_deterministically() -> None:
    rng = np.random.default_rng(1)
    centers = _unit(rng.standard_normal((4, 8)))
    x = _unit(np.repeat(centers, 25, axis=0) + 0.05 * rng.standard_normal((100, 8)))
    dist = np.clip(1 - x @ x.T, 0, 2).astype(np.float64)
    med, labels, cost, _ = kmedoids(dist, 4, seed=0)
    med2, labels2, _, _ = kmedoids(dist, 4, seed=0)
    assert np.array_equal(med, med2)
    assert np.array_equal(labels, labels2)
    assert list(med) == sorted(med)
    truth = np.repeat(np.arange(4), 25)
    for c in range(4):  # each true cluster maps to exactly one label
        assert len(set(labels[truth == c])) == 1
    assert len(set(labels)) == 4
    assert all(labels[m] == i for i, m in enumerate(med))
    assert cost >= 0


def test_fit_pca_and_unit_square() -> None:
    rng = np.random.default_rng(2)
    x = rng.standard_normal((50, 10)).astype(np.float32)
    p = fit_pca(x, 4)
    assert p["coords"].shape == (50, 4)
    assert p["components"].shape == (4, 10)
    assert np.allclose(p["components"] @ p["components"].T, np.eye(4), atol=1e-5)
    assert np.all(np.diff(p["explained_variance"]) <= 1e-6)
    assert np.allclose((x - p["mean"]) @ p["components"].T, p["coords"], atol=1e-4)
    assert np.array_equal(fit_pca(x, 4)["components"], p["components"])
    xy = unit_square(np.array([[0.0, 0.0], [4.0, 2.0], [2.0, 1.0]]))
    assert xy.min() == 0.0
    assert xy.max() == 1.0
    assert np.allclose(xy[1], [1.0, 0.5])


def test_dedupe_and_project_stages(abo_paths: Paths) -> None:
    sd_i = ingest.run(abo_paths, limit=None, seed=0)
    sd_img = images.run(abo_paths, sd_i, workers=1)
    sd_e = fake_embed_stage(abo_paths, sd_img, non_product=("BVAS0002",))
    sd_d = dedupe.run(abo_paths, sd_img, sd_e, sd_i)
    m = sd_d.manifest()
    assert m["n_removed_non_product"] == 1
    assert m["n_removed_near_duplicate"] == 1  # BDUPE0001 has the same bytes as BRUG0000
    kept = dedupe.load_kept(sd_d)
    assert "BVAS0002" not in kept
    assert len({"BDUPE0001", "BRUG0000"} & set(kept)) == 1
    sd_p = project.run(abo_paths, sd_e, sd_d, sd_i, pca_dim=8, k=5, seed=0)
    proj = project.load_projection(sd_p, "siglip2-base")
    assert list(proj["item_ids"]) == kept
    assert proj["pca_coords"].shape == (len(kept), 8)
    assert proj["umap_xy"].shape == (len(kept), 2)
    assert proj["medoid_indices"].shape == (5,)
    assert sd_p.manifest()["projection_version"].startswith("pv2-")
    # served spaces only: the held-out CLIP space is never projected
    assert [m["model"] for m in sd_p.manifest()["models"]] == [
        "siglip2-base",
        "dinov2-base",
        "hybrid",
    ]
    assert not (sd_p.path / "clip-heldout.npz").exists()
    again = project.run(abo_paths, sd_e, sd_d, sd_i, pca_dim=8, k=5, seed=0)
    assert again.path == sd_p.path  # cached
    _ = io  # keep import for clarity of the synthetic fixtures
