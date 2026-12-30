from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pytest

from tastegraph_eval.bundle import (
    ATTRIBUTE_FIELDS,
    FORMAT_VERSION,
    HELDOUT_SPACE,
    SERVED_SPACES,
    BundleError,
    EvalBundle,
    ItemAttributes,
    find_bundle,
    load_bundle,
    synthetic_bundle,
    write_bundle,
)


def test_synthetic_is_deterministic_and_valid() -> None:
    a, b = synthetic_bundle(120, seed=1), synthetic_bundle(120, seed=1)
    assert a.ids == b.ids
    for s in (*SERVED_SPACES, HELDOUT_SPACE):
        np.testing.assert_array_equal(a.embeddings[s], b.embeddings[s])
        norms = np.linalg.norm(a.embeddings[s], axis=1)
        np.testing.assert_allclose(norms, 1.0, atol=1e-5)
    assert a.ids[:2] == ("item-0000", "item-0001")
    assert [x.category for x in a.attributes[:4]] == ["chair", "table", "sofa", "lamp"]
    assert a.size == 120
    assert a.manifest["synthetic"] is True
    assert "persona_text_emb" in a.extras
    c = synthetic_bundle(120, seed=2)
    assert not np.array_equal(a.embeddings["hybrid"], c.embeddings["hybrid"])


def test_round_trip(tmp_path: Path) -> None:
    b = synthetic_bundle(80, seed=4)
    d = write_bundle(b, tmp_path)
    assert d == tmp_path / b.projection_version
    manifest = json.loads((d / "manifest.json").read_text())
    assert manifest["format_version"] == FORMAT_VERSION
    assert manifest["counts"]["items"] == 80
    attrs = json.loads((d / "attributes.json").read_text())
    assert set(attrs[0]) == set(ATTRIBUTE_FIELDS)
    back = load_bundle(find_bundle(tmp_path))
    assert back.ids == b.ids
    np.testing.assert_array_equal(back.cluster, b.cluster)
    np.testing.assert_array_equal(back.heldout, b.heldout)
    np.testing.assert_array_equal(back.extras["persona_text_emb"], b.extras["persona_text_emb"])
    assert back.attributes == b.attributes
    assert find_bundle(tmp_path, b.projection_version) == d


def test_catalog_view_derived_and_heldout_refused() -> None:
    b = synthetic_bundle(100, seed=0)
    view = b.catalog_view("siglip2", reduced_dim=6)
    assert view.size == 100
    assert view.reduced_dim == 6
    assert view.embedding_model == "synthetic/siglip2-like"
    assert len(view.medoid_indices) == len(np.unique(b.cluster))
    assert view.projection_version == b.projection_version
    with pytest.raises(BundleError, match="ground truth"):
        b.catalog_view(HELDOUT_SPACE)
    with pytest.raises(BundleError, match="unknown space"):
        b.catalog_view("nope")


def test_catalog_view_uses_stored_extras() -> None:
    b = synthetic_bundle(60, seed=0)
    red = np.ascontiguousarray(b.embeddings["hybrid"][:, :5])
    xy = np.zeros((60, 2), dtype=np.float32)
    b2 = EvalBundle(
        ids=b.ids,
        embeddings=b.embeddings,
        cluster=b.cluster,
        attributes=b.attributes,
        manifest=b.manifest,
        extras={"reduced_hybrid": red, "umap_xy": xy, "medoid_indices": np.array([0, 5])},
    )
    v = b2.catalog_view("hybrid")
    np.testing.assert_array_equal(v.reduced, red)
    assert list(v.medoid_indices) == [0, 5]
    v2 = b2.catalog_view("hybrid", reduced_dim=3)  # PCA ablation refits and tags the version
    assert v2.reduced_dim == 3
    assert v2.projection_version.endswith("+pca3")


def _base(**over: object) -> dict[str, object]:
    b = synthetic_bundle(20, seed=0)
    kw: dict[str, object] = {
        "ids": b.ids,
        "embeddings": dict(b.embeddings),
        "cluster": b.cluster,
        "attributes": b.attributes,
        "manifest": b.manifest,
    }
    kw.update(over)
    return kw


@pytest.mark.parametrize(
    ("over", "match"),
    [
        ({"ids": ()}, "non-empty"),
        ({"cluster": np.zeros(3, dtype=np.int64)}, "cluster"),
        ({"cluster": -np.ones(20, dtype=np.int64)}, ">= 0"),
        ({"attributes": ()}, "attributes has"),
        ({"manifest": {"models": {}}}, "projection_version"),
        ({"manifest": {"projection_version": "../x", "models": {}}}, "projection_version"),
        ({"manifest": {"projection_version": "p"}}, "models"),
        ({"extras": {"bogus": np.zeros(2)}}, "unknown extra"),
        ({"extras": {"reduced_clip_heldout": np.zeros((20, 2), np.float32)}}, "served"),
        ({"extras": {"reduced_hybrid": np.zeros((20, 2))}}, "float32"),
        ({"extras": {"umap_xy": np.zeros((20, 3), np.float32)}}, "umap_xy"),
        ({"extras": {"medoid_indices": np.array([99])}}, "out of range"),
        ({"extras": {"medoid_indices": np.zeros((2, 2), np.int64)}}, "1-D"),
        ({"extras": {"persona_text_emb": np.zeros((2, 3), np.float32)}}, "dimension"),
        ({"extras": {"persona_text_emb": np.zeros((2, 3))}}, "persona_text_emb"),
    ],
)
def test_validation_errors(over: dict[str, object], match: str) -> None:
    with pytest.raises(BundleError, match=match):
        EvalBundle(**_base(**over))  # type: ignore[arg-type]


def test_embedding_validation() -> None:
    b = synthetic_bundle(20, seed=0)
    emb = dict(b.embeddings)
    emb.pop("dinov2")
    with pytest.raises(BundleError, match="missing embedding"):
        EvalBundle(**_base(embeddings=emb))  # type: ignore[arg-type]
    for bad, match in [
        (b.embeddings["dinov2"].astype(np.float64), "float32"),
        (b.embeddings["dinov2"] * 2.0, "L2"),
        (np.full_like(b.embeddings["dinov2"], np.nan), "non-finite"),
    ]:
        emb = dict(b.embeddings)
        emb["dinov2"] = bad
        with pytest.raises(BundleError, match=match):
            EvalBundle(**_base(embeddings=emb))  # type: ignore[arg-type]


def test_attributes_parsing() -> None:
    a = ItemAttributes.from_dict({"category": "chair", "color": "", "extra": 1})
    assert a.color is None
    assert a.category == "chair"
    assert ItemAttributes.from_dict(a.to_dict()) == a
    with pytest.raises(BundleError):
        ItemAttributes.from_dict({"category": ""})
    with pytest.raises(BundleError):
        ItemAttributes.from_dict({"category": "x", "brand": 3})
    with pytest.raises(BundleError):
        ItemAttributes.from_dict([1])  # type: ignore[arg-type]


def test_load_errors(tmp_path: Path) -> None:
    with pytest.raises(BundleError, match=r"missing bundle\.npz"):
        load_bundle(tmp_path)
    with pytest.raises(BundleError, match="no eval bundle"):
        find_bundle(tmp_path)
    with pytest.raises(BundleError, match="no bundle at"):
        find_bundle(tmp_path, "nope")
    d = write_bundle(synthetic_bundle(30, seed=0), tmp_path)
    m = json.loads((d / "manifest.json").read_text())
    (d / "manifest.json").write_text(json.dumps({**m, "format_version": 99}))
    with pytest.raises(BundleError, match="format_version"):
        load_bundle(d)
    (d / "manifest.json").write_text("[]")
    with pytest.raises(BundleError, match="object"):
        load_bundle(d)
    (d / "manifest.json").write_text(json.dumps(m))
    (d / "attributes.json").write_text("{}")
    with pytest.raises(BundleError, match="list"):
        load_bundle(d)


def test_load_rejects_missing_array_and_bad_ids(tmp_path: Path) -> None:
    b = synthetic_bundle(30, seed=0)
    d = write_bundle(b, tmp_path)
    with np.load(d / "bundle.npz") as npz:
        arrays = {k: npz[k] for k in npz.files}
    np.savez(d / "bundle.npz", **{k: v for k, v in arrays.items() if k != "emb_dinov2"})
    with pytest.raises(BundleError, match="emb_dinov2"):
        load_bundle(d)
    np.savez(d / "bundle.npz", **{**arrays, "ids": np.arange(30)})
    with pytest.raises(BundleError, match="unicode"):
        load_bundle(d)


def test_model_info_default_and_small_synthetic() -> None:
    b = synthetic_bundle(20, seed=0)
    m = {**b.manifest, "models": {}}
    b2 = EvalBundle(**_base(manifest=m))  # type: ignore[arg-type]
    assert b2.model_info("hybrid") == ("hybrid", "unknown")
    with pytest.raises(BundleError):
        synthetic_bundle(3, n_clusters=8)


# --- review MLR-01: each served space uses its own clusters, medoids and map ----------------


def _with_geometry(b: EvalBundle, extras: dict[str, np.ndarray]) -> EvalBundle:
    return EvalBundle(
        ids=b.ids,
        embeddings=b.embeddings,
        cluster=b.cluster,
        attributes=b.attributes,
        manifest={**b.manifest, "cluster_space": "hybrid"},
        extras=extras,
    )


def test_catalog_view_uses_per_space_geometry(tmp_path: Path) -> None:
    b = synthetic_bundle(60, seed=0)
    shared = {
        "medoid_indices": np.array([0, 5]),
        "umap_xy": np.zeros((60, 2), dtype=np.float32),
    }
    dino_cluster = (np.arange(60) % 3).astype(np.int64)
    dino_xy = np.ones((60, 2), dtype=np.float32)
    per_space = {
        "cluster_dinov2": dino_cluster,
        "medoid_indices_dinov2": np.array([1, 2, 3]),
        "umap_xy_dinov2": dino_xy,
    }
    b2 = _with_geometry(b, {**shared, **per_space})
    v = b2.catalog_view("dinov2")
    np.testing.assert_array_equal(v.cluster_labels, dino_cluster)
    assert list(v.medoid_indices) == [1, 2, 3]
    np.testing.assert_array_equal(v.umap_xy, dino_xy)
    # The hybrid (shared) geometry is untouched for the hybrid view.
    vh = b2.catalog_view("hybrid")
    np.testing.assert_array_equal(vh.cluster_labels, b.cluster)
    assert list(vh.medoid_indices) == [0, 5]
    # And the arrays survive a write / load round trip.
    back = load_bundle(write_bundle(b2, tmp_path))
    np.testing.assert_array_equal(back.catalog_view("dinov2").cluster_labels, dino_cluster)
    assert back.manifest["format_version"] == FORMAT_VERSION == 2


def test_format_1_bundle_falls_back_with_a_warning(tmp_path: Path) -> None:
    b = synthetic_bundle(60, seed=0)
    b2 = _with_geometry(
        b, {"medoid_indices": np.array([0, 5]), "umap_xy": np.zeros((60, 2), dtype=np.float32)}
    )
    with pytest.warns(UserWarning, match="confounded"):
        v = b2.catalog_view("siglip2")
    np.testing.assert_array_equal(v.cluster_labels, b.cluster)
    assert list(v.medoid_indices) == [0, 5]
    # The served default space itself is not confounded: no warning.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        b2.catalog_view("hybrid")
    # A version-1 manifest on disk still loads.
    d = write_bundle(b2, tmp_path)
    m = json.loads((d / "manifest.json").read_text())
    (d / "manifest.json").write_text(json.dumps({**m, "format_version": 1}))
    assert load_bundle(d).manifest["format_version"] == 1


@pytest.mark.parametrize(
    ("extras", "match"),
    [
        ({"cluster_clip_heldout": np.zeros(20, np.int64)}, "served spaces"),
        ({"cluster_dinov2": np.zeros(3, np.int64)}, "cluster_dinov2"),
        ({"cluster_dinov2": -np.ones(20, np.int64)}, ">= 0"),
        ({"umap_xy_dinov2": np.zeros((20, 2))}, "umap_xy_dinov2"),
        ({"medoid_indices_siglip2": np.array([99])}, "out of range"),
        ({"medoid_indices_siglip2": np.zeros((2, 2), np.int64)}, "1-D"),
    ],
)
def test_per_space_geometry_validation(extras: dict[str, object], match: str) -> None:
    with pytest.raises(BundleError, match=match):
        EvalBundle(**_base(extras=extras))  # type: ignore[arg-type]


def test_analysis_load_rows_rejects_a_non_checkpoint(tmp_path: Path) -> None:
    from tastegraph_eval.analysis import load_rows  # noqa: PLC0415

    log = tmp_path / "full-run.log"
    log.write_text('[eval] 10/100 tasks\n{"not": "a task"}\n')
    with pytest.raises(ValueError, match="not a checkpoint"):
        load_rows(log)
    ok = tmp_path / "tasks.jsonl"
    ok.write_text(json.dumps({"task_id": "t1", "run_key": "k", "rows": [{"a": 1}]}) + "\n")
    assert load_rows(ok) == [{"a": 1}]
