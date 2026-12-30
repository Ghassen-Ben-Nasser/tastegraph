"""Phase 2 pipeline: hybrid space, held-out CLIP, ML-4 leader dedupe, ML-6 zero-shot
calibration, UX-08 titles / variants, UX-09 photo tag, medoid eligibility, cluster summaries,
the eval bundle and the hi-res (originals) variants. Synthetic data only (no torch)."""

from __future__ import annotations

import io
import json
import os
import pathlib

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from PIL import Image

from tastegraph_pipeline import bundle, dedupe, hires, images, ingest, load, project
from tastegraph_pipeline.config import Paths
from tastegraph_pipeline.dedupe import duplicate_matrix, leader_dedupe, photo_kind
from tastegraph_pipeline.embed import served_spaces, spaces
from tastegraph_pipeline.embedders import (
    HYBRID,
    MODEL_REGISTRY,
    SERVED_DEFAULT,
    get_spec,
    hybrid_embeddings,
    space_info,
)
from tastegraph_pipeline.normalize import clean_title, variant_key
from tastegraph_pipeline.project import cluster_summaries, kmedoids
from tastegraph_pipeline.testing import fake_embed_stage, jpeg_bytes, product_image
from tastegraph_pipeline.zeroshot import kind_logits, scores_from_kind_logits


def _unit(v: np.ndarray) -> np.ndarray:
    return (v / np.linalg.norm(v, axis=-1, keepdims=True)).astype(np.float32)


# ------------------------------------------------------------------ models / hybrid


def test_heldout_clip_spec_is_pinned_and_not_served() -> None:
    c = get_spec("clip-heldout")
    assert c.hf_id == "laion/CLIP-ViT-B-32-laion2B-s34B-b79K"
    assert c.revision == "1a25a446712ba5ee05982a381eed697ef9b435cf"  # ADR-0002 pin
    assert c.dim == 512
    assert c.served is False
    assert c.text_max_length == 77
    d = get_spec("dinov2-base")
    assert d.revision == "f9e44c814b77203eaa57a6bdbbd535f21ede1415"
    assert d.served
    assert [n for n, s in MODEL_REGISTRY.items() if not s.served] == ["clip-heldout"]
    assert SERVED_DEFAULT == "hybrid"


def test_hybrid_spec_and_space_info() -> None:
    assert HYBRID.dim == 1536
    assert HYBRID.dim <= 2000  # pgvector HNSW `vector` limit (ADR-0002 decision 7)
    assert HYBRID.model_version == "w=0.50+3f9f96cb90da+f9e44c814b77+pad-white-square/v1"
    assert space_info("hybrid") == ("hybrid:siglip2+dinov2", HYBRID.model_version, 1536)
    assert space_info("siglip2-base")[0] == "google/siglip2-base-patch16-256"


@settings(max_examples=40, deadline=None)
@given(st.floats(0.0, 1.0), st.integers(0, 10_000))
def test_hybrid_cosine_is_weighted_sum(w: float, seed: int) -> None:
    """ADR-0002 decision 7: cos(h1, h2) = w cos_s + (1 - w) cos_d, and ||h|| = 1."""
    rng = np.random.default_rng(seed)
    s = _unit(rng.standard_normal((5, 7)))
    d = _unit(rng.standard_normal((5, 4)))
    h = hybrid_embeddings(s, d, w)
    assert h.dtype == np.float32
    assert h.shape == (5, 11)
    assert np.allclose(np.linalg.norm(h.astype(np.float64), axis=1), 1.0, atol=1e-6)
    want = w * (s @ s.T) + (1 - w) * (d @ d.T)
    assert np.allclose(h @ h.T, want, atol=1e-5)


def test_hybrid_rejects_bad_inputs() -> None:
    s = _unit(np.ones((2, 3)))
    with pytest.raises(ValueError, match="weight"):
        hybrid_embeddings(s, s, 1.5)
    with pytest.raises(ValueError, match="row mismatch"):
        hybrid_embeddings(s, s[:1], 0.5)


def test_fake_embed_stage_spaces(abo_paths: Paths) -> None:
    sd_i = ingest.run(abo_paths, limit=None, seed=0)
    sd_img = images.run(abo_paths, sd_i, workers=1)
    sd_e = fake_embed_stage(abo_paths, sd_img)
    assert [s["name"] for s in spaces(sd_e)] == [
        "siglip2-base",
        "dinov2-base",
        "clip-heldout",
        "hybrid",
    ]
    assert served_spaces(sd_e) == ["siglip2-base", "dinov2-base", "hybrid"]
    with pytest.raises(load.NotServedError):
        load.check_served(sd_e, "clip-heldout")
    with pytest.raises(KeyError):
        load.check_served(sd_e, "nope")
    load.check_served(sd_e, "hybrid")


# ------------------------------------------------------------------ ML-6 zero-shot


def _kinds_logits(n_product: int, n_scene: int) -> tuple[list[str], np.ndarray]:
    """Image 0 matches the 'product' prompts, image 1 the 'room_scene' prompts and image 2 the
    'placeholder' prompt (cos 0.3 vs 0.1)."""
    kinds = ["product"] * n_product + ["room_scene"] * n_scene + ["placeholder"]
    txt = np.zeros((len(kinds), 3), dtype=np.float64)
    txt[:n_product, 0] = 1.0
    txt[n_product : n_product + n_scene, 1] = 1.0
    txt[-1, 2] = 1.0
    img = np.array([[0.3, 0.1, 0.0], [0.1, 0.3, 0.0], [0.1, 0.0, 0.3]])
    return kind_logits(img, txt, 50.0, kinds)


@pytest.mark.parametrize(("n_product", "n_scene"), [(1, 1), (4, 2), (2, 7), (9, 1)])
def test_ml6_score_does_not_depend_on_prompt_counts(n_product: int, n_scene: int) -> None:
    names, kl = _kinds_logits(n_product, n_scene)
    sc = scores_from_kind_logits(names, kl)
    ref = scores_from_kind_logits(*_kinds_logits(1, 1))
    assert np.allclose(sc["p_non_product"], ref["p_non_product"])
    assert np.allclose(sc["p_scene"], ref["p_scene"])
    # a room scene shows the product: it is tagged (p_scene), not scored as a non-product
    assert sc["p_non_product"][0] < 0.5
    assert sc["p_non_product"][1] < 0.5
    assert sc["p_non_product"][2] > 0.5
    assert sc["p_scene"][0] < 0.5 < sc["p_scene"][1]
    assert [names[int(t)] for t in sc["top_kind"]] == ["product", "room_scene", "placeholder"]


def test_ml6_adding_a_non_matching_kind_cannot_raise_the_score() -> None:
    names, kl = _kinds_logits(2, 2)
    base = scores_from_kind_logits(names, kl)["p_non_product"]
    extra = np.concatenate([kl, np.full((3, 1), -100.0)], axis=1)
    more = scores_from_kind_logits([*names, "logo"], extra)["p_non_product"]
    assert np.allclose(base, more)


# ------------------------------------------------------------------ ML-4 leader dedupe


def test_ml4_leader_dedupe_does_not_chain() -> None:
    """a~b and b~c but not a~c: union-find removed two items; leader dedupe keeps a and c."""
    dup = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=bool)
    sim = np.array([[1, 0.99, 0.5], [0.99, 1, 0.99], [0.5, 0.99, 1]])
    removed = leader_dedupe(dup, sim, [0, 1, 2])
    assert removed == {1: 0}


@settings(max_examples=60, deadline=None)
@given(st.integers(2, 25), st.integers(0, 10_000), st.floats(0.05, 0.6))
def test_ml4_leader_invariants(n: int, seed: int, p: float) -> None:
    rng = np.random.default_rng(seed)
    upper = np.triu(rng.random((n, n)) < p, k=1)
    dup = upper | upper.T
    sim = rng.random((n, n))
    sim = (sim + sim.T) / 2
    removed = leader_dedupe(dup, sim, list(rng.permutation(n)))
    kept = [k for k in range(n) if k not in removed]
    for k, leader in removed.items():
        assert dup[k, leader]  # every removal is a direct duplicate of its leader
        assert leader not in removed  # leaders are kept
    for a in kept:  # no two kept items are duplicates
        for b in kept:
            assert not dup[a, b]
    for k in range(n):  # an item without any duplicate is never removed
        if not dup[k].any():
            assert k not in removed


def test_variant_rule_needs_same_title_and_high_cosine() -> None:
    v0 = np.zeros(16)
    v0[0] = 1.0
    near = np.zeros(16)
    near[[0, 1]] = [0.95, np.sqrt(1 - 0.95**2)]  # cosine 0.95: below strict, above variant
    vecs = _unit(np.stack([v0, near, near]))
    ph = np.array([0, 0xFFFFFFFF, (1 << 64) - 1], dtype=np.uint64)  # pairwise Hamming >= 32
    c = float(vecs[0] @ vecs[1])
    assert 0.92 <= c < 0.98
    keys = [variant_key("Rivet", "Lounge Chair")] * 2 + [variant_key("Rivet", "Other Chair")]
    dup, reason, _ = duplicate_matrix(vecs, ph, keys)
    assert dup[0, 1]
    assert reason[0, 1] == 3
    assert not dup[0, 2]  # same look, different title: not a variant
    assert dup[1, 2]  # identical vectors: strict duplicate
    assert reason[1, 2] == 1


def test_photo_kind_rules() -> None:
    assert photo_kind(0.99, 0.01) == "studio_white"
    assert photo_kind(0.2, 0.01) == "studio_tinted"
    assert photo_kind(0.99, 0.9) == "lifestyle"
    assert photo_kind(0.2, dedupe.SCENE_TAG_THRESHOLD) == "lifestyle"


def test_dedupe_stage_tags_photos_and_prefers_white_leaders(abo_paths: Paths) -> None:
    sd_i = ingest.run(abo_paths, limit=None, seed=0)
    sd_img = images.run(abo_paths, sd_i, workers=1)
    sd_e = fake_embed_stage(abo_paths, sd_img, scene=("BSOF0001",))
    sd_d = dedupe.run(abo_paths, sd_img, sd_e, sd_i)
    photo = dedupe.load_photo(sd_d)
    kept = dedupe.load_kept(sd_d)
    assert set(photo) == set(kept)
    # Second fixer pass (UX2-07): room scenes are tagged, then removed from the served catalog.
    assert "BSOF0001" not in kept
    assert all(p["photo_kind"] != "lifestyle" for p in photo.values())
    assert all(p["image_source"] == "main" and p["image_id"] for p in photo.values())
    m = sd_d.manifest()
    assert m["photo_kind_counts_before_filter"]["lifestyle"] == 1
    assert m["n_removed_lifestyle_photo"] == 1
    assert m["n_removed_by_reason"]["lifestyle_photo"] == 1
    assert m["params"]["method"] == "leader"
    assert sum(m["n_removed_by_reason"].values()) == m["n_input"] - m["n_kept"]


# ------------------------------------------------------------------ UX-08 titles


@pytest.mark.parametrize(
    ("name", "brand", "color", "expected"),
    [
        (
            'Amazon Brand \u2013 Stone & Beam Arlington Contemporary Bookcase, 31.49"W, '
            "Wood and Dark Metal",
            "Stone & Beam",
            "Wood and Dark Metal",
            "Arlington Contemporary Bookcase",
        ),
        (
            'Ravenna Home 1-Drawer Kitchen Cart, 36.5"H, White with Wood Top',
            "Ravenna Home",
            None,
            "1-Drawer Kitchen Cart",
        ),
        (
            "AmazonBasics Ergonomic High-Back Reclining Mesh Office Chair - Bonded Leather "
            "Seating with Adjustable Lumbar Support",
            "AmazonBasics",
            None,
            "Ergonomic High-Back Reclining Mesh Office Chair",
        ),
        (
            "Amazon Brand - Ravenna Home Single-Light Modern Table Lamp with Crackled Glass "
            "Base and Beige Shade, LED Bulb",
            "Ravenna Home",
            None,
            "Single-Light Modern Table Lamp",
        ),
        ("Movian Laura Armchair Yellow", "Movian", "Yellow", "Laura Armchair"),
    ],
)
def test_ux08_titles_name_the_product(
    name: str, brand: str, color: str | None, expected: str
) -> None:
    assert clean_title(name, brand, color=color) == expected


def test_variant_key_normalises_case_and_punctuation() -> None:
    assert variant_key("Rivet", "Mid-Century Chair") == variant_key("Rivet", "mid century  chair")
    assert variant_key("Rivet", "Chair") != variant_key("Pinzon", "Chair")
    assert variant_key(None, "Chair") == "|chair"


# ------------------------------------------------------------------ project


def test_kmedoids_respects_eligibility() -> None:
    rng = np.random.default_rng(1)
    centers = _unit(rng.standard_normal((3, 8)))
    x = _unit(np.repeat(centers, 20, axis=0) + 0.05 * rng.standard_normal((60, 8)))
    dist = np.clip(1 - x @ x.T, 0, 2).astype(np.float64)
    eligible = np.zeros(60, dtype=bool)
    eligible[[5, 25, 26, 45]] = True
    med, labels, _, _ = kmedoids(dist, 3, seed=0, eligible=eligible)
    assert set(med.tolist()) <= {5, 25, 26, 45}
    assert len(set(med.tolist())) == 3
    assert labels.shape == (60,)
    truth = np.repeat(np.arange(3), 20)
    for c in range(3):
        assert len(set(labels[truth == c])) == 1
    # no eligible item at all -> falls back to every item
    med2, _, _, _ = kmedoids(dist, 3, seed=0, eligible=np.zeros(60, dtype=bool))
    assert len(med2) == 3


def test_cluster_summaries() -> None:
    ids = ["a", "b", "c", "d"]
    attrs = {
        "a": {"category": "chair", "material": "wood", "color": "brown", "style": "mid_century"},
        "b": {"category": "chair", "material": "wood", "color": None, "style": "mid_century"},
        "c": {"category": "chair", "material": "metal", "color": "black", "style": None},
        "d": {"category": "rug", "material": None, "color": "blue", "style": None},
    }
    labels = np.array([0, 0, 0, 1])
    xy = np.array([[0.0, 0.0], [0.2, 0.0], [0.4, 0.3], [1.0, 1.0]], dtype=np.float32)
    out = cluster_summaries(labels, np.array([0, 3]), xy, ids, attrs)
    assert [c["size"] for c in out] == [3, 1]
    assert out[0]["label"] == "mid-century · wood · chair"
    assert out[0]["top"]["material"][0] == {"value": "wood", "n": 2, "share": 0.6667}
    assert out[0]["coverage"]["color"] == 0.6667
    assert out[0]["umap_centroid"] == [0.2, 0.1]
    assert out[1]["label"] == "blue · rug"
    assert out[1]["medoid_item_id"] == "d"


def test_project_stage_writes_cluster_summaries(abo_paths: Paths) -> None:
    sd_i = ingest.run(abo_paths, limit=None, seed=0)
    sd_img = images.run(abo_paths, sd_i, workers=1)
    sd_e = fake_embed_stage(abo_paths, sd_img, scene=("BSOF0001",))
    sd_d = dedupe.run(abo_paths, sd_img, sd_e, sd_i)
    sd_p = project.run(abo_paths, sd_e, sd_d, sd_i, pca_dim=8, k=5, seed=0)
    for model in ("siglip2-base", "dinov2-base", "hybrid"):
        clusters = project.load_clusters(sd_p, model)
        assert len(clusters) == 5
        assert sum(c["size"] for c in clusters) == len(dedupe.load_kept(sd_d))
        proj = project.load_projection(sd_p, model)
        kept = [str(x) for x in proj["item_ids"]]
        assert "BSOF0001" not in {kept[int(m)] for m in proj["medoid_indices"]}
    assert project.load_clusters(sd_p, "clip-heldout") == []


# ------------------------------------------------------------------ eval bundle


def _all_stages(paths: Paths) -> dict[str, object]:
    sd_i = ingest.run(paths, limit=None, seed=0)
    sd_img = images.run(paths, sd_i, workers=1)
    sd_e = fake_embed_stage(paths, sd_img)
    sd_d = dedupe.run(paths, sd_img, sd_e, sd_i)
    sd_p = project.run(paths, sd_e, sd_d, sd_i, pca_dim=8, k=5, seed=0)
    return {"ingest_sd": sd_i, "embed_sd": sd_e, "dedupe_sd": sd_d, "project_sd": sd_p}


def test_eval_bundle_round_trip(
    abo_paths: Paths, monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    from tastegraph_eval.bundle import find_bundle, load_bundle

    monkeypatch.setattr(bundle, "personas_path", lambda: tmp_path / "no-personas.toml")
    st_ = _all_stages(abo_paths)
    out = bundle.run(abo_paths, **st_)  # type: ignore[arg-type]
    pv = st_["project_sd"].manifest()["projection_version"]  # type: ignore[attr-defined]
    assert out == abo_paths.derived_dir / "eval_bundle" / pv
    assert find_bundle(abo_paths.derived_dir / "eval_bundle") == out
    b = load_bundle(out)
    kept = dedupe.load_kept(st_["dedupe_sd"])  # type: ignore[arg-type]
    assert list(b.ids) == kept == sorted(kept)
    assert b.embeddings["clip_heldout"].shape == (len(kept), 16)
    assert b.embeddings["hybrid"].shape[1] == 32 + 24
    assert b.manifest["served_default"] == "hybrid"
    assert b.manifest["models"]["clip_heldout"]["served"] is False
    assert b.manifest["models"]["hybrid"]["w"] == HYBRID.w
    assert b.manifest["counts"]["items"] == len(kept)
    items = {r["item_id"]: r for r in ingest.load_items(st_["ingest_sd"])}  # type: ignore[arg-type]
    a0 = b.attributes[0]
    assert a0.category == items[kept[0]]["category"]
    assert a0.display_name == items[kept[0]]["title"]
    proj = project.load_projection(st_["project_sd"], "hybrid")  # type: ignore[arg-type]
    assert np.array_equal(b.cluster, proj["cluster_labels"])
    cv = b.catalog_view("hybrid")
    assert cv.size == len(kept)
    # cached: a second run returns without rewriting
    mtime = (out / "manifest.json").stat().st_mtime_ns
    assert bundle.run(abo_paths, **st_) == out  # type: ignore[arg-type]
    assert (out / "manifest.json").stat().st_mtime_ns == mtime


def test_read_personas(tmp_path: pathlib.Path) -> None:
    p = tmp_path / "personas.toml"
    assert bundle.read_personas(p) == []
    p.write_text(
        'tuning = ["a walnut lounge chair"]\nevaluation = ["a cream boucle sofa"]\n',
        encoding="utf-8",
    )
    assert bundle.read_personas(p) == [
        {"prompt": "a walnut lounge chair", "split": "tuning"},
        {"prompt": "a cream boucle sofa", "split": "evaluation"},
    ]
    assert bundle.personas_path().name == "personas.toml"


# ------------------------------------------------------------------ originals / hires


def test_disk_guard() -> None:
    gib = 1024**3
    ok = hires.disk_guard(13 * gib, 3 * gib, 3 * gib)
    assert ok.proceed
    assert ok.free_after_bytes == 13 * gib - 3 * gib - int(
        3 * gib * hires.VARIANT_BYTES_PER_ORIGINAL_BYTE
    )
    tight = hires.disk_guard(8 * gib, 3 * gib, 3 * gib)
    assert not tight.proceed
    resumed = hires.disk_guard(8 * gib, 0, 3 * gib)  # everything already downloaded
    assert resumed.proceed


def _fake_originals(paths: Paths, sd_i: object, kept: list[str]) -> dict[str, str]:
    """Write a fake originals dir (images.csv.gz + original/<path> + manifest.jsonl) for the
    first three kept items: two large originals and one small (no 1024 variant)."""
    import gzip

    items = {r["item_id"]: r for r in ingest.load_items(sd_i)}  # type: ignore[arg-type]
    root = hires.originals_dir(paths)
    (root / "metadata").mkdir(parents=True)
    rows = ["image_id,height,width,path"]
    out: dict[str, str] = {}
    for n, item_id in enumerate(kept[:3]):
        image_id = items[item_id]["main_image_id"]
        rel = f"{n:02x}/{n:08x}.jpg"
        size = (1600, 1200) if n < 2 else (600, 600)
        data = jpeg_bytes(product_image(n + 100, size=size))
        dest = root / "original" / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        rows.append(f"{image_id},{size[1]},{size[0]},{rel}")
        out[item_id] = rel
    rows.append("evil,1,1,../../etc/passwd")
    (root / "metadata" / "images.csv.gz").write_bytes(gzip.compress("\n".join(rows).encode()))
    (root / "manifest.jsonl").write_text("{}\n", encoding="utf-8")
    return out


def test_hires_variants_from_originals(abo_paths: Paths) -> None:
    sd_i = ingest.run(abo_paths, limit=None, seed=0)
    sd_img = images.run(abo_paths, sd_i, workers=1)
    sd_e = fake_embed_stage(abo_paths, sd_img)
    sd_d = dedupe.run(abo_paths, sd_img, sd_e, sd_i)
    assert hires.run(abo_paths, sd_i, sd_d) is None  # no originals on disk yet
    kept = dedupe.load_kept(sd_d)
    fake = _fake_originals(abo_paths, sd_i, kept)
    sel = hires.write_selection(abo_paths, sd_i, sd_d)
    assert len(sel.read_text().split()) == len(kept)
    sd_h = hires.run(abo_paths, sd_i, sd_d, workers=1)
    assert sd_h is not None
    rows = {r["item_id"]: r for r in hires.load_hires(sd_h)}
    assert set(rows) == set(fake)
    big, small = rows[kept[0]], rows[kept[2]]
    assert {(v["format"], v["width"]) for v in big["variants"]} == {
        ("avif", 512),
        ("webp", 512),
        ("avif", 1024),
        ("webp", 1024),
    }
    # never upscaled: a 600 px original yields 512 and its native 600 instead of 1024
    assert {(v["format"], v["width"]) for v in small["variants"]} == {
        ("avif", 512),
        ("webp", 512),
        ("avif", 600),
        ("webp", 600),
    }
    for r in rows.values():
        for v in r["variants"]:
            assert v["key"] == f"img/{r['original_sha256'][:16]}/{v['width']}.{v['format']}"
            data = (sd_h.path / "media" / v["key"]).read_bytes()
            assert len(data) == v["bytes"]
            with Image.open(io.BytesIO(data)) as im:
                assert im.size == (v["width"], v["height"])
    m = sd_h.manifest()
    assert m["n_encoded"] == 3
    assert m["variant_total_bytes"] == sum(v["bytes"] for r in rows.values() for v in r["variants"])
    assert hires.run(abo_paths, sd_i, sd_d, workers=1).path == sd_h.path  # type: ignore[union-attr]


def test_load_adds_hires_variants(abo_paths: Paths, tmp_path: pathlib.Path) -> None:
    """``upload_media`` uploads the hi-res keys too; the item image keeps the 256 fallback."""
    from tastegraph_pipeline.blobstore import LocalFSStore

    sd_i = ingest.run(abo_paths, limit=None, seed=0)
    sd_img = images.run(abo_paths, sd_i, workers=1)
    sd_e = fake_embed_stage(abo_paths, sd_img)
    sd_d = dedupe.run(abo_paths, sd_img, sd_e, sd_i)
    kept = dedupe.load_kept(sd_d)
    _fake_originals(abo_paths, sd_i, kept)
    sd_h = hires.run(abo_paths, sd_i, sd_d, workers=1)
    assert sd_h is not None
    hr = load._load_hires(sd_h, set(kept))
    imgs = {r["item_id"]: r for r in images.load_images(sd_img)}
    store = LocalFSStore(tmp_path / "m")
    res = load.upload_media(store, sd_img, [imgs[i] for i in kept], hires_sd=sd_h, hires=hr)
    n_hires = sum(len(r["variants"]) for r in hr.values())
    assert res["uploaded"] == 2 * len(kept) + n_hires
    key = hr[kept[0]]["variants"][-1]["key"]
    assert store.exists(key)
    assert json.dumps(res)


def test_image_paths_rejects_traversal(tmp_path: pathlib.Path) -> None:
    import gzip

    p = tmp_path / "images.csv.gz"
    p.write_bytes(gzip.compress(b"image_id,height,width,path\na,1,1,0a/0a01.jpg\nb,1,1,../x.jpg\n"))
    assert hires.image_paths(p, {"a", "b"}) == {"a": "0a/0a01.jpg"}


# ------------------------------------------------------------------ embed stage (fake model)


class _FakeEmbedder:
    loads: list[str] = []  # noqa: RUF012 - test-only call log

    def __init__(self, spec: object) -> None:
        self.spec = spec
        self.device = "cpu"

    @classmethod
    def load(cls, spec: object, device: str | None = None) -> _FakeEmbedder:
        cls.loads.append(spec.name)  # type: ignore[attr-defined]
        return cls(spec)

    def embed_images(
        self, images: list[Image.Image], *, batch_size: int = 32
    ) -> tuple[np.ndarray, dict[str, float]]:
        dim = self.spec.dim  # type: ignore[attr-defined]
        rows = []
        for im in images:
            a = np.asarray(im.resize((8, 8)), dtype=np.float64).ravel()
            rng = np.random.default_rng(int(a.sum()) % 2**32)
            rows.append(rng.standard_normal(dim) + 1e-3 * a[:dim].sum())
        timing = {
            "preprocess_ms_per_image": 0.1,
            "forward_ms_per_image_incl_warmup": 1.0,
            "forward_ms_per_image_steady": 1.0,
            "first_batch_s": 0.0,
        }
        return _unit(np.asarray(rows)), timing

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        rng = np.random.default_rng(len(texts))
        return _unit(rng.standard_normal((len(texts), self.spec.dim)))  # type: ignore[attr-defined]

    def logit_params(self) -> tuple[float, float]:
        return 100.0, -10.0


def test_embed_stage_vector_cache_hybrid_and_served(
    abo_paths: Paths, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tastegraph_pipeline import embed

    monkeypatch.setattr(embed, "Embedder", _FakeEmbedder)
    _FakeEmbedder.loads = []
    sd_i = ingest.run(abo_paths, limit=None, seed=0)
    sd_img = images.run(abo_paths, sd_i, workers=1)
    sd_e = embed.run(abo_paths, sd_img)
    assert _FakeEmbedder.loads == ["siglip2-base", "dinov2-base", "clip-heldout"]
    m = sd_e.manifest()
    assert [x["name"] for x in m["models"]] == ["siglip2-base", "dinov2-base", "clip-heldout"]
    assert [x["served"] for x in m["models"]] == [True, True, False]
    assert m["hybrid"]["dim"] == 768 + 768
    assert m["hybrid"]["model_version"] == HYBRID.model_version
    ids, h = embed.load_embeddings(sd_e, "hybrid")
    _, s = embed.load_embeddings(sd_e, "siglip2-base")
    _, d = embed.load_embeddings(sd_e, "dinov2-base")
    assert np.allclose(h @ h.T, 0.5 * (s @ s.T) + 0.5 * (d @ d.T), atol=1e-5)
    zs = embed.load_zeroshot(sd_e)
    assert set(zs) == set(ids)
    assert {"p_non_product", "p_scene", "top_kind"} <= set(zs[ids[0]])
    # a forced re-run reuses every model's vectors; only the SigLIP text tower is reloaded
    _FakeEmbedder.loads = []
    sd_e2 = embed.run(abo_paths, sd_img, force=True)
    assert _FakeEmbedder.loads == ["siglip2-base"]
    assert all(x["cached"] for x in sd_e2.manifest()["models"])
    _, s2 = embed.load_embeddings(sd_e2, "siglip2-base")
    assert np.array_equal(s, s2)


def test_non_product_filter_exempts_flat_graphic_categories(
    abo_paths: Paths, monkeypatch: pytest.MonkeyPatch
) -> None:
    sd_i = ingest.run(abo_paths, limit=None, seed=0)
    sd_img = images.run(abo_paths, sd_i, workers=1)
    sd_e = fake_embed_stage(abo_paths, sd_img, non_product=("BVAS0002", "BCHA0001"))
    vase = next(r["category"] for r in ingest.load_items(sd_i) if r["item_id"] == "BVAS0002")
    monkeypatch.setattr(dedupe, "FLAT_GRAPHIC_CATEGORIES", frozenset({vase}))
    sd_d = dedupe.run(abo_paths, sd_img, sd_e, sd_i)
    kept = dedupe.load_kept(sd_d)
    m = sd_d.manifest()
    assert "BVAS0002" in kept  # exempt category: a flat graphic is the product itself
    assert "BCHA0001" not in kept
    assert m["n_removed_non_product"] == 1
    assert m["diagnostics"]["non_product_exempt_at_threshold"] == 1
    assert m["params"]["non_product_exempt"] == [vase]


@pytest.mark.integration
@pytest.mark.skipif(
    not os.environ.get("TG_TEST_DATABASE_URL"),
    reason="set TG_TEST_DATABASE_URL (throwaway pgvector Postgres)",
)
def test_load_writes_hires_variants_to_db(abo_paths: Paths, tmp_path: pathlib.Path) -> None:
    import uuid

    import psycopg

    from tastegraph_pipeline.blobstore import LocalFSStore

    base_url = os.environ["TG_TEST_DATABASE_URL"]
    name = f"tg_test_{uuid.uuid4().hex[:8]}"
    with psycopg.connect(base_url, autocommit=True) as c:
        c.execute(f'CREATE DATABASE "{name}"')
    db = f"{base_url.rsplit('/', 1)[0]}/{name}"
    try:
        sd_i = ingest.run(abo_paths, limit=None, seed=0)
        sd_img = images.run(abo_paths, sd_i, workers=1)
        sd_e = fake_embed_stage(abo_paths, sd_img)
        sd_d = dedupe.run(abo_paths, sd_img, sd_e, sd_i)
        sd_p = project.run(abo_paths, sd_e, sd_d, sd_i, pca_dim=8, k=5, seed=0)
        kept = dedupe.load_kept(sd_d)
        fake = _fake_originals(abo_paths, sd_i, kept)
        sd_h = hires.run(abo_paths, sd_i, sd_d, workers=1)
        assert sd_h is not None
        m = load.run(
            abo_paths,
            ingest_sd=sd_i,
            images_sd=sd_img,
            embed_sd=sd_e,
            dedupe_sd=sd_d,
            project_sd=sd_p,
            database_url=db,
            store=LocalFSStore(tmp_path / "media", "http://localhost:8000/media"),
            hires_sd=sd_h,
        )
        assert m["items_with_hires_variants"] == len(fake)
        with psycopg.connect(db) as c:
            rows = dict(
                c.execute("SELECT item_id, variants FROM item_images").fetchall()  # type: ignore[arg-type]
            )
            storage = dict(c.execute("SELECT item_id, storage_key FROM item_images").fetchall())  # type: ignore[arg-type]
        for item_id, variants in rows.items():
            widths = {v["width"] for v in variants}
            assert 256 in widths  # the 256 px fallback always stays
            assert storage[item_id].endswith("/256.webp")
            if item_id in fake:
                assert widths & {512, 600, 1024}
            else:
                assert widths == {256}
    finally:
        with psycopg.connect(base_url, autocommit=True) as c:
            c.execute(f'DROP DATABASE "{name}" WITH (FORCE)')
