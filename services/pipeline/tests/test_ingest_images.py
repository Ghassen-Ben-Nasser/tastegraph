from __future__ import annotations

import base64
import io
import json

import numpy as np
import pytest
from PIL import Image

from tastegraph_pipeline import images, ingest
from tastegraph_pipeline.config import Paths
from tastegraph_pipeline.images import (
    ImageRejectedError,
    Job,
    border_stats,
    decode,
    hamming,
    phash64,
    process_one,
    thumb_key,
    to_signed64,
)
from tastegraph_pipeline.tarindex import TarIndex
from tastegraph_pipeline.testing import jpeg_bytes, product_image


def test_tar_index_reads_members(abo_paths: Paths) -> None:
    idx = TarIndex.build(abo_paths.images_tar, abo_paths.derived_dir)
    meta = idx.image_metadata()
    assert "img00001" in meta
    m = meta["img00001"]
    data = idx.read(f"images/small/{m.path}")
    assert Image.open(io.BytesIO(data)).size == (m.width, m.height)
    again = TarIndex.build(abo_paths.images_tar, abo_paths.derived_dir)  # cached index
    assert again.members == idx.members
    names = [f"images/small/{meta[i].path}" for i in ("img00003", "img00001")]
    assert dict(idx.read_many(names)).keys() == set(names)


def test_ingest_applies_adr_rules(abo_paths: Paths) -> None:
    sd = ingest.run(abo_paths, limit=None, seed=0)
    m = sd.manifest()
    f = m["funnel"]
    # 48 good + non-English chair + dup id + shared image + 3 family + broken/small/dupe = 57;
    # the rejected type and the swatch never become candidates.
    assert f["candidate_listings"] == 57
    assert f["with_english_name"] == f["candidate_listings"] - 1
    assert f["unique_item_id"] == f["with_main_image"] - 1
    assert f["unique_main_image_id"] == f["unique_item_id"] - 1
    assert f["after_max_2_variants_per_family"] == f["unique_main_image_id"] - 1
    items = ingest.load_items(sd)
    ids = {r["item_id"] for r in items}
    assert {"BNOEN0001", "BREJ00001", "BSWA00001", "BSHARED01"}.isdisjoint(ids)
    fam = [r for r in items if r["item_id"].startswith("BFAM")]
    assert len(fam) == 2
    r = next(r for r in items if r["item_id"] == "BCHA0000")
    assert r["title"] == "Modelb Lounge Chair"
    assert (r["category"], r["super_category"], r["color"], r["material"], r["style"]) == (
        "chair",
        "seating",
        "blue",
        "wood",
        "mid_century",
    )
    grey = next(r for r in items if r["item_id"] == "BFAMGREY0")
    assert grey["color"] == "grey"
    # cache hit returns the same directory without recomputing
    assert ingest.run(abo_paths, limit=None, seed=0).path == sd.path


def test_ingest_limit_is_balanced_and_deterministic(abo_paths: Paths) -> None:
    a = ingest.load_items(ingest.run(abo_paths, limit=14, seed=3))
    b = ingest.load_items(ingest.run(abo_paths, limit=14, seed=3))
    assert [r["item_id"] for r in a] == [r["item_id"] for r in b]
    assert len(a) == 14
    supers = {r["super_category"] for r in a}
    assert len(supers) == 7  # every super-category represented


def test_thumb_key() -> None:
    sha = "3fa9c0e1d2b4a6f8" + "0" * 48
    assert thumb_key(sha, 256, "webp") == "img/3fa9c0e1d2b4a6f8/256.webp"
    assert thumb_key(sha, 160, "avif") == "img/3fa9c0e1d2b4a6f8/160.avif"
    with pytest.raises(ValueError, match="format"):
        thumb_key(sha, 256, "gif")
    with pytest.raises(ValueError, match="width"):
        thumb_key(sha, 0, "webp")


def test_phash_properties() -> None:
    a = product_image(1)
    assert hamming(phash64(a), phash64(a)) == 0
    recompressed = Image.open(io.BytesIO(jpeg_bytes(a, quality=60)))
    assert hamming(phash64(a), phash64(recompressed)) <= 4
    resized = a.resize((200, 200))
    assert hamming(phash64(a), phash64(resized)) <= 4
    assert hamming(phash64(a), phash64(product_image(2))) > 10
    assert to_signed64((1 << 64) - 1) == -1
    assert to_signed64(5) == 5


def test_border_stats_white_vs_dark() -> None:
    assert border_stats(product_image(1))["bg_white_fraction"] == 1.0
    dark = border_stats(product_image(1, bg=40))
    assert dark["bg_white_fraction"] == 0.0
    assert dark["bg_median_rgb"] == [40, 40, 40]


def test_decode_rejects() -> None:
    with pytest.raises(ImageRejectedError) as e:
        decode(b"tiny")
    assert e.value.reason == "too_small_bytes"
    with pytest.raises(ImageRejectedError) as e:
        decode(b"\xff\xd8\xff" + b"\x00" * 4000)
    assert e.value.reason == "undecodable"
    rgba = Image.new("RGBA", (300, 200), (0, 0, 0, 0))
    buf = io.BytesIO()
    rgba.save(buf, format="PNG")
    out = decode(buf.getvalue() + b"\x00" * 1024)
    assert out.mode == "RGB"
    assert out.getpixel((0, 0)) == (255, 255, 255)  # alpha composited on white


def test_process_one_variants(tmp_path) -> None:  # type: ignore[no-untyped-def]
    (tmp_path / "src").mkdir()
    img = product_image(3, size=(256, 180))
    row = process_one(Job("I1", "img1", jpeg_bytes(img), str(tmp_path)))
    assert "rejected" not in row
    assert {v["format"] for v in row["variants"]} == {"avif", "webp"}
    for v in row["variants"]:
        assert (v["width"], v["height"]) == (256, 256)  # padded square, never upscaled
        assert v["key"] == thumb_key(row["sha256"], 256, v["format"])
        out = Image.open(tmp_path / "media" / v["key"])
        assert out.size == (256, 256)
        assert v["bytes"] == (tmp_path / "media" / v["key"]).stat().st_size
    assert row["blur_data_url"].startswith("data:image/webp;base64,")
    blur = Image.open(io.BytesIO(base64.b64decode(row["blur_data_url"].split(",", 1)[1])))
    assert blur.width == 12  # UX-13: 12 px lossless
    assert row["pad_rgb"] == [255, 255, 255]
    assert (tmp_path / "src" / "img1.jpg").is_file()
    small = process_one(
        Job(
            "I2",
            "img2",
            jpeg_bytes(product_image(3, size=(100, 80)), 100) + b"\x00" * 2048,
            str(tmp_path),
        )
    )
    assert small["rejected"] == "too_small"


def test_images_stage(abo_paths: Paths) -> None:
    sd_i = ingest.run(abo_paths, limit=None, seed=0)
    sd = images.run(abo_paths, sd_i, workers=1)
    m = sd.manifest()
    assert m["rejected_by_reason"] == {"undecodable": 1, "too_small": 1}
    assert m["n_kept"] == m["n_input"] - 2
    rows = images.load_images(sd)
    assert all((sd.path / "media" / v["key"]).is_file() for r in rows for v in r["variants"])
    rej = [json.loads(x) for x in (sd.path / "rejected.jsonl").read_text().splitlines()]
    assert {r["item_id"] for r in rej} == {"BBROKEN01", "BSMALL001"}
    assert np.isclose(m["bg_white_fraction"]["max"], 1.0)
