"""Regression tests for the Phase 1 review's pipeline findings (docs/review/phase1-findings.md)."""

from __future__ import annotations

import io
import pathlib
import shutil

import pytest

from tastegraph_pipeline import ingest
from tastegraph_pipeline.config import Paths
from tastegraph_pipeline.images import ImageRejectedError, Job, decode, process_one, source_path
from tastegraph_pipeline.tarindex import TarIndex
from tastegraph_pipeline.testing import jpeg_bytes, listing, product_image


def test_c8_read_many_fails_loudly_on_a_short_read(
    abo_paths: Paths, tmp_path: pathlib.Path
) -> None:
    idx = TarIndex.build(abo_paths.images_tar, abo_paths.derived_dir)
    meta = idx.image_metadata()
    name = f"images/small/{meta['img00001'].path}"
    # Same index, but the archive behind it is truncated just inside that member.
    cut = tmp_path / "cut.tar"
    shutil.copyfile(abo_paths.images_tar, cut)
    with cut.open("r+b") as fh:
        fh.truncate(idx.members[name].offset + 10)
    stale = TarIndex(tar_path=cut, members=idx.members, fingerprint=idx.fingerprint)
    with pytest.raises(ValueError, match="short read"):
        list(stale.read_many([name]))


def test_sec09_image_ids_cannot_escape_the_stage_dir(tmp_path: pathlib.Path) -> None:
    out = tmp_path / "stage"
    (out / "src").mkdir(parents=True)
    assert source_path(out, "img001") == (out / "src" / "img001.jpg").resolve()
    for bad in ("../../escape", "../x", "a/b"):
        with pytest.raises(ImageRejectedError):
            source_path(out, bad)
    data = jpeg_bytes(product_image(1))
    row = process_one(Job(item_id="B1", image_id="../../escape", data=data, out_dir=str(out)))
    assert row["rejected"] == "bad_image_id"
    assert not (tmp_path / "escape.jpg").exists()
    assert not list(tmp_path.rglob("escape.jpg"))


def test_sec09_ingest_drops_ids_the_api_cannot_address() -> None:
    good = listing("BGOOD0001", "CHAIR", "Lounge Chair", "img00001")
    bad_item = listing("B/../x", "CHAIR", "Lounge Chair", "img00002")
    bad_image = listing("BGOOD0002", "CHAIR", "Lounge Chair", "../../img")
    plus_image = listing("BGOOD0003", "SOFA", "Tufted Sofa", "71+abcDEF0L")  # real ABO shape
    bad_plus_item = listing("B+PLUS001", "CHAIR", "Lounge Chair", "img00004")
    rows, funnel = ingest.select_candidates([good, bad_item, bad_image, plus_image, bad_plus_item])
    assert [r["item_id"] for r in rows] == ["BGOOD0001", "BGOOD0003"]
    assert funnel["with_main_image"] == 5
    assert funnel["with_safe_ids"] == 2


def test_sec10_decode_accepts_only_jpeg_png_webp() -> None:
    img = product_image(2)
    for fmt in ("PNG", "WEBP"):
        buf = io.BytesIO()
        img.save(buf, format=fmt)
        assert decode(buf.getvalue()).size == img.size
    tiff = io.BytesIO()
    img.save(tiff, format="TIFF")
    with pytest.raises(ImageRejectedError) as exc:
        decode(tiff.getvalue())
    assert exc.value.reason == "undecodable"
