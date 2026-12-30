"""Phase 3 gate regressions in the pipeline (docs/review/phase3-findings.md)."""

from __future__ import annotations

import gzip
import pathlib

import pytest

from tastegraph_pipeline import dedupe, hires, images, ingest
from tastegraph_pipeline.config import Paths
from tastegraph_pipeline.testing import fake_embed_stage, jpeg_bytes, product_image


def _fake_originals(paths: Paths, sd_i: object, kept: list[str]) -> None:
    """Two fake ABO originals for the first two kept items (as in test_phase2)."""
    items = {r["item_id"]: r for r in ingest.load_items(sd_i)}  # type: ignore[arg-type]
    root = hires.originals_dir(paths)
    (root / "metadata").mkdir(parents=True)
    rows = ["image_id,height,width,path"]
    for n, item_id in enumerate(kept[:2]):
        rel = f"{n:02x}/{n:08x}.jpg"
        dest = root / "original" / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(jpeg_bytes(product_image(n + 100, size=(700, 700))))
        rows.append(f"{items[item_id]['main_image_id']},700,700,{rel}")
    (root / "metadata" / "images.csv.gz").write_bytes(gzip.compress("\n".join(rows).encode()))
    (root / "manifest.jsonl").write_text("{}\n", encoding="utf-8")


def test_hires_cache_survives_a_rewritten_originals_manifest(abo_paths: Paths) -> None:
    """QA3: the originals stage rewrites manifest.jsonl on every run; the hires stage used to key
    on that file and re-encoded everything on each `make seed`."""
    sd_i = ingest.run(abo_paths, limit=None, seed=0)
    sd_img = images.run(abo_paths, sd_i, workers=1)
    sd_e = fake_embed_stage(abo_paths, sd_img)
    sd_d = dedupe.run(abo_paths, sd_img, sd_e, sd_i)
    kept = dedupe.load_kept(sd_d)
    _fake_originals(abo_paths, sd_i, kept)
    first = hires.run(abo_paths, sd_i, sd_d, workers=1)
    assert first is not None
    manifest = hires.originals_dir(abo_paths) / "manifest.jsonl"
    manifest.write_text('{"status": "skipped"}\n{"status": "skipped"}\n', encoding="utf-8")
    again = hires.run(abo_paths, sd_i, sd_d, workers=1)
    assert again is not None
    assert again.path == first.path
    # A changed original is a new key.
    some = next((hires.originals_dir(abo_paths) / "original").rglob("*.jpg"))
    some.write_bytes(some.read_bytes() + b"\0")
    changed = hires.run(abo_paths, sd_i, sd_d, workers=1)
    assert changed is not None
    assert changed.path != first.path


def test_originals_fingerprint_is_location_independent(tmp_path: pathlib.Path) -> None:
    for root in (tmp_path / "a", tmp_path / "b" / "deeper"):
        (root / "x").mkdir(parents=True)
        (root / "x" / "1.jpg").write_bytes(b"abc")
    jobs = lambda root: [hires.HiresJob("i1", "m1", str(root / "x" / "1.jpg"), "")]  # noqa: E731
    a, b = tmp_path / "a", tmp_path / "b" / "deeper"
    assert hires.originals_fingerprint(jobs(a), a) == hires.originals_fingerprint(jobs(b), b)


def test_hires_workers_are_capped(monkeypatch: pytest.MonkeyPatch) -> None:
    """QA3: cpu_count - 1 = 11 encoders took the shared machine to a load of 58."""
    monkeypatch.delenv("TASTEGRAPH_PIPELINE_WORKERS", raising=False)
    monkeypatch.setattr(hires.os, "cpu_count", lambda: 12)
    assert hires.default_workers() == hires.MAX_DEFAULT_WORKERS == 6
    monkeypatch.setattr(hires.os, "cpu_count", lambda: 3)
    assert hires.default_workers() == 2
    monkeypatch.setenv("TASTEGRAPH_PIPELINE_WORKERS", "3")
    assert hires.default_workers() == 3
    monkeypatch.setenv("TASTEGRAPH_PIPELINE_WORKERS", "0")
    assert hires.default_workers() == 1
    monkeypatch.setenv("TASTEGRAPH_PIPELINE_WORKERS", "x")
    monkeypatch.setattr(hires.os, "cpu_count", lambda: 12)
    assert hires.default_workers() == 6
