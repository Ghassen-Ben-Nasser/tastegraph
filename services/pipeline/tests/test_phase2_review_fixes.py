"""Regression tests for the Phase 2 review findings owned by the pipeline:

* MLR-01: the eval bundle carries per-space clusters / medoids / UMAP (no hybrid geometry
  under the siglip2 / dinov2 ablation runs).
* UX2-06: ``seed`` builds hi-res variants by default (``auto``) when originals are available.
* UX2-07: non-furniture listings (bulbs, string / security / night lights, bedding, cushions,
  covers) are excluded at ingest and counted.
* UX2-24: wall-label categories follow the title's head noun within the super-category.
* SEC-P2-03 (a): ``images.csv.gz`` is pinned by SHA-256 (download and reuse).
* SEC-P2-05: every ``from_pretrained`` in the tree pins a revision (and safetensors).
"""

from __future__ import annotations

import ast
import gzip
import hashlib
import io
import json
import pathlib
from typing import Any

import numpy as np
import pytest
from typer.testing import CliRunner

from tastegraph_pipeline import bundle, cli, curation, dedupe, hires, images, ingest, project
from tastegraph_pipeline.config import Paths, repo_root
from tastegraph_pipeline.testing import fake_embed_stage, listing

# ------------------------------------------------------------------ MLR-01 per-space bundle


def _stages(paths: Paths) -> dict[str, Any]:
    sd_i = ingest.run(paths, limit=None, seed=0)
    sd_img = images.run(paths, sd_i, workers=1)
    sd_e = fake_embed_stage(paths, sd_img)
    sd_d = dedupe.run(paths, sd_img, sd_e, sd_i)
    sd_p = project.run(paths, sd_e, sd_d, sd_i, pca_dim=8, k=5, seed=0)
    return {"ingest_sd": sd_i, "embed_sd": sd_e, "dedupe_sd": sd_d, "project_sd": sd_p}


@pytest.fixture
def bundle_dir(
    abo_paths: Paths, monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> tuple[pathlib.Path, dict[str, Any]]:
    monkeypatch.setattr(bundle, "personas_path", lambda: tmp_path / "no-personas.toml")
    st = _stages(abo_paths)
    return bundle.run(abo_paths, **st), st


def test_bundle_has_each_spaces_own_clusters_medoids_and_map(
    bundle_dir: tuple[pathlib.Path, dict[str, Any]],
) -> None:
    out, st = bundle_dir
    with np.load(out / "bundle.npz", allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    for b in ("siglip2", "dinov2", "hybrid"):
        proj = project.load_projection(st["project_sd"], bundle.SPACE_MAP[b])
        assert np.array_equal(arrays[f"cluster_{b}"], proj["cluster_labels"])
        assert np.array_equal(arrays[f"medoid_indices_{b}"], proj["medoid_indices"])
        assert np.allclose(arrays[f"umap_xy_{b}"], proj["umap_xy"])
        assert arrays[f"cluster_{b}"].dtype == np.int64
        assert arrays[f"umap_xy_{b}"].dtype == np.float32
    assert "cluster_clip_heldout" not in arrays  # the held-out space is never projected
    # format-v1 readers keep the shared (hybrid) arrays
    assert np.array_equal(arrays["cluster"], arrays["cluster_hybrid"])
    assert np.array_equal(arrays["medoid_indices"], arrays["medoid_indices_hybrid"])
    m = json.loads((out / "manifest.json").read_text())
    assert m["per_space_arrays"] == ["dinov2", "hybrid", "siglip2"]
    assert set(m["per_space_clusters"]) == {"dinov2", "hybrid", "siglip2"}
    from tastegraph_eval.bundle import load_bundle

    assert load_bundle(out).size == len(arrays["ids"])  # still loads with the eval reader


def test_bundle_without_per_space_arrays_is_rewritten(
    abo_paths: Paths, bundle_dir: tuple[pathlib.Path, dict[str, Any]]
) -> None:
    out, st = bundle_dir
    npz = out / "bundle.npz"
    with np.load(npz, allow_pickle=False) as z:
        old = {k: z[k] for k in z.files if not k.startswith(bundle.PER_SPACE_PREFIXES)}
    np.savez(npz, **old)  # what a crash between write_bundle and the npz update leaves
    assert bundle.run(abo_paths, **st) == out
    with np.load(npz, allow_pickle=False) as z:
        assert "medoid_indices_dinov2" in z.files


def test_bundle_cache_hit_does_not_rewrite(
    abo_paths: Paths, bundle_dir: tuple[pathlib.Path, dict[str, Any]]
) -> None:
    out, st = bundle_dir
    mtime = (out / "bundle.npz").stat().st_mtime_ns
    assert bundle.run(abo_paths, **st) == out
    assert (out / "bundle.npz").stat().st_mtime_ns == mtime


def test_per_space_arrays_go_through_eval_validation_when_supported(
    abo_paths: Paths, monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """An eval package that knows the per-space extras gets them as validated extras."""
    from tastegraph_eval import bundle as eval_bundle

    seen: list[str] = []
    orig = eval_bundle.EvalBundle._check_extra

    def accept(name: str, arr: Any, n: int) -> Any:
        if name.startswith(bundle.PER_SPACE_PREFIXES):
            seen.append(name)
            return np.ascontiguousarray(arr)
        return orig(name, arr, n)

    monkeypatch.setattr(eval_bundle.EvalBundle, "_check_extra", staticmethod(accept))
    monkeypatch.setattr(bundle, "add_arrays_to_npz", lambda *_: pytest.fail("late path used"))
    monkeypatch.setattr(bundle, "personas_path", lambda: tmp_path / "no-personas.toml")
    out = bundle.run(abo_paths, **_stages(abo_paths))
    assert sorted(seen) == sorted(
        f"{p}{b}" for p in bundle.PER_SPACE_PREFIXES for b in ("siglip2", "dinov2", "hybrid")
    )
    with np.load(out / "bundle.npz", allow_pickle=False) as z:
        assert "umap_xy_siglip2" in z.files


# ------------------------------------------------------------------ UX2-07 exclusions


@pytest.mark.parametrize(
    ("ptype", "title", "rule"),
    [
        ("HOME_LIGHTING_AND_LAMPS", "BR40 LED Light Bulb", "light_bulb"),
        ("HOME_LIGHTING_AND_LAMPS", "A19 LED Light Bulbs 100W Equivalent", "light_bulb"),
        ("STRING_LIGHT", "LED Decorative Motif", "string_lights"),
        ("HOME_LIGHTING_AND_LAMPS", "Weatherproof Outdoor Patio String Lights", "string_lights"),
        ("LIGHT_FIXTURE", "28W LED Outdoor Motion Sensor Security Light", "security_light"),
        ("LIGHT_FIXTURE", "Motion-Activated Flood Light", "security_light"),
        ("LAMP", "LED Plug-in Night Light", "night_light"),
        ("HOME", "Includes Timer and 7-Color Night Light", "night_light"),
        ("HOME_BED_AND_BATH", "Bed-In-A-Bag", "bedding"),
        ("HOME", "Bed in a Bag", "bedding"),
        ("CHAIR", "St. Thomas Cast Aluminum Chaise Lounge Cushion", "cushion_cover"),
        ("PILLOW", "Modern Striped Throw Pillow Cover", "cushion_cover"),
        ("TABLE", "Coffee Table Furniture Cover", "cushion_cover"),
        # integration gate (full catalog): wattage-only bulbs and patio party lights
        ("LAMP", "40 Watt Equivalent", "light_bulb"),
        ("LAMP", "4.7W to 50W LED GU10", "light_bulb"),
        ("LAMP", "L200 Electric Patio Party Lights", "string_lights"),
        ("LAMP", "L2065 Electric Flamingo Patio Lights", "string_lights"),
        ("BED", "Hotel Egyptian Cotton Sateen King Bed Skirt", "bedding"),
        ("HOME_BED_AND_BATH", "Ruffled Bed Skirt", "bedding"),
        # second fixer pass (clean-clone grid / bed wall label): sleeping pillows and
        # phone / monitor stands
        ("HOME_BED_AND_BATH", "Down Alternative Bed Pillows", "bed_pillow"),
        ("HOME_BED_AND_BATH", "Ultra Soft Bed Pillow Set", "bed_pillow"),
        ("HOME_BED_AND_BATH", "Premium Bed Pillow", "bed_pillow"),
        ("HOME", "Pinzon Micro Bead Medium Density Therapy Pillow", "bed_pillow"),
        ("HOME_BED_AND_BATH", "Memory-Foam-Cooling-Pillow", "bed_pillow"),
        ("HOME", "Chamonix Density White Goose Down King Pillow", "bed_pillow"),
        ("HOME_BED_AND_BATH", "Contour Memory-Foam Pillow with Aloe Vera", "bed_pillow"),
        ("HOME_BED_AND_BATH", "Pillow Insert", "bed_pillow"),
        ("HOME_BED_AND_BATH", "Pillow Rest Premium Airbed", "bed_pillow"),
        ("HOME", "Eono Smartphone Stand Holder", "device_holder"),
        ("HOME", "] Eono Smartphone Stand Holder", "device_holder"),
        ("SHELF", "Adjustable Monitor Stand", "device_holder"),
        ("HOME", "FITUEYES Desktop Stand", "device_holder"),
        ("AV_FURNITURE", "Satellite Speaker Stand", "device_holder"),
        ("HOME", "Toilet Bowl Brush and Holder", "device_holder"),
        ("HOME", "Adjustable Tablet Holder", "device_holder"),
    ],
)
def test_exclusion_rules(ptype: str, title: str, rule: str) -> None:
    assert curation.exclusion_reason(ptype, title) == rule


@pytest.mark.parametrize(
    ("ptype", "title"),
    [
        ("LAMP", "Floor Lamp with LED Bulb"),
        ("LAMP", "Mid-Century Exposed Bulb Task Table Lamp"),
        ("LIGHT_FIXTURE", "Theory Edison Bulb Chandelier"),
        ("WALL_ART", "Black of 1890 Bulb in Black Frame"),
        ("SOFA", "Mid-Century Sofa with Cushions"),
        ("BENCH", "Cushioned Storage Bench"),
        ("LIGHT_FIXTURE", "Mid-Century Modern Oval Plug-In Light Wall Sconce"),
        ("BED", "Upholstered Platform Bed"),
        ("PILLOW", "Velvet Decorative Throw Pillow"),
        ("SOFA", "Midtown Removable Cushion Modern Sofa"),
        ("CHAIR", "Sascha Removable Cushion Wingback Accent Chair"),
        ("LAMP", "Traditional Table Lamp with LED Light Bulb"),
        ("LAMP", "Outdoor Patio Light Floor Lamp"),
        # second fixer pass: decor pillows, pillow-top furniture and real stands stay
        ("PILLOW", "Casual Striped Throw Pillow"),
        ("PILLOW", "Rivet Bohemian Stripe Pillow"),
        ("PILLOW", "Velvet Fleece Decorative Throw Pillows"),
        ("PILLOW", "Modern Macrame Fringe Lumbar Throw Pillow"),
        ("PILLOW", "Throw-Pillows Multi Cool Tufted"),
        ("PILLOW", "Standard Decorative Throw Pillow Set"),
        ("CHAIR", "Elmore Pillow-Top Armless Chair"),
        ("BED", "King Platform Bed Pillow-Top"),
        ("OTTOMAN", "Genova Fabric-Upholstery Pillow-Top Storage Ottoman Bench"),
        ("AV_FURNITURE", "Mid-Century TV Stand"),
        ("PLANTER", "Mid-Century Ceramic Planter with Iron Stand"),
        ("TABLE", "Laptop Stand Desk"),
        ("TABLE", "Wood Night Stand"),
    ],
)
def test_exclusion_keeps_real_pieces(ptype: str, title: str) -> None:
    assert curation.exclusion_reason(ptype, title) is None


def _extra_listings(paths: Paths, recs: list[dict[str, Any]]) -> None:
    meta = paths.listings_dir / "listings_1.json.gz"
    with gzip.open(meta, "wt", encoding="utf-8") as fh:
        for r in recs:
            fh.write(json.dumps(r) + "\n")


def test_ingest_excludes_and_counts_non_furniture(abo_paths: Paths) -> None:
    _extra_listings(
        abo_paths,
        [
            listing("BXBULB001", "HOME_LIGHTING_AND_LAMPS", "BR40 LED Light Bulb, 65W", "imgx1"),
            listing("BXSTR0001", "STRING_LIGHT", "Patio String Lights, 48 ft", "imgx2"),
            listing("BXSEC0001", "LIGHT_FIXTURE", "Motion Sensor Security Light", "imgx3"),
            listing("BXBAG0001", "HOME_BED_AND_BATH", "Bed-in-A-Bag 7 Piece Set", "imgx4"),
            listing("BXCUS0001", "CHAIR", "Chaise Lounge Cushion, Outdoor", "imgx5"),
        ],
    )
    sd = ingest.run(abo_paths, limit=None, seed=0)
    m = sd.manifest()
    assert m["curation"]["excluded_by_rule"] == {
        "light_bulb": 1,
        "string_lights": 1,
        "security_light": 1,
        "bedding": 1,
        "cushion_cover": 1,
    }
    assert m["curation"]["excluded"] == 5
    f = m["funnel"]
    assert f["after_curation_exclusions"] == f["unique_main_image_id"] - 5
    assert not {r["item_id"] for r in ingest.load_items(sd)} & {
        "BXBULB001",
        "BXSTR0001",
        "BXSEC0001",
        "BXBAG0001",
        "BXCUS0001",
    }


# ------------------------------------------------------------------ UX2-24 category override


@pytest.mark.parametrize(
    ("category", "sup", "title", "want"),
    [
        ("ottoman", "seating", "Teak Bar Stool", "stool"),
        ("ottoman", "seating", "Teak High Bar Stool with Back", "stool"),
        ("ottoman", "seating", "Tufted Barrel Accent Chair with Ottoman", "chair"),
        ("chair", "seating", "Andover Leather L-Shaped Sectional", "sofa"),
        ("stool", "seating", "Kinsley Dining Chair", "chair"),
        ("cabinet", "storage", "2-Door TV Stand", "media_console"),
        ("light_fixture", "lighting", "Vintage Adjustable 3-Joint Floor Lamp", "lamp"),
        # unchanged: the head still names the current category, sticky types, no noun
        ("ottoman", "seating", "Tolt Upholstered Storage Ottoman Bench", "ottoman"),
        ("sofa", "seating", "Emerly Modern Sofa Chaise", "sofa"),
        ("mirror", "decor", "Iron Latticework Decorative Hanging Mirror Wall Art", "mirror"),
        ("wall_art", "decor", "Pink Villa in a Black Wood Frame", "wall_art"),
        ("wall_art", "decor", "White Frame", "wall_art"),
        ("chair", "seating", "Lounge Chair", "chair"),
        ("table", "tables", "Retro Hairpin", "table"),
        # never across super-categories (caps stay as ADR-0001 set them)
        ("table", "tables", "Side Table Lamp", "table"),
    ],
)
def test_category_override(category: str, sup: str, title: str, want: str) -> None:
    assert curation.override_category(category, sup, title) == want


def test_ingest_records_category_overrides() -> None:
    stats: dict[str, Any] = {}
    rows, _ = ingest.select_candidates(
        [
            listing("BOTT00001", "OTTOMAN", "Teak Bar Stool, Natural", "imgo1"),
            listing("BCHA00009", "CHAIR", "Lounge Chair", "imgo2"),
        ],
        stats,
    )
    by = {r["item_id"]: r for r in rows}
    assert (by["BOTT00001"]["category"], by["BOTT00001"]["category_source"]) == (
        "stool",
        "ottoman",
    )
    assert "category_source" not in by["BCHA00009"]
    assert stats["category_overrides"] == 1
    assert stats["category_overrides_by_pair"] == {"ottoman->stool": 1}


# ------------------------------------------------------------------ UX2-06 originals auto


@pytest.mark.parametrize(
    ("mode", "limit", "cached", "reachable", "want"),
    [
        (False, 0, True, True, "skip"),
        (True, 300, False, False, "fetch"),
        (None, 0, False, True, "fetch"),
        (None, 0, True, False, "disk"),
        (None, 0, False, False, "skip"),
        (None, 300, True, True, "disk"),  # slices never download originals in auto mode
        (None, 300, False, True, "skip"),
    ],
)
def test_originals_plan(
    mode: bool | None, limit: int, cached: bool, reachable: bool, want: str
) -> None:
    assert cli.originals_plan(mode, limit=limit, cached=cached, reachable=reachable) == want


def test_seed_defaults_to_auto_originals(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}
    run = cli.Run(Paths.from_env(), {})
    monkeypatch.setattr(cli, "run_stages", lambda *a, **k: run)
    monkeypatch.setattr(cli, "_bundle", lambda r: "")
    monkeypatch.setattr(cli, "_load", lambda r, **k: seen.setdefault("load", k))

    def fake_originals(r: cli.Run, mode: bool | None = True, *, limit: int = 0) -> None:
        seen.setdefault("modes", []).append((mode, limit))

    monkeypatch.setattr(cli, "_originals", fake_originals)
    runner = CliRunner()
    assert runner.invoke(cli.app, ["seed"]).exit_code == 0
    assert runner.invoke(cli.app, ["seed", "--no-originals", "--limit", "5"]).exit_code == 0
    assert runner.invoke(cli.app, ["seed", "--originals"]).exit_code == 0
    assert seen["modes"] == [(None, 0), (False, 5), (True, 0)]


def _run_with_stages(abo_paths: Paths) -> cli.Run:
    sd_i = ingest.run(abo_paths, limit=None, seed=0)
    sd_img = images.run(abo_paths, sd_i, workers=1)
    sd_e = fake_embed_stage(abo_paths, sd_img)
    sd_d = dedupe.run(abo_paths, sd_img, sd_e, sd_i)
    return cli.Run(abo_paths, {"ingest": sd_i, "dedupe": sd_d})


def test_auto_originals_falls_back_when_the_fetch_fails(
    abo_paths: Paths, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = _run_with_stages(abo_paths)
    monkeypatch.setattr(hires, "reachable", lambda *a, **k: True)
    used: list[str] = []

    def boom(*_: Any, **__: Any) -> dict[str, Any]:
        raise RuntimeError("network down")

    monkeypatch.setattr(hires, "fetch_originals", boom)
    monkeypatch.setattr(hires, "run", lambda *a, **k: used.append("disk") or None)
    assert cli._originals(run, None, limit=0) is None
    assert used == ["disk"]  # still builds variants from whatever is on disk
    with pytest.raises(RuntimeError, match="network down"):
        cli._originals(run, True, limit=0)  # an explicit --originals stays fatal


def test_auto_originals_uses_cached_originals_offline(
    abo_paths: Paths, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = _run_with_stages(abo_paths)
    root = hires.originals_dir(abo_paths)
    root.mkdir(parents=True)
    (root / "manifest.jsonl").write_text("{}\n", encoding="utf-8")
    monkeypatch.setattr(hires, "reachable", lambda *a, **k: False)
    monkeypatch.setattr(hires, "fetch_originals", lambda *a, **k: pytest.fail("fetched"))
    used: list[str] = []
    monkeypatch.setattr(hires, "run", lambda *a, **k: used.append("disk") or None)
    cli._originals(run, None, limit=0)
    assert used == ["disk"]


# ------------------------------------------------------------------ SEC-P2-03 (a)


class _Resp(io.BytesIO):
    status = 200

    def __enter__(self) -> _Resp:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def _pin(monkeypatch: pytest.MonkeyPatch, good: bytes) -> None:
    monkeypatch.setattr(hires, "IMAGES_CSV_SIZE", len(good))
    monkeypatch.setattr(hires, "IMAGES_CSV_SHA256", hashlib.sha256(good).hexdigest())


def test_images_csv_download_rejects_same_size_other_content(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import urllib.request

    good = gzip.compress(b"image_id,height,width,path\n")
    evil = bytes(len(good))
    _pin(monkeypatch, good)
    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: _Resp(evil))
    dest = tmp_path / "metadata" / "images.csv.gz"
    with pytest.raises(RuntimeError, match="SHA-256"):
        hires.ensure_images_csv(dest)
    assert not dest.exists()
    assert not dest.with_name(dest.name + ".part").exists()
    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: _Resp(good))
    hires.ensure_images_csv(dest)
    assert dest.read_bytes() == good


def test_images_csv_is_verified_on_reuse(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    good = gzip.compress(b"image_id,height,width,path\n")
    _pin(monkeypatch, good)
    dest = tmp_path / "images.csv.gz"
    dest.write_bytes(bytes(len(good)))  # planted file of the right size
    with pytest.raises(RuntimeError, match="SHA-256"):
        hires.ensure_images_csv(dest)
    dest.write_bytes(good + b"x")
    with pytest.raises(RuntimeError, match="bytes"):
        hires.ensure_images_csv(dest)


def test_images_csv_pin_matches_the_recorded_download() -> None:
    """The pinned digest is the one ADR-0008 records (checked against the local copy if any)."""
    adr = (repo_root() / "docs" / "adr" / "ADR-0008-image-storage.md").read_text()
    assert hires.IMAGES_CSV_SHA256 in adr
    local = repo_root() / "data" / "raw" / "abo_originals" / "metadata" / "images.csv.gz"
    if local.is_file():
        hires.verify_images_csv(local)


# ------------------------------------------------------------------ SEC-P2-05


def _from_pretrained_calls() -> list[tuple[pathlib.Path, ast.Call]]:
    root = repo_root()
    out: list[tuple[pathlib.Path, ast.Call]] = []
    for base in ("services", "packages", "scripts"):
        for path in (root / base).rglob("*.py"):
            if any(p in path.parts for p in ("tests", "node_modules", ".venv")):
                continue
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "from_pretrained"
                ):
                    out.append((path, node))
    return out


def test_every_from_pretrained_pins_a_revision_and_safetensors() -> None:
    calls = _from_pretrained_calls()
    assert calls, "expected the pipeline embedder's from_pretrained calls"
    for path, call in calls:
        kw = {k.arg: k.value for k in call.keywords}
        where = f"{path.relative_to(repo_root())}:{call.lineno}"
        assert "revision" in kw, f"{where}: from_pretrained without revision="
        owner = ast.unparse(call.func.value) if isinstance(call.func, ast.Attribute) else ""
        if "Tokenizer" not in owner and "Processor" not in owner:  # weights, not configs
            v = kw.get("use_safetensors")
            assert isinstance(v, ast.Constant), f"{where}: weights without use_safetensors=True"
            assert v.value is True, f"{where}: weights without use_safetensors=True"
