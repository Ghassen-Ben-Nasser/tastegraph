"""Regression tests for the Phase 2 second fixer pass (pipeline half of UX2-07 and UX2-17):

* Studio alternates: an item whose ABO main image is a room scene or a tinted shot serves the
  first white-background alternate that the zero-shot prompts call a product shot
  (``images.select_alternates``); flat graphics keep their tinted main; diagrams are skipped.
* Room scenes left without an alternate are removed from the served catalog (dedupe), and the
  originals step fetches the image the catalog actually serves (``hires.served_images``).
* Titles lose leading punctuation ("] Eono Smartphone Stand Holder").

The exclusion-rule cases (sleeping pillows, phone / monitor stands) live with the other UX2-07
cases in ``test_phase2_review_fixes.py``.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import pathlib
import tarfile
from collections.abc import Iterator
from typing import Any

import pytest
from PIL import Image

from tastegraph_pipeline import dedupe, hires, images, ingest
from tastegraph_pipeline.config import Paths
from tastegraph_pipeline.normalize import clean_title
from tastegraph_pipeline.testing import fake_embed_stage, jpeg_bytes, listing, product_image

PRODUCT = {"p_non_product": 0.02, "p_scene": 0.01, "top_kind": "product"}
DIAGRAM = {"p_non_product": 0.97, "p_scene": 0.01, "top_kind": "dimension_drawing"}
ROOM = {"p_non_product": 0.02, "p_scene": 0.8, "top_kind": "room_scene"}


def _fp(img: Image.Image) -> str:
    return hashlib.sha256(img.tobytes()).hexdigest()


class FakeScorer:
    """Zero-shot scores looked up by decoded pixels; records every image it was asked about."""

    def __init__(self, scores: dict[bytes, dict[str, Any]]):
        self.by_fp = {_fp(images.decode(data)): sc for data, sc in scores.items()}
        self.seen: list[str] = []

    def __call__(self, imgs: list[Image.Image]) -> list[dict[str, Any]]:
        out = []
        for im in imgs:
            fp = _fp(im)
            self.seen.append(fp)
            out.append(self.by_fp.get(fp, PRODUCT))
        return out

    def saw(self, data: bytes) -> bool:
        return _fp(images.decode(data)) in self.seen


def white(seed: int) -> bytes:
    return jpeg_bytes(product_image(seed))


def tinted(seed: int) -> bytes:
    return jpeg_bytes(product_image(seed, bg=120))


# ------------------------------------------------------------------ photo kind


@pytest.mark.parametrize(
    ("bg", "scene", "category", "kind"),
    [
        (0.99, 0.01, "chair", "studio_white"),
        (0.80, 0.01, "chair", "studio_tinted"),  # near-white studio shot stays tinted
        (0.99, 0.9, "chair", "lifestyle"),
        (0.2, images.SCENE_TAG_THRESHOLD, "rug", "lifestyle"),
        # room shot: a rug on a floor (no white border, some scene evidence)
        (0.01, 0.13, "rug", "lifestyle"),
        (0.30, images.ROOM_SHOT_MIN_SCENE, "cabinet", "lifestyle"),
        (0.30, 0.04, "cabinet", "studio_tinted"),
        (images.ROOM_SHOT_MAX_WHITE, 0.2, "sofa", "studio_tinted"),
        # flat graphics: art that fills the frame is the product
        (0.0, 0.13, "wall_art", "studio_tinted"),
        (0.0, 0.29, "frame", "studio_tinted"),
        (0.0, 0.31, "wall_art", "lifestyle"),
    ],
)
def test_photo_kind_room_shots(bg: float, scene: float, category: str, kind: str) -> None:
    assert images.photo_kind(bg, scene, category) == kind


def test_wants_alternate_and_studio_verdict() -> None:
    assert images.wants_alternate("lifestyle", "wall_art")
    assert images.wants_alternate("studio_tinted", "chair")
    assert not images.wants_alternate("studio_tinted", "wall_art")
    assert not images.wants_alternate("studio_white", "chair")
    assert images.is_studio_alternate(PRODUCT)
    assert not images.is_studio_alternate(DIAGRAM)
    assert not images.is_studio_alternate({**PRODUCT, "p_non_product": 0.5})
    assert not images.is_studio_alternate({**PRODUCT, "p_scene": 0.3})
    assert not images.is_studio_alternate({**PRODUCT, "top_kind": "option_grid"})


# ------------------------------------------------------------------ select_alternates


def _process(out: pathlib.Path, item_id: str, image_id: str, data: bytes) -> dict[str, Any]:
    return images.process_one(images.Job(item_id, image_id, data, str(out)))


def test_select_alternates_swaps_room_and_tinted_mains(tmp_path: pathlib.Path) -> None:
    (tmp_path / "src").mkdir()
    blob: dict[str, bytes] = {
        # chair: tinted main; alternates = diagram (white), tinted shot, product (white)
        "chair_main": tinted(1),
        "chair_a0": white(2),
        "chair_a1": tinted(3),
        "chair_a2": white(4),
        "chair_a3": white(14),  # also a product: the earlier ABO position wins
        # wall art: tinted main (art fills the frame) with a white product alternate
        "art_main": tinted(5),
        "art_a0": white(6),
        # rug: room-scene main, only a tinted alternate
        "rug_main": tinted(7),
        "rug_a0": tinted(8),
        # bed: room-scene main; one alternate is a room too, one is an option grid
        "bed_main": tinted(9),
        "bed_a0": white(10),
        "bed_a1": white(11),
        # white main: never scored even though it has alternates
        "white_main": white(12),
        "white_a0": white(13),
    }
    scorer = FakeScorer(
        {
            blob["chair_a0"]: DIAGRAM,
            blob["rug_main"]: ROOM,
            blob["bed_main"]: ROOM,
            blob["bed_a0"]: {**PRODUCT, "p_scene": 0.5},
            blob["bed_a1"]: {**PRODUCT, "p_non_product": 0.7},
        }
    )
    cats = {"chair": "chair", "art": "wall_art", "rug": "rug", "bed": "bed", "white": "sofa"}
    alts = {
        "chair": ["chair_a0", "chair_a1", "chair_a2", "chair_a3"],
        "art": ["art_a0"],
        "rug": ["rug_a0"],
        "bed": ["bed_a0", "bed_a1"],
        "white": ["white_a0"],
    }
    items = {
        f"B{k.upper()}": {
            "item_id": f"B{k.upper()}",
            "category": cats[k],
            "alternates": [{"image_id": a, "path": f"x/{a}.jpg"} for a in alts[k]],
        }
        for k in cats
    }
    rows = [_process(tmp_path, f"B{k.upper()}", f"{k}_main", blob[f"{k}_main"]) for k in cats]
    rows.append({"item_id": "BBROKEN", "image_id": "broken", "rejected": "undecodable"})
    read_names: list[list[str]] = []

    def read_many(names: list[str]) -> Iterator[tuple[str, bytes]]:
        read_names.append(names)
        for n in names:
            yield n, blob[pathlib.PurePosixPath(n).stem]

    out, stats = images.select_alternates(rows, items, read_many, tmp_path, scorer)
    by = {r["item_id"]: r for r in out}
    assert by["BBROKEN"]["rejected"] == "undecodable"
    # chair: the diagram (position 0) and the tinted shot (1) are skipped -> position 2
    assert by["BCHAIR"]["image_id"] == "chair_a2"
    assert by["BCHAIR"]["image_source"] == "alternate"
    assert by["BCHAIR"]["main_image_id"] == "chair_main"
    assert by["BCHAIR"]["alternate_position"] == 2
    assert by["BCHAIR"]["bg_white_fraction"] >= images.WHITE_BG_FRACTION
    assert (tmp_path / "src" / "chair_a2.jpg").read_bytes() == blob["chair_a2"]
    # wall art keeps its tinted main; its alternates are never read
    assert by["BART"]["image_id"] == "art_main"
    assert by["BART"]["image_source"] == "main"
    assert not any("art_a0" in n for names in read_names for n in names)
    # no studio alternate: the room-scene mains stay (dedupe removes them later)
    assert by["BRUG"]["image_id"] == "rug_main"
    assert by["BBED"]["image_id"] == "bed_main"
    # white mains are never scored
    assert by["BWHITE"]["image_source"] == "main"
    assert not scorer.saw(blob["white_main"])
    assert not scorer.saw(blob["chair_a1"])  # tinted alternates are not scored either
    assert stats == {
        "main_not_white_with_alternates": 4,
        "main_kind_counts": {"studio_tinted": 2, "lifestyle": 2},
        "wanting_alternate": 3,
        "alternates_read": 7,
        "alternates_white": 5,
        "alternate_candidates_scored": 5,
        "swapped_to_alternate": 1,
        "no_studio_alternate": 2,
        "alternate_position_counts": {"2": 1},
    }


def test_safe_alternate_ids() -> None:
    raw = ["a1", "../../x", "a1", "b+2", 7, "c/d", *[f"z{i}" for i in range(20)]]
    got = ingest._safe_image_ids(raw)
    assert got[:2] == ["a1", "b+2"]
    assert len(got) == ingest.MAX_ALTERNATES
    assert ingest._safe_image_ids(None) == []
    assert ingest._safe_image_ids("a1") == []


# ------------------------------------------------------------------ stage integration


def _add_to_abo(paths: Paths, recs: list[dict[str, Any]], blobs: dict[str, bytes]) -> None:
    """Add listings (``listings_1.json.gz``) and images (rewritten tar + ``images.csv.gz``)."""
    with gzip.open(paths.listings_dir / "listings_1.json.gz", "wt", encoding="utf-8") as fh:
        for r in recs:
            fh.write(json.dumps(r) + "\n")
    tar_path = paths.images_tar
    members: dict[str, bytes] = {}
    with tarfile.open(tar_path, "r:") as tf:
        for m in tf:
            f = tf.extractfile(m)
            if f is not None:
                members[m.name] = f.read()
    csv_name = "images/metadata/images.csv.gz"
    rows = list(csv.reader(io.StringIO(gzip.decompress(members.pop(csv_name)).decode())))
    for img_id, data in blobs.items():
        path = f"{img_id[-2:]}/{img_id}.jpg"
        members[f"images/small/{path}"] = data
        rows.append([img_id, "256", "256", path])
    buf = io.StringIO()
    csv.writer(buf).writerows(rows)
    members[csv_name] = gzip.compress(buf.getvalue().encode())
    with tarfile.open(tar_path, "w") as tf:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))


def test_pipeline_serves_the_studio_alternate_and_drops_room_scenes(abo_paths: Paths) -> None:
    blobs = {
        "imgalt0main": tinted(101),
        "imgalt0diag": white(102),
        "imgalt0prod": white(103),
        "imgroommain": tinted(104),
    }
    chair = listing("BALTCHAIR1", "CHAIR", "Rivet Alt Lounge Chair", "imgalt0main")
    chair["other_image_id"] = ["imgalt0diag", "../../etc/passwd", "imgmissing", "imgalt0prod"]
    room = listing("BROOMRUG01", "RUG", "Rivet Room Area Rug", "imgroommain")
    _add_to_abo(abo_paths, [chair, room], blobs)
    scorer = FakeScorer({blobs["imgalt0diag"]: DIAGRAM, blobs["imgroommain"]: ROOM})

    sd_i = ingest.run(abo_paths, limit=None, seed=0)
    by_item = {r["item_id"]: r for r in ingest.load_items(sd_i)}
    # unsafe and missing ids are dropped; ABO order is kept
    assert [a["image_id"] for a in by_item["BALTCHAIR1"]["alternates"]] == [
        "imgalt0diag",
        "imgalt0prod",
    ]
    assert "other_image_ids" not in by_item["BALTCHAIR1"]
    assert sd_i.manifest()["items_with_alternates"] == 1

    sd_img = images.run(abo_paths, sd_i, workers=1, scorer=scorer)
    rows = {r["item_id"]: r for r in images.load_images(sd_img)}
    assert rows["BALTCHAIR1"]["image_id"] == "imgalt0prod"
    assert rows["BROOMRUG01"]["image_source"] == "main"
    alt = sd_img.manifest()["alternates"]
    assert alt["swapped_to_alternate"] == 1
    assert alt["no_studio_alternate"] == 0  # the rug has no alternates at all
    assert sd_img.manifest()["params"]["alternates"]["max_non_product"] == 0.5

    sd_e = fake_embed_stage(abo_paths, sd_img, scene=("BROOMRUG01",))
    sd_d = dedupe.run(abo_paths, sd_img, sd_e, sd_i)
    kept = dedupe.load_kept(sd_d)
    assert "BROOMRUG01" not in kept
    photo = dedupe.load_photo(sd_d)
    assert photo["BALTCHAIR1"]["image_id"] == "imgalt0prod"
    assert photo["BALTCHAIR1"]["image_source"] == "alternate"
    assert photo["BALTCHAIR1"]["photo_kind"] == "studio_white"
    assert sd_d.manifest()["image_source_counts"]["alternate"] == 1

    served = hires.served_images(sd_i, sd_d)
    assert served["BALTCHAIR1"] == "imgalt0prod"
    assert set(served) == set(kept)
    sel = hires.write_selection(abo_paths, sd_i, sd_d).read_text().split()
    assert "imgalt0prod" in sel
    assert "imgalt0main" not in sel


# ------------------------------------------------------------------ UX2-17 titles


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("] Eono Smartphone Stand Holder, Black", "Eono Smartphone Stand Holder"),
        ("- Modern Accent Chair", "Modern Accent Chair"),
        ("... Teak Bench", "Teak Bench"),
        ("128 Disc Holder Storage Capacity)", "128 Disc Holder Storage Capacity"),
        ("Lounge Chair (Grey)", "Lounge Chair"),
        ("#1 Rated Floor Lamp", "#1 Rated Floor Lamp"),
    ],
)
def test_titles_drop_stray_punctuation(name: str, expected: str) -> None:
    assert clean_title(name, None) == expected
