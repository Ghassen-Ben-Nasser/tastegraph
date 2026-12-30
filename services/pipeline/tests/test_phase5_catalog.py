"""Phase 5 catalog revision: furniture / design-decor allowlist (QA3-X01), brand-mark filter
(QA3-X01), variant collapse and family cap (QA3-X02 / UX4-01) and the onboarding-medoid
eligibility (UX4-01). Synthetic data only."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pytest

from tastegraph_pipeline import curation, dedupe, images, ingest, project, zeroshot
from tastegraph_pipeline.config import Paths
from tastegraph_pipeline.dedupe import (
    BADGE_MARGIN_MIN,
    COSINE_MODEL_LINE,
    COSINE_VARIANT,
    FAMILY_CAP,
    LOGO_MARGIN_MIN,
    MEDOID_MAX_NN_COSINE,
    brand_mark,
    duplicate_matrix,
    family_cap,
    medoid_exclusions,
    resolve_duplicates,
)
from tastegraph_pipeline.normalize import (
    design_family,
    model_line,
    model_line_vocabulary,
    title_stem,
)
from tastegraph_pipeline.testing import fake_embed_stage, listing

# --------------------------------------------------------------------------------------
# QA3-X01: allowlist
# --------------------------------------------------------------------------------------

OFF_BRIEF = [
    # (category, title, rule) — the items QA3-X01 / the QA notes named, plus sheet finds
    ("frame", "Classic Wood Picture Frame", "frame_accessory"),
    ("desk", "Bamboo Imitation Photo Frame", "frame_accessory"),
    ("wall_art", "Essentials Photo Frame 4 Set Picture Frames", "frame_accessory"),
    ("basket", "Corner Shower Basket with Suction Mount", "bath_shower"),
    ("rug", "Luxury Reversible 30-By-50-Inch Cotton Bath Rug", "bath_shower"),
    ("wall_art", "Stretched Canvas Chunky Blank 100% Cotton", "blank_board"),
    ("storage", "Wooden Jewelry/Watch Box with Glass Top", "jewelry_storage"),
    ("decor_object", "Stackable Jewelry Trays", "jewelry_makeup"),
    ("shelving", "Plastic Multipurpose Modular Drawer", "storage_container"),
    ("basket", "Fabric Storage Bin", "storage_container"),
    ("decor_object", "Laundry Box", "laundry_closet"),
    ("cabinet", "3-Door Foldable Wardrobe", "laundry_closet"),
    ("rack", "Revolving Spice Rack set", "kitchen_utility"),
    ("chair", "Portable Camping Chair", "camping_portable"),
    ("chair", "Deluxe Anti-Gravity Adjustable Recliner", "camping_portable"),
    ("desk", "Essentials Height Adjustable Ergonomic Sit-stand Desktop", "device_mount"),
    ("light_fixture", "20W Pack with Dusk to Dawn Sensor", "utility_light"),
    ("lamp", "LED ECO UFO Highbay", "utility_light"),
    ("decor_object", "Gravity Pet Feeder", "pet_goods"),
    ("clock", "Essentials Digital Alarm Clock", "alarm_clock"),
    ("pillow", "Velvet Texture Decorative Throw Pillow", "textile_pillow"),
    ("plant", "Essentials Schneller Aufbau mit Klappsystem Material PVC", "artificial_plant"),
    ("cabinet", "Wardrobe Storage Bag with Zipper", "bag_cart_bed_base"),
    ("basket", "Folding Shopping Basket with Aluminium Handle", "bag_cart_bed_base"),
    ("desk", "Multipurpose Rolling Cart", "bag_cart_bed_base"),
    ("bed", "Smart Box Spring", "bag_cart_bed_base"),
    ("lamp", "Outdoor Solar Light Set", "utility_light"),
    ("lamp", "LED Grill Light with Stand", "utility_light"),
]


@pytest.mark.parametrize(("category", "title", "rule"), OFF_BRIEF)
def test_off_brief_items_are_excluded(category: str, title: str, rule: str) -> None:
    assert curation.off_brief_reason(category, title) == rule


ON_BRIEF = [
    ("chair", "Plastic Stackable Kids Chairs"),  # guard: a chair
    ("sofa", "Modern Sofa with Storage Basket"),  # guard: the head names a sofa
    ("basket", "Essentials Nesting Rattan Storage Baskets"),  # woven: decor basket
    ("basket", "Modern Woven Seagrass Storage Organizer Basket"),
    ("shelving", "Wooden Wall Shelves Hanging Shelves Floating Shelves"),
    ("wall_art", "Arizona Sand Horizon Photo with Wood Hanger"),
    ("clock", "Modern Brass Clock"),
    ("mirror", "Round Glass Hanging Wall Mirror"),
    ("mirror", "Vintage-Look Rectangular Hanging Wall Frame Mirror Decor"),
    ("rug", "Vintage Damask Patterned Rug"),
    ("lamp", "Contemporary Spherical Glass Table Lamp"),
    ("chair", "Foldable Plastic Round Patio Bistro Dining Set"),
    ("cabinet", "Bathroom Wall Cabinet"),
    ("rack", "Wooden Easel Garment Rack"),
    ("cabinet", "Multifunction Rolling Kitchen Cart Island"),
    ("light_fixture", "Modern Cylinder Outdoor Wall Sconce"),
]


@pytest.mark.parametrize(("category", "title"), ON_BRIEF)
def test_furniture_and_design_decor_stay(category: str, title: str) -> None:
    assert curation.off_brief_reason(category, title) is None


def test_framed_art_filed_under_frame_moves_to_wall_art() -> None:
    art = "Rivet Vintage Book Art Paris 11 x 14, Black Frame-P"
    photo = "Amazon Brand - Stone & Beam Modern Photo of Rocky Cliffs by Sea in Silver Frame"
    assert curation.framed_art_category("frame", art) == "wall_art"
    assert curation.framed_art_category("frame", photo) == "wall_art"
    assert curation.framed_art_category("frame", "Amazon Basics Classic Wood Picture Frame") == (
        "frame"
    )
    assert curation.framed_art_category("chair", art) == "chair"


def _row(item_id: str, category: str, sup: str, title: str, **kw: Any) -> dict[str, Any]:
    return {
        "item_id": item_id,
        "product_type": kw.get("product_type", "HOME"),
        "category": category,
        "super_category": sup,
        "title": title,
        "item_name": kw.get("item_name", title),
        "brand": kw.get("brand", "Rivet"),
    }


def test_curate_counts_off_brief_rules_and_keeps_framed_art() -> None:
    rows = [
        _row("a", "frame", "decor", "Picture Frame"),
        _row("b", "frame", "decor", "Black Frame", item_name="Photo of Big Ben, Black Frame"),
        _row("c", "pillow", "decor", "Casual Tassel Throw Pillow", product_type="PILLOW"),
        _row("d", "chair", "seating", "Camping Chair"),
        _row("e", "chair", "seating", "Lounge Chair"),
    ]
    kept, stats = curation.curate(rows)
    assert [r["item_id"] for r in kept] == ["b", "e"]
    assert kept[0]["category"] == "wall_art"
    assert kept[0]["category_source"] == "frame"
    assert stats["off_brief_excluded"] == 3
    assert stats["off_brief_by_rule"] == {
        "frame_accessory": 1,
        "textile_pillow": 1,
        "camping_portable": 1,
    }
    assert stats["category_overrides_by_pair"] == {"frame->wall_art": 1}


# --------------------------------------------------------------------------------------
# QA3-X02 / UX4-01: design families, model lines, variant collapse, family cap
# --------------------------------------------------------------------------------------


def test_title_stem_drops_sizes_packs_and_plurals() -> None:
    assert title_stem("12-inch Wall Clock") == "wall clock"
    assert title_stem("11-inch Wall Clock") == "wall clock"
    assert title_stem("Wall Clock") == "wall clock"
    assert title_stem("End Tables") == title_stem("End Table") == "end table"
    assert title_stem("Storage Basket Set of 3") == "storage basket"
    assert title_stem("Glass Vase") == "glass vase"  # "ss" is not a plural
    assert title_stem("Contemporary Geometric Mosaic II") != title_stem(
        "Contemporary Geometric Mosaic I"
    )
    assert design_family("Solimo", "12-inch Wall Clock") == design_family("Solimo", "Wall Clock")
    assert design_family("Solimo", "Wall Clock") != design_family("Rivet", "Wall Clock")
    assert design_family(None, "Table Lamp") == "|table lamp"


def test_model_line_needs_a_brand_specific_first_word() -> None:
    rows = [
        {"brand": "Rivet", "title": "Decatur Modern Kitchen Bar Stool"},
        {"brand": "Rivet", "title": "Decatur Modern Faux Leather Kitchen Bar Stool"},
        {"brand": "Stone & Beam", "title": "Modern Tufted Accent Chair"},
        {"brand": "Rivet", "title": "Modern Lounge Chair"},
    ]
    vocab = model_line_vocabulary(rows)  # type: ignore[arg-type]
    line = model_line("Rivet", "Decatur Modern Kitchen Bar Stool", "stool", vocab)
    assert line == "rivet|decatur|stool"
    assert model_line("Rivet", "Decatur Modern Faux Leather Kitchen Bar Stool", "stool", vocab) == (
        line
    )
    # "Modern" is used by two brands: a descriptor, not a model name
    assert model_line("Rivet", "Modern Lounge Chair", "chair", vocab) is None
    assert model_line(None, "Decatur Stool", "stool", vocab) is None
    assert model_line("Rivet", "decatur stool", "stool", vocab) is None  # not capitalised


def test_ingest_caps_a_branded_design_family_before_the_category_caps() -> None:
    recs = [
        listing(
            f"BCLK{n:04d}", "CLOCK", f"Amazon Brand - Solimo 12-inch Wall Clock - D{n}", f"i{n}"
        )
        for n in range(30)
    ] + [listing("BCHA0001", "CHAIR", "Amazon Brand - Rivet Lounge Chair", "ichair")]
    for r in recs[:30]:
        r["brand"] = [{"language_tag": "en_US", "value": "Amazon Brand - Solimo"}]
    rows, funnel = ingest.select_candidates(iter(recs))
    clocks = [r for r in rows if r["category"] == "clock"]
    assert len(clocks) == ingest.DESIGN_FAMILY_INGEST_CAP
    assert funnel["after_design_family_cap"] == ingest.DESIGN_FAMILY_INGEST_CAP + 1
    assert {r["design_family"] for r in clocks} == {"solimo|wall clock"}
    assert all("model_line" in r for r in rows)


def _vecs_at(cosines: list[float]) -> np.ndarray:
    """Item 0 = e0; item j has cosine ``cosines[j-1]`` with item 0 and ~0 with the others."""
    n = len(cosines) + 1
    v = np.zeros((n, n + 1))
    v[0, 0] = 1.0
    for j, c in enumerate(cosines, start=1):
        v[j, 0] = c
        v[j, j] = np.sqrt(1.0 - c**2)
    return v


@pytest.mark.parametrize(
    ("cosine", "expected"), [(0.90, True), (0.851, True), (0.849, False), (0.80, False)]
)
def test_design_family_variant_threshold(cosine: float, expected: bool) -> None:
    v = _vecs_at([cosine])
    ph = np.array([0, 2**63 - 1], dtype=np.uint64)  # far apart: no pHash rule
    fam = [design_family("Rivet", "Lounge Chair"), design_family("Rivet", "Lounge Chairs")]
    dup, reason, _ = duplicate_matrix(v, ph, fam)
    assert bool(dup[0, 1]) is expected
    if expected:
        assert reason[0, 1] == 3
    other = [design_family("Rivet", "Lounge Chair"), design_family("Rivet", "Dining Chair")]
    assert not duplicate_matrix(v, ph, other)[0][0, 1]


@pytest.mark.parametrize(("cosine", "expected"), [(0.90, True), (0.881, True), (0.879, False)])
def test_model_line_variant_threshold(cosine: float, expected: bool) -> None:
    v = _vecs_at([cosine])
    ph = np.array([0, 2**63 - 1], dtype=np.uint64)
    fams = ["rivet|decatur bar stool", "rivet|decatur counter stool"]  # different stems
    lines: list[str | None] = ["rivet|decatur|stool", "rivet|decatur|stool"]
    dup, _, _ = duplicate_matrix(v, ph, fams, line_keys=lines)
    assert bool(dup[0, 1]) is expected
    assert not duplicate_matrix(v, ph, fams, line_keys=[None, None])[0][0, 1]


def test_thresholds_are_the_contact_sheet_choices() -> None:
    assert (COSINE_VARIANT, COSINE_MODEL_LINE, FAMILY_CAP) == (0.85, 0.88, 3)
    assert (BADGE_MARGIN_MIN, LOGO_MARGIN_MIN, MEDOID_MAX_NN_COSINE) == (3.75, 2.0, 0.95)


def test_family_cap_keeps_the_best_three_per_group() -> None:
    fam: list[str | None] = ["f", "f", "f", "f", "f", "g", None]
    line: list[str | None] = [None] * 5 + ["l", "l"]
    order = [4, 3, 2, 1, 0, 5, 6]
    removed = family_cap(order, [fam, line], cap=3)
    assert set(removed) == {1, 0}
    assert removed[1] == 4  # attributed to the first kept member of the full group
    removed = family_cap(order, [fam, line], cap=1)
    assert set(removed) == {3, 2, 1, 0, 6}


def test_seventy_distinct_prints_of_one_clock_collapse_to_the_cap() -> None:
    # UX4-01: 70 "12-inch Wall Clock" items whose printed dials keep the cosine low.
    rng = np.random.default_rng(0)
    n = 70
    v = rng.standard_normal((n + 2, 64))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    ids = [f"CLK{k:03d}" for k in range(n)] + ["CHAIR1", "LAMP1"]
    fams = [design_family("Solimo", "12-inch Wall Clock")] * n + ["rivet|chair", "rivet|lamp"]
    lines: list[str | None] = [None] * (n + 2)
    ph = rng.integers(0, 2**63, size=n + 2, dtype=np.uint64)
    kept, removed, _ = resolve_duplicates(
        ids,
        v,
        ph,
        [0.0] * (n + 2),
        variant_keys=fams,
        line_keys=lines,
        cap_groups=[list(fams), lines],
    )
    assert sum(1 for i in kept if i.startswith("CLK")) == FAMILY_CAP
    assert {"CHAIR1", "LAMP1"} <= set(kept)
    assert {r["reason"] for r in removed} == {"family_cap"}
    # without the cap the low-cosine prints all survive (the Phase 4 state)
    kept0, _, _ = resolve_duplicates(ids, v, ph, [0.0] * (n + 2), variant_keys=fams)
    assert sum(1 for i in kept0 if i.startswith("CLK")) == n


def test_brand_mark_thresholds_and_wall_art_exemption() -> None:
    assert brand_mark({"badge_margin": 3.8, "logo_margin": 0.0}, "cabinet") == "badge"
    assert brand_mark({"badge_margin": 3.7, "logo_margin": 0.0}, "cabinet") is None
    assert brand_mark({"badge_margin": 0.0, "logo_margin": 2.0}, "frame") == "logo"
    assert brand_mark({"badge_margin": 0.0, "logo_margin": 1.99}, "chair") is None
    assert brand_mark({"badge_margin": 0.0, "logo_margin": 5.0}, "wall_art") is None
    assert brand_mark({"badge_margin": 4.0, "logo_margin": 5.0}, "wall_art") == "badge"
    assert brand_mark({}, "chair") is None  # rows from before prompt set v4


def test_brand_mark_margins_from_kind_logits() -> None:
    img = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    text = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    kinds = ["product", "badge_strip", "logo_overlay"]
    m = zeroshot.brand_mark_margins(img, text, 10.0, kinds)
    assert np.allclose(m["badge_margin"], [-10.0, 10.0])
    assert np.allclose(m["logo_margin"], [-10.0, 0.0])
    assert set(zeroshot.BRAND_MARK_PROMPTS) == set(zeroshot.BRAND_MARK_FIELDS)
    assert not set(zeroshot.BRAND_MARK_PROMPTS) & set(zeroshot.PROMPTS)  # p_non_product unchanged


class _TextEmbedder:
    """Text tower stub: one fixed unit vector per distinct prompt."""

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        out = np.stack(
            [np.random.default_rng(abs(hash(t)) % 2**32).standard_normal(8) for t in texts]
        )
        return np.asarray(out / np.linalg.norm(out, axis=1, keepdims=True))

    def logit_params(self) -> tuple[float, float]:
        return 10.0, -5.0


def test_zero_shot_rows_carry_brand_mark_margins() -> None:
    vecs = np.eye(8)[:3]
    rows, summary = zeroshot.zero_shot_scores(_TextEmbedder(), vecs)  # type: ignore[arg-type]
    assert all({"badge_margin", "logo_margin", "p_non_product"} <= set(r) for r in rows)
    assert "badge_margin_quantiles" in summary
    assert summary["prompt_set"] == "zeroshot-prompts/v4"


def test_medoid_exclusions_flag_families_and_close_neighbours() -> None:
    ids = ["a", "b", "c", "d", "e"]
    sim = np.eye(5)
    sim[3, 4] = sim[4, 3] = 0.955
    fam: list[str | None] = ["f", "f", "g", None, None]
    line: list[str | None] = [None] * 5
    out = medoid_exclusions(ids, sim, [fam, line])
    assert out == {"a": "family", "b": "family", "d": "near_duplicate", "e": "near_duplicate"}
    sim[3, 4] = sim[4, 3] = 0.945
    assert set(medoid_exclusions(ids, sim, [fam, line])) == {"a", "b"}


def test_medoid_eligibility_excludes_flagged_items() -> None:
    kept = ["a", "b", "c"]
    photo = {"a": {"photo_kind": "studio_white"}, "b": {"photo_kind": "studio_tinted"}}
    mask = project.medoid_eligibility(kept, photo, {"c": "family"})
    assert mask.tolist() == [True, False, False]


# --------------------------------------------------------------------------------------
# Stage level (synthetic ABO): brand mark removed, medoid file written and honoured
# --------------------------------------------------------------------------------------


def test_dedupe_stage_removes_brand_marks_and_project_skips_flagged_medoids(
    abo_paths: Paths,
) -> None:
    sd_i = ingest.run(abo_paths, limit=None, seed=0)
    sd_img = images.run(abo_paths, sd_i, workers=1)
    marks = {"BCHA0001": {"badge_margin": 9.0}, "BSOF0001": {"logo_margin": 4.0}}
    sd_e = fake_embed_stage(abo_paths, sd_img, marks=marks)
    sd_d = dedupe.run(abo_paths, sd_img, sd_e, sd_i)
    kept = dedupe.load_kept(sd_d)
    assert "BCHA0001" not in kept
    assert "BSOF0001" not in kept
    m = sd_d.manifest()
    assert m["n_removed_brand_mark"] == 2
    assert m["brand_mark_by_kind"] == {"badge": 1, "logo": 1}
    assert m["params"]["family_cap"] == FAMILY_CAP
    assert m["max_items_per_branded_design_family"] <= FAMILY_CAP
    removed = [json.loads(x) for x in (sd_d.path / "removed.jsonl").read_text().splitlines()]
    assert {r["item_id"] for r in removed if r["reason"] == "brand_mark"} == set(marks)
    excl = dedupe.load_medoid_exclusions(sd_d)
    assert set(excl) <= set(kept)
    # the fixture's colour family (BFAM*) keeps two members, so both are flagged
    assert {i for i in kept if i.startswith("BFAM")} <= set(excl)
    sd_p = project.run(abo_paths, sd_e, sd_d, sd_i, pca_dim=8, k=5, seed=0)
    proj = project.load_projection(sd_p, "siglip2-base")
    medoid_ids = {str(proj["item_ids"][n]) for n in proj["medoid_indices"]}
    assert not medoid_ids & set(excl)
    assert sd_p.manifest()["models"][0]["kmedoids_excluded_near_duplicates"] == len(excl)
