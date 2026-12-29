# ABO listings survey (Phase 0)

Status: Phase 0 metadata survey. Image-level numbers (resolution, decode failures, near-duplicates,
product-shot vs lifestyle) are **TBD (measured in Phase 1/2)**, because the image archive
`abo-images-small.tar` was still downloading when this survey ran.

## How to reproduce

All numbers below come from one script that uses only the standard library. Run it from the repo
root with an isolated interpreter, because the dataset is untrusted downloaded data:

```bash
python3 -I scripts/survey/abo_survey.py data/raw/abo/listings/metadata \
    --out docs/data/abo_survey_output.json
```

- The script takes about 6 s on an Apple M3 Pro.
- Its full output is committed at [`abo_survey_output.json`](abo_survey_output.json). That file
  holds every count in this document, plus the keyword rules, the material and style
  vocabularies, and sample item names.
- Input fingerprint: running `shasum -a 256 data/raw/abo/listings/metadata/*.json.gz | shasum -a 256`
  gives `9225882e069be292983d5d30664c47d4f4c4ffa99d1e08f98f15fdd27239e840`.
- An earlier exploratory pass (`python3 -I scripts/survey/explore_types.py
  data/raw/abo/listings/metadata`) listed all 576 product types, the field coverage and the
  language tags. Its numbers agree with the ones below.

## 1. Global facts

| Metric | Value |
|---|---|
| Total listings (lines across 16 files) | 147,702 |
| Distinct `product_type` values | 576 |
| Unique `item_id` | 145,615 |
| `item_id`s listed more than once (same product on several marketplaces / languages) | 1,932 (max 5 listings for one id) |
| Unique `main_image_id` | 123,511 |
| `main_image_id`s shared by more than one `item_id` | 11,053 (covering 33,217 item_ids) |
| Listings with `main_image_id` | 147,127 |
| Listings with `spin_id` / `3dmodel_id` | 8,222 / 7,960 |

The listing key is (`item_id`, `domain_name`) according to the ABO README. So the same physical
product can appear once per marketplace with a different language. Shared main images across
*different* item_ids are mostly colour or size variants that reuse one photo. This shows that
deduplicating on `item_id` alone is not enough.

The single largest product type is `CELLULAR_PHONE_CASE` with 64,853 listings. Furniture is a
minority of ABO: the candidate pool below holds 12,450 listings.

## 2. Candidate product types

These are all the types whose names or contents relate to furniture, lighting, decor, rugs or
storage (found with a keyword grep over all 576 types). For each type the table shows the
listings count, the % that have an English `item_name` (`language_tag` starting `en_`), the % with
a main image, how many have a spin or a 3D model, and the any-language coverage % of the main
attributes. Source: `types` in the output JSON.

| product_type | listings | EN name % | main img % | spin | 3D | material % | color % | style % | brand % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CHAIR | 2,100 | 81.6 | 100.0 | 1,159 | 1,184 | 65.7 | 90.6 | 47.9 | 100.0 |
| SOFA | 1,199 | 83.2 | 99.9 | 810 | 859 | 77.0 | 95.0 | 61.8 | 100.0 |
| TABLE | 936 | 79.8 | 100.0 | 606 | 584 | 78.3 | 86.0 | 66.0 | 100.0 |
| RUG | 817 | 100.0 | 100.0 | 803 | 817 | 88.5 | 81.5 | 80.9 | 99.9 |
| WALL_ART | 599 | 100.0 | 99.8 | 595 | 599 | 80.6 | 92.8 | 88.1 | 100.0 |
| LIGHT_FIXTURE | 544 | 89.5 | 100.0 | 383 | 197 | 59.7 | 94.9 | 67.1 | 100.0 |
| LAMP | 544 | 84.0 | 100.0 | 441 | 345 | 56.1 | 97.2 | 56.8 | 100.0 |
| OTTOMAN | 403 | 90.1 | 100.0 | 285 | 288 | 43.2 | 96.5 | 18.6 | 100.0 |
| STOOL_SEATING | 393 | 93.1 | 100.0 | 337 | 340 | 42.0 | 91.1 | 49.1 | 100.0 |
| HEADBOARD | 297 | 91.9 | 100.0 | 200 | 206 | 66.3 | 99.0 | 89.6 | 100.0 |
| SHELF | 287 | 73.2 | 100.0 | 110 | 106 | 56.8 | 70.7 | 54.7 | 100.0 |
| PILLOW | 275 | 100.0 | 100.0 | 271 | 275 | 39.3 | 100.0 | 28.4 | 100.0 |
| PLANTER | 273 | 90.5 | 100.0 | 182 | 182 | 70.7 | 84.2 | 39.2 | 100.0 |
| CABINET | 229 | 65.9 | 100.0 | 138 | 137 | 75.1 | 89.5 | 79.5 | 100.0 |
| BED | 221 | 94.1 | 100.0 | 161 | 140 | 81.0 | 91.4 | 71.9 | 100.0 |
| DESK | 180 | 77.2 | 100.0 | 137 | 145 | 81.1 | 93.3 | 73.3 | 99.4 |
| HOME_LIGHTING_AND_LAMPS | 146 | 65.8 | 100.0 | 15 | 3 | 24.0 | 58.9 | 36.3 | 100.0 |
| CLOCK | 125 | 88.0 | 100.0 | 6 | 8 | 73.6 | 93.6 | 13.6 | 100.0 |
| HOME_MIRROR | 109 | 98.2 | 100.0 | 109 | 109 | 72.5 | 96.3 | 96.3 | 100.0 |
| BENCH | 105 | 70.5 | 100.0 | 37 | 39 | 71.4 | 77.1 | 31.4 | 100.0 |
| BED_FRAME | 103 | 69.9 | 100.0 | 47 | 52 | 76.7 | 95.1 | 75.7 | 100.0 |
| DRESSER | 96 | 74.0 | 100.0 | 60 | 62 | 68.8 | 97.9 | 75.0 | 100.0 |
| BASKET | 89 | 67.4 | 100.0 | 1 | 1 | 44.9 | 89.9 | 28.1 | 100.0 |
| STRING_LIGHT | 79 | 60.8 | 100.0 | 2 | 0 | 35.4 | 89.9 | 45.6 | 100.0 |
| BEAN_BAG_CHAIR | 73 | 83.6 | 60.3 | 12 | 14 | 58.9 | 90.4 | 58.9 | 100.0 |
| CLOTHES_RACK | 73 | 72.6 | 100.0 | 26 | 24 | 57.5 | 89.0 | 45.2 | 100.0 |
| VASE | 55 | 96.4 | 100.0 | 50 | 50 | 70.9 | 54.5 | 16.4 | 100.0 |
| JEWELRY_STORAGE, STORAGE_RACK, STORAGE_DRAWER, AV_FURNITURE, CANDLE_HOLDER, PICTURE_FRAME, BOOKEND, MEDIA_STORAGE, FOUNTAIN, FIGURINE, ARTIFICIAL_TREE, ROOM_DIVIDER, ARTIFICIAL_PLANT, SCULPTURE | 27 down to 1 each | see JSON | | | | | | | |

**Generic types.** These five types are mixed bags. Each listing is routed to a super-category
by regex on its English `item_name` (rules in `KEYWORD_RULES`; first match wins; exclusion rules
run first). Source: `generic_subclassification`.

| type | listings | kept (routed to a furniture super-category) | no English name | textile / bedding | utility / hardware | unmatched |
|---|---:|---:|---:|---:|---:|---:|
| HOME | 5,264 | 854 | 2,622 | 949 | 477 | 327 |
| HOME_FURNITURE_AND_DECOR | 2,255 | 1,008 | 820 | 40 | 140 | 84 |
| HOME_BED_AND_BATH | 3,082 | 203 | 1,418 | 1,322 | 11 | 123 |
| OUTDOOR_LIVING | 635 | 170 | 161 | 2 | 115 | 183 |
| FURNITURE | 123 | 51 | 7 | 3 | 2 | 0 (60 bean-bag covers removed by the global exclusion) |

What the generic types contain:

- `HOME` is mostly bedding, textiles, storage boxes and utility items. The usable part is wall art
  (prints, murals), photo frames, cushions, a few rugs, sofas, mirrors and lamps.
- `HOME_FURNITURE_AND_DECOR` is the richest of the five. It holds rugs, ottomans and stools,
  chairs, clocks, cabinets and dressers, and sofas.
- `HOME_BED_AND_BATH` is overwhelmingly sheets, duvets and towels. The keepable part is cushions
  and headboards.
- `OUTDOOR_LIVING` mixes patio chairs, sofas and tables with garden tools and hoses.
- 163 `HOME_FURNITURE_AND_DECOR` listings are fabric **swatches** (for example "Smoky Teal Swatch,
  Stone & Beam ..."). They are removed by a global swatch / slipcover / bean-bag-cover exclusion.

**Types rejected on inspection** (reasons are in `REJECTED_TYPES` in the script): LIGHT_BULB,
HOME_LIGHTING_ACCESSORY, FURNITURE_COVER, FURNITURE_LINER, RUG_PAD, MATTRESS, AIR_MATTRESS,
CURTAIN, WINDOW_SHADE, STORAGE_HOOK, STORAGE_BOX, STORAGE_BAG, TRASH_CAN, LAUNDRY_HAMPER,
DRYING_RACK and CANDLE. They are functional, consumable or textile items with little furniture
design language. In ABO, STORAGE_BOX and STORAGE_BAG are mostly plastic or fabric bins.

## 3. Inclusion funnel (before any image-quality filtering)

Source: `funnel`.

| Step | Items left |
|---|---:|
| Candidate listings after type inclusion, keyword routing and global exclusions | 12,450 |
| English `item_name` present (first `en_*` value) | 10,909 |
| `main_image_id` present | 10,826 |
| Unique `item_id` (first English listing kept) | 10,810 |
| Unique `main_image_id` (drop items reusing another item's main photo) | 9,525 |
| Variant families (brand + English name with the colour string removed) | 7,395 families; 1,151 of them have >1 member |
| At most 2 variants per family | **8,546** |
| After the proposed per-category caps (below) | **6,440** |

Kept items by marketplace (at the unique-main-image step): amazon.com 6,869, amazon.co.uk 796,
amazon.in 794, amazon.de 350, amazon.ca 336, others below 110 each.

### Category balance and proposed caps

| Super-category | Unique main image | Max 2 variants per family | Proposed cap | After cap | Share of capped total |
|---|---:|---:|---:|---:|---:|
| seating (chair, sofa, ottoman, stool, bench) | 3,444 | 2,840 | 1,800 | 1,800 | 28% |
| decor (wall art, planters, clocks, frames, cushions, mirrors, vases, baskets) | 1,886 | 1,754 | 1,200 | 1,200 | 19% |
| lighting (fixtures, lamps, string lights) | 1,104 | 1,087 | 900 | 900 | 14% |
| tables (tables, desks, nightstands, carts) | 1,035 | 1,000 | 900 | 900 | 14% |
| rugs | 898 | 825 | 600 | 600 | 9% |
| storage (shelves, cabinets, dressers, racks) | 729 | 686 | 700 | 686 | 11% |
| beds (headboards, beds, frames) | 429 | 354 | 500 | 354 | 5% |
| **Total** | 9,525 | 8,546 | | **6,440** | |

The shares are computed from the "After cap" column (for example 1,800 / 6,440 = 28%).

Before capping, seating is 3,444 / 9,525 = 36% of the pool, and chairs alone are the largest
sub-type (1,629 at the unique-image step; `per_sub_pre_cap`). The caps keep any one
super-category at or below 28%. That matters most for Stage 1 onboarding, where the brief warns
against a deck that is 80% chairs. Onboarding also draws its coverage from k-medoids across the
whole embedding space rather than from category quotas. Within a capped super-category, Phase 2
samples sub-types proportionally, using a fixed seed and preferring items with more interpretable
attributes. That way no single sub-type, such as throw pillows in decor (236 + 104 cushions),
takes over the category.

**Expected count before image filtering:** 6,440 with the caps, or up to 8,546 without them. The
final count after image filtering is **TBD (measured in Phase 2)**. The brief's 3k–10k target
leaves room for image filtering to remove up to about half of the capped set and still give
≥3,000 items. If filtering removes more than that, relax the caps for seating, decor and lighting,
where there is headroom above the cap.

## 4. Attribute usability (for simulation ground truth and facet labels)

Source: `pool_attribute_coverage` and `pool_attribute_coverage_by_super`. These are measured on
the 8,546-item pool (after deduplication and the family cap, before category caps), using English
values only.

| Attribute | Pool coverage | Notes |
|---|---:|---|
| brand (EN) | 96.1% | Only **77 distinct brands**; the top 10 cover **93.9%**. ABO furniture is dominated by Amazon private labels (Stone & Beam 2,350, Rivet 2,247, AmazonBasics 900, Ravenna Home 821, Amazon Brand - Solimo 539, Strathwood 319, Movian 278). |
| material (EN) | 59.5% | 68.4% in any language. Bucketed into 9 coarse materials: wood 1,565, fabric 944, metal 768, plastic 422, leather 337, stone/ceramic 249, glass 196, velvet 100, rattan/wicker 72, other 428, missing 3,465. |
| color (EN free text) | 82.6% | |
| color standardized (EN) | 53.1% | 35 distinct values (black 873, brown 766, blue 516, beige 436, grey 370, multi 363, gray 237, white 225, ...). "grey" and "gray" must be merged. |
| style (EN free text) | 51.1% | **724 distinct strings**, many of them sub-types rather than styles ("coffee table", "floor lamp", "0"). |
| style in a curated aesthetic vocabulary | **25.5%** | contemporary/modern 1,107, transitional 373, traditional/classic 254, mid-century 169, farmhouse/rustic 124, industrial 67, bohemian 47, glam 25, coastal 7, scandinavian/minimal 6. |
| has 3D model / has spin | 63.8% / 67.2% | |

Number of interpretable attributes per item (a known material bucket, a standardized colour other
than "multi", a curated style): 0 → 2,076, 1 → 2,898, 2 → 2,608, 3 → 964. So **41.8% of items
(3,572 / 8,546) have at least 2 of the 3**. Coverage varies a lot by super-category. Curated style
covers 56.5% of rugs but 15.3% of decor and 16.8% of storage. Standardized colour covers only
20.1% of lighting.

**Data-quality bug found: brand leaking into `material`.** Across all of ABO, 757 listings have
`material == "stone"` as their first English material value. 750 of them (99.1%) are Stone &
Beam listings: CHAIR 134, RUG 131, HOME_FURNITURE_AND_DECOR 101, SOFA 93, HEADBOARD 56,
OTTOMAN 50, BED 49, TABLE 37, and so on. A rug or sofa is not made of stone, so the value is the
brand name, not a material. In the 8,546-item pool, 459 Stone & Beam items carry this value. The
survey treats it as missing (see `clean_material`), and the Phase 2 pipeline must apply the same
rule. This is a good example of why metadata normalization is a step of its own. Reproduce with:

```bash
python3 -I scripts/survey/stone_material_leak.py data/raw/abo/listings/metadata
```

Consequences for the design (ADR-0007):

1. Style alone is too sparse to define hidden tastes (25.5%). Attribute users must combine
   material, colour, style and brand line, and treat a missing attribute as "unknown" rather
   than "not liked".
2. Brand is nearly complete, but it is really a "house style" (each private label has a fairly
   consistent aesthetic). It is useful as a coarse taste signal. It is also a confound: a brand
   line is visually consistent in lighting and backgrounds, so an image model may find it
   without understanding any aesthetic.

### Feasibility of attribute-defined tastes

Source: `attribute_taste_feasibility`. It is computed on the 8,546 pool, where an attribute value
is a material bucket, a standardized colour with grey/gray merged and multi dropped, a curated
style, or a brand. An attribute value or combination counts as usable when it has **≥30 items**.

- 6,463 / 8,546 items (75.6%) have at least one visual attribute (material, colour or style).
- Single values with ≥30 items: material 9, colour 13, style 7, brand 12.
- Visual **pairs** with ≥30 items: **42**. The largest are colour=brown & material=wood (344),
  material=wood & style=contemporary_modern (293), material=fabric & style=contemporary_modern
  (219), and colour=black & material=metal (143).
- Visual **triples** with ≥30 items: only **4**. The largest is brown & wood & contemporary_modern
  (134).

So attribute users can be built from single values and pairs, but not from fine-grained triples.
Each hidden-taste mode is therefore 1–2 attribute constraints plus a soft preference over the
rest (ADR-0007).

## 5. Image cleaning plan (thresholds tuned and reported in Phase 2)

All thresholds below are **starting points**. The final values, the counts removed at each step,
and 24 sampled rejects per step (as a contact sheet in `docs/data_report.md`) are
**TBD (measured in Phase 2)**.

1. **Main image only.** Use `main_image_id` (98–100% coverage per type, except BEAN_BAG_CHAIR at
   60.3%). Keep `other_image_id` (median 5 per item) only as a fallback when the main image fails
   the product-shot filter.
2. **Broken or low-resolution images.** Open and fully decode each image with Pillow. Drop it if
   decoding fails, if its shorter side is under 160 px, or if its aspect ratio is outside
   [0.5, 2.0]. The ABO README says the `small` set is downscaled to 256 px, so all images are
   already small. Read `images/metadata/images.csv.gz` (width and height of the originals) first
   to reject tiny originals cheaply.
3. **Exact and near duplicates.**
   - Exact: identical `main_image_id` (already applied above: 10,810 → 9,525).
   - Perceptual: 64-bit pHash with Hamming distance ≤ 6 (starting value). Compare pairs only
     within a super-category, to avoid O(N²) work across the catalog.
   - Embedding: SigLIP 2 cosine ≥ 0.97 (starting value) within a super-category.
   - Merge the candidates with union-find and keep the member with the most interpretable
     attributes.
   - Tune both thresholds by labelling about 50 sampled pairs per distance bin as
     duplicate / variant / different, and report precision at the chosen threshold.
   - Also apply the variant-family cap (at most 2 colour variants per brand + name family; 7,395
     families measured).
4. **Product shot vs lifestyle, and non-furniture.** Two independent signals:
   - (a) A model-free border heuristic: the fraction of near-white pixels in a 4 px border. Studio
     shots on white score high.
   - (b) A SigLIP 2 zero-shot margin between "a product photo of a {category} on a plain white
     background" and "a photo of a {category} in a furnished room" / "a close-up of fabric" /
     "a product dimension diagram" / "a colour swatch".
   - Drop an item only when both signals agree, or when one is extreme (thresholds reported).
   - Category consistency: flag an item when the SigLIP 2 zero-shot argmax over super-category
     prompts disagrees with the metadata super-category by a margin.
   - Caveat: using SigLIP for filtering tilts the catalog toward what SigLIP recognises. That is
     why the model-free heuristic is one of the two signals, and why the filter's precision is
     checked on hand-labelled samples.
5. **Category balance.** Apply the caps in §3 after filtering, then publish the per-category and
   per-sub-type balance report.
6. **Metadata normalization.** English-first values; the coarse material buckets; standardized
   colour with grey/gray merged; the curated style vocabulary; the Stone & Beam material-leak
   fix. Imputed values (if any, see ADR-0007) are flagged and never shown as facts in the UI.

## 6. Open questions

- Pixel-level checks need the image archive. That happens in Phase 1.
- Spins: 67.2% of pool items have a turntable spin, and those frames are clean studio shots. If
  lifestyle main images turn out to be common, a spin frame could replace them. That needs the
  spins archive, which has not been downloaded and whose size has not been measured; it counts
  against the 20 GB download budget.
- The routing regexes are heuristic. 2,286 of the 12,450 candidate listings (18.4%) come from
  the generic types via keyword routing (854 + 1,008 + 203 + 170 + 51, before deduplication).
  Phase 2 will spot-check 100 of them and report the mis-routing rate.
