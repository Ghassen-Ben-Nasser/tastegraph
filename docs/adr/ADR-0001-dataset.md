# ADR-0001: Dataset choice and license

- **Status:** Accepted. Product-type inclusion and the category caps are **Proposed**; they are
  re-checked after image filtering in Phase 2.
- **Date:** 2026-12-29

## Context

Tastegraph needs a catalog of **3k–10k furniture, lighting and decor items** with clean product
photos where possible (brief §2.2). The license must allow a public, possibly commercial-context
portfolio demo, and the brief forbids scraping commercial marketplaces (brief §0, "Respect data
licenses"). The evaluation harness also needs **metadata attributes** (category, material, colour,
style, brand) that are independent of the image embeddings, so simulated users can have hidden
tastes defined outside the strategy's own space (ADR-0007).

Requirements, in priority order:

1. A clear license that allows redistributing derivative thumbnails and embeddings in a public
   demo. A non-commercial or unclear license is a blocker. The brief says to stop and ask before
   using one.
2. Thousands of furniture-like items across varied categories.
3. Product-shot imagery with stable ids.
4. Structured attributes.
5. A download well under the 20 GB budget.

## Options considered

| Option | License (as verified) | Fit | Verdict |
|---|---|---|---|
| **Amazon Berkeley Objects (ABO)**, Collins et al., CVPR 2022 | **CC BY 4.0**. Verified from `LICENSE-CC-BY-4.0.txt` and `README.md` shipped in the archive. Credit for the data goes to Amazon.com; credit for building the dataset goes to Guillaumin, Dideriksen, Deng, Arora, Collins and Malik. | 147,702 listings. After filtering, 9,525 unique-image furniture/lighting/decor candidates (see [abo_survey.md](../data/abo_survey.md)). Main image for 98–100% of items in most furniture types. Material, colour, style and brand attributes. 256 px "small" image set (abo-images-small.tar, about 3.25 GB). | **Chosen** |
| 3D-FUTURE (Alibaba Tianchi) | Governed by the "3D-FUTURE Terms of Use", a click-through agreement on the Tianchi platform. I could not find the full text publicly; the Tianchi promotion page shows no license wording. The Hugging Face mirror requires accepting conditions, and HyperAI lists the license as "Other". The sibling dataset 3D-FRONT's license is revocable on 7 days' notice. | Rendered 3D furniture, about 10k models. Images are renders, not product photography. | **Rejected:** terms unclear and revocable |
| IKEA-derived academic sets: IKEA ASM; IKEA 3D Assembly Dataset (the IKEA Object State work) | IKEA ASM: **CC BY-NC 4.0**. IKEA 3D Assembly Dataset: **CC BY-NC-SA 4.0**, with IKEA keeping the design rights. | Assembly videos and 3D parts, not a browsable aesthetic catalog. | **Rejected:** non-commercial |
| Bonn Furniture Styles Dataset (Aggarwal et al., GCPR 2018) | I found no license file. The images were collected from a commercial design marketplace, and the dataset page link (cvml.comp.nus.edu.sg/furniture) returned HTTP 404 when checked on 2026-12-29. | 90,298 images, 6 categories, 17 styles. Good style labels. | **Rejected:** unknown license, scraped from a commercial site |
| DeepFurniture (Kujiale, Liu et al. 2019) | Full access needs a signed terms-of-use form. Hugging Face mirrors tag it `afl-3.0`, which conflicts with the gated original. | Scene renders with furniture instances. | **Rejected:** conflicting and gated terms |
| Scraping commercial galleries or marketplaces | Not allowed by the brief | — | **Rejected** |

## Decision

1. Use **ABO listings metadata + `abo-images-small`** (256 px main images) under CC BY 4.0.
2. Inclusion is by `product_type`, with keyword routing for the generic types. The rules are in
   `scripts/survey/abo_survey.py`.
   - **Seating:** CHAIR, SOFA, OTTOMAN, STOOL_SEATING, BENCH, BEAN_BAG_CHAIR.
   - **Tables:** TABLE, DESK.
   - **Beds:** BED, BED_FRAME, HEADBOARD.
   - **Storage:** SHELF, CABINET, DRESSER, STORAGE_DRAWER, AV_FURNITURE, MEDIA_STORAGE,
     CLOTHES_RACK, STORAGE_RACK, JEWELRY_STORAGE.
   - **Lighting:** LAMP, LIGHT_FIXTURE, HOME_LIGHTING_AND_LAMPS, STRING_LIGHT.
   - **Rugs:** RUG.
   - **Decor:** HOME_MIRROR, VASE, PLANTER, WALL_ART, CLOCK, CANDLE_HOLDER, PICTURE_FRAME,
     BOOKEND, FIGURINE, SCULPTURE, ARTIFICIAL_PLANT, ARTIFICIAL_TREE, BASKET, PILLOW,
     ROOM_DIVIDER, FOUNTAIN.
   - **Keyword-routed generic types:** HOME, HOME_FURNITURE_AND_DECOR, FURNITURE, OUTDOOR_LIVING
     and HOME_BED_AND_BATH, routed by English `item_name`.
   - **Excluded everywhere:** fabric swatches, slipcovers and bean-bag covers.
   - **Rejected types:** bulbs, covers, liners, mattresses, curtains, hooks, bins and similar
     (the list is in the survey).
3. Deduplicate in this order:
   1. English listing only (first `en_*` `item_name`).
   2. Unique `item_id`.
   3. Unique `main_image_id`.
   4. At most **2 colour variants per brand+name family**.
   5. pHash + embedding near-duplicates (Phase 2; thresholds tuned and reported).
4. Proposed per-super-category caps: seating 1,800, decor 1,200, lighting 900, tables 900,
   storage 700, rugs 600, beds 500. Together these give **6,440 items before image filtering**.
5. Attribution appears in [`DATA_LICENSE.md`](../../DATA_LICENSE.md), in the web UI footer, and
   on the Lab/Evaluation page. Changes we make (filtering, re-encoded thumbnails, embeddings,
   normalized metadata) are stated there, as CC BY 4.0 §3(a)(1)(B) requires.
6. Raw data stays out of git under `data/raw/abo/` (gitignored). Only derived artifacts produced
   by the pipeline get published: thumbnails, embeddings, and the normalized subset of metadata.

## Consequences

- **Good:** a clear license; real product photography; attribute metadata that supports
  attribute-defined simulated users (ADR-0007); 3D models and spins exist for a majority of the
  pool (63.8% / 67.2%), which leaves room for later upgrades.
- **Bad: catalog is skewed to private labels.** The top 10 brands cover 93.9% of the pool (77
  distinct brands). Aesthetic diversity is narrower than a real design-led catalog, and brand
  lines are visually consistent, which makes some tastes easy for an image model to find. This
  is stated in EVALUATION.md as a threat to validity and in PROPOSAL_NOTES as "what changes with
  a real catalog".
- **Bad: mixed image types.** Some main images are lifestyle shots or swatches. This is handled
  by the product-shot filter (Phase 2; thresholds and rejects reported).
- **Bad: low resolution.** The small set is 256 px. That is fine for cards and embeddings, but
  the large hero image on the recommendation page will look soft. The fallback is
  `abo-images-original` for the final subset only. It has not been downloaded; its size is TBD
  and needs a check against the 20 GB budget.
- **Bad: metadata quirks need normalization.** One example: `material == "stone"` is a brand leak
  on 459 Stone & Beam pool items.
- **Bad: English-name requirement.** Requiring an English name drops 1,541 candidate listings
  (12,450 → 10,909). That is acceptable for a demo with English UI copy.

## Measurements

All numbers come from:

```bash
python3 -I scripts/survey/abo_survey.py data/raw/abo/listings/metadata \
    --out docs/data/abo_survey_output.json   # ~6 s on M3 Pro
python3 -I scripts/survey/stone_material_leak.py data/raw/abo/listings/metadata
```

| Measure | Value |
|---|---:|
| Total listings / unique item_id | 147,702 / 145,615 |
| Candidate listings (included types + routed generic types) | 12,450 |
| → English name → main image → unique item_id → unique main image | 10,909 → 10,826 → 10,810 → 9,525 |
| → at most 2 variants per family | 8,546 |
| → proposed category caps | 6,440 |
| Items left after image filtering (whole capped catalog, `--limit 0`), Phase 1 | 6,440 decodable → 5,624 after the non-product filter (−71) and near-duplicate removal (−745) |
| **Served catalog, Phase 2** (`uv run tastegraph-pipeline seed`, 2026-12-29) | 6,440 decodable → **4,872**: −45 non-product shots, −581 near-duplicates (353 cosine ≥ 0.98, 228 pHash + cosine), −942 colour/size variants |
| **Served catalog, Phase 2 after review** (`make seed`, 2026-12-30; ingest curation UX2-07 / UX2-24) | ingest excludes 374 non-furniture listings (cushion covers 169, bedding 77, string lights 68, security lights 25, bulbs 19, night lights 16) and re-categorizes 347 → 6,389 ingested → **4,819** (projection `pv2-23bd83d6c991`): −38 non-product shots, −1,532 near-duplicates (347 cosine, 228 pHash + cosine, 957 colour/size variants) |
| **Served catalog, Phase 2 second fixer pass** (`uv run tastegraph-pipeline bundle`, 2026-12-30; UX2-07 / UX2-17) | ingest excludes 419 listings (adds sleeping pillows 36, device stands / holders 9) → 6,381 ingested; 1,014 room-scene / tinted mains swapped for a studio alternate → **4,664** (projection `pv2-9554f8297ba5`): −38 non-product shots, −164 room scenes, −1,515 near-duplicates (406 cosine, 205 pHash + cosine, 904 colour/size variants); photo kinds studio_white 4,030 / studio_tinted 634 |
| **Served catalog, Phase 5 catalog revision** (`uv run tastegraph-pipeline bundle`, 2026-12-30; QA3-X01 / QA3-X02 / UX4-01) | ingest excludes 419 listings by the Phase 2 rules plus 841 off-brief listings (throw pillows 249, frames 162, storage containers 114, laundry / closet 84, bath / shower 68, camping 56, other 108), moves 27 framed artworks from frame to wall art, caps branded design families at 4 → 5,965 ingested → **3,465** (projection `pv2-af83dde02a35`): −16 non-product shots, −156 room scenes, −114 brand marks (107 badge strips, 7 logos), −871 near-duplicates (cosine), −53 pHash + cosine, −1,274 variants (design family ≥ 0.85, model line ≥ 0.88), −16 family cap; photo kinds studio_white 2,942 / studio_tinted 523 |
| Phase 1 demo slice (`seed --limit 1000`, category-balanced) | 1,000 → 965 (−11 non-product, −24 near-duplicates), pipeline before the Phase 1 review fixes; the clean-clone4 gate run after them (2026-12-29): 1,000 → 976 (−6, −18) |

Pipeline measurements (rows 6 to 8):

- Commands: `uv run tastegraph-pipeline project --limit 0` (Phase 1) and
  `uv run tastegraph-pipeline seed` (Phase 2, whole capped catalog by default).
- Thresholds and per-stage numbers: [docs/data/pipeline_report.md](../data/pipeline_report.md).
- Every main image in the selection decoded and was at least 128 px on its long edge, so the
  image-quality filter removed 0 items. The losses come from the embedding-based filters.
- Phase 1: 711 of the 745 near-duplicate removals shared the brand of the item they duplicate,
  mostly the same private-label product listed again under another size or colour.
- Phase 2 collapses those variants explicitly (review UX-08): same canonical brand and display
  title, plus SigLIP cosine ≥ 0.92. Dedupe is now a leader pass (review ML-4) instead of
  union-find chaining. On the same duplicate relation, union-find would remove 1,756 items,
  through connected components of up to 62 items; the leader pass removes 1,523
  (scratch script over the stage artifacts, numbers in the pipeline report).
- The Phase 1 "~5.6k" expectation did not include the variant collapse. 4,872 items (4,819
  after the review's curation) is still above the 3k–10k target of this ADR.
- Phase 2 restores the items that the Phase 1 review fix SEC-09 had dropped because their image
  ids contain `+`: 17,226 listings in the whole dataset, 1,269 candidates (`with_safe_ids` had
  fallen to 9,557) and 111 items of the capped catalog (6,440 → 6,329; ingest manifests before
  and after the fix). Image ids now use their own allow-list,
  `[A-Za-z0-9+_-]{1,64}`. The ingest funnel is again identical to the survey: `with_safe_ids`
  10,826 = `with_main_image` 10,826.
- Super-categories in the served catalog follow the caps before dedupe (seating 1,800, decor
  1,200, lighting 900, tables 900, storage 686, rugs 600, beds 354; ingest manifest).

The full per-type tables are in [docs/data/abo_survey.md](../data/abo_survey.md).

### Amendment (Phase 2 review, 2026-12-30): gallery curation at ingest (UX2-07, UX2-24)

The onboarding stages still showed things that are not furniture: string lights, a
motion-activated security light, a "BR40 LED Light Bulb", night lights, bed-in-a-bag sets and
chaise-lounge cushions. Some wall labels were also wrong ("Teak Bar Stool" labelled ottoman). The
ingest stage (`ingest/v3`) now applies `tastegraph_pipeline/curation.py` after dedupe steps 1-3
and before the family cap (step 4). `abo_rules.py` is unchanged, so the Phase 0 survey still
reproduces.

- **Exclusion:** the `STRING_LIGHT` type, plus a regex on the head of the display title (the
  part before a "with / for ..." clause). The rule fires only when no furniture or decor noun
  follows the match. So "Floor Lamp with LED Bulb", "Exposed Bulb Table Lamp" and "Removable
  Cushion Modern Sofa" stay. The rules cover bulbs, string / rope / strip lights, security,
  flood, motion-sensor and work lights, night lights, bedding sets, and cushions, pads and
  covers.
- **Category override:** the head noun of the title (the last product noun before a clause or
  an "in / on" phrase) sets the fine category, and only within the same super-category. So the
  caps never move. The override does nothing when the head still names the current category,
  and nothing for wall art, mirrors and rugs.
- Measured on the whole dataset (ingest manifest `curation`, run of 2026-12-30): 338 listings
  excluded (cushion / cover 169, bedding 61, string lights 57, security lights 25, night
  lights 16, bulbs 10) and 347 categories overridden. The capped catalog is 6,403 items (it was
  6,440; beds 317, it was 354). The served catalog after dedupe is **4,844** (it was 4,872).
  Details are in [docs/data/pipeline_report.md](../data/pipeline_report.md).
- Not covered here: lifestyle and tinted-background photos stay in the catalog, and they still
  cannot be onboarding medoids (UX-09). Removing them from the Stage 2 / 3 pools needs
  `photo_kind` in the `CatalogView` (ml / API). *Superseded by the next amendment: the pipeline
  alone can do it.*

### Amendment (Phase 2 second fixer pass, 2026-12-30): studio photos only in the pools (UX2-07)

The clean-clone gate still showed off-brief tiles: a smartphone stand and a therapy pillow in
the Stage 3 grid, a rug and a bed photographed in a room, and bed pillows under the "bed" wall
label. 506 lifestyle and 981 tinted items (31% of 4,819) could reach Stage 2 and 3. No interface
changes: the fix is all in the pipeline.

- **Curation:** two more rules. `bed_pillow` covers sleeping pillows: a bedding word (bed, down,
  memory foam, therapy, gusseted, king, ...) before "pillow", never with throw / decorative /
  lumbar / accent, and never "pillow-top". It also covers pillow inserts and airbeds.
  `device_holder` covers phone / tablet / monitor / speaker / desktop stands and holders, disc
  holders and toilet-brush holders. Both use the existing "no furniture noun follows" guard.
- **Studio alternate** (`images/v3`): when an item's main image is a room scene, or a tinted shot
  outside wall art / frames / clocks, the images stage serves the first `other_image_id` (in ABO
  order, at most 8) that has a white border and that the SigLIP 2 zero-shot prompts call a
  product shot (`top_kind == product`, `p_non_product < 0.5`, `p_scene < 0.3`). Diagrams and
  infographics fail that check. Downstream stages follow the served `image_id`, including the
  originals fetch.
- **Room scenes removed** (`dedupe/v3`): items whose served photo is still a room scene are
  dropped from the served catalog (reason `lifestyle_photo`). Room scene means `p_scene ≥ 0.3`,
  or a border less than 50% white with `p_scene ≥ 0.05` outside the flat-graphic categories.
  Tinted studio shots stay.
- Measured (ingest / images / dedupe manifests, 2026-12-30): 419 listings excluded (36 sleeping
  pillows, 9 stands / holders added); 1,014 of 1,550 candidate items swapped to a studio
  alternate; 164 room scenes removed. The served catalog is **4,664** items: studio_white
  4,030, studio_tinted 634, lifestyle 0. Details are in
  [docs/data/pipeline_report.md](../data/pipeline_report.md).

### Amendment (Phase 5, 2026-12-30): furniture / design-decor allowlist, brand marks, variant collapse (QA3-X01, QA3-X02, UX4-01)

Phase 3 QA and the Phase 4 review still found off-brief items in every stage. They included a
wall clock with 70 near-identical siblings that opened every onboarding deck and filled 22 of
24 recommendation slots, plus a jewellery box, a shower caddy, a blank canvas, a branded photo
frame and a plastic drawer cart. 1,018 of the 4,447 served items shared a display title. One
revision fixes all of these. The scope decision is in docs/DECISIONS_LOG.md ("Phase 5 catalog
revision"). `abo_rules.py` is unchanged, so the Phase 0 survey still reproduces.

- **Allowlist (ingest, `curation.py`).** The served catalog is furniture, lighting, rugs and
  design decor: mirrors, wall art, vases, planters, clocks, candle holders, decorative baskets
  and objects.
  - Whole fine categories out: picture / photo frames, jewellery storage, artificial plants,
    and throw pillows (textiles, consistent with the curtains and bedding this ADR rejects).
  - Thirteen title rules remove utility goods. They match the whole lower-cased title, and the
    guarded ones only fire when the title head names no furniture noun.
  - A "frame" listing whose ABO name describes a picture moves to `wall_art`.
- **Brand marks (dedupe).** SigLIP 2 zero-shot margins over the product prompts: a badge strip of
  warranty / certification seals (≥ 3.75), or a logo / watermark / promo overlay (≥ 2.0,
  outside wall art).
- **Variant collapse (dedupe).** The variant rule joins one design family (brand + title stem) at
  cosine ≥ 0.85, or one model line (brand + model name + fine category) at cosine ≥ 0.88.
- **Family cap.** At most 3 kept items per branded design family and per model line. At most 4
  ingested listings per branded design family, applied before the category caps so the freed
  slots go to other pieces.
- **Onboarding medoids.** Medoids skip any item that shares a family or model line with another
  kept item, or whose nearest kept neighbour has cosine ≥ 0.95.
- **Measured** (stage manifests, run of 2026-12-30): **3,465 served items** (was 4,447). That is
  still inside this ADR's 3k–10k target, with every super-category present: seating 912 /
  tables 629 / decor 606 / lighting 604 / storage 356 / rugs 232 / beds 126 (one-off count over
  the kept items). At most 3 items share a design family or a display title (was 70). 260 items
  share a display title with another (was 1,018). 711 of 3,465 kept items are excluded from the
  medoid pool, leaving 2,321 eligible for k = 48. Details, contact sheets and per-rule counts
  are in [docs/data/pipeline_report.md](../data/pipeline_report.md).
- **Consequence.** Every evaluation number measured on `pv2-6bf62ff330e9` is out of date for the
  new catalog. The next evaluation run uses `pv2-af83dde02a35`.

## References

- J. Collins, S. Goel, K. Deng, A. Luthra, L. Xu, E. Gundogdu, X. Zhang, T. F. Yago Vicente,
  T. Dideriksen, H. Arora, M. Guillaumin, J. Malik. *ABO: Dataset and Benchmarks for Real-World
  3D Object Understanding.* CVPR 2022. https://amazon-berkeley-objects.s3.us-east-1.amazonaws.com/index.html
- CC BY 4.0 legal code: https://creativecommons.org/licenses/by/4.0/legalcode (copy shipped as
  `data/raw/abo/LICENSE-CC-BY-4.0.txt`)
- 3D-FUTURE: https://tianchi.aliyun.com/specials/promotion/alibaba-3d-future ; arXiv:2009.09633
- IKEA ASM: https://ikeaasm.github.io ; IKEA 3D Assembly Dataset: https://github.com/IKEA/IKEA3DAssemblyDataset
- Bonn Furniture Styles: arXiv:1812.03570
- DeepFurniture: arXiv:1911.09299 ; https://huggingface.co/datasets/byliu/DeepFurniture
