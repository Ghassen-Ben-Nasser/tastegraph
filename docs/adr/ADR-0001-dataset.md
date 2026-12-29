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
| Items left after image filtering (whole capped catalog, `--limit 0`) | 6,440 decodable → 5,624 after the non-product filter (−71) and near-duplicate removal (−745) |
| Phase 1 demo slice (`seed --limit 1000`, category-balanced) | 1,000 → 965 (−11 non-product, −24 near-duplicates), pipeline before the Phase 1 review fixes; the clean-clone4 gate run after them (2026-12-29): 1,000 → 976 (−6, −18) |

The last two rows are Phase 1 pipeline measurements:

- Commands: `uv run tastegraph-pipeline project --limit 0` and `make seed`.
- Thresholds and per-stage numbers: [docs/data/pipeline_report.md](../data/pipeline_report.md).
- Every main image in the selection decoded and was at least 128 px on its long edge, so the
  image-quality filter removed 0 items. The losses come from the embedding-based filters.
- 711 of the 745 near-duplicate removals share the brand of the item they duplicate. They are
  mostly the same private-label product listed again under another size or colour.

The full per-type tables are in [docs/data/abo_survey.md](../data/abo_survey.md).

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
