# Pipeline report (Phase 2, Phase 3 dedupe update, Phase 5 catalog revision)

What `tastegraph-pipeline` does to the Amazon Berkeley Objects (ABO) data, which thresholds it
uses, and what came out of the real runs on the **whole capped catalog** (the served catalog
since Phase 2).

- **Run date and machine:** 2026-12-29, Apple M3 Pro (12 cores), macOS 26.0.1, torch 2.16.0
  (MPS), transformers 5.27.1. The machine was shared with other workloads during the run
  (`uptime` load average 15 to 20), so timings are not best case.
- **Source of every number (review ML-5).** Each count names the manifest key or the command it
  came from. Stage manifests live at `data/derived/<stage>/<key16>/manifest.json`. The run
  reported here used these stage keys:

  | Stage | Key (dir) | Code version |
  |---|---|---|
  | ingest | `c58059e1c3b4a7b3` | `ingest/v2` |
  | images | `c2b0464766cfc8cc` | `images/v2` |
  | embed | `cdc64b92f0fde9c2` | `embed/v2` |
  | dedupe | `0eb919d6218c16e2` | `dedupe/v2` |
  | project | `a9aca7b182b72d55` → `projection_version = pv2-a9aca7b182b7` | `project/v2` |
  | eval bundle | `data/derived/eval_bundle/pv2-a9aca7b182b7/` | `bundle/v1` |
  | load | `data/derived/load/<key16>/last_run.json` | `load/v2` |

  Where a number comes from a one-off check over these artifacts instead of a manifest, the
  check is described next to it.
- **Current served catalog (Phase 5, 2026-12-30):** `projection_version = pv2-af83dde02a35`,
  3,465 items. The stage keys are listed in "Phase 5 catalog revision" below. The table above
  is the Phase 2 baseline.
- **Code:** `services/pipeline/src/tastegraph_pipeline/`.
- **Dataset rules:** ADR-0001. Models: ADR-0002. Image storage: ADR-0008.

## Commands

```bash
make seed                                     # fresh clone: downloads ABO if missing, runs every stage on the whole capped catalog, loads DB + media
SEED_LIMIT=1000 make seed                     # a category-balanced 1,000-item slice instead (CI, quick checks)
SEED_ORIGINALS=1 make seed                    # force the originals fetch (errors fatal); default is auto, SEED_ORIGINALS=0 = 256 px only
uv run tastegraph-pipeline seed               # same as make seed, without the download step
uv run tastegraph-pipeline <stage> [--limit N]   # ingest | images | embed | dedupe | project | bundle | load (runs upstream stages as needed)
uv run tastegraph-pipeline originals          # opt-in: fetch originals + encode hi-res variants (no DB)
uv run tastegraph-pipeline load --originals   # load, adding the hi-res variants to item_images.variants
uv run tastegraph-pipeline activate <projection_version>   # serve an older loaded version (rollback)
uv run tastegraph-pipeline bench-embed --model siglip2-base --n 512   # ADR-0002 timing
```

`make seed` runs `infra/scripts/seed.sh`.

- **Default:** the whole capped catalog (`SEED_LIMIT` defaults to `0`). `SEED_LIMIT=N` still
  takes a category-balanced slice.
- **Originals are automatic (review UX2-06):** with `SEED_ORIGINALS` unset, `make seed` passes no
  flag, so the pipeline's auto mode runs (variants from originals on disk; missing ones fetched
  for the full catalog when the bucket answers and the disk guard passes). `SEED_ORIGINALS=1`
  passes `--originals`, `SEED_ORIGINALS=0` passes `--no-originals` (256 px variants only).
- **Download:** if `$TASTEGRAPH_ABO_DIR/listings/metadata/` or `abo-images-small.tar` is
  missing, the script downloads it from the public ABO bucket, by default into
  `TASTEGRAPH_ABO_DIR=data/raw/abo`.
  - It uses `curl -C -` (resume) with `--retry 10 --retry-all-errors` plus 6 outer attempts.
  - It checks the exact size before using a file: 87,480,320 bytes for `abo-listings.tar` and
    3,253,381,120 bytes for `abo-images-small.tar`, both from a `HEAD` on 2026-12-29.
  - From the listings tar it extracts only `listings/` and the licence. The image tar is never
    extracted: it is indexed once and members are read by offset.
- **Load target:** the compose Postgres at `localhost:${POSTGRES_PORT:-5432}`.
- **Media:** `data/media/` (`TASTEGRAPH_MEDIA_BACKEND=local`, served by the API at `/media`), or
  MinIO with `TASTEGRAPH_MEDIA_BACKEND=s3`.

## Phase 5 catalog revision (2026-12-30): allowlist, brand marks, variant collapse (QA3-X01, QA3-X02, UX4-01)

**Problem.** Phase 3 QA found off-brief items at every stage: a jewellery box, a shower caddy, a
blank canvas, a branded photo frame, a throw pillow and a plastic drawer cart. The Phase 4 review
(UX4-01) found that one "12-inch Wall Clock" design had 70 served copies. It opened every
onboarding deck and filled 22 of 24 recommendation slots. On the served `pv2-6bf62ff330e9`
catalog (4,447 items), 1,018 items shared a display title with another item. The scope
decision (what decor is in) is in docs/DECISIONS_LOG.md, "Phase 5 catalog revision".

**Command and run.** `TASTEGRAPH_PIPELINE_WORKERS=6 uv run tastegraph-pipeline bundle`, then
`uv run tastegraph-pipeline seed` against a throwaway pgvector container (both exit 0). The
bundle run took 328 s of wall time: ingest 6.4 s, images 103.7 s, embed 185.2 s (a full
re-embed, because the embed vector cache is keyed on the images stage), dedupe, and project
28.4 s. The seed run took 462.6 s, mostly the originals fetch (218.3 s) and hi-res encoding
(232.7 s). The machine was shared: load average 7 to 17 during the bundle run, up to 36 from
other workloads during the seed.

| Stage | Key (dir) | Code version |
|---|---|---|
| ingest | `160165acd12d09cc` | `ingest/v4` |
| images | `4d5d0191d6175ae8` | `images/v2` (unchanged code) |
| embed | `ffd28754cd40ecd4` | zero-shot prompt set `zeroshot-prompts/v4` |
| dedupe | `c966d4d191919b73` | `dedupe/v5` |
| project | `af83dde02a351a76` → **`projection_version = pv2-af83dde02a35`** | `project/v3` |
| eval bundle | **`data/derived/eval_bundle/pv2-af83dde02a35/`** (51 MB, 3,465 items, 40 personas, format v2 unchanged) | `bundle/v1` |
| hires | `a044ce76622e897a` (3,465 originals → 3,465 encoded, 388,481,674 B of variants) | `hires/v1` |

**Ingest (manifest `curation`, `funnel`).**

- Funnel: 8,265 listings after curation exclusions → 7,449 after max 2 variants → 6,894 after
  the design-family cap (4 per branded family) → 5,965 after the category caps. By
  super-category: seating 1,800, decor 967, lighting 900, tables 900, rugs 600, storage 525,
  beds 273.
- The Phase 2 rules still exclude 419 listings. The new allowlist excludes **841**, by rule:

  | Rule | Excluded |
  |---|---:|
  | `textile_pillow` (fine category pillow) | 249 |
  | `frame_accessory` (frame category, or a frame title with no furniture noun) | 162 |
  | `storage_container` (plastic / fabric bins, organisers, totes, cd racks; woven or wooden baskets stay) | 114 |
  | `laundry_closet` (hangers, garment racks, laundry hampers) | 84 |
  | `bath_shower` (caddies, shower / bath accessories, bath rugs) | 68 |
  | `camping_portable` (camping, zero-gravity, beach chairs) | 56 |
  | `utility_light` (dusk-to-dawn, high-bay, shop / work / grill / path / solar lights) | 29 |
  | `jewelry_storage` (fine category) | 20 |
  | `bag_cart_bed_base` (storage bags, shopping and utility carts, box springs, bed bases) | 16 |
  | `blank_board` (blank canvases, cork / white boards) | 14 |
  | `device_mount` (TV / monitor mounts and stands) | 8 |
  | `kitchen_utility` (dish racks, spice racks) | 7 |
  | `pet_goods` | 6 |
  | `alarm_clock` | 4 |
  | `mat` (floor / door mats) | 2 |
  | `artificial_plant` (fine category) | 1 |
  | `jewelry_makeup` | 1 |

- 27 "frame" listings whose ABO item name describes a picture moved to `wall_art` (counted in
  the 370 category overrides).
- The furniture-noun guard protects listings like "Plastic Stackable Kids Chairs", "Sofa with
  Storage Basket" and "Rolling Kitchen Cart Island". The tests list them in
  `test_phase5_catalog.py` (`ON_BRIEF`).

**Zero-shot brand-mark margins (embed manifest `zeroshot`).** Two SigLIP 2 prompts give a logit
margin over the product kind: `badge_strip` (seals and icons printed along the bottom) and
`logo_overlay` (a badge, logo or promo text added on top). Over the 5,965 ingested items, the
quantiles were badge p50 −1.40 / p90 1.74 / p99 6.38 / p99.9 9.02, and logo p50 −5.10 / p90
−2.51 / p99 0.93 / p99.9 4.21.

**How the thresholds were chosen (contact sheets, kept out of the repo).**

| Rule | Threshold | Contact-sheet evidence |
|---|---|---|
| Badge strip | margin ≥ 3.75 | A sheet sorted by margin showed seal strips down to about 3.77, and none between 3.0 and 3.75. After the run, 24 of 25 random badge removals showed the strip; 1 was doubtful. |
| Logo overlay | margin ≥ 2.0, not wall art | Above 2.0: tracker and promo images, laundry products and gaming-chair logos. Wall art is exempt because lettering is often the art. |
| Variant (same design family) | SigLIP 2 cosine ≥ 0.85 (was the exact display title at ≥ 0.92) | Same-stem pairs at 0.85–0.88 were variants. At 0.80–0.85, distinct designs under generic stems appeared. After the run, the 0.85–0.88 sheet showed the same design in about 18 of 20 pairs, and the 0.88–0.92 sheet nearly all. |
| Variant (same model line) | cosine ≥ 0.88 | Model-line pairs at 0.88–0.92 were variants (finish / size). At 0.85–0.88, different configurations were mixed in. |
| Family cap | 3 kept per branded design family / model line; 4 ingested per branded family | Clock sheet: printed dials have cosines as low as unrelated products, so a cosine cannot separate them. |
| Medoid eligibility | no family / model-line sibling, nearest kept neighbour cosine < 0.95 | 0.92 excluded 1,721 items on the first run, too many for k = 48 coverage. 0.95 matches the Phase 3 band where the same design still showed up. |

**Dedupe (manifest).** 5,965 in → **3,465 kept**. Removed, by reason:

| Reason | Removed |
|---|---:|
| `variant` (design family ≥ 0.85 or model line ≥ 0.88) | 1,274 |
| `near_duplicate` (cosine ≥ 0.92) | 871 |
| `lifestyle_photo` | 156 |
| `brand_mark` (107 badge strips, 7 logos) | 114 |
| `near_duplicate_phash` | 53 |
| `family_cap` | 16 |
| `non_product_shot` | 16 |

- Duplicate pairs: 4,412 in total (1,597 strict, 104 pHash, 2,711 variant).
- After dedupe: at most 3 items per design family, per branded design family and per display
  title (was 70). **260 items** share a display title with another (was 1,018).
- Photo kinds: studio_white 2,942, studio_tinted 523. Image source: main 2,939, alternate 526.
- Kept per super-category (one-off count over `kept.json`): seating 912, tables 629, decor 606,
  lighting 604, storage 356, rugs 232, beds 126. Clocks fell from 99 to 24 (one-off count).
- The QA3-X01 title probes (case-insensitive substring over the kept titles, one-off count) are
  "Wall Clock" 19 (was 96), "Picture Frame" 0 (was 34), "Shower" 0 (was 8), "Jewelry" 2 (was
  7), "Blank" 0 (was 6). The two "Jewelry" hits are standing and locking jewellery armoires,
  which are furniture.
- Medoid exclusions (`medoid_exclusions.json`): 711 (452 for a family / model-line sibling, 259
  for a nearest neighbour ≥ 0.95).

**Project (manifest).** k = 48 medoids per space, from the 2,321 eligible items (studio_white and
not excluded). Cluster sizes (min / median / max): SigLIP 2 8 / 66 / 218, DINOv2 2 / 59.5 /
250, hybrid 5 / 50.5 / 253.

**Load and API check (throwaway Postgres, 2026-12-30).**

- `seed` loaded 3,465 items, 3,465 item images, 10,395 embeddings, 9 projections and 31,185
  projection points (`last_run.json`).
  - Media: 3,580 objects uploaded, 16,962 skipped as already present (content-addressed).
  - Originals: 3,144 were already on disk. 321 were fetched (144,107,910 B); the disk guard
    passed.
- The API (`tastegraph-api` against that database) answered `/v1/ready` with `ready`, and the
  three catalogs loaded with 3,465 items each.
  - `/v1/catalog/map` serves `pv2-af83dde02a35` with 3,465 ids. `/v1/items/{id}` lists 6 image
    variants, and the image URL returns 200 `image/webp`.
  - An onboarding swipe deck of 10 had 10 distinct design families across 10 categories, with
    no medoid-excluded item in 8 decks.
  - A session that liked only decor got 24 recommendations with 0 clocks and at most 1 item per
    design family and per title.
  - The container and the API process were removed after the check.

**Consequences.**

- The catalog changed, so every eval number measured on `pv2-6bf62ff330e9` is out of date. The
  next pre-registered eval run uses `data/derived/eval_bundle/pv2-af83dde02a35/`.
- The main database needs a re-seed (`make seed`) to serve the new catalog.

## Phase 3 run (2026-12-30): visible near-duplicates (UX2-17-dup-visible)

**Problem.** Lists still showed near-identical products side by side: the same design in
another size, colour or listing. The strict duplicate rule fired only at SigLIP 2 cosine
≥ 0.98.

**How the threshold was chosen (contact sheets).**

- Every pair of the 4,664 served items was scored with SigLIP 2 base and DINOv2 base cosine. A
  one-off script outside the repo did this from the cached `embed/3c3085cf738f432f` vectors and
  the `dedupe/30b5f6b9e3eade06` kept list.
- Kept pairs at SigLIP 2 cosine ≥ c: 0.97 → 81, 0.96 → 273, 0.95 → 592, 0.94 → 1,132,
  0.92 → 3,411.
- For each band, a contact sheet showed 18 random pairs (seed 0) with titles. I labelled
  each pair "same design" or "distinct design":

  | SigLIP 2 cosine band | Pairs in band | Same design among the 18 shown |
  |---|---:|---:|
  | 0.97–0.98 | 81 | 18 |
  | 0.96–0.97 | 186 | 14 |
  | 0.95–0.96 | 327 | 6 |
  | 0.94–0.95 | 526 | not labelled (below the chosen cut) |
  | 0.92–0.94 | 2,263 | not labelled |

- DINOv2 cosine did not separate the labels. Same-design pairs ranged from 0.67 to 0.99, and
  distinct pairs from 0.76 to 0.97.
- **Decision:** `COSINE_STRICT = 0.96`, down from 0.98. Below 0.96, distinct designs are the
  majority. `dedupe/v4`; regression test `services/pipeline/tests/test_phase3_dedupe.py`.

**Effect (the catalog changed, so the bundle was regenerated).** Command:
`uv run tastegraph-pipeline bundle`, 1 m 31 s wall; upstream stages were cache hits.

| Stage | Key (dir) | Result (stage log line) |
|---|---|---|
| dedupe | `be35e4fd474dcfa7` | **4,447 kept** (was 4,664). Removed: 38 non-product, 164 room scenes, 1,014 near-duplicate (was 406), 51 pHash near-duplicate (was 205), 667 variants (was 904). Photo kinds: studio_white 3,847, studio_tinted 600 |
| project | `6bf62ff330e9…` | `projection_version = pv2-6bf62ff330e9` (72.7 s) |
| eval bundle | `eval_bundle/pv2-6bf62ff330e9/` | 4,447 items, 40 personas |

- Net effect: 217 more items removed. Rule codes are reassigned, not added: the strict rule
  takes precedence, so pairs that pHash or variant used to catch now carry the strict code.
- **Not run here:** `make seed` (Postgres load) and the `originals` step for the new selection.
  The selection is a subset of the previous one, so every original is already on disk. The
  next `make seed` builds the 512 / 1024 px variants for it without fetching anything.

## Second fixer pass run (2026-12-30): studio alternates, room scenes out, more curation

Run after the second fixer pass on UX2-07 / UX2-17 (`ingest/v3` with two new curation rules
and the title punctuation fix, `images/v3` studio alternates, `dedupe/v3` room-scene
exclusion). Commands, in the main tree with the shared caches:

```bash
uv run tastegraph-pipeline bundle      # ingest -> images -> embed -> dedupe -> project -> bundle, 5 m 28 s
uv run tastegraph-pipeline originals   # fetch the new selection's originals + 512/1024 variants, 13 m 6 s
```

| Stage | Key (dir) | Result (stage log line / manifest) |
|---|---|---|
| ingest | `61b8f3a5ad8b6cd9` | 6,381 items: seating 1,800, decor 1,200, lighting 900, tables 900, storage 683, rugs 600, beds 298; 6,238 have at least one usable `other_image_id` |
| images | `7e4314140bcde140` | 6,381 in, 6,381 kept (100.4 s, of which 74.5 s for the alternates); 5,392 served images have a white border |
| embed | `3c3085cf738f432f` | 6,381 × 4 spaces (200.1 s; the swapped images are new to the vector cache) |
| dedupe | `30b5f6b9e3eade06` | **4,664 kept**: 38 non-product, **164 room scenes**, 406 near-duplicate, 205 pHash near-duplicate, 904 variants; photo kinds studio_white 4,030 / studio_tinted 634 / lifestyle 0; 717 served items show a studio alternate |
| project | `9554f8297ba54035` | `projection_version = pv2-9554f8297ba5` |
| eval bundle | `eval_bundle/pv2-9554f8297ba5/` | 4,664 items, 40 personas |
| originals + hires | `hires/1138c58c52f7ae1b` | 4,664 planned (1,821,322,164 bytes); 3,796 already on disk, 868 fetched (365,037,337 bytes, 414 s); 4,664 of 4,664 encoded at 512 / 1024 px (552,738,173 bytes) |

**Curation (ingest manifest `curation`).** 419 listings excluded (it was 374): cushion / cover
169, bedding 77, string lights 68, **sleeping pillows 36** (`bed_pillow`), security lights 25,
bulbs 19, night lights 16, **device stands and holders 9** (`device_holder`). A one-off pass of
the two new rules over every candidate listing printed each title they exclude (49 pillow and
10 stand listings before the ingest dedupe steps, 35 and 7 distinct titles). Every one was a bed / sleeping pillow, an
airbed, a duct insulator pillow, a phone / monitor / speaker / desktop stand, a disc holder or
a toilet-brush holder. No throw pillow, pillow-top piece, TV / plant / night stand matched.
Titles lose leading punctuation ("] Eono Smartphone Stand Holder" → "Eono Smartphone Stand
Holder", review UX2-17).

**Studio alternates (images manifest `alternates`).** Of 6,381 ingested items:

| Step | Count |
|---|---:|
| main image not white-bordered, with alternates | 1,976 |
| … of which the main is a room scene / tinted (`photo_kind` of the main) | 844 / 1,132 |
| … that want an alternate (every room scene; tinted outside wall art, frames, clocks) | 1,550 |
| alternates read / with a white border / scored by the SigLIP 2 zero-shot prompts | 6,702 / 2,234 / 2,486 rows |
| **swapped to a studio alternate** (ABO position 0-7: 350, 271, 193, 107, 61, 21, 7, 4) | **1,014** |
| no alternate passes (`top_kind == product`, `p_non_product < 0.5`, `p_scene < 0.3`) | 536 |

Choosing the rule (contact sheets over the 1,487 non-white items of the previous served
catalog, scratch script): 1,102 had at least one white-bordered alternate, but taking the first
one blindly put scale-figure diagrams, dimension drawings and feature infographics on both
random sheets of 48. With the zero-shot check, 878 of the 1,487 got an alternate, and two random sheets
of 48 showed product shots (a few with small badge icons, one leg detail). The rejected band was
mostly diagrams, plus some false rejects of real products (kept on the main photo instead).

**Room scenes out of the served catalog (dedupe).** `photo_kind` now also calls a non-white shot
(border < 50% white) with `p_scene ≥ 0.05` a room scene, outside wall art, frames and clocks. On
the previous catalog every such item was a rug on a floor, a cabinet against a wall or a
kitchen rack (sheet of the 7 items in the 0.01-0.1 band: the 5 above 0.05 were rooms, the 2
below were studio shots). After the swap, 189 items are still room scenes; 164 of them are
removed as `lifestyle_photo` (rug 88, table 20, cabinet 18, bed 16, dresser 6, chair 4,
shelving 4, sofa 2), the rest were already removed as duplicates. The 634 `studio_tinted` items
that stay are near-white studio shots and art that fills the frame (random sheet of 48).

**Effect on the served catalog.** 4,819 → 4,664 items; 4,174 items are in both. The items
from the review are gone or fixed: the three "Eono Smartphone Stand Holder" listings, the three
bed pillows filed under bed and the therapy pillow are excluded at ingest. The "Aquilla ...
Bed" room scene is removed (`lifestyle_photo`). The "Modern Ombre Wool Rug" now shows its
studio alternate, which is byte-identical to another listing's photo, so dedupe removes it as a
near-duplicate. The six other "Aquilla" pieces show white-background alternates.

## Phase 2 review fixes run (2026-12-30): curation and per-space bundle

Run after the review fixes UX2-07, UX2-24 (`curation.py`, `ingest/v3`) and MLR-01 (per-space
arrays, `eval_bundle/v2`). It ran in a scratch derived dir, so the shared
`data/derived/eval_bundle/` did not change while other runs were using it. Embedding vectors
came from the shared per-image cache. Command:

```bash
TASTEGRAPH_DERIVED_DIR=<scratch>/derived uv run tastegraph-pipeline bundle --limit 0
```

| Stage | Key (dir) | Result (stage log line / manifest) |
|---|---|---|
| ingest | `8c8386d6ee787a8d` | 6,403 items: seating 1,800, decor 1,200, lighting 900, tables 900, storage 686, rugs 600, beds 317 |
| images | `7b15e3f730ccb8e5` | 6,403 in, 6,403 kept |
| embed | `6599c788635aaf40` | 6,403 × 4 spaces (253.8 s, mostly the new images) |
| dedupe | `3481259b9ac17cc5` | **4,844 kept**: 38 non-product, 338 near-duplicate, 229 pHash near-duplicate, 954 variants; photo kinds studio_white 3,344 / studio_tinted 994 / lifestyle 506 |
| project | `a19dc5c237fac334` | `projection_version = pv2-a19dc5c237fa` |
| eval bundle | `eval_bundle/pv2-a19dc5c237fa/` | 4,844 items, 40 personas, per-space arrays for siglip2 / dinov2 / hybrid (48 clusters each) |

**Curation (ingest manifest `curation`).** 338 listings were excluded after dedupe steps 1-3,
before the family cap: cushion / cover 169, bedding 61, string lights 57, security / flood /
work lights 25, night lights 16, light bulbs 10. Across the whole funnel, 347 categories were
overridden. 248 of the overrides are in the 6,403 capped items (`curation_in_final`) and 183 in
the 4,844 served items (one-off count of `category_source` over `items.jsonl`). The most
frequent pairs are chair → sofa 59 (sectionals typed `CHAIR`), cabinet → media_console 26,
shelving → rack 26, ottoman → chair 26, chair → ottoman 26 and ottoman → stool 10 ("Teak Bar
Stool"). The new funnel step, `after_curation_exclusions` = 9,187, sits between
`unique_main_image_id` 9,525 and `after_max_2_variants_per_family` 8,275. The ADR-0001 survey
steps up to `unique_main_image_id` are unchanged.

Effect on the previously served catalog (the 4,872 items of dedupe `0eb919d6218c16e2`, one-off
check with the final rules): 174 items would be excluded. That is cushion / cover 77, string
lights 37, bedding 26, security lights 15, light bulbs 10 and night lights 9. By photo kind,
138 are studio_white, 29 studio_tinted and 7 lifestyle. A further 182 items would get another
wall label. The served set moved more than those 174, because the category caps re-draw their
seeded sample once members leave: 3,730 of the 4,844 new items were also in the old 4,872, and
1,114 are new.

Known limits of the rules: "Hardwood Cushion Storage Box" (a deck box) is excluded with the
cushions. At the time of this run, lifestyle and studio_tinted photos were still in the
catalog; the second fixer pass (section above) swaps them for studio alternates or removes room
scenes in the pipeline, with no `CatalogView` change.

**Per-space bundle geometry (review MLR-01).** Each space now has its own clusters, medoids and
map in `bundle.npz`. The spaces really differ (one-off `numpy` / scikit-learn check on the
bundle):

| Pair | Shared medoids (of 48) | Adjusted Rand index of the cluster labels |
|---|---:|---:|
| siglip2 / hybrid | 5 | 0.3424 |
| dinov2 / hybrid | 8 | 0.4309 |
| siglip2 / dinov2 | 3 | 0.3142 |

So before this fix, a siglip2 or dinov2 run used hybrid coverage that shares 5 or 8 of its 48
medoids with the space's own medoids. The shared `cluster` / `medoid_indices` / `umap_xy` stay
equal to the hybrid ones (checked), so format-v1 readers see no change. `bundle.npz` is
73,756,476 bytes.

**Originals for the new selection** (`python3 -I scripts/originals/fetch_selected.py --items
<selection of the 4,844> --source objects --workers 16 --dry-run`, 49.6 s): 4,844 planned,
2,260,605,696 bytes. 3,730 images (1,764,901,072 bytes) are already on disk and 495,704,624
bytes would be downloaded. Not fetched in this run.

The tables below are the 2026-12-29 run (4,872 items) and are kept as recorded. They are
superseded for the served catalog once the fixes above are seeded.

## Whole-catalog run (Phase 2)

The run below used a throwaway pgvector Postgres and MinIO (S3 backend). Command:

```bash
TASTEGRAPH_DATABASE_URL=postgresql://…@localhost:55520/tastegraph TASTEGRAPH_MEDIA_BACKEND=s3 \
TASTEGRAPH_S3_ENDPOINT_URL=http://localhost:59520 … uv run tastegraph-pipeline seed --no-originals
```

Counts per stage:

| Stage | In | Out | Removed | Source |
|---|---:|---:|---|---|
| ingest | 147,702 listings | 6,440 items | see the funnel below | ingest manifest `funnel` |
| images | 6,440 | 6,440 | 0 rejected | images manifest `n_kept`, `rejected_by_reason` |
| embed | 6,440 | 6,440 × 4 spaces | — | embed manifest `n_items`, `models`, `hybrid` |
| dedupe | 6,440 | **4,872** | 45 non-product, 353 near-duplicate, 228 pHash near-duplicate, 942 variants | dedupe manifest `n_removed_by_reason`, `n_kept` |
| project | 4,872 | 3 served spaces × (PCA, UMAP, k-medoids) | — | project manifest `models[*].n_items` |
| eval bundle | 4,872 | 4 spaces + 40 personas | — | bundle `manifest.json` `counts` |
| load | 4,872 | DB rows and media below | — | load `last_run.json` |

Timings of that run (seconds, from each stage's log line). Upstream stages were cache hits:
ingest, images and embed show 0.0 to 0.1 s here, and their computed times are in their sections.

| dedupe | project | eval bundle | load (migrate / media / db) | whole `seed` |
|---:|---:|---:|---|---:|
| 2.2 | 24.8 | 5.9 | 44.5 (1.03 / 24.45 / 18.63) | 78.2 (`real` 1m19.9s) |

Fresh computed times: ingest 8.8 s (ingest manifest `seconds`), images 38.5 s (log line; the
manifest has 36.73 s processing and 1.63 s reading), embed about 8 min (three models; see
section 3).

## Stages, caching and idempotency

Every stage writes to `data/derived/<stage>/<key[:16]>/`. Its `manifest.json` is written last, so
a directory without a manifest is an interrupted run and is recomputed.

- The cache key is `sha256(stage, CODE_VERSION, params, upstream keys)`.
- `CODE_VERSION` includes a digest of the stage's source files, so a code change invalidates
  that stage and everything downstream of it.
- Inputs are fingerprinted by size and by the first and last MiB.
- Per-model image vectors are cached separately (`data/derived/embed_vectors/<model>/<key16>/`),
  keyed on the model spec, the embedder code and the images stage. A zero-shot prompt change
  therefore re-runs the text tower only (7.3 s on the whole catalog), not the three networks.
- The `load` stage is not cached. It is an idempotent upsert, so re-running it is always safe.

| Stage | Reads | Writes |
|---|---|---|
| ingest | listings `*.json.gz`, the tar index | `items.jsonl` (normalised items), funnel and coverage counts |
| images | tar members (by offset) | `images.jsonl`, `rejected.jsonl`, `src/<image_id>.jpg`, `media/img/<sha16>/256.{avif,webp}` |
| embed | thumbnails' source images | `ids.json`, `<model>.npy` and `hybrid.npy` (float32, L2-normalised), `zeroshot.json` |
| dedupe | images + embeddings + items | `kept.json`, `removed.jsonl` (with reason and leader), `photo.json` (photo tag) |
| project | served embeddings + kept ids + items | `<model>.npz` (PCA, UMAP, k-medoids), `clusters_<model>.json`, `projection_version` |
| eval bundle | embed + dedupe + project + ingest | `data/derived/eval_bundle/<projection_version>/` (see section 6) |
| originals (opt-in) | kept ids, ABO per-image objects | `data/raw/abo_originals/original/…`, `data/derived/hires/<key16>/` (512/1024 variants) |
| load | all of the above | Postgres rows and media objects; `data/derived/load/<key16>/last_run.json` |

## 1. ingest

- The ADR-0001 rules live in `tastegraph_pipeline/abo_rules.py`. `scripts/survey/abo_survey.py`
  imports them.
- Normalisation (`normalize.py`, `ingest/v2`):
  - **Display title v2 (review UX-08).** The store prefix and the brand are removed, then the
    title is split into segments at commas and dashes. The earliest segment that names a
    product noun is kept (the wordiest segment otherwise). A trailing colour that equals the
    item's colour is stripped. Dimensions and pack sizes are removed. Over the word budget, a
    trailing "with / for / made of …" clause is cut. The result is at most 60 characters.
    - Examples (ingest `items.jsonl`, `item_name` → `title`):
      "Amazon Basics - 5'X8' Plush Diamond Trellis Shag Rug, Ivory" → "Plush Diamond Trellis Shag
      Rug"; "Amazon Brand – Stone & Beam Floral Wool Area Rug, 5 x 8 Foot, Blue" → "Floral Wool Area
      Rug"; "Amazon Brand – Rivet Olander Mid-Century Modern Recliner Chair with a Swivel Base,
      31.1"W, …" → "Olander Mid-Century Modern Recliner Chair".
    - Whole catalog: p50 5 words and 35 characters, at most 11 words and 60 characters, no empty
      titles (one-off check over `items.jsonl`). Against the Phase 1 rule, v2 changed 1,101 of
      the 6,440 titles (one-off comparison on the Phase 1 artifacts, same 6,440 items).
  - Brand canonicalisation (Amazon Basics, Solimo, …), colour (grey/gray merged), material
    bucket, style bucket, fine category: unchanged from Phase 1.
- **Id allow-lists (review SEC-09, relaxed in Phase 2).** `item_id` must match
  `[A-Za-z0-9]{1,32}`. `main_image_id` now has its own allow-list, `[A-Za-z0-9+_-]{1,64}`: ABO
  image ids contain `+`. The Phase 1 rule applied the item-id pattern to both and silently
  dropped 17,226 listings overall (`with_safe_ids` 9,557 of 10,826 candidates; 6,329 instead of
  6,440 capped items; ingest manifest of the run before the fix). Both ids are still validated
  before they reach a path or a key.

Funnel (ingest manifest `funnel`, `--limit 0 --seed 0`). It matches the ADR-0001 survey exactly:

| Step | Count |
|---|---:|
| Listings | 147,702 |
| Candidate listings | 12,450 |
| English name | 10,909 |
| Main image | 10,826 |
| Safe ids (SEC-09) | 10,826 |
| Unique item_id | 10,810 |
| Unique main image | 9,525 |
| ≤ 2 variants per family | 8,546 |
| Main image present in images-small | 8,546 |
| Category caps (= the `--limit 0` catalog) | 6,440 |

Per super-category (ingest manifest `per_super_category`): seating 1,800, decor 1,200,
lighting 900, tables 900, storage 686, rugs 600, beds 354. Attribute coverage (ingest manifest
`attribute_coverage`, 6,440 items): brand 0.959, colour 0.5158, material 0.5486, style 0.2523.

Timing: 8.8 s computed (ingest manifest `seconds`), with the cached tar index of 398,474
members; 0.1 s when cached.

## 2. images

- **Rejection rules:** undecodable sources, sources under 1,024 bytes, long edge under 128 px,
  and a decompression-bomb guard.
- **Variants:** 256 px AVIF q60 and WebP q82, keyed `img/{sha256(source)[:16]}/{w}.{fmt}`
  (content-addressed, served `Cache-Control: public, max-age=31536000, immutable`). They stay
  the fallback for every item; the opt-in originals step adds 512 and 1024 (section 7).
- **Padding:** white square, or the median border colour when the background is not white.
- **Placeholder (review UX-13, `images/v2`):** a **12 px lossless** WebP data URL. The Phase 1
  16 px q40 lossy placeholder showed chroma noise when the UI scaled it up. Measured on 400
  catalog images (one-off script over the images stage sources): v1 16 px q40 p50 114 bytes
  (175 characters); 16 px lossless p50 350 bytes (491 characters); 16 px q80 p50 161 bytes;
  **12 px lossless p50 241 bytes (345 characters), chosen**.
- **pHash:** 64-bit (DCT 32 → 8×8, median threshold).
- **Background whiteness:** the fraction of border pixels with all channels ≥ 235; white means
  ≥ 0.9.

Whole capped catalog (images manifest):

| Measure | Value |
|---|---|
| Kept / rejected | 6,440 / 0 |
| Source long edge | 256 for every image (ABO small set) |
| Source short edge | min 23, p05 143, p50 256 |
| AVIF bytes per thumbnail | p50 3,377.5, mean 4,382.7, total 28,224,751 |
| WebP bytes per thumbnail | p50 3,908, mean 5,466.9, total 35,206,894 |
| Blur data URL length | p50 335, p95 519, max 643 characters |
| Encode ms/image (11 workers) | AVIF p50 34.98, WebP p50 7.87, blur p50 3.63 |
| White background (≥ 0.9) | 4,389 / 6,440; `bg_white_fraction` p50 0.9523 |
| Stage time | 36.73 s processing + 1.63 s reading |

## 3. embed

Four spaces, all float32 and L2-normalised (asserted within 1e-4 of unit norm):

| Space (`name`) | Model | dim | Served | `model_version` |
|---|---|---:|---|---|
| `siglip2-base` | `google/siglip2-base-patch16-256` @ `3f9f96cb90da…` | 768 | yes | `3f9f96cb90da+pad-white-square/v1` |
| `dinov2-base` | `facebook/dinov2-base` @ `f9e44c814b77…`, CLS (`pooler_output`) | 768 | yes | `f9e44c814b77+pad-white-square/v1` |
| `hybrid` (default) | `hybrid:siglip2+dinov2`, `[√w·s ; √(1−w)·d]`, `w = 0.5` | 1,536 | yes | `w=0.50+3f9f96cb90da+f9e44c814b77+pad-white-square/v1` |
| `clip-heldout` | `laion/CLIP-ViT-B-32-laion2B-s34B-b79K` @ `1a25a446712b…` | 512 | **no** (eval bundle only) | `1a25a446712b+pad-white-square/v1` |

- **Hybrid.** Each part is already unit-norm, so the concatenation has norm 1 and its cosine is
  exactly `w·cos_siglip + (1 − w)·cos_dino`. It is still re-normalised (float round-off).
  `w = 0.5` is the served default until the ADR-0002 ablation on tuning users picks `w`.
- **Held-out CLIP.** The load stage refuses any space whose spec says `served: false`
  (`NotServedError`), so CLIP never reaches Postgres (checked on the run: the `embeddings` table
  has exactly the three served models, 4,872 rows each).

Timings, whole catalog (embed manifest `models[*]`; ADR-0002 has the `bench-embed` table):

| Space | Steady ms/image | Total s | Model load s |
|---|---:|---:|---:|
| SigLIP 2 | 15.07 | 118.3 | 7.6 |
| DINOv2 | 15.94 | 118.1 | 2.6 |
| CLIP B/32 | 2.62 | 29.4 | 213.0 (includes the first download of the weights) |
| hybrid | — | 0.13 | — |

Pairwise cosine on a 2,000-item sample (embed manifest `hybrid.pairwise_cosine`): SigLIP 2 mean
0.5996 / std 0.0803; DINOv2 0.1512 / 0.1476; hybrid 0.3754 / 0.1044. The interpretation is in
ADR-0002.

### Zero-shot product-shot score (reviews ML-6, UX-09)

The SigLIP 2 text tower scores every image against a prompt set (`zeroshot-prompts/v3`, scoring
`class-mean-logit/v2`; code and rationale in `zeroshot.py`).

- **Kinds:** `product` (4 prompts), `room_scene` (2), `option_grid` (2), `placeholder` (2),
  `logo` (1), `dimension_drawing` (1), `material_swatch` (1).
- **ML-6, no dependence on prompt counts.** Each kind's logit is the *mean* of its prompts'
  logits (`logit_scale` 112.9012 applied to the cosines). Then:
  - `p_non_product = sigmoid(max over non-product kinds − max(product, room_scene))`;
  - `p_scene = sigmoid(room_scene − product)`.
  Adding paraphrases of a kind leaves its score unchanged in expectation, and a kind that does
  not match cannot raise the score (unit tests in `tests/test_phase2.py`).
- **Why v3.** Contact sheets of the first Phase 2 score, which counted `room_scene` as
  non-product and used generic "diagram" and "person" prompts, showed that its ≥ 0.9 band (262
  items) was mostly real products photographed in a room, plus wall art of people. A room
  scene shows the product, so it is now on the product side and handled by the photo tag
  (dedupe, below).

Distribution on the whole catalog (embed manifest `zeroshot`; dedupe manifest `diagnostics`):

| `p_non_product` ≥ | 0.5 | 0.7 | 0.8 | 0.9 | 0.95 | 0.98 |
|---|---:|---:|---:|---:|---:|---:|
| Items | 485 | 237 | 165 | 99 | 68 | 42 |

| `p_scene` ≥ | 0.15 | 0.3 | 0.5 | 0.7 | 0.9 |
|---|---:|---:|---:|---:|---:|
| Items | 906 | 778 | 600 | 377 | 127 |

## 4. dedupe

Three steps, in this order (`dedupe/v2`; the stage docstring has the full rules).

1. **Non-product filter.** Remove an item when `p_non_product ≥ 0.95`, except in the
   flat-graphic categories `wall_art`, `frame` and `clock`.
   - Contact sheets per band: outside the flat-graphic categories, the ≥ 0.95 band was option
     grids (sofa configuration sheets), "Image Coming Soon" placeholders and logos. The
     0.8–0.95 band still held real products (beds, rugs and multipacks of lamps).
   - Inside the flat-graphic categories, most high scores were real prints, frames and clocks:
     for them the product *is* a flat graphic, and zero-shot cannot tell a print from a
     placeholder. 23 items at ≥ 0.95 were exempt for that reason (dedupe manifest
     `diagnostics.non_product_exempt_at_threshold`).
   - Removed: 45 (dedupe manifest `n_removed_non_product`).
2. **Duplicate relation.** Two items are duplicates when
   - their SigLIP 2 cosine is ≥ 0.98 (`near_duplicate`); or
   - their pHash Hamming distance is ≤ 4 *and* their cosine is ≥ 0.95 (`near_duplicate_phash`); or
   - **variants (review UX-08):** they have the same canonical brand and the same display-title
     key (`normalize.variant_key`) *and* a cosine ≥ 0.92 (`variant`). Contact sheets of
     same-brand, same-title pairs: the 0.92–0.95 band was all colour or size variants of one
     product; the 0.88–0.92 band mixed in distinct designs (Solimo wall clocks).

   Pairs (dedupe manifest `duplicate_pairs_by_rule`): 2,765 in all, 638 strict, 409 pHash,
   1,718 variant.
3. **Leader dedupe (review ML-4).** Items are visited in priority order: white-background shot
   first, then lower `p_non_product`, then item id. An item that is a duplicate of an already
   kept leader is removed and attributed to its most similar leader; otherwise it is kept and
   becomes a leader. Every removal is justified by a direct duplicate relation with a kept item,
   so there is no chaining `a ~ b ~ c`.
   - Check over the stage artifacts (one-off script: same filter, same duplicate relation,
     `scipy.sparse.csgraph.connected_components` for the Phase 1 union-find):

     | Relation | Union-find removes | Leader removes | Largest component |
     |---|---:|---:|---:|
     | strict + pHash only (the Phase 1 rules) | 745 | 676 | 24 |
     | + variants (Phase 2) | 1,756 | **1,523** | 62 |

     The leader result reproduces the stage's own count (dedupe manifest
     `n_removed_near_duplicate` 1,523).

**Photo tag (review UX-09): tag, not filter.** Every kept item gets `photo_kind`:

- `lifestyle` when `p_scene ≥ 0.3`;
- else `studio_white` when the border is white (`bg_white_fraction ≥ 0.9`);
- else `studio_tinted`.

Contact sheets: the `p_scene` 0.3–0.5 band was almost all in-room shots; below 0.3 studio
cut-outs start to appear (an armchair at 0.28, a sofa at 0.21). Counts in the kept catalog
(dedupe manifest `photo_kind_counts`): studio_white 3,342, studio_tinted 1,017, lifestyle 513.

- The tag is stored in `items.attributes.photo` (`photo_kind`, `p_scene`, `bg_white_fraction`).
  The UI can skip the multiply blend for non-white shots.
- Only `studio_white` items may become k-medoids medoids, that is the onboarding coverage set
  (project manifest `kmedoids_eligible_items` 3,342).
- Lifestyle shots are not removed: they are real products and a fair share of the catalog
  (rugs especially are mostly shot on a floor). The decision is in `docs/DECISIONS_LOG.md`.

| Measure (dedupe manifest) | Value |
|---|---:|
| Input | 6,440 |
| Removed as non-product | 45 |
| Removed as near-duplicate (cosine) / (pHash + cosine) / variant | 353 / 228 / 942 |
| **Kept** | **4,872** |
| Nearest-neighbour cosine p50 / p90 / p99 | 0.9443 / 0.9836 / 0.9999 |
| Pairs with cosine ≥ 0.92 / 0.95 / 0.98 | 11,083 / 3,247 / 638 |
| Pairs with pHash ≤ 0 / 4 | 277 / 1,999 |

The Phase 1 brief expected about 5.6k kept items. That figure predates the variant collapse,
which removes 942 more.

## 5. project

Per served space (`siglip2-base`, `dinov2-base`, `hybrid`; the held-out CLIP is never projected):

- **PCA:** 64 dimensions by SVD, with the component sign fixed deterministically.
- **UMAP:** cosine metric, `n_neighbors` 15, `min_dist` 0.1, fixed seed, `n_jobs` 1
  (deterministic), `compatibility_layout=True`. The output is scaled to the unit square.
- **k-medoids:** k = 48 on cosine distance, k-medoids++ seeding, then alternating updates. Only
  `studio_white` items are eligible as medoids (UX-09).
- **Cluster summaries** (`clusters_<model>.json`, also in the `kmedoids` projection artifact as
  `clusters`): per cluster its size, medoid item, UMAP centroid, the top 3 values of category,
  material, colour and style with their shares, and a label. The label joins the style, colour
  and material values that reach a 0.4 share, then the top category: for example
  "fabric · rug" (275 items, 88 % rugs, 43 % fabric) or "metal · light fixture" (246).
  In the hybrid space, 32 labels have one part, 14 have two and 2 have three.
- `projection_version = pv2-<project key[:12]>`.

| Measure (project manifest) | SigLIP 2 | DINOv2 | hybrid |
|---|---:|---:|---:|
| Items | 4,872 | 4,872 | 4,872 |
| PCA 64 explained variance (sum of ratios) | 0.7064 | 0.6945 | 0.6495 |
| k-medoids iterations / mean cosine distance to medoid | 5 / 0.203 | 4 / 0.3767 | 6 / 0.313 |
| Cluster size min / median / max | 8 / 89.5 / 373 | 4 / 90.5 / 433 | 9 / 65.5 / 316 |
| Seconds: PCA / UMAP / k-medoids | 0.33 / 8.92 / 0.36 | 0.43 / 5.94 / 0.22 | 1.73 / 6.28 / 0.51 |

## 6. eval bundle

**Since the review fix MLR-01 (`eval_bundle/v2`):** `bundle.npz` also has `cluster_<space>`,
`medoid_indices_<space>` and `umap_xy_<space>` for `siglip2`, `dinov2` and `hybrid`, from each
space's own k-medoids and UMAP. `manifest.json` lists them in `per_space_arrays`, and their
cluster counts in `per_space_clusters`. The installed `tastegraph_eval.bundle` (format version
1) does not validate these extras yet, so the pipeline adds them to `bundle.npz` right after
`write_bundle`. A reused bundle that lacks them is rewritten. `EvalBundle.catalog_view(space)`
still reads the shared hybrid arrays until the eval package switches to the per-space ones (eval
owner).

`uv run tastegraph-pipeline bundle` (also part of `seed`) writes
`data/derived/eval_bundle/<projection_version>/` in the format owned by
`tastegraph_eval.bundle` (format version 1), through its `write_bundle`.

- `bundle.npz`: `ids` (item id ascending, the same order as the API's `CatalogView`),
  `emb_siglip2` (4,872 × 768), `emb_dinov2` (4,872 × 768), `emb_hybrid` (4,872 × 1,536),
  `emb_clip_heldout` (4,872 × 512), `cluster` (hybrid k-medoids labels). Extras:
  `reduced_<space>` (PCA 64) for the three served spaces, `medoid_indices` (48) and `umap_xy`
  of the hybrid space, and `persona_text_emb` (40 × 512, CLIP text tower, in
  `tastegraph_eval.personas.load_personas()` order).
- Every embedding array is float32 with max |‖v‖ − 1| = 1e-7 (one-off check with `numpy` on the
  written file).
- `attributes.json`: per item `category`, `super_category`, `material_bucket`, `color`, `style`,
  `brand`, `display_name`.
- `manifest.json`: models (with revisions and `served` flags), the hybrid `w` and parts,
  `served_default` and `cluster_space` = `hybrid`, the stage keys, and `counts`: 4,872 items,
  48 clusters, 40 personas, attribute coverage (brand 0.9514, colour 0.4918, material 0.533,
  style 0.2455) and photo kinds.
- Sizes: `bundle.npz` 73,944,904 bytes, `attributes.json` 925,294 bytes.
- Validation: `tastegraph_eval.bundle.load_bundle(find_bundle("data/derived/eval_bundle"))`
  loads it (4,872 ids).

## 7. originals and hi-res variants

`uv run tastegraph-pipeline originals` (or `SEED_ORIGINALS=1 make seed`). Since review UX2-06,
`tastegraph-pipeline seed` with neither flag runs this step in **auto** mode. It always builds
variants from the originals already on disk. It fetches the missing ones only for `--limit 0`,
when one HEAD to the bucket succeeds and the disk guard passes, and a fetch error then falls back
to the originals on disk. `make seed` passes no flag unless `SEED_ORIGINALS` is set, so it runs auto mode too
(ADR-0008 amendment). Since review SEC-P2-03,
`images.csv.gz` is SHA-256 pinned, and each original is MD5-checked against its single-part S3
ETag, both on fetch and on reuse (ADR-0008 amendment).

1. Writes the kept item ids to `data/derived/originals/selection_<dedupe key16>.txt`.
2. Runs `python -I scripts/originals/fetch_selected.py --source objects --dry-run` on that
   selection: the plan reports planned bytes, bytes already present and bytes to download.
3. **Disk guard:** proceeds only if `free − to_download − 0.4 × planned ≥ 5 GiB`; otherwise it
   stops with `skipped_disk_guard` and `make seed` continues without originals. Nothing under
   `data/raw` is deleted. The 0.4 is an upper estimate of the variant bytes: the measured ratio
   is 0.3301 (below). The first run used 0.15, which was too low, and it was raised after this
   measurement.
4. Fetches the missing originals (16 workers, resumable, sizes checked) into
   `data/raw/abo_originals/original/`.
5. Encodes 512 and 1024 px AVIF and WebP per kept item, keyed `img/{sha256(original)[:16]}/{w}.{fmt}`.
   An original smaller than a width is encoded at its own size once (never upscaled).
6. `load --originals` appends these to `item_images.variants`. `storage_key` stays the 256 px
   WebP, and the 256 variants stay as the fallback.

Whole-catalog run (`uv run tastegraph-pipeline originals`, then `load --originals`; plan and
fetch numbers from the command's JSON output, variant numbers from the hires stage manifest
and its `hires.jsonl`):

| Measure | Value |
|---|---:|
| Selected ids (kept items) / unknown ids | 4,872 / 0 |
| Planned originals bytes | 2,273,558,540 (2.27 GB; 66.0 s HEAD plan) |
| Already present (Phase 1 probe) | 136 images, 49,893,844 bytes |
| Downloaded | 4,736 images, 2,223,664,696 bytes in 2,397.9 s (0.93 MB/s, 310 retries) |
| Disk guard at start | 23,742,365,696 bytes free → 21,177,667,219 projected after (≥ 5 GiB: proceed) |
| Originals encoded / rejected | 4,872 / 0 |
| Items with a variant above 512 px / with a full 1024 px variant | 4,718 / 4,349 |
| Variant bytes total | 750,422,915 (0.3301 × the originals) |
| Encode time | 477.4 s for 4,872 originals (11 workers; a first run took 489.0 s) |

Per nominal width (a variant narrower than its slot is an original smaller than the slot,
encoded at its own size):

| Variant | Count | p50 bytes | mean bytes | total bytes | encode p50 ms/image |
|---|---:|---:|---:|---:|---:|
| 512 AVIF q60 | 4,872 | 8,855.5 | 13,050.4 | 63,581,404 | 105.72 |
| 512 WebP q82 | 4,872 | 11,377 | 18,439.9 | 89,839,108 | 55.20 |
| 1024 AVIF q60 | 4,718 | 31,630 | 52,072.1 | 245,675,939 | 142.62 |
| 1024 WebP q82 | 4,718 | 40,736 | 74,465.1 | 351,326,464 | 250.66 |

- The download ran at 0.93 MB/s, against the 2.92 MB/s of the Phase 1 probe (ADR-0008); the
  network was slower on the day. The 17.5 min projection became 40 min.
- The planned 2.27 GB is below the Phase 1 projection of 3.06 GB for 6,440 ids, because only
  the 4,872 kept items are fetched.

`uv run tastegraph-pipeline load --originals` on the loaded catalog (load `last_run.json`,
`psql`):

- 19,180 new objects uploaded (2 × 4,872 at 512 plus 2 × 4,718 above 512) and 9,744 existing
  256 px objects skipped: 28,924 media objects in all. Seconds: migrate 0.77, media 47.81,
  db 22.1.
- `item_images.variants`: 6 entries for 4,718 items and 4 for 154 items; `storage_key` is the
  256 px WebP for all 4,872.
- The API then returned the 6 variants for a served item (`GET …/next`), and its 1024 AVIF URL returned
  `200 image/avif` from MinIO.

## 8. load

1. `alembic upgrade head` (the frozen schema 0001; no new migration).
2. Media upload through the `BlobStore` (LocalFS or S3, chosen by env; existing keys are skipped).
3. Upserts `items`, `item_images` and `embeddings` for the **served** spaces only.
4. Writes each served space's three projections with their points.
5. **Activation (review C7).** The new version is activated by deactivating every other active
   projection of the same `(model, kind)` across *all* model versions, inside the same
   transaction. Exactly one version per model and kind is active, so the API never needs
   `created_at` to choose one (the API's catalog store now relies on `is_active` alone and
   refuses an ambiguous state). `tastegraph-pipeline activate <projection_version>` re-activates
   an older loaded version the same way (rollback).
6. Commits, then calls `tastegraph_ensure_embedding_hnsw(model, model_version, dim)` per space.

Items that are no longer in the catalog get `is_active = false`.

Whole-catalog run, throwaway pgvector Postgres + MinIO (load `last_run.json`, checked with
`psql`):

| Measure | Value |
|---|---:|
| `items` / `item_images` rows | 4,872 / 4,872 |
| `embeddings` rows | 14,616 (3 served spaces × 4,872; no CLIP rows) |
| `projections` / `projection_points` rows | 9 / 43,848 (3 spaces × 3 kinds × 4,872), all active |
| Active items | 4,872 |
| Media objects uploaded (2 per item, 256 px) | 9,744 |
| HNSW indexes | 3 (`ix_embeddings_hnsw_0bd37b49b281`, `…e188fdbe2dcb`, `…eedd99a980cb`) |
| Seconds: migrate / media / db | 1.03 / 24.45 / 18.63 |
| Photo kinds in `items.attributes.photo` | studio_white 3,342, studio_tinted 1,017, lifestyle 513 |
| k-medoids cluster summaries in the hybrid artifact | 48 |

**API check** against this database: `TASTEGRAPH_DEFAULT_EMBEDDING=hybrid TASTEGRAPH_API_PORT=58520
uv run python -m tastegraph_api`.

- The API loaded all three spaces: siglip2-base and dinov2-base at 4,872 × 768, hybrid at
  4,872 × 1,536, each with reduced dimension 64 (its `catalog loaded` log lines; hybrid took
  1,395 ms).
- `/v1/ready` returned `database`, `migrations` and `catalog` all `ok`.
- `POST /v1/sessions` created a session on embedding `hybrid` (`hybrid:siglip2+dinov2`, dim
  1,536). `GET …/next?mode=swipe` returned 3 coverage medoids with their AVIF/WebP variants and
  blur placeholders. The AVIF URL returned `200 image/avif` from MinIO.
- `GET /v1/catalog/map?embedding=hybrid` returned 4,872 points and 48 clusters.

## Projection storage convention (pipeline → API)

This is data inside the frozen schema 0001; no columns were added. It is also described in the
`tastegraph_pipeline.load` docstring, and the API's `catalog_store.py` reads it this way.

- **Shared version:** all projections of a run share `projections.version =
  projection_version`. Activation is described in section 8.
- **`pca`:** `artifact = {mean, components, explained_variance, explained_variance_ratio}`, each
  array stored as `{dtype: "<f4", shape, b64}`. Each point's `coords` holds its 64 PCA
  coordinates.
- **`umap2d`:** `artifact = {"scaling": "unit_square"}`. Each point's `coords` is `[x, y]` in
  [0, 1].
- **`kmedoids`:** `artifact = {"medoid_item_ids": [...], "clusters": [<cluster summary>, ...]}`
  (`clusters` added in Phase 2, additive). Each point carries `cluster` and `is_medoid`.
- **`embeddings`:** `model` is the Hugging Face id (or `hybrid:siglip2+dinov2`), `model_version`
  as in section 3, `dim` the vector length. The vectors are L2-normalised float32.
- **`items.attributes`:** gains `photo` = `{photo_kind, p_scene, bg_white_fraction}` (additive,
  JSONB).
- **`item_images`:** `storage_key` is the 256 px WebP key; `variants` is a list of
  `{format, width, height, key}` (256 always, 512/1024 when originals were processed);
  `blur_data_url` is the placeholder. The API builds URLs as `TASTEGRAPH_MEDIA_BASE_URL + key`.

## Environment variables (pipeline)

| Variable | Default | Meaning |
|---|---|---|
| `TASTEGRAPH_ABO_DIR` | `data/raw/abo` | ABO download (listings + `abo-images-small.tar`) |
| `TASTEGRAPH_DERIVED_DIR` | `data/derived` | Stage cache |
| `TASTEGRAPH_MEDIA_DIR` | `data/media` | LocalFS media root (the API serves it at `/media`) |
| `TASTEGRAPH_DATABASE_URL` | `postgresql://tastegraph:tastegraph@localhost:5432/tastegraph` | `+asyncpg` is stripped |
| `TASTEGRAPH_MEDIA_BACKEND` | `local` | `local` or `s3` |
| `TASTEGRAPH_MEDIA_BASE_URL` | `http://localhost:8000/media` (local) or `<endpoint>/<bucket>` (s3) | Recorded in the load report only. The API builds URLs itself |
| `TASTEGRAPH_S3_ENDPOINT_URL`, `_BUCKET`, `_ACCESS_KEY_ID`, `_SECRET_ACCESS_KEY`, `_REGION` | `seed.sh`: `http://localhost:9000`, `tastegraph-images`, the MinIO dev credentials, `us-east-1` | S3 / MinIO target. Without `seed.sh`, the bucket defaults to `tastegraph-media` |
| `TASTEGRAPH_DEVICE` | auto (`mps` > `cuda` > `cpu`) | Embedding device |
| `SEED_LIMIT` (`seed.sh` only) | `0` | `0` = whole capped catalog; `N` = balanced slice |
| `SEED_ORIGINALS` (`seed.sh` only) | unset (auto) | `1` = always fetch originals (errors fatal); `0` = 256 px only |

The API must serve the hybrid space by default: `TASTEGRAPH_DEFAULT_EMBEDDING=hybrid` (its
setting, owned by the API).

## Tests

`uv run pytest services/pipeline/tests` covers normalisation (titles v2, variant keys),
sampling, the cache, ingest rules and the SEC-09 allow-lists on a synthetic ABO, images
(padding, pHash, keys, rejects, blur), the zero-shot scoring invariants (ML-6), leader dedupe
(including Hypothesis properties: no removal without a direct duplicate kept leader), the
variant rule and the photo tag, the non-product exemption, k-medoids eligibility and cluster
summaries, the embed stage with a fake embedder (vector cache, hybrid identity, served flags),
the hybrid math (Hypothesis), the eval bundle round trip through `tastegraph_eval.bundle`, the
disk guard and hi-res variants, BlobStores and the CLI.

Opt-in tests:

- `TG_TEST_S3_ENDPOINT=http://localhost:59520` runs the MinIO integration test.
- `TG_TEST_DATABASE_URL=…:55520/tastegraph` runs the load tests against a throwaway pgvector
  database: three served spaces and no CLIP rows, idempotent reload, a `CatalogView` rebuilt
  from rows, deactivation, C7 (one active version per model after a second load, and
  re-activation of the old version), and hi-res variants in `item_images.variants`.
- `TG_TEST_MODELS=1` runs the real SigLIP 2 test.

Final run, 2026-12-29: `TG_TEST_DATABASE_URL=…:55520/tastegraph TG_TEST_S3_ENDPOINT=http://localhost:59520
TG_TEST_MODELS=1 uv run pytest services/pipeline/tests scripts/originals/tests` → 132 passed,
0 skipped. `ruff check`, `ruff format --check` and `mypy services/pipeline/src` are clean.
