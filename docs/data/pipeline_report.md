# Pipeline report (Phase 1)

What `tastegraph-pipeline` does to the Amazon Berkeley Objects (ABO) data, which thresholds it
uses and what came out of the real runs.

- **Run date and machine:** 2026-12-29, Apple M3 Pro, macOS 26.0.1, torch 2.16.0 (MPS),
  transformers 5.27.1.
- **Source of the numbers:** every number below comes from a stage manifest
  (`data/derived/<stage>/<key16>/manifest.json`) or from the command shown next to it.
- **Code:** `services/pipeline/src/tastegraph_pipeline/`.
- **Dataset rules:** ADR-0001. Models: ADR-0002. Image storage: ADR-0008.

## Commands

```bash
make seed                                     # fresh clone: downloads ABO if missing, runs all stages, loads DB + media
SEED_LIMIT=0 make seed                        # whole capped catalog instead of the 1,000-item slice
uv run tastegraph-pipeline seed --limit 1000  # same as make seed, without the download step
uv run tastegraph-pipeline <stage> --limit N  # ingest | images | embed | dedupe | project | load (runs upstream stages as needed)
uv run tastegraph-pipeline bench-embed --model siglip2-base --n 512   # ADR-0002 timing
```

`make seed` runs `infra/scripts/seed.sh`.

- **Download:** if `$TASTEGRAPH_ABO_DIR/listings/metadata/` or `abo-images-small.tar` is
  missing, the script downloads it from the public ABO bucket, by default into
  `TASTEGRAPH_ABO_DIR=data/raw/abo`.
  - It uses `curl -C -` (resume) with `--retry 10 --retry-all-errors` plus 6 outer attempts.
  - It checks the exact size before using a file: 87,480,320 bytes for `abo-listings.tar` and
    3,253,381,120 bytes for `abo-images-small.tar`, both from a `HEAD` on 2026-12-29.
  - From the listings tar it extracts only `listings/` and the licence. The image tar is never
    extracted: it is indexed once and members are read by offset.
  - Tested: a scratch directory with a truncated `abo-listings.tar.part` (30 MB) resumed to a
    file byte-identical to the original, and the seed then ran through.
- **Load target:** the script then runs the stages and loads into the compose Postgres at
  `localhost:${POSTGRES_PORT:-5432}`.
- **Media:** thumbnails go to `data/media/` (`TASTEGRAPH_MEDIA_BACKEND=local`, the compose
  API default, served at `/media`), or to MinIO with `TASTEGRAPH_MEDIA_BACKEND=s3`.

## Stages, caching and idempotency

Every stage writes to `data/derived/<stage>/<key[:16]>/`. Its `manifest.json` is written last, so
a directory without a manifest is an interrupted run and is recomputed.

- The cache key is `sha256(stage, CODE_VERSION, params, upstream keys)`.
- `CODE_VERSION` includes a digest of the stage's source files, so a code change invalidates
  that stage and everything downstream of it.
- Inputs are fingerprinted by size and by the first and last MiB.
- The `load` stage is not cached. It is an idempotent upsert, so re-running it is always safe.

| Stage | Reads | Writes |
|---|---|---|
| ingest | listings `*.json.gz`, the tar index | `items.jsonl` (normalised items), funnel and coverage counts |
| images | tar members (by offset) | `images.jsonl`, `rejected.jsonl`, `src/<image_id>.jpg`, `media/img/<sha16>/256.{avif,webp}` |
| embed | thumbnails' source images | `ids.json`, `<model>.npy` (float32, L2-normalised), `zeroshot.json` |
| dedupe | images + embeddings | `kept.json`, `removed.jsonl` (with reason) |
| project | embeddings + kept ids | `<model>.npz` (PCA, UMAP, k-medoids) and `projection_version` |
| load | all of the above | Postgres rows and media objects; `data/derived/load/<key16>/last_run.json` |

Idempotency was checked on the real slice:

- A second `make seed` took 2.8 s wall. Every stage was a cache hit, the load uploaded 0 objects
  and skipped 1,930, and the row counts were identical.
- The load integration test (`services/pipeline/tests/test_load_integration.py`) asserts the same.
  It also asserts that a re-load with a smaller catalog deactivates the dropped items and keeps
  older projection versions inactive.

### 1. ingest

- The ADR-0001 rules live in `tastegraph_pipeline/abo_rules.py` (moved out of
  `scripts/survey/abo_survey.py`, which now imports them).
- The survey output is byte-identical after the move: `cmp` against
  `docs/data/abo_survey_output.json` passes.
- Normalisation (`normalize.py`) covers:
  - display title: store prefix and brand removed, dimensions and pack sizes removed, at most
    7 words and 60 characters;
  - brand canonicalisation (Amazon Basics, Solimo, ...);
  - colour (grey/gray merged), material bucket, style bucket;
  - fine category.
- The balanced sample (`sampling.py`) uses largest-remainder allocation across super-categories
  and a seeded permutation per group. It is deterministic for a seed, whatever the input order
  (property-tested).

Funnel (`--limit 1000 --seed 0`, ingest manifest). It matches the ADR-0001 survey numbers exactly:

| Step | Count |
|---|---:|
| Listings | 147,702 |
| Candidate listings | 12,450 |
| English name | 10,909 |
| Main image | 10,826 |
| Unique item_id | 10,810 |
| Unique main image | 9,525 |
| ≤ 2 variants per family | 8,546 |
| Main image present in images-small | 8,546 |
| Category caps (= `--limit 0` catalog) | 6,440 |
| Balanced limit | 1,000 |

Slice per super-category: seating 273, decor 182, lighting 136, tables 136, storage 106,
rugs 91, beds 76. Attribute coverage in the slice: brand 0.945, colour 0.526, material 0.55,
style 0.263.

Timing: 16.8 s on a fresh run. The one-off tar index of 398,474 members is built once and
cached; a cached ingest takes 0.1 s.

### 2. images

- **Rejection rules:**
  - undecodable sources and sources under 1,024 bytes are rejected;
  - images whose long edge is under 128 px are rejected;
  - a decompression-bomb guard applies.
- **Variants:** one width (256), AVIF q60 and WebP q82. Keys follow
  `img/{sha256(source)[:16]}/{w}.{fmt}` (content-addressed, served
  `Cache-Control: public, max-age=31536000, immutable`).
- **Padding:** non-square images are padded to a square with white, or with the median border
  colour when the background is not white.
- **Placeholder:** a 16 px WebP q40 blur data URL.
- **pHash:** 64-bit (DCT 32 → 8×8, median threshold).
- **Background whiteness statistic:** the fraction of border pixels with all channels ≥ 235.
  A white background means a fraction ≥ 0.9.

| Measure (1,000-item slice) | Value |
|---|---|
| Kept / rejected | 1,000 / 0 |
| Source long edge | 256 for every image (ABO small set) |
| Source short edge | min 91, p05 150.95, p50 256 |
| AVIF bytes per thumbnail | p50 3,328, mean 4,460, total 4,460,206 |
| WebP bytes per thumbnail | p50 3,850, mean 5,554, total 5,553,908 |
| Blur data URL length | p50 155, max 267 characters |
| Encode ms/image (11 workers) | AVIF p50 25.2, WebP p50 6.4, blur p50 0.19 |
| White background (≥ 0.9) | 649 / 1,000; `bg_white_fraction` p50 0.948 |
| Stage time | 4.5 s (fresh run) |

Whole capped catalog (`--limit 0`): 6,440 kept and 0 rejected. AVIF totals 28,224,751 bytes and
WebP 35,206,894 bytes. 4,389 images have a white background. Processing took 23.9 s.

The 640/1024 px variants need the original images (ADR-0008 "Originals investigation"). They
are not part of Phase 1. The variant byte sizes and encode times for those widths are
TBD (Phase 2).

### 3. embed

- **Model:** SigLIP 2 base/16 256 (`google/siglip2-base-patch16-256` at the pinned revision
  `3f9f96cb90da…`).
- **Preprocessing (`pad-white-square/v1`):** pad to a white square, bilinear resize to 256,
  mean/std 0.5. `model_version = 3f9f96cb90da+pad-white-square/v1`.
- **Output:** float32 vectors, L2-normalised and asserted to be within 1e-4 of unit norm.
- **DINOv2:** base is pre-registered (pinned revision, 224 px, ImageNet mean/std, bicubic,
  `pooler_output`), so `--models siglip2-base dinov2-base` adds the second space.
- On-device timing is in ADR-0002. In this run, the slice took 12.25 ms/image steady state and
  13.5 s in total; the whole catalog took 12.86 ms/image and 93.3 s.

The zero-shot non-product score uses the same model's text tower with the prompt set
`zeroshot-prompts/v1`.

- **Prompts:** 4 product prompts and 6 non-product prompts (room interior, lifestyle scene,
  fabric swatch, dimension diagram, infographic, person).
- **Calibration:** the model's own `logit_scale` = 112.9012 is applied to the cosines, and a
  softmax is taken over all 10 prompts. `p_non_product` is the probability mass on the
  non-product prompts.

`p_non_product` quantiles on the slice: p50 0.0063, p90 0.1845, p95 0.5923, p99 0.9058. In the
histogram, 862 of 1,000 items are below 0.1 and 11 are at 0.9 or above.

### 4. dedupe

Two filters, in this order:

1. **Non-product filter.** Remove an item when `p_non_product ≥ 0.9`.
   - Removal counts at other thresholds: 0.5 → 61, 0.7 → 35, 0.8 → 21, 0.9 → 11, 0.95 → 3.
   - Contact sheets of each band were inspected. 0.9 removes only clear diagrams and room
     scenes. Lower thresholds start removing legitimate products shot in situ, for example rugs
     photographed on a floor.
   - Removed in the slice: 7 dimension diagrams and 4 lifestyle scenes.
2. **Near-duplicate removal.** Two items are duplicates when their cosine is ≥ 0.98, or when
   their cosine is ≥ 0.95 and their pHash Hamming distance is ≤ 4.
   - Duplicates are grouped into connected components (union-find).
   - In each group the item with the lowest `p_non_product` is kept, with the item id breaking
     ties.

| Measure | 1,000-item slice | Whole capped catalog (6,440) |
|---|---:|---:|
| Removed as non-product | 11 | 71 |
| Duplicate pairs | 26 | 1,050 |
| Removed as near-duplicate | 24 | 745 |
| **Kept** | **965** | **5,624** |
| Nearest-neighbour cosine p50 / p99 | 0.8934 / 0.9909 | 0.9444 / 0.9999 |
| Pairs with cosine ≥ 0.98 / pHash ≤ 4 | 17 / 46 | 644 / 1,984 |

> **Provenance (2026-12-29).** The 1,000-item slice figures in this report (965 kept and the
> slice statistics derived from it in sections 4 to 6) come from the pipeline before the Phase 1
> review fixes. The clean-clone4 gate run after them (`time make seed`, fresh `data/derived`)
> logged `n_removed_non_product` 6, `n_removed_near_duplicate` 18, `n_kept` 976, 1,952 media
> objects and 2,928 projection points. The other slice statistics were not re-measured: TBD
> (Phase 2 data-report pass, review ML-5). The whole-catalog figures were not re-checked in this pass.

Duplicates are much denser in the whole catalog than in the balanced slice, because the slice
samples only 1 in 6.4 items.

- In the whole catalog, 711 of the 745 near-duplicate removals share their brand with the kept
  item, and 376 have an identical title.
- The top brands among them are Stone & Beam (248), Amazon Basics (162) and Rivet (161).
- These are the same private-label product listed again for another size or colour. The
  "≤ 2 variants per family" rule in ADR-0001 cannot catch them, because the family key includes
  the title.

### 5. project

- **PCA:** 64 dimensions by SVD, with the component sign fixed deterministically.
- **UMAP:** cosine metric, `n_neighbors` 15, `min_dist` 0.1, `n_jobs` 1 (deterministic),
  `compatibility_layout=True` (pins the umap-learn 0.5 layout). The output is scaled to the unit
  square.
- **k-medoids:** k = 48 on cosine distance, k-medoids++ seeding, then alternating updates.
- `projection_version = pv1-<project key[:12]>`.

| Measure | Slice (965) | Whole catalog (5,624) |
|---|---:|---:|
| PCA 64 explained variance (sum of ratios) | 0.7359 | 0.709 |
| k-medoids iterations / mean cosine distance to medoid | 5 / 0.1921 | 5 / 0.1937 |
| Cluster size min / median / max | 1 / 16.5 / 49 | 4 / 118.5 / 298 |
| Seconds: PCA / UMAP / k-medoids | 0.08 / 2.78 / 0.01 | 0.27 / 39.49 / 0.29 |

The first UMAP run in a fresh environment also pays for numba JIT compilation: 37.6 s on the
slice the first time.

### 6. load

The load stage does the following:

1. Runs `alembic upgrade head` (the frozen schema 0001).
2. Uploads the media through the `BlobStore` (LocalFS or S3, chosen by env; existing keys are
   skipped).
3. Upserts `items`, `item_images` and `embeddings`.
4. Writes the three projections and their points.
5. Commits, then calls `tastegraph_ensure_embedding_hnsw(model, model_version, dim)`.

Items that are no longer in the catalog get `is_active = false`.

Real slice run, fresh containers, S3 backend (MinIO):

| Measure | Value |
|---|---:|
| `items` / `item_images` / `embeddings` rows | 965 / 965 / 965 |
| `projections` / `projection_points` rows | 3 / 2,895 |
| Active items | 965 |
| Media objects uploaded (2 per item) | 1,930 |
| HNSW index | `ix_embeddings_hnsw_0bd37b49b281` |
| Seconds: migrate / media / db | 0.48 / 2.70 / 0.77 |

End-to-end check against the loaded DB with the local media backend:

- The API (`python -m tastegraph_api`) reported `/v1/ready` with database, migrations and
  catalog all `ok`.
- `POST /v1/sessions` followed by `GET …/next?mode=swipe` returned medoid items whose AVIF and
  WebP variant URLs resolved. An AVIF came back with `200 image/avif`.
- A `CatalogView` rebuilt from the DB rows validated: 965 × 768, reduced dimension 64,
  48 medoids. Recomputing the PCA from the stored artifact differs by at most 4.5e-7.

Full fresh `make seed` of the slice on this machine:

- 57.9 s wall, with every stage computed: ingest 16.8 s, images 4.5 s, embed 28.5 s, dedupe 0.1 s,
  project 2.8 s, load 4.2 s.
- That embed included a 3.8 s model load from the local HF cache and ran at 19.26 ms/image, which
  is slower than the 12.25 ms/image the same stage measured on its next fresh run.
- The first-ever run also downloads the model and pays for numba JIT.

## Projection storage convention (pipeline → API)

This is data inside the frozen schema 0001; no columns were added. It is also described in the
`tastegraph_pipeline.load` docstring, and the API's `catalog_store.py` reads it this way.

- **Shared version:** all three projections of a run share `projections.version =
  projection_version` and are activated together. Older versions of the same model are
  deactivated.
- **`pca`:**
  - `artifact = {mean, components, explained_variance, explained_variance_ratio}`. Each array is
    stored as `{dtype: "<f4", shape, b64}`.
  - Each point's `coords` holds its 64 PCA coordinates.
- **`umap2d`:**
  - `artifact = {"scaling": "unit_square"}`.
  - Each point's `coords` is `[x, y]` in [0, 1].
- **`kmedoids`:**
  - `artifact = {"medoid_item_ids": [...]}`.
  - Each point carries `cluster` and `is_medoid`.
- **`embeddings`:**
  - `model` is the Hugging Face id, `model_version` is `<rev12>+<preprocessing version>`, and
    `dim` is the vector length.
  - The vectors are L2-normalised float32.
- **`item_images`:**
  - `storage_key` is the 256 px WebP key.
  - `variants` is a list of `{format, width, height, key}`.
  - `blur_data_url` is the placeholder.
  - The API builds URLs as `TASTEGRAPH_MEDIA_BASE_URL + key`.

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
| `SEED_LIMIT` (`seed.sh` only) | `1000` | `0` = whole capped catalog |

## Tests

`uv run pytest services/pipeline/tests` runs 70 tests and skips 1 (the real-model test). They
cover:

- normalisation;
- sampling determinism (including a Hypothesis property);
- the cache;
- ingest rules on a synthetic ABO;
- image decode, padding and pHash, thumbnail keys and image rejects;
- dedupe on synthetic images and vectors;
- k-medoids recovery and determinism, PCA;
- BlobStores (LocalFS and a fake S3 client);
- the embedder registry and preprocessing;
- the CLI.

Opt-in tests:

- `TG_TEST_S3_ENDPOINT=http://localhost:59000` runs the MinIO integration test: bucket policy,
  anonymous read of `img/*`, private elsewhere, immutable `Cache-Control`.
- `TG_TEST_DATABASE_URL=…:55441/tastegraph` runs the load tests against a throwaway pgvector
  database: a fresh database per test, idempotent reload, a `CatalogView` rebuilt from rows, and
  deactivation.
- `TG_TEST_MODELS=1` runs the real SigLIP 2 test.

With all three set, the result was 71 passed.
