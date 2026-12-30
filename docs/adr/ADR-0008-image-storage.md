# ADR-0008: Image storage, thumbnail variants and delivery

- **Status:** Accepted (storage abstraction, variants, dev/compose backends). The production bucket/CDN vendor is **Proposed** and tied to ADR-0009 (needs user approval before any account is created).
- **Date:** 2026-12-29

## Context

Tastegraph is image-first. Every interaction shows 1 to 9 product images, and the brief requires:

- responsive thumbnails in AVIF/WebP, blur-up placeholders, and preloading of the next 2–3 candidates so swipes feel instant (brief §1.2);
- local static serving in dev, an S3-compatible abstraction with MinIO in compose, and S3/R2 + CDN in production (brief §2.2);
- first contentful paint < 1.5 s and Lighthouse performance ≥ 90.

Source images are the ABO `abo-images-small` set (CC BY 4.0, see ADR-0001 / `DATA_LICENSE.md`). The catalog target is 3k–10k items, with one main image per item (multi-angle images are out of scope for the slice). Images are written once by the offline pipeline (ADR-0006) and never by the API at request time. That makes the store a **write-once, read-many, immutable** asset store.

## Options considered

1. **Serve originals and let Next.js `/_next/image` optimise on demand** (Vercel Image Optimization).
   - Least pipeline work.
   - Usage-metered on Vercel. Hobby includes 5K transformations/month, 300K cache reads and 100K cache writes ([Vercel pricing / fair-use page](https://vercel.com/docs/limits/fair-use-guidelines), lastUpdated 2026-12-15). With 5k–10k items × several widths × 2 formats, one full catalog crawl alone could exceed the transformation allowance.
   - Puts optimisation latency on the first view of every variant, which hurts exactly the swipe-preload path.
   - Next.js 16 also refuses to optimise images from local/private IPs unless `dangerouslyAllowLocalIP` is set ([Next.js Image docs, version history v16.0.0](https://nextjs.org/docs/app/api-reference/components/image), lastUpdated 2026-12-04). That complicates the MinIO-on-localhost dev setup.
2. **Pre-generate all variants offline, store them in object storage, and serve them from a CDN through a custom `next/image` loader** (no runtime optimisation).
   - Deterministic and cache-friendly.
   - No per-transformation billing.
   - Same URLs in dev, compose and prod, differing only by base URL.
3. **On-the-fly image CDN** (imgproxy / Cloudflare Images / Thumbor).
   - Flexible, but it adds a moving part and (for hosted versions) another account.
   - Not needed for a fixed, small catalog.
4. **Store image bytes in Postgres (bytea).**
   - Rejected. It bloats the DB that holds vectors and sessions, gives no CDN, and makes backups heavy.

## Decision

**Option 2: pre-generated, content-addressed variants behind one storage abstraction.**

### Storage abstraction

The pipeline gets a small `BlobStore` protocol: `put(key, bytes, content_type, cache_control)`, `exists(key)` and `public_url(key)`. It has two implementations:

| Environment | Backend | `public_url` base |
|---|---|---|
| dev (no Docker) | `LocalFSStore` writing to `data/media/` (gitignored), served as static files by the API (`/media/...`) | `http://localhost:8000/media` |
| `docker compose` | `S3Store` → **MinIO** (S3 API), bucket `tastegraph-media`, anonymous read policy on the `img/` prefix | `http://localhost:9000/tastegraph-media` |
| prod | `S3Store` → S3-compatible bucket (**Cloudflare R2 proposed**, see ADR-0009) with a public custom domain / CDN in front | `https://media.<domain>` |

- `S3Store` uses the plain S3 API (boto3/aioboto3-compatible endpoint URL, region, key and secret from env), so MinIO, R2, S3 and Tigris are all interchangeable by configuration only.
- *Phase 6 note (2026-12-30):* the upstream `minio/minio` image left Docker Hub (the repository returns 404), so compose and CI now pin `pgsty/minio:RELEASE.2026-08-04T00-00-00Z` by digest, a community build of the same server with the same `server /data` command, environment and health endpoint. `make check-images` fails CI if any pinned image stops resolving. The S3 API the pipeline talks to is unchanged.
- The API never proxies image bytes. It returns URLs built from `MEDIA_BASE_URL` + key. The `item_images` table stores the key, width, height, format, bytes and the blur placeholder.

### Variant scheme

- Key layout: `img/{sha256(source)[:16]}/{width}.{fmt}`, for example `img/3fa9c0e1d2b4a6f8/640.avif`.
  - Content-addressed, so objects are immutable and get `Cache-Control: public, max-age=31536000, immutable`.
  - Re-processing a changed source produces a new key, so no CDN invalidation is ever needed.
- Widths: **320, 640, 1024** px (long edge), square-padded on a neutral background (product shots).
  - 320: grid cells (3×3) and the taste map hover.
  - 640: swipe card and pair cards on mobile and most desktops.
  - 1024: swipe and pair on large/HiDPI desktop.
  - **Verified constraint:** the ABO index page describes `abo-images-small.tar` as "Downscaled (max 256 pixels) catalog images and metadata (3 Gb)". It describes `abo-images-original.tar` as "Original catalog images and metadata (110 Gb)" (https://amazon-berkeley-objects.s3.amazonaws.com/index.html, fetched 2026-12-29). The originals tarball is above the brief's ~20 GB stop-and-ask limit.
  - **Widths above the source size are never upscaled.** The pipeline emits `min(width, source_long_edge)` and records the real width. With the small set, the effective variants are therefore **≤ 256 px**: in practice a 160 px variant for grids/map hovers and the native ≤ 256 px variant for cards. The 640/1024 slots stay in the scheme for a higher-resolution source.
  - **Consequence for the UI:** swipe/pair cards on desktop would display a ≤ 256 px image upscaled by the browser, which will look soft on HiDPI screens. Options (decided 2026-12-29, see the Decision bullet below):
    - (a) design the cards at a modest display size (e.g. ~256–320 CSS px) with generous whitespace (gallery look). This is the default.
    - (b) fetch higher-resolution originals **only for the selected 3k–10k items**, if ABO exposes per-image objects. Whether it does, and the resulting size, is **TBD (verify in Phase 1)**. A download must stay under ~20 GB, or the user must be asked.
  - **Decision (orchestrator, 2026-12-29):** Phase 1 works with the 256 px small set (option a). In parallel, the Phase 1 pipeline runs the investigation below; option (b) is adopted only if it succeeds within budget.

### Investigation item (Phase 1 pipeline): originals for the selected items only

Goal: sharp swipe / pair cards without downloading the 110 GB `abo-images-original.tar`.

1. **Offset index by HTTP range requests.** A POSIX tar is a sequence of 512-byte headers, each followed by the member's data padded to a 512-byte boundary. The pipeline walks the archive with sequential `Range: bytes=o-(o+511)` requests: read a header, parse the member name and size, skip to the next header at `o + 512 + ceil(size/512)·512`, repeat. It records `(member path, data offset, size)` in an index file under `data/derived/` (never committed). Only headers are read, not the image data. First check that the S3 endpoint honours `Range` (`206 Partial Content`) and whether the archive is plain or compressed (a compressed archive cannot be indexed this way).
2. **Selective fetch.** Map each selected item's served image id (its `main_image_id`, or the studio alternate the images stage chose; second fixer pass) to its original's member path through the images metadata CSV, then fetch only those byte ranges and resize to 1024 px offline (ADR-0008 variant scheme).
3. **Budget check before fetching.** Sum the indexed sizes of the selected members first. The expected total is far below 20 GB (a few thousand images; **TBD, verify from the index**). If it is over ~20 GB, stop and ask.
4. **Cost of the index walk.** The number of header requests equals the number of members in the archive, so the walk itself may take long. Measure the request rate on a sample and estimate the full walk before running it (**TBD, Phase 1**).

If the investigation is infeasible (no range support, compressed archive, too many members, or over budget), the design stays at option (a): cards are designed for about 320 CSS px (DESIGN.md §8, tier T1).
- Formats: **AVIF** (primary) + **WebP** (fallback), encoded with Pillow (`pillow-avif` or Pillow ≥ 11 native AVIF, verify in Phase 1). Quality settings and resulting byte sizes are **TBD (measured in Phase 1)**.
- **Blur placeholder:** a 16 px-wide WebP, base64 data URL (≈ a few hundred bytes, exact size TBD Phase 1), stored inline in `item_images.blur_data_url` and returned in the API item payload. That way, the placeholder needs no extra request. BlurHash was considered. A data URL works directly with `next/image` `placeholder="blur"` + `blurDataURL` without a client-side decoder.
- Object count: up to 3 widths × 2 formats = 6 objects per item, so ≤ 60k objects for 10k items. Total bytes are **TBD (measured in Phase 1 after thumbnails are generated)**.

### Next.js implications

- `next.config` uses `images: { loader: 'custom', loaderFile: './src/lib/image-loader.ts' }` ([Next.js `loaderFile`](https://nextjs.org/docs/app/api-reference/components/image#loaderfile)). The loader maps the requested `width` to the nearest pre-generated width ≥ the request and returns `${MEDIA_BASE_URL}/${key}/${w}.webp`. No `/_next/image` calls happen, so Vercel Image Optimization usage stays at 0.
- `next/image` only emits one URL per width (no per-format negotiation in a custom loader). AVIF is therefore delivered with a thin `<picture>` wrapper component (`<source type="image/avif" srcset=...>` + `next/image`-style WebP `<img>` fallback), or by the loader returning AVIF only for browsers known to support it. **Decision: `<picture>` wrapper (`ProductImage` component)**, so format choice stays declarative and SSR-safe.
- `images.deviceSizes` / `imageSizes` are trimmed to `[320, 640, 1024]` so generated `srcset`s only reference variants that exist. The Next.js defaults are `[640, 750, 828, 1080, 1200, 1920, 2048, 3840]` and `[32, 48, 64, 96, 128, 256, 384]` ([Next.js Image docs](https://nextjs.org/docs/app/api-reference/components/image)).
- `remotePatterns` is not required with a custom loader. The CSP `img-src` must still allow `MEDIA_BASE_URL`.
- Preloading: the API returns the next 2–3 candidates with their variant URLs. The client issues `new Image()` / `<link rel="preload" as="image" imagesrcset=...>` for the variant matching the current layout.
- The UI footer and item detail credit ABO (CC BY 4.0) as required.

## Consequences

- **Positive:**
  - No runtime image processing in prod.
  - Immutable URLs give near-100% CDN hit rates.
  - Identical code paths in dev/compose/prod.
  - No Vercel image-optimisation metering.
  - The MinIO → R2 swap is configuration only.
- **Negative:**
  - The pipeline must run (and upload) before the app shows images. The `make seed` path must include thumbnail generation, or download a prebuilt media bundle.
  - Adding a new width requires a backfill job (async, ADR-0006).
  - AVIF encoding is slow on CPU. Timing is **TBD (Phase 1)**, and it runs offline only.
- **Risk (verified, not hypothetical):** `abo-images-small` is capped at 256 px, so large-screen swipe cards will look soft unless option (b) above is taken. Decided 2026-12-29: Phase 1 ships with the small set and ~256–320 CSS px cards (option a), and option (b) is pursued through the Investigation item above.

## Measurements

Per-variant byte sizes, bucket size and encode time come from the pipeline (images stage and the
opt-in hires stage manifests). Commands and details are in
[docs/data/pipeline_report.md](../data/pipeline_report.md), sections 2 and 7.

**256 px variants, whole capped catalog** (6,440 images, `uv run tastegraph-pipeline images`,
images manifest, 11 workers, M3 Pro):

| Variant | p50 bytes | mean bytes | total bytes | encode p50 ms/image |
|---|---:|---:|---:|---:|
| 256 AVIF q60 | 3,377.5 | 4,382.7 | 28,224,751 | 34.98 |
| 256 WebP q82 | 3,908 | 5,466.9 | 35,206,894 | 7.87 |
| Blur placeholder (12 px lossless WebP data URL) | 335 characters | 345.6 characters | — | 3.63 |

- **Served catalog bucket (256 px only):** 9,744 objects for the 4,872 kept items (load
  `last_run.json`).
- **Blur placeholder (amended in Phase 2, review UX-13):** the Phase 1 16 px q40 lossy WebP
  showed chroma noise when scaled up. Phase 2 uses a 12 px *lossless* WebP: p50 241 bytes
  (345 characters) on a 400-image sample, against 114 bytes (175 characters) for the Phase 1
  placeholder. That still fits inline in the API item payload.

**Hi-res variants from the originals (Phase 2, opt-in).** 4,872 kept items,
`uv run tastegraph-pipeline originals` (hires stage manifest and `hires.jsonl`, 11 workers):

| Variant | Count | p50 bytes | mean bytes | total bytes | encode p50 ms/image |
|---|---:|---:|---:|---:|---:|
| 512 AVIF q60 | 4,872 | 8,855.5 | 13,050.4 | 63,581,404 | 105.72 |
| 512 WebP q82 | 4,872 | 11,377 | 18,439.9 | 89,839,108 | 55.20 |
| 1024 AVIF q60 | 4,718 | 31,630 | 52,072.1 | 245,675,939 | 142.62 |
| 1024 WebP q82 | 4,718 | 40,736 | 74,465.1 | 351,326,464 | 250.66 |

- Originals: 2,273,558,540 bytes for the 4,872 kept items. 2,223,664,696 bytes were downloaded
  in 2,397.9 s (0.93 MB/s; the network was about 3× slower than in the Phase 1 probe). Encoding
  all variants took 477.4 s (11 workers).
- Variants total 750,422,915 bytes, 0.33 × the originals. 154 originals are at most 512 px
  wide, so they get no variant above 512. 369 more are between 512 and 1,024 px and get
  their native width instead of 1024.
- The full-width 1024 WebP is the largest object class: p95 280,808 bytes. That matters for the LCP
  budget on large screens (Phase 3 Lighthouse).

- Curated catalog (2026-12-30, clean-clone `make seed` in auto originals mode, 4,819 items):
  the originals plan selected 4,819 images (2,254,783,315 bytes); 3,713 were already on disk,
  so 495,862,367 bytes were fetched (originals stage 552.3 s including the 62.7 s plan). Hi-res
  encoding took 289.0 s for 4,819 items, 734,851,198 variant bytes, 0 rejected. `load` uploaded
  28,614 media objects; 4,819 items have hi-res variants. `[seed] done in 878.0s`
  (14 m 42 s wall).

- Second fixer pass (2026-12-30, `uv run tastegraph-pipeline originals`, 4,664 items): the
  selection is now the image each item **serves**. For 717 served items that is a studio
  alternate (`other_image_id`) chosen by the images stage, not the ABO `main_image_id` (ADR-0001
  amendment of the same date). The plan selected 4,664 images (1,821,322,164 bytes). 3,796 were
  on disk, so 868 were fetched (365,037,337 bytes, 414.2 s, 58 retries). Hi-res encoding took
  245.6 s: 4,664 of 4,664 encoded, 552,738,173 variant bytes, 0 rejected.

- CDN/LCP effect: **TBD (Phase 3, Lighthouse)**.

### Amendment (Phase 2, 2026-12-29): widths 256 / 512 / 1024

The Phase 2 build task fixed the hi-res widths at **512 and 1024** px, on top of the existing
256 px variants, instead of the 320 / 640 / 1024 of the variant scheme above.

- 256 stays the always-present fallback (and the grid / map size). Every item has it, with or
  without originals.
- 512 covers the swipe and pair cards at 1× to 2× on mobile. 1024 covers large and HiDPI
  desktops.
- Widths are still never upscaled: an original smaller than a width is encoded once at its own
  long edge, and the real width is recorded.
- Keys are unchanged in shape: `img/{sha256(original)[:16]}/{w}.{fmt}`. The hash is of the
  original, so hi-res keys differ from the 256 px keys of the same item (whose hash is of the
  small-set source).
- `item_images.storage_key` stays the 256 px WebP. `item_images.variants` lists every variant,
  so the API and `next/image` pick widths from it. No schema change.
- Logged in `docs/DECISIONS_LOG.md`.

### Amendment (Phase 2 review, 2026-12-30): hi-res by default, pinned originals downloads

**Hi-res by default (review UX2-06).** Every product image was drawn from the 256 px source at
2-3x device scale, because the originals step was opt-in. `tastegraph-pipeline seed` now runs
it in **auto** mode when neither `--originals` nor `--no-originals` is given:

| Situation | What `seed` does |
|---|---|
| `--no-originals` | 256 px variants only (as before) |
| `--originals` | plan + disk guard + fetch, then 512 / 1024 variants; a fetch error is fatal |
| auto, `--limit 0`, the bucket answers one HEAD | as `--originals`, but a fetch error falls back to the originals on disk |
| auto, the bucket does not answer, or a `--limit N` slice | variants from originals already on disk (`abo_originals/manifest.jsonl`), else 256 px only; no download |

The disk guard (`free - to_download - 0.4 x planned >= 5 GiB`) is unchanged, so on a tight
volume auto mode skips the download and reports `skipped_disk_guard`. `make seed` follows it
(integration gate, 2026-12-30): `infra/scripts/seed.sh` passes no flag when `SEED_ORIGINALS` is
unset (auto), `--originals` for `1` and `--no-originals` for `0`
(`services/pipeline/tests/test_seed_script.py`). The web side needed no change: `Plinth`
already builds its `srcset` from every `item_images.variants` width, and `maxObjectPx` grows
with the widest variant (`apps/web/src/lib/media.ts`).

**Pinned downloads (review SEC-P2-03).** The archives were already pinned by SHA-256
(SEC-10(b)). The Phase 2 originals path now has the same protection:

- `images/metadata/images.csv.gz` decides every original path that gets fetched. It is pinned
  in `hires.IMAGES_CSV_SHA256 = 915263ef354d7a5d3503e899e610082f510c0011cccd5b4dc4f4c5efa86ef539`
  (`shasum -a 256 data/raw/abo_originals/metadata/images.csv.gz` on the size-verified
  2026-12-29 download; 6,430,535 bytes). The digest is checked after download, before
  `os.replace`, with the `.part` deleted on mismatch, and again whenever an existing copy is
  reused. Its MD5 (`md5 -q`) is `d919359284ace5bb02b8bc1345785571`, which equals the bucket's
  current ETag (`curl -sI .../images/metadata/images.csv.gz`, 2026-12-30).
- `fetch_selected.py` keeps the HEAD ETag per object. A single-part S3 ETag (no `-`) is the
  body's MD5. Spot check on 2026-12-30: `curl -sI .../images/original/90/9055a1bd.jpg` gave
  ETag `a897358a16335b31b86a3a06fb346ed2`, the same as `md5 -q` of the local file. Every
  fetched body must match that MD5, or the fetch is a `RuntimeError`. A file that is reused
  because it has the planned size is MD5-checked as well, and fetched again if it does not
  match. Multipart ETags and index mode (which has no digest) keep the size check only.
  `manifest.jsonl` records the ETag next to the SHA-256.

## References

- Next.js Image component API, lastUpdated 2026-12-04: https://nextjs.org/docs/app/api-reference/components/image
- Vercel fair-use guidelines (Image Optimization allowances), lastUpdated 2026-12-15: https://vercel.com/docs/limits/fair-use-guidelines
- Cloudflare R2 pricing (dateModified 2026-12-15): https://developers.cloudflare.com/r2/pricing/
- Vercel Blob pricing, lastUpdated 2026-12-16: https://vercel.com/docs/vercel-blob/usage-and-pricing
- Amazon Berkeley Objects dataset: https://amazon-berkeley-objects.s3.amazonaws.com/index.html
- ADR-0006 (offline vs request-time split), ADR-0009 (deployment target)

## Originals investigation

Phase 1 probe for decision D9, option (b). Run on 2026-12-29 from the dev machine. The tools are in `scripts/originals/` (standard library only, run with `python3 -I`; tests in `scripts/originals/tests/`). Every number below comes from the command listed next to it. The JSON outputs are in `data/derived/originals_index/` (gitignored).

### Findings

1. **The originals are also individual public S3 objects, so the tar header walk is not needed.**
   - `curl -s "https://amazon-berkeley-objects.s3.amazonaws.com/?list-type=2&prefix=images/&delimiter=/"` shows that the bucket allows anonymous listing and has the prefixes `images/metadata/`, `images/original/` and `images/small/`.
   - Every original is served at `images/original/<path>`, for example `HEAD .../images/original/00/00000529.jpg` → `200`, `Content-Length: 124906`, `Accept-Ranges: bytes`.
   - The bucket's `images/README.md` says that `images/metadata/images.csv.gz` (`image_id,height,width,path`) gives the path "relative to the `images/original/` or `images/small/` directories", and that `height`/`width` are the **original's** dimensions.
   - `curl` fetched `images/metadata/images.csv.gz` as a separate 6,430,535-byte object with 398,212 data rows (`gzip -dc | wc -l` = 398,213 with the header).
2. **The tar supports byte ranges and is uncompressed, so the header walk works. It is just slow.**
   - `curl -sI .../archives/abo-images-original.tar` → `Accept-Ranges: bytes`, `Content-Length: 118271436800`, `Content-Type: application/x-tar`. A `Range: bytes=0-1023` request returns `206` and a GNU-format header (`ustar  `) for `LICENSE-CC-BY-4.0.txt`.
   - `python3 -I scripts/originals/index_tar.py --max-members 3000 --expected-members 398472` indexed 3,000 members: 2,996 files and 4 directories.
     - 3,000 requests over one keep-alive connection, 1,536,000 bytes downloaded (headers only), 846.15 s, so **3.55 headers/s**, 0 retries.
     - Those 3,000 members cover 0.764 % of the archive's bytes.
   - The same walk with `--no-keepalive` and 200 members ran at **1.28 headers/s**.
   - `curl -w` on ranged GETs measured ≈ 0.19 s TCP connect, ≈ 0.40 s TLS done and 0.59–0.73 s time to first byte. The walk is bound by per-request latency, not bandwidth.
   - A walk cannot be parallelised, because each header's offset is only known once the previous header has been read. The member order is not sorted either: directory `00/` is followed by `1d/`, so a partial walk cannot be aimed at one subset.
   - **Projected full walk:** about 398.5k members (398,212 images plus directories, licence and metadata; the exact count is unknown until a walk finishes) ÷ 3.55/s ≈ **112,389 s ≈ 31 h**, with ≈ 204 MB of header bytes (members × 512).
   - Cross-check: the tar range `[data_offset, data_offset+size)` of `images/original/1d/1ddfe0d1.jpg` taken from the index and the per-object GET of the same path have the same SHA-256 (`facb5c63…`).
3. **Download size for the catalog selection is about 3.06 GB, well under the 20 GB stop-and-ask limit.**
   - `uv run python -I scripts/originals/proxy_selection.py` rebuilds the Phase 0 survey selection with the `tastegraph_pipeline.abo_rules` rules and caps, which gives **6,440** image ids, the same number as the survey.
   - `python3 -I scripts/originals/fetch_selected.py --items …/proxy_selection.txt --dry-run --workers 16` sent one HEAD per image: 6,440 / 6,440 were found, **3,059,909,754 bytes (3.06 GB)** in total, a mean of ≈ 475 KB per image. The plan pass took 86.68 s.
   - The real pipeline selection adds image-quality and embedding-dedupe filters, so its total should be at or below this figure. `fetch_selected.py` re-checks the budget on the real list before it downloads anything.
4. **The originals are large enough to justify the 640 and 1024 px variants.**
   - Long edge of the 6,440 originals, from `images.csv.gz`: median 2,560 px, p05 1,000 px, p95 2,560 px.
   - 100 % are larger than 256 px, 97.0 % are ≥ 640 px and 89.7 % are ≥ 1,024 px.
5. **Fetch throughput.**
   - `fetch_selected.py --max-items 200 --workers 16` downloaded 200 originals: 75,060,946 bytes in 25.72 s, which is **2.92 MB/s**, with 0 retries. Each file's size matched its HEAD size.
   - `file` identified a spot-checked download as a 2560×2560 baseline JPEG.
   - A second run skipped all 200 files (resumable).
   - **Projected full fetch:** 3.06 GB ÷ 2.92 MB/s ≈ 1,048 s ≈ **17.5 min**.

### Recommendation: GO, through per-object fetch (not the tar walk)

- **Adopt option (b).** Run `fetch_selected.py --source objects` on the pipeline's real selection. Expect about 3.06 GB and about 20 minutes of download (both measured or projected above). Then generate the hi-res AVIF/WebP variants offline from the originals (512/1024 px since the Phase 2 amendment above). Variant byte sizes and encode time: see "Measurements" above.
- **Keep the small set** as the default and fallback for `make seed`, so a fresh clone does not need a 3 GB download. The originals path is an opt-in pipeline step.
- **Do not run the full tar walk.** It would take about 31 h for an index that the bucket listing and `images.csv.gz` already provide. `index_tar.py` (resumable with `--resume`, capped by `--max-members`) and `fetch_selected.py --source index` stay as a tested fallback, in case per-object access is ever withdrawn.
- **Licence:** the same CC BY 4.0 dataset and attribution as the small set (ADR-0001). The originals go to `data/raw/abo_originals/` (gitignored) and are never committed.
