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
2. **Selective fetch.** Map each selected item's `main_image_id` to its original's member path through the images metadata CSV, then fetch only those byte ranges and resize to 1024 px offline (ADR-0008 variant scheme).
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

- Per-variant byte sizes, total bucket size, encode time per image: **TBD (measured in Phase 1)** by the pipeline thumbnail step.
- CDN/LCP effect: **TBD (Phase 3, Lighthouse)**.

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

- **Adopt option (b).** Run `fetch_selected.py --source objects` on the pipeline's real selection. Expect about 3.06 GB and about 20 minutes of download (both measured or projected above). Then generate the 640/1024 px AVIF/WebP variants offline from the originals. Variant byte sizes and encode time are **TBD (pipeline thumbnail step, Phase 1/2)**.
- **Keep the small set** as the default and fallback for `make seed`, so a fresh clone does not need a 3 GB download. The originals path is an opt-in pipeline step.
- **Do not run the full tar walk.** It would take about 31 h for an index that the bucket listing and `images.csv.gz` already provide. `index_tar.py` (resumable with `--resume`, capped by `--max-members`) and `fetch_selected.py --source index` stay as a tested fallback, in case per-object access is ever withdrawn.
- **Licence:** the same CC BY 4.0 dataset and attribution as the small set (ADR-0001). The originals go to `data/raw/abo_originals/` (gitignored) and are never committed.
