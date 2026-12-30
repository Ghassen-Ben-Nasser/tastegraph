# tastegraph-pipeline

These are the offline jobs that turn the Amazon Berkeley Objects (ABO) data (ADR-0001) into the
Tastegraph catalog: Postgres rows, pgvector embeddings, projections and thumbnails.

- **Stages:** `ingest → images → embed → dedupe → project → eval_bundle → load`, plus the
  `originals → hires` step (`seed` default: auto, see below). Every stage except `load` is cached by content hash in
  `data/derived/<stage>/`. `load` is an idempotent upsert.
- **Spaces:** SigLIP 2, DINOv2 and the derived `hybrid` (the default served space) are loaded
  into Postgres. The held-out CLIP B/32 (`clip-heldout`, `served: false`) is written only to the
  eval bundle (`data/derived/eval_bundle/<projection_version>/`) and the load stage refuses it.
- **Report:** [docs/data/pipeline_report.md](../../docs/data/pipeline_report.md) has the
  thresholds, the measured counts and timings, the projection storage convention and the
  environment variables.

```bash
make seed                                     # download ABO if missing, run everything (whole capped catalog), load DB + media
SEED_LIMIT=300 make seed                      # a category-balanced slice (CI, quick checks)
SEED_ORIGINALS=1 make seed                    # force the originals fetch (default unset = auto; 0 = 256 px only)
uv run tastegraph-pipeline seed               # no ABO download; originals auto: reuse the ones on disk, fetch missing ones (--limit 0, disk guard)
uv run tastegraph-pipeline seed --no-originals  # 256 px variants only (what make seed passes with SEED_ORIGINALS=0)
uv run tastegraph-pipeline dedupe --limit 300 # any stage; runs upstream stages; default 0 = whole capped catalog
uv run tastegraph-pipeline bundle             # (re)write the eval bundle
uv run tastegraph-pipeline originals          # fetch originals (disk guard, SHA-256 / ETag checked) + encode hi-res variants
uv run tastegraph-pipeline activate <projection_version>   # roll back to an already loaded version
uv run tastegraph-pipeline bench-embed --model dinov2-base --n 512
uv run tastegraph-pipeline --help
```

The modules are in `src/tastegraph_pipeline/`:

- `abo_rules.py`: the ADR-0001 rules, shared with `scripts/survey/`.
- `normalize.py`, `sampling.py`, `ingest.py`: listings to normalised items.
- `tarindex.py`: random access into `abo-images-small.tar` without extracting it.
- `images.py`: decoding, padding, AVIF/WebP thumbnails, blur placeholder, pHash and background
  whiteness.
- `embedders.py`, `zeroshot.py`, `embed.py`: the SigLIP 2 / DINOv2 / held-out CLIP registry, the
  hybrid space, the batched embedder and the zero-shot non-product / scene / brand-mark scores.
- `dedupe.py`, `project.py`: the filters (brand marks, leader dedupe, design-family / model-line
  variant collapse, family cap, photo tag, onboarding-medoid exclusions), then PCA, UMAP,
  k-medoids and the cluster summaries.
- `bundle.py`: the eval bundle (format owned by `tastegraph_eval.bundle`).
- `hires.py`: the originals fetch (disk guard, pinned `images.csv.gz`) and the 512 / 1024 px
  variants.
- `curation.py`: the gallery-curation rules of ingest (non-furniture exclusions, head-noun
  category override; review UX2-07 / UX2-24) and the furniture / design-decor allowlist with
  its furniture-noun guard (Phase 5, QA3-X01). `normalize.py` holds the title stem, design
  family and model line that ingest and dedupe share.
- `blobstore.py`: the `LocalFSStore` and `S3Store` media stores (MinIO or AWS).
- `load.py`: alembic, upserts and the HNSW index.
- `cache.py`, `config.py`, `cli.py`, `testing.py` (synthetic ABO fixtures for the tests).

Tests:

```bash
uv run pytest services/pipeline/tests             # unit tests, synthetic data only
# opt-in integration tests (throwaway containers):
TG_TEST_DATABASE_URL=postgresql://tastegraph:tastegraph@localhost:55520/tastegraph \
TG_TEST_S3_ENDPOINT=http://localhost:59520 TG_TEST_MODELS=1 uv run pytest services/pipeline/tests
```

Raw ABO data is untrusted:

- The pipeline reads it as data only and never executes anything from it.
- Tar members are read by offset, with size and pixel-count guards.
- Run ad-hoc Python on the raw data with `python -I`.
