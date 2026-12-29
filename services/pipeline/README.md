# tastegraph-pipeline

These are the offline jobs that turn the Amazon Berkeley Objects (ABO) data (ADR-0001) into the
Tastegraph catalog: Postgres rows, pgvector embeddings, projections and thumbnails.

- **Stages:** `ingest → images → embed → dedupe → project → load`. Every stage except `load` is
  cached by content hash in `data/derived/<stage>/`. `load` is an idempotent upsert.
- **Report:** [docs/data/pipeline_report.md](../../docs/data/pipeline_report.md) has the
  thresholds, the measured counts and timings, the projection storage convention and the
  environment variables.

```bash
make seed                                     # download ABO if missing, run everything, load DB + media
uv run tastegraph-pipeline seed --limit 1000  # same, no download (needs TASTEGRAPH_ABO_DIR populated)
uv run tastegraph-pipeline dedupe --limit 0   # any stage; runs upstream stages; 0 = whole capped catalog
uv run tastegraph-pipeline bench-embed --model siglip2-base --n 512
uv run tastegraph-pipeline --help
```

The modules are in `src/tastegraph_pipeline/`:

- `abo_rules.py`: the ADR-0001 rules, shared with `scripts/survey/`.
- `normalize.py`, `sampling.py`, `ingest.py`: listings to normalised items.
- `tarindex.py`: random access into `abo-images-small.tar` without extracting it.
- `images.py`: decoding, padding, AVIF/WebP thumbnails, blur placeholder, pHash and background
  whiteness.
- `embedders.py`, `zeroshot.py`, `embed.py`: the SigLIP 2 / DINOv2 registry, the batched embedder
  and the zero-shot non-product score.
- `dedupe.py`, `project.py`: the filters, then PCA, UMAP and k-medoids.
- `blobstore.py`: the `LocalFSStore` and `S3Store` media stores (MinIO or AWS).
- `load.py`: alembic, upserts and the HNSW index.
- `cache.py`, `config.py`, `cli.py`, `testing.py` (synthetic ABO fixtures for the tests).

Tests:

```bash
uv run pytest services/pipeline/tests             # unit tests, synthetic data only
# opt-in integration tests (throwaway containers):
TG_TEST_DATABASE_URL=postgresql://tastegraph:tastegraph@localhost:55441/tastegraph \
TG_TEST_S3_ENDPOINT=http://localhost:59000 TG_TEST_MODELS=1 uv run pytest services/pipeline/tests
```

Raw ABO data is untrusted:

- The pipeline reads it as data only and never executes anything from it.
- Tar members are read by offset, with size and pixel-count guards.
- Run ad-hoc Python on the raw data with `python -I`.
