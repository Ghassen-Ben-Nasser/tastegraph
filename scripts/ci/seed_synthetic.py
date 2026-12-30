"""CI-sized seed for the compose stack: a synthetic ABO catalog through the real pipeline.

Review COR-05: the E2E job must run the Playwright suite against the docker compose stack, but
``make seed`` needs the 3.25 GB ABO image archive and the SigLIP 2 / DINOv2 weights.
This script needs neither. It

1. writes a tiny synthetic ABO download (``tastegraph_pipeline.testing.build_abo``: listings
   plus a tar of generated 256 px product shots, 1.7 MB) under ``--work``;
2. runs the real ``ingest -> images -> dedupe -> project`` stages on it, with the torch-free
   ``fake_embed_stage`` in place of the model forward pass (same file layout, same four
   spaces, Gaussian vectors seeded by each image's SHA-256);
3. runs the real ``load`` stage: ``alembic upgrade head``, the thumbnails into ``--media-dir``,
   items / embeddings / projections / HNSW indexes into ``TASTEGRAPH_DATABASE_URL``.

So the stack serves real pipeline output (real thumbnails, real projections, real DB rows) of
synthetic products. Recommendations are meaningless by construction (random embeddings); the
E2E suite tests the product's behaviour, never its taste. Facet labels fall back to
categories (the label vocabulary needs the SigLIP 2 text tower).

Usage::

    TASTEGRAPH_DATABASE_URL=postgresql://tastegraph:tastegraph@localhost:5432/tastegraph \\
      uv run python scripts/ci/seed_synthetic.py --work data/derived/ci_seed \\
        --media-dir data/derived/ci_seed/media --media-base-url http://localhost:8000/media
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import shutil
import sys
import time
from typing import Any

from tastegraph_pipeline import dedupe, images, ingest, load, project
from tastegraph_pipeline.blobstore import LocalFSStore
from tastegraph_pipeline.config import Paths, database_url_from_env
from tastegraph_pipeline.testing import build_abo, fake_embed_stage

DEFAULT_PER_TYPE = 40
"""Items per synthetic category (8 categories): ~320 items, enough for every E2E stage."""


def seed(
    *,
    work: pathlib.Path,
    media_dir: pathlib.Path,
    media_base_url: str,
    database_url: str,
    per_type: int = DEFAULT_PER_TYPE,
    pca_dim: int = 16,
    k: int = 12,
    fresh: bool = False,
) -> dict[str, Any]:
    if fresh and work.exists():
        shutil.rmtree(work)
    abo = work / "abo"
    if not (abo / "abo-images-small.tar").is_file():
        if abo.exists():
            shutil.rmtree(abo)
        abo.mkdir(parents=True)
        build_abo(abo, n_per_type=per_type)
    paths = Paths(abo_dir=abo, derived_dir=work / "derived", media_dir=media_dir)

    t0 = time.perf_counter()
    sd_i = ingest.run(paths, limit=None, seed=0)
    sd_img = images.run(paths, sd_i, workers=2)
    sd_e = fake_embed_stage(paths, sd_img)
    sd_d = dedupe.run(paths, sd_img, sd_e, sd_i)
    sd_p = project.run(paths, sd_e, sd_d, sd_i, pca_dim=pca_dim, k=k, seed=0)
    manifest = load.run(
        paths,
        ingest_sd=sd_i,
        images_sd=sd_img,
        embed_sd=sd_e,
        dedupe_sd=sd_d,
        project_sd=sd_p,
        database_url=database_url,
        store=LocalFSStore(media_dir, media_base_url),
        run_migrations=True,
    )
    manifest["seed_synthetic_s"] = round(time.perf_counter() - t0, 1)
    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--work", type=pathlib.Path, default=pathlib.Path("data/derived/ci_seed"))
    ap.add_argument("--media-dir", type=pathlib.Path, default=None)
    ap.add_argument(
        "--media-base-url",
        default=f"http://localhost:{os.environ.get('API_PORT', '8000')}/media",
    )
    ap.add_argument("--per-type", type=int, default=DEFAULT_PER_TYPE)
    ap.add_argument("--fresh", action="store_true", help="Delete --work first.")
    args = ap.parse_args(argv)
    media = args.media_dir if args.media_dir is not None else args.work / "media"
    manifest = seed(
        work=args.work.resolve(),
        media_dir=media.resolve(),
        media_base_url=args.media_base_url,
        database_url=database_url_from_env(),
        per_type=args.per_type,
        fresh=args.fresh,
    )
    keys = ("n_items", "db_rows_items", "db_rows_embeddings", "media", "seed_synthetic_s")
    print(json.dumps({k: manifest.get(k) for k in keys}))
    if not manifest.get("n_items"):
        print("seed_synthetic: no items loaded", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
