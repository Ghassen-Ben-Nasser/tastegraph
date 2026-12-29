"""Typer CLI ``tastegraph-pipeline``.

Every stage command runs (or reuses from cache) the stages it depends on, so
``tastegraph-pipeline project --limit 1000`` is valid on a clean checkout. ``seed`` runs all six
stages and loads the result into Postgres + the media store.
"""

from __future__ import annotations

import io
import json
import time
from dataclasses import dataclass
from typing import Annotated, Any

import typer

from tastegraph_pipeline import __version__
from tastegraph_pipeline.cache import StageDir
from tastegraph_pipeline.config import Paths, database_url_from_env

app = typer.Typer(
    name="tastegraph-pipeline",
    help="Tastegraph offline pipeline: ingest, images, embed, dedupe, project, load (seed = all).",
    no_args_is_help=True,
)

DEFAULT_LIMIT = 1000

LimitOpt = Annotated[
    int, typer.Option("--limit", help="Category-balanced sample size; 0 = whole capped catalog.")
]
SeedOpt = Annotated[int, typer.Option("--seed", help="Seed for sampling, UMAP and k-medoids.")]
ModelsOpt = Annotated[
    list[str] | None, typer.Option("--models", help="Embedding models (registry names).")
]
ForceOpt = Annotated[
    bool, typer.Option("--force", help="Recompute the named stage even if cached.")
]


@dataclass
class Run:
    paths: Paths
    stages: dict[str, StageDir]


def _echo_stage(name: str, sd: StageDir, t0: float) -> None:
    m = sd.manifest()
    keys = {
        "ingest": ["n_items", "per_super_category"],
        "images": ["n_input", "n_kept", "rejected_by_reason"],
        "embed": ["n_items"],
        "dedupe": ["n_input", "n_removed_non_product", "n_removed_near_duplicate", "n_kept"],
        "project": ["projection_version"],
    }[name]
    summary = {k: m.get(k) for k in keys}
    if name == "embed":
        summary["models"] = [
            {
                "name": x["name"],
                "device": x["device"],
                "ms_per_image": x["timing"]["forward_ms_per_image_steady"],
            }
            for x in m["models"]
        ]
    typer.echo(f"[{name}] {sd.path} ({time.perf_counter() - t0:.1f}s) {json.dumps(summary)}")


def run_stages(
    upto: str,
    *,
    limit: int,
    seed: int,
    models: list[str] | None,
    force: str | None = None,
    pca_dim: int = 64,
    k: int = 48,
    batch_size: int = 32,
) -> Run:
    from tastegraph_pipeline import dedupe, embed, images, ingest, project

    order = ["ingest", "images", "embed", "dedupe", "project"]
    paths = Paths.from_env()
    out: dict[str, StageDir] = {}
    lim = None if limit <= 0 else limit
    mods = tuple(models) if models else embed.DEFAULT_MODELS
    for name in order[: order.index(upto) + 1]:
        t0 = time.perf_counter()
        f = force == name
        if name == "ingest":
            sd = ingest.run(paths, limit=lim, seed=seed, force=f)
        elif name == "images":
            sd = images.run(paths, out["ingest"], force=f)
        elif name == "embed":
            sd = embed.run(paths, out["images"], models=mods, batch_size=batch_size, force=f)
        elif name == "dedupe":
            sd = dedupe.run(paths, out["images"], out["embed"], force=f)
        else:
            sd = project.run(
                paths, out["embed"], out["dedupe"], pca_dim=pca_dim, k=k, seed=seed, force=f
            )
        out[name] = sd
        _echo_stage(name, sd, t0)
    return Run(paths, out)


@app.command()
def version() -> None:
    """Print the pipeline version."""
    typer.echo(__version__)


@app.command()
def ingest(limit: LimitOpt = DEFAULT_LIMIT, seed: SeedOpt = 0, force: ForceOpt = False) -> None:
    """Stage 1: ADR-0001 inclusion/dedupe, metadata normalization, balanced sample."""
    run_stages("ingest", limit=limit, seed=seed, models=None, force="ingest" if force else None)


@app.command()
def images(limit: LimitOpt = DEFAULT_LIMIT, seed: SeedOpt = 0, force: ForceOpt = False) -> None:
    """Stage 2: extract images, quality filter, pHash, thumbnails + blur placeholders."""
    run_stages("images", limit=limit, seed=seed, models=None, force="images" if force else None)


@app.command()
def embed(
    limit: LimitOpt = DEFAULT_LIMIT,
    seed: SeedOpt = 0,
    models: ModelsOpt = None,
    batch_size: Annotated[int, typer.Option(help="Images per forward pass.")] = 32,
    force: ForceOpt = False,
) -> None:
    """Stage 3: image embeddings (SigLIP 2 on MPS by default) + zero-shot product scores."""
    run_stages(
        "embed",
        limit=limit,
        seed=seed,
        models=models,
        batch_size=batch_size,
        force="embed" if force else None,
    )


@app.command()
def dedupe(
    limit: LimitOpt = DEFAULT_LIMIT,
    seed: SeedOpt = 0,
    models: ModelsOpt = None,
    force: ForceOpt = False,
) -> None:
    """Stage 4: non-product filter + pHash/cosine near-duplicate removal."""
    run_stages("dedupe", limit=limit, seed=seed, models=models, force="dedupe" if force else None)


@app.command()
def project(  # noqa: PLR0917 - Typer maps each parameter to a CLI option
    limit: LimitOpt = DEFAULT_LIMIT,
    seed: SeedOpt = 0,
    models: ModelsOpt = None,
    pca_dim: Annotated[int, typer.Option(help="PCA dimension (CatalogView.reduced).")] = 64,
    k: Annotated[int, typer.Option(help="k-medoids clusters (onboarding coverage set).")] = 48,
    force: ForceOpt = False,
) -> None:
    """Stage 5: PCA basis, UMAP 2-D, k-medoids clusters."""
    run_stages(
        "project",
        limit=limit,
        seed=seed,
        models=models,
        pca_dim=pca_dim,
        k=k,
        force="project" if force else None,
    )


def _load(run: Run, *, migrate: bool) -> dict[str, Any]:
    from tastegraph_pipeline import load as load_stage
    from tastegraph_pipeline.blobstore import store_from_env

    t0 = time.perf_counter()
    s = run.stages
    manifest = load_stage.run(
        run.paths,
        ingest_sd=s["ingest"],
        images_sd=s["images"],
        embed_sd=s["embed"],
        dedupe_sd=s["dedupe"],
        project_sd=s["project"],
        database_url=database_url_from_env(),
        store=store_from_env(run.paths.media_dir),
        run_migrations=migrate,
    )
    typer.echo(f"[load] ({time.perf_counter() - t0:.1f}s) {json.dumps(manifest)}")
    return manifest


@app.command()
def load(
    limit: LimitOpt = DEFAULT_LIMIT,
    seed: SeedOpt = 0,
    models: ModelsOpt = None,
    migrate: Annotated[bool, typer.Option(help="Run `alembic upgrade head` first.")] = True,
) -> None:
    """Stage 6: alembic upgrade, upload thumbnails, upsert items/embeddings/projections."""
    _load(run_stages("project", limit=limit, seed=seed, models=models), migrate=migrate)


@app.command()
def seed(
    limit: LimitOpt = DEFAULT_LIMIT,
    seed: SeedOpt = 0,
    models: ModelsOpt = None,
    migrate: Annotated[bool, typer.Option(help="Run `alembic upgrade head` first.")] = True,
) -> None:
    """Run all stages (cached) and load Postgres + the media store."""
    t0 = time.perf_counter()
    _load(run_stages("project", limit=limit, seed=seed, models=models), migrate=migrate)
    typer.echo(f"[seed] done in {time.perf_counter() - t0:.1f}s")


@app.command("bench-embed")
def bench_embed(
    model: Annotated[str, typer.Option(help="Registry model name.")] = "siglip2-base",
    n: Annotated[int, typer.Option(help="Real ABO images to embed (from the images stage).")] = 256,
    batch_size: Annotated[int, typer.Option()] = 32,
    repeats: Annotated[int, typer.Option()] = 3,
    device: Annotated[str | None, typer.Option(help="mps | cpu | cuda (default: auto).")] = None,
) -> None:
    """Time the pipeline embedder on real ABO images (ADR-0002 measurement)."""
    import platform
    import statistics

    import torch
    from PIL import Image

    from tastegraph_pipeline.cache import latest
    from tastegraph_pipeline.embedders import Embedder, get_spec
    from tastegraph_pipeline.images import load_images

    paths = Paths.from_env()
    sd = latest(paths.derived_dir, "images")
    if sd is None:
        raise typer.BadParameter("run `tastegraph-pipeline images` first")
    rows = load_images(sd)[:n]
    pil = [
        Image.open(io.BytesIO((sd.path / "src" / f"{r['image_id']}.jpg").read_bytes())).convert(
            "RGB"
        )
        for r in rows
    ]
    emb = Embedder.load(get_spec(model), device)
    emb.embed_images(pil[:batch_size], batch_size=batch_size)  # warm-up
    runs = [emb.embed_images(pil, batch_size=batch_size)[1] for _ in range(repeats)]
    fwd = [r["forward_ms_per_image_incl_warmup"] for r in runs]
    pre = [r["preprocess_ms_per_image"] for r in runs]
    typer.echo(
        json.dumps(
            {
                "model": get_spec(model).hf_id,
                "revision": get_spec(model).revision,
                "device": emb.device,
                "torch": torch.__version__,
                "machine": platform.machine(),
                "n_images": len(pil),
                "batch_size": batch_size,
                "repeats": repeats,
                "forward_ms_per_image_median": round(statistics.median(fwd), 2),
                "forward_ms_per_image_all": [round(x, 2) for x in fwd],
                "preprocess_ms_per_image_cpu_median": round(statistics.median(pre), 2),
            }
        )
    )


if __name__ == "__main__":
    app()
