"""Typer CLI ``tastegraph-pipeline``.

Every stage command runs (or reuses from cache) the stages it depends on, so
``tastegraph-pipeline project --limit 1000`` is valid on a clean checkout. ``seed`` runs every
stage, writes the eval bundle and loads the result into Postgres + the media store;
``seed`` also adds the 512 / 1024 px variants from the ABO originals of the kept catalog:
``--originals`` fetches them (disk-guarded), ``--no-originals`` skips them, and the default
(neither flag, ``auto``, review UX2-06) uses the originals already on disk and fetches the
missing ones only for the whole catalog when the bucket is reachable and the disk guard passes;
in ``auto`` a failed fetch falls back to what is on disk (or the 256 px images).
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

DEFAULT_LIMIT = 0
"""0 = the whole capped catalog (the Phase 2 default); tests and CI pass a small ``--limit``."""

LimitOpt = Annotated[
    int, typer.Option("--limit", help="Category-balanced sample size; 0 = whole capped catalog.")
]
OriginalsOpt = Annotated[
    bool | None,
    typer.Option(
        "--originals/--no-originals",
        help="Fetch the kept items' ABO originals (disk-guarded) and add 512/1024 px variants. "
        "Neither flag = auto: use originals on disk; fetch missing ones for --limit 0 only.",
    ),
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
        "dedupe": [
            "n_input",
            "n_removed_non_product",
            "n_removed_near_duplicate",
            "n_removed_by_reason",
            "n_kept",
            "photo_kind_counts",
        ],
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
        if m.get("hybrid"):
            summary["hybrid"] = {k: m["hybrid"][k] for k in ("model_version", "dim", "w")}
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
            sd = dedupe.run(paths, out["images"], out["embed"], out["ingest"], force=f)
        else:
            sd = project.run(
                paths,
                out["embed"],
                out["dedupe"],
                out["ingest"],
                pca_dim=pca_dim,
                k=k,
                seed=seed,
                force=f,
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


def _bundle(run: Run, *, force: bool = False) -> str:
    from tastegraph_pipeline import bundle as bundle_stage

    t0 = time.perf_counter()
    s = run.stages
    out = bundle_stage.run(
        run.paths,
        ingest_sd=s["ingest"],
        embed_sd=s["embed"],
        dedupe_sd=s["dedupe"],
        project_sd=s["project"],
        force=force,
    )
    m = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    typer.echo(
        f"[eval_bundle] {out} ({time.perf_counter() - t0:.1f}s) "
        f"{json.dumps({'items': m['counts']['items'], 'personas': m['counts'].get('personas')})}"
    )
    return str(out)


def originals_plan(mode: bool | None, *, limit: int, cached: bool, reachable: bool) -> str:
    """What the originals step does: ``fetch`` | ``disk`` (variants from originals on disk
    only) | ``skip``. ``mode`` is ``--originals`` (True), ``--no-originals`` (False) or auto."""
    if mode is False:
        return "skip"
    if mode is True:
        return "fetch"
    if limit <= 0 and reachable:
        return "fetch"
    return "disk" if cached else "skip"


def _originals(
    run: Run, mode: bool | None = True, *, limit: int = DEFAULT_LIMIT
) -> StageDir | None:
    """Disk-guarded fetch of the kept items' originals, then their 512/1024 variants."""
    from tastegraph_pipeline import hires

    cached = hires.cached_originals(run.paths)
    plan = originals_plan(
        mode,
        limit=limit,
        cached=cached,
        reachable=mode is None and limit <= 0 and hires.reachable(),
    )
    typer.echo(f"[originals] mode={'auto' if mode is None else mode} plan={plan}")
    if plan == "skip":
        return None
    if plan == "fetch":
        t0 = time.perf_counter()
        try:
            report = hires.fetch_originals(run.paths, run.stages["ingest"], run.stages["dedupe"])
        except (RuntimeError, OSError) as exc:
            if mode is True:
                raise
            report = {"status": "failed", "error": str(exc)[-500:]}
        typer.echo(f"[originals] ({time.perf_counter() - t0:.1f}s) {json.dumps(report)}")
        if report["status"] not in ("ok", "dry_run"):
            typer.echo(f"[originals] {report['status']}: continuing with the originals on disk")
    t1 = time.perf_counter()
    sd = hires.run(run.paths, run.stages["ingest"], run.stages["dedupe"])
    if sd is None:
        typer.echo("[hires] no originals on disk for this selection; 256 px variants only")
        return None
    m = sd.manifest()
    summary = {
        k: m[k] for k in ("n_originals", "n_encoded", "variant_total_bytes", "rejected_by_reason")
    }
    typer.echo(f"[hires] {sd.path} ({time.perf_counter() - t1:.1f}s) {json.dumps(summary)}")
    return sd


def _labels(run: Run) -> StageDir | None:
    """Facet-label vocabulary (UX2-03; cached). A failure only costs the zero-shot labels."""
    from tastegraph_pipeline import labels as labels_stage

    t0 = time.perf_counter()
    try:
        sd = labels_stage.build(run.paths)
    except Exception as exc:  # labels are optional words: never block a seed on them
        typer.echo(f"[labels] skipped ({type(exc).__name__}: {exc}); facets keep category labels")
        return None
    typer.echo(f"[labels] {sd.path} ({time.perf_counter() - t0:.1f}s)")
    return sd


def _load(run: Run, *, migrate: bool, hires_sd: StageDir | None = None) -> dict[str, Any]:
    from tastegraph_pipeline import load as load_stage
    from tastegraph_pipeline.blobstore import store_from_env

    t0 = time.perf_counter()
    s = run.stages
    labels_sd = _labels(run)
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
        hires_sd=hires_sd,
        labels_sd=labels_sd,
    )
    typer.echo(f"[load] ({time.perf_counter() - t0:.1f}s) {json.dumps(manifest)}")
    return manifest


@app.command()
def bundle(
    limit: LimitOpt = DEFAULT_LIMIT,
    seed: SeedOpt = 0,
    force: ForceOpt = False,
) -> None:
    """Stage 7: write the eval bundle (all four embedding spaces + attributes + clusters)."""
    _bundle(run_stages("project", limit=limit, seed=seed, models=None), force=force)


@app.command()
def originals(limit: LimitOpt = DEFAULT_LIMIT, seed: SeedOpt = 0) -> None:
    """Opt-in: fetch the kept items' ABO originals (disk-guarded), encode 512/1024 variants."""
    _originals(run_stages("dedupe", limit=limit, seed=seed, models=None))


@app.command()
def load(
    limit: LimitOpt = DEFAULT_LIMIT,
    seed: SeedOpt = 0,
    models: ModelsOpt = None,
    migrate: Annotated[bool, typer.Option(help="Run `alembic upgrade head` first.")] = True,
    with_originals: OriginalsOpt = False,
) -> None:
    """Stage 6: alembic upgrade, upload thumbnails, upsert items/embeddings/projections."""
    run = run_stages("project", limit=limit, seed=seed, models=models)
    _load(run, migrate=migrate, hires_sd=_originals(run, True) if with_originals else None)


@app.command()
def seed(  # noqa: PLR0917 - Typer maps each parameter to a CLI option
    limit: LimitOpt = DEFAULT_LIMIT,
    seed: SeedOpt = 0,
    models: ModelsOpt = None,
    migrate: Annotated[bool, typer.Option(help="Run `alembic upgrade head` first.")] = True,
    with_originals: OriginalsOpt = None,
    eval_bundle: Annotated[
        bool, typer.Option("--bundle/--no-bundle", help="Write the eval bundle.")
    ] = True,
) -> None:
    """Run all stages (cached), write the eval bundle, load Postgres + the media store."""
    t0 = time.perf_counter()
    run = run_stages("project", limit=limit, seed=seed, models=models)
    if eval_bundle:
        _bundle(run)
    _load(run, migrate=migrate, hires_sd=_originals(run, with_originals, limit=limit))
    typer.echo(f"[seed] done in {time.perf_counter() - t0:.1f}s")


@app.command()
def activate(
    projection_version: Annotated[str, typer.Argument(help="A loaded projection_version.")],
) -> None:
    """Re-activate an already loaded projection version (every served model and kind)."""
    from tastegraph_pipeline import load as load_stage

    typer.echo(
        json.dumps(
            load_stage.activate_projection_version(database_url_from_env(), projection_version)
        )
    )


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
