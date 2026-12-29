"""Typer CLI for the offline pipeline. Commands are stubs until Phase 1."""

import typer

from tastegraph_pipeline import __version__

app = typer.Typer(
    name="tastegraph-pipeline",
    help="Tastegraph offline pipeline: ingest, clean, embed, project, load.",
    no_args_is_help=True,
)


@app.command()
def version() -> None:
    """Print the pipeline version."""
    typer.echo(__version__)


@app.command()
def ingest() -> None:
    """Ingest ABO listings metadata and images (TODO Phase 1)."""
    typer.echo("ingest: TODO Phase 1")


@app.command()
def embed() -> None:
    """Compute image embeddings for each configured model (TODO Phase 1)."""
    typer.echo("embed: TODO Phase 1")


@app.command()
def seed() -> None:
    """Load cleaned items, embeddings and projections into Postgres (TODO Phase 1)."""
    typer.echo("seed: TODO Phase 1")


if __name__ == "__main__":
    app()
