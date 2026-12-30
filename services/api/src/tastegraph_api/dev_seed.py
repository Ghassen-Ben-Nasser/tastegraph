"""Seed a **synthetic** catalog into Postgres (tests, local latency loops; never real data).

The real catalog is loaded by the pipeline (``make seed``). This module writes the same tables
the pipeline writes (``items``, ``item_images``, ``embeddings``, active ``pca`` / ``umap2d`` /
``kmedoids`` projections and their points) from
:func:`tastegraph_ml.testing.synthetic_catalog`, so the API can be exercised end to end without
the dataset. Item titles say "Synthetic"; images point at placeholder keys that do not exist.

Usage::

    TASTEGRAPH_DATABASE_URL=postgresql+asyncpg://... \\
      uv run python -m tastegraph_api.dev_seed --n 1000 --dim 768 --reduced-dim 64 --reset
"""

from __future__ import annotations

import argparse
import asyncio
import json

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

from tastegraph_api.db.engine import create_engine
from tastegraph_api.db.vector import format_vector
from tastegraph_api.settings import Settings
from tastegraph_ml import CatalogView
from tastegraph_ml.testing import synthetic_catalog

__all__ = ["SYNTHETIC_MODEL", "reset_catalog", "seed_catalog", "seed_embedding_version"]

SYNTHETIC_MODEL = "synthetic/random-unit"
"""``embeddings.model`` written by :func:`tastegraph_ml.testing.synthetic_catalog`."""

_CATALOG_TABLES = ("projection_points", "projections", "embeddings", "item_images", "items")


async def reset_catalog(engine: AsyncEngine) -> None:
    """Delete every catalog row (sessions keep their rows; their catalog pins become stale)."""
    async with engine.begin() as conn:
        for table in _CATALOG_TABLES:
            await conn.execute(text(f"DELETE FROM {table}"))  # noqa: S608 - fixed table names


async def seed_catalog(engine: AsyncEngine, catalog: CatalogView) -> None:
    """Write ``catalog`` (items, images, embeddings, active projections) in one transaction."""
    ids = catalog.item_ids
    async with engine.begin() as conn:
        await conn.execute(
            text(
                "INSERT INTO items (id, title, category, attributes) "
                "VALUES (:id, :title, :category, CAST(:attrs AS jsonb))"
            ),
            [
                {
                    "id": item_id,
                    "title": f"Synthetic {cat} {n}",
                    "category": cat,
                    "attrs": json.dumps({"synthetic": True}),
                }
                for n, (item_id, cat) in enumerate(zip(ids, catalog.categories, strict=True))
            ],
        )
        await conn.execute(
            text(
                "INSERT INTO item_images (id, item_id, role, width, height, storage_key, variants)"
                " VALUES (:id, :item_id, 'main', 256, 256, :key, CAST(:variants AS jsonb))"
            ),
            [
                {
                    "id": f"{item_id}-main",
                    "item_id": item_id,
                    "key": f"img/{item_id}/256.webp",
                    "variants": json.dumps(
                        [
                            {
                                "format": "webp",
                                "width": 256,
                                "height": 256,
                                "key": f"img/{item_id}/256.webp",
                            },
                            {
                                "format": "avif",
                                "width": 256,
                                "height": 256,
                                "key": f"img/{item_id}/256.avif",
                            },
                        ]
                    ),
                }
                for item_id in ids
            ],
        )
        await _insert_version(conn, catalog)


async def seed_embedding_version(
    engine: AsyncEngine, catalog: CatalogView, *, activate: bool = True
) -> None:
    """Add another embedding version of already-seeded items (a re-embedding backfill).

    Writes ``catalog``'s embeddings and its ``pca`` / ``umap2d`` / ``kmedoids`` projections for
    ``(catalog.embedding_model, catalog.embedding_model_version)``. With ``activate`` the
    other versions' projections of the same model are deactivated in the same transaction:
    exactly the pipeline's "flip the active version" step (ADR-0006).
    """
    async with engine.begin() as conn:
        if activate:
            await conn.execute(
                text(
                    "UPDATE projections SET is_active = false "
                    "WHERE model = :model AND model_version <> :mv AND is_active"
                ),
                {"model": catalog.embedding_model, "mv": catalog.embedding_model_version},
            )
        await _insert_version(conn, catalog, active=activate)


async def _insert_version(
    conn: AsyncConnection, catalog: CatalogView, *, active: bool = True
) -> None:
    ids = catalog.item_ids
    model, version = catalog.embedding_model, catalog.embedding_model_version
    await conn.execute(
        text(
            "INSERT INTO embeddings (item_id, model, model_version, dim, vec) "
            "VALUES (:item_id, :model, :mv, :dim, CAST(:vec AS vector))"
        ),
        [
            {
                "item_id": item_id,
                "model": model,
                "mv": version,
                "dim": catalog.dim,
                "vec": format_vector(catalog.embeddings[i].tolist()),
            }
            for i, item_id in enumerate(ids)
        ],
    )
    medoids = set(catalog.medoid_indices.tolist())
    for kind, coords in (
        ("pca", catalog.reduced),
        ("umap2d", catalog.umap_xy),
        ("kmedoids", None),
    ):
        pid = (
            await conn.execute(
                text(
                    "INSERT INTO projections (model, model_version, kind, version, n_items, "
                    "is_active) VALUES (:model, :mv, :kind, :version, :n, :active) RETURNING id"
                ),
                {
                    "model": model,
                    "mv": version,
                    "kind": kind,
                    "version": catalog.projection_version,
                    "n": catalog.size,
                    "active": active,
                },
            )
        ).scalar_one()
        await conn.execute(
            text(
                "INSERT INTO projection_points (projection_id, item_id, coords, cluster, "
                "is_medoid) VALUES (:pid, :item_id, :coords, :cluster, :medoid)"
            ),
            [
                {
                    "pid": pid,
                    "item_id": item_id,
                    "coords": None if coords is None else coords[i].tolist(),
                    "cluster": int(catalog.cluster_labels[i]) if coords is None else None,
                    "medoid": coords is None and i in medoids,
                }
                for i, item_id in enumerate(ids)
            ],
        )


async def _main(args: argparse.Namespace) -> None:
    engine = create_engine(Settings().database_url)
    try:
        if args.reset:
            await reset_catalog(engine)
        cat = synthetic_catalog(
            n=args.n, dim=args.dim, reduced_dim=args.reduced_dim, seed=args.seed
        )
        await seed_catalog(engine, cat)
        print(f"seeded {cat.size} synthetic items ({cat.embedding_model}, dim {cat.dim})")
    finally:
        await engine.dispose()


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--n", type=int, default=1000)
    parser.add_argument("--dim", type=int, default=768)
    parser.add_argument("--reduced-dim", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--reset", action="store_true", help="delete existing catalog rows first")
    asyncio.run(_main(parser.parse_args()))


if __name__ == "__main__":
    main()
