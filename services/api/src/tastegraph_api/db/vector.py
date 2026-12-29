"""pgvector helpers: per-embedding-space HNSW indexes and the kNN query that uses them.

``embeddings.vec`` is a dimensionless ``vector`` column because different models have different
dimensions. pgvector can only build an HNSW index over a fixed dimension, so each
(model, model_version) gets its own *partial expression index*::

    CREATE INDEX ix_embeddings_hnsw_<md5[:12]> ON embeddings
      USING hnsw ((vec::vector(<dim>)) vector_cosine_ops)
      WHERE model = '<model>' AND model_version = '<model_version>';

The index is created by the SQL function ``tastegraph_ensure_embedding_hnsw`` (defined in
migration 0001) after the pipeline has backfilled a new embedding version, so a new model version
can be indexed and switched to without downtime. A query hits the index only if it repeats the
same cast and the same WHERE predicate -- :func:`knn_statement` builds exactly that.

Whether the API serves kNN from pgvector or from an in-process numpy matrix is decided by
measurement in ADR-0003; this module is the pgvector half of that comparison.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence

from sqlalchemy import TextClause, text
from sqlalchemy.ext.asyncio import AsyncConnection

MAX_HNSW_DIM = 2000
"""pgvector's HNSW limit for the ``vector`` type."""


def hnsw_index_name(model: str, model_version: str) -> str:
    """Python mirror of the index name computed by ``tastegraph_ensure_embedding_hnsw``."""
    digest = hashlib.md5(f"{model}@{model_version}".encode(), usedforsecurity=False).hexdigest()
    return f"ix_embeddings_hnsw_{digest[:12]}"


def _check_dim(dim: int) -> int:
    if not isinstance(dim, int) or isinstance(dim, bool) or not 1 <= dim <= MAX_HNSW_DIM:
        raise ValueError(f"dim must be an int in [1, {MAX_HNSW_DIM}], got {dim!r}")
    return dim


async def ensure_hnsw_index(
    conn: AsyncConnection,
    model: str,
    model_version: str,
    dim: int,
    *,
    m: int = 16,
    ef_construction: int = 64,
) -> str:
    """Create (if missing) the partial HNSW index for one embedding space; return its name."""
    result = await conn.execute(
        text("SELECT tastegraph_ensure_embedding_hnsw(:model, :mv, :dim, :m, :efc)"),
        {
            "model": model,
            "mv": model_version,
            "dim": _check_dim(dim),
            "m": m,
            "efc": ef_construction,
        },
    )
    return str(result.scalar_one())


def format_vector(values: Sequence[float]) -> str:
    """Render a vector as a pgvector text literal, e.g. ``[0.1,0.2]``."""
    return "[" + ",".join(repr(float(v)) for v in values) + "]"


def knn_statement(dim: int) -> TextClause:
    """Cosine kNN over one embedding space, written so the planner can use the partial index.

    Bind parameters: ``q`` (pgvector text literal, see :func:`format_vector`), ``model``,
    ``model_version``, ``k``. Returns ``item_id`` and cosine ``distance`` (``1 - cos``).
    The dimension is interpolated (it must be a literal in the cast) after validation.
    """
    d = _check_dim(dim)
    expr = f"vec::vector({d})"
    q = f"CAST(:q AS vector({d}))"
    return text(
        f"SELECT item_id, {expr} <=> {q} AS distance "  # noqa: S608 - d is a validated int
        "FROM embeddings "
        "WHERE model = :model AND model_version = :model_version "
        f"ORDER BY {expr} <=> {q} "
        "LIMIT :k"
    )
