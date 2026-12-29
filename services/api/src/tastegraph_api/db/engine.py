"""Async engine and session factory.

The database URL is read from ``TASTEGRAPH_DATABASE_URL``. Plain ``postgres://`` /
``postgresql://`` URLs (as handed out by managed Postgres providers) are rewritten to the
``postgresql+asyncpg://`` driver form.
"""

from __future__ import annotations

import os

from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker
from sqlalchemy.ext.asyncio import create_async_engine as _create_async_engine

DATABASE_URL_ENV = "TASTEGRAPH_DATABASE_URL"
DEFAULT_DATABASE_URL = "postgresql+asyncpg://tastegraph:tastegraph@localhost:5432/tastegraph"


def normalize_database_url(url: str) -> str:
    """Return ``url`` with the asyncpg driver selected.

    >>> normalize_database_url("postgres://u:p@h:5432/d")
    'postgresql+asyncpg://u:p@h:5432/d'
    >>> normalize_database_url("postgresql+asyncpg://u:p@h/d")
    'postgresql+asyncpg://u:p@h/d'
    """
    for prefix in ("postgres://", "postgresql://"):
        if url.startswith(prefix):
            return "postgresql+asyncpg://" + url[len(prefix) :]
    return url


def database_url_from_env(default: str = DEFAULT_DATABASE_URL) -> str:
    """Read and normalize the database URL from the environment."""
    return normalize_database_url(os.environ.get(DATABASE_URL_ENV, default))


def create_engine(
    url: str | None = None,
    *,
    pool_size: int = 5,
    max_overflow: int = 5,
    pool_timeout_s: float = 5.0,
    statement_timeout_ms: int = 5_000,
    echo: bool = False,
) -> AsyncEngine:
    """Create the process-wide :class:`AsyncEngine`.

    ``pool_pre_ping`` guards against connections dropped by a managed Postgres proxy, and a
    server-side ``statement_timeout`` bounds any runaway query so request latency stays bounded.
    """
    return _create_async_engine(
        normalize_database_url(url) if url is not None else database_url_from_env(),
        pool_size=pool_size,
        max_overflow=max_overflow,
        pool_timeout=pool_timeout_s,
        pool_pre_ping=True,
        echo=echo,
        connect_args={
            "server_settings": {
                "application_name": "tastegraph-api",
                "statement_timeout": str(statement_timeout_ms),
            }
        },
    )


def create_session_factory(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    """Session factory; ``expire_on_commit=False`` so ORM rows stay readable after commit."""
    return async_sessionmaker(engine, expire_on_commit=False, autoflush=False)
