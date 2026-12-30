"""Alembic environment (async, asyncpg).

URL resolution order: ``alembic -x db_url=...`` (local use) > ``TASTEGRAPH_MIGRATION_DATABASE_URL``
(the schema owner; ``tastegraph-migrate`` relies on it, so the owner password never reaches argv,
review DS-P7-08) > ``TASTEGRAPH_DATABASE_URL`` > local default.
"""

from __future__ import annotations

import asyncio
from logging.config import fileConfig

from alembic import context
from sqlalchemy import pool
from sqlalchemy.engine import Connection
from sqlalchemy.ext.asyncio import create_async_engine

import tastegraph_api.db.models  # noqa: F401  (registers tables on Base.metadata)
from tastegraph_api.db.base import Base
from tastegraph_api.db.engine import normalize_database_url
from tastegraph_api.db.wait import migration_url

config = context.config
if config.config_file_name is not None:
    fileConfig(config.config_file_name)

target_metadata = Base.metadata


def _database_url() -> str:
    override = context.get_x_argument(as_dictionary=True).get("db_url")
    return normalize_database_url(override or migration_url())


def _configure(connection: Connection | None = None, url: str | None = None) -> None:
    context.configure(
        connection=connection,
        url=url,
        target_metadata=target_metadata,
        compare_type=True,
        compare_server_default=True,
        literal_binds=url is not None,
        transaction_per_migration=True,
    )


def run_migrations_offline() -> None:
    """Emit SQL to stdout (``alembic upgrade head --sql``)."""
    _configure(url=_database_url())
    with context.begin_transaction():
        context.run_migrations()


def _run_sync(connection: Connection) -> None:
    _configure(connection=connection)
    with context.begin_transaction():
        context.run_migrations()


async def run_migrations_online() -> None:
    engine = create_async_engine(_database_url(), poolclass=pool.NullPool)
    async with engine.connect() as connection:
        await connection.run_sync(_run_sync)
    await engine.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    asyncio.run(run_migrations_online())
