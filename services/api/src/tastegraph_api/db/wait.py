"""Wait until the migration database accepts connections (``tastegraph-migrate``, review DS-P7-08).

``python -m tastegraph_api.db.wait`` reads the URL from the environment, never from argv, so
the owner password does not show up in ``ps`` or ``/proc/<pid>/cmdline``:
``TASTEGRAPH_MIGRATION_DATABASE_URL``, else ``TASTEGRAPH_DATABASE_URL``.

Only "not reachable yet" is retried (connection refused / reset, DNS not resolvable yet,
timeouts, "the database system is starting up"). Anything else (a wrong password, a missing
database, a permission error) fails at once, so a release step reports a real error in seconds
instead of repeating it for a minute.

Exit codes: 0 reachable, 1 still unreachable after ``TASTEGRAPH_MIGRATE_ATTEMPTS`` tries
(``TASTEGRAPH_MIGRATE_RETRY_S`` apart), 2 a non-retryable error.
"""

from __future__ import annotations

import asyncio
import os
import sys
from collections.abc import Awaitable, Callable

import asyncpg

from tastegraph_api.db.engine import (
    DATABASE_URL_ENV,
    DEFAULT_DATABASE_URL,
    normalize_database_url,
)

__all__ = ["MIGRATION_URL_ENV", "asyncpg_dsn", "main", "migration_url", "wait_for_database"]

MIGRATION_URL_ENV = "TASTEGRAPH_MIGRATION_DATABASE_URL"

Connect = Callable[[str], Awaitable[None]]


def migration_url(env: dict[str, str] | None = None) -> str:
    """The URL migrations use: the owner URL if set, else the server URL, else the local default."""
    env = dict(os.environ) if env is None else env
    return env.get(MIGRATION_URL_ENV) or env.get(DATABASE_URL_ENV) or DEFAULT_DATABASE_URL


def asyncpg_dsn(url: str) -> str:
    """Any accepted database URL -> the ``postgresql://...`` form asyncpg takes.

    >>> asyncpg_dsn("postgresql+asyncpg://u:p@h:5432/d")
    'postgresql://u:p@h:5432/d'
    >>> asyncpg_dsn("postgres://u:p@h/d")
    'postgresql://u:p@h/d'
    """
    return normalize_database_url(url).replace("postgresql+asyncpg://", "postgresql://", 1)


def _retryable(exc: BaseException) -> bool:
    return isinstance(
        exc, OSError | TimeoutError | asyncio.TimeoutError | asyncpg.CannotConnectNowError
    )


async def _connect(dsn: str) -> None:
    conn = await asyncpg.connect(dsn, timeout=5)
    await conn.close()


async def wait_for_database(
    url: str,
    attempts: int,
    retry_s: float,
    *,
    connect: Connect = _connect,
    log: Callable[[str], None] = lambda msg: print(msg, file=sys.stderr),
) -> int:
    """Try to connect up to ``attempts`` times; return the exit code described above."""
    dsn = asyncpg_dsn(url)
    for attempt in range(1, max(attempts, 1) + 1):
        try:
            await connect(dsn)
        except Exception as exc:  # classified below; the message never contains the URL
            if not _retryable(exc):
                log(f"tastegraph-migrate: database error, not retrying: {type(exc).__name__}")
                return 2
            if attempt >= attempts:
                log(f"tastegraph-migrate: database unreachable after {attempts} attempts")
                return 1
            log(
                f"tastegraph-migrate: database not reachable yet ({type(exc).__name__}), "
                f"retrying ({attempt}/{attempts})"
            )
            await asyncio.sleep(retry_s)
        else:
            return 0
    return 1  # pragma: no cover - the loop always returns


def main() -> int:
    attempts = int(os.environ.get("TASTEGRAPH_MIGRATE_ATTEMPTS", "30"))
    retry_s = float(os.environ.get("TASTEGRAPH_MIGRATE_RETRY_S", "2"))
    return asyncio.run(wait_for_database(migration_url(), attempts, retry_s))


if __name__ == "__main__":
    sys.exit(main())
