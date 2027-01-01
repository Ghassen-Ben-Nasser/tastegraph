"""Least-privilege table grants for the API's database role (reviews SEC-P4-04, DS-P7-05).

The API only *reads* the catalog (written by the pipeline as the schema owner) and
``alembic_version`` (readiness). It writes sessions, strategy states and the append-only event
log. So the role gets:

* ``SELECT`` on :data:`READ_ONLY_TABLES`;
* the privileges in :data:`READ_WRITE_TABLES` (``events``: ``SELECT, INSERT`` only);
* ``USAGE, SELECT`` on the sequences (identity columns of the tables it inserts into).

Every other privilege it may hold on a table in ``public`` is revoked first, so re-applying
narrows a role that an older ``002_roles.sh`` gave DML on every table.

Applied by ``tastegraph-migrate`` (``python -m tastegraph_api.db.grants``) after every
``alembic upgrade head``, as the schema owner, because the tables exist only from then on; the
role itself is created by ``infra/db/init/002_roles.sh``. A table that a new migration adds
must be listed here (``services/api/tests/test_deploy_fixes.py`` fails otherwise); until then
the API role cannot read it.

Environment: ``TASTEGRAPH_MIGRATION_DATABASE_URL`` (else ``TASTEGRAPH_DATABASE_URL``) and
``TASTEGRAPH_APP_DB_USER`` (default ``tastegraph_app``). A missing role is not an error: the
step logs and exits 0 (tests, a database before the role is created).
"""

from __future__ import annotations

import asyncio
import os
import re
import sys

import asyncpg

from tastegraph_api.db.wait import asyncpg_dsn, migration_url

__all__ = ["READ_ONLY_TABLES", "READ_WRITE_TABLES", "apply_grants", "grant_statements", "main"]

READ_ONLY_TABLES: tuple[str, ...] = (
    "items",
    "item_images",
    "embeddings",
    "projections",
    "projection_points",
    "alembic_version",
)
READ_WRITE_TABLES: dict[str, str] = {
    # purge.py deletes idle sessions (FOR UPDATE needs UPDATE); the cascade to strategy_states
    # and events runs as the table owner, so they need no DELETE.
    "sessions": "SELECT, INSERT, UPDATE, DELETE",
    # INSERT ... ON CONFLICT DO UPDATE and optimistic-version UPDATEs.
    "strategy_states": "SELECT, INSERT, UPDATE",
    # Append-only log (a trigger also blocks UPDATE).
    "events": "SELECT, INSERT",
    # Append-only funnel log beside it (migration 0002; a trigger blocks UPDATE).
    "journey_events": "SELECT, INSERT",
}

_ROLE = re.compile(r"^[a-z_][a-z0-9_]{0,62}$")


def _ident(name: str) -> str:
    if not _ROLE.fullmatch(name):
        msg = f"unsafe SQL identifier: {name!r}"
        raise ValueError(msg)
    return f'"{name}"'


def grant_statements(role: str, existing: set[str]) -> list[str]:
    """The SQL that narrows ``role`` to the grants above, for the tables in ``existing``."""
    r = _ident(role)
    out = [f"REVOKE ALL ON ALL TABLES IN SCHEMA public FROM {r}"]
    out += [f"GRANT SELECT ON TABLE {_ident(t)} TO {r}" for t in READ_ONLY_TABLES if t in existing]
    out += [
        f"GRANT {privileges} ON TABLE {_ident(t)} TO {r}"
        for t, privileges in READ_WRITE_TABLES.items()
        if t in existing
    ]
    out.append(f"GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA public TO {r}")
    return out


async def apply_grants(dsn: str, role: str) -> list[str]:
    """Apply :func:`grant_statements` in one transaction; return the tables left unlisted."""
    conn = await asyncpg.connect(dsn, timeout=10)
    try:
        if await conn.fetchval("SELECT 1 FROM pg_roles WHERE rolname = $1", role) is None:
            print(f"tastegraph-grants: role {role} does not exist; skipped", file=sys.stderr)
            return []
        rows = await conn.fetch(
            "SELECT tablename FROM pg_tables WHERE schemaname = 'public' ORDER BY tablename"
        )
        existing = {row["tablename"] for row in rows}
        async with conn.transaction():
            for statement in grant_statements(role, existing):
                await conn.execute(statement)
    finally:
        await conn.close()
    print(f"tastegraph-grants: {role} narrowed to the API's tables")
    unlisted = sorted(existing - set(READ_ONLY_TABLES) - set(READ_WRITE_TABLES))
    for table in unlisted:
        print(
            f"tastegraph-grants: table {table} is not listed in grants.py; {role} cannot use it",
            file=sys.stderr,
        )
    return unlisted


def main() -> int:
    role = os.environ.get("TASTEGRAPH_APP_DB_USER") or "tastegraph_app"
    asyncio.run(apply_grants(asyncpg_dsn(migration_url()), role))
    return 0


if __name__ == "__main__":
    sys.exit(main())
