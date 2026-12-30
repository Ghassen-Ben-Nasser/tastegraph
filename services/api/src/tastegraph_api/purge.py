"""Retention purge: delete sessions idle for more than N days (review SEC-04, ADR-0006).

A session's ``last_seen_at`` is refreshed by every state write (events, edits, served
selections, strategy switches). Deleting the session row cascades to its ``strategy_states``
and ``events`` rows (FK ``ON DELETE CASCADE``; the append-only trigger blocks only ``UPDATE``).
Deletes run in batches so a large purge never holds one long transaction.

Usage::

    TASTEGRAPH_DATABASE_URL=postgresql+asyncpg://... \\
      uv run tastegraph-api-purge --idle-days 30 [--dry-run] [--batch 500]

``--idle-days`` defaults to ``TASTEGRAPH_RETENTION_IDLE_DAYS`` (30). Run it from cron or a
scheduled job; it is idempotent.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
from dataclasses import asdict, dataclass

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from tastegraph_api.db.engine import create_engine
from tastegraph_api.settings import Settings

__all__ = ["PurgeResult", "main", "purge_idle_sessions"]

log = logging.getLogger("tastegraph.purge")

_COUNT = text(
    "SELECT count(*) AS sessions, COALESCE(sum((SELECT count(*) FROM events e "
    "WHERE e.session_id = s.id)), 0) AS events FROM sessions s "
    "WHERE s.last_seen_at < now() - make_interval(days => :days)"
)
_DELETE_BATCH = text(
    "DELETE FROM sessions WHERE id IN (SELECT id FROM sessions "
    "WHERE last_seen_at < now() - make_interval(days => :days) "
    "ORDER BY last_seen_at LIMIT :batch FOR UPDATE SKIP LOCKED)"
)


@dataclass(frozen=True, slots=True)
class PurgeResult:
    """What a purge found (``dry_run``) or deleted."""

    idle_days: int
    dry_run: bool
    sessions: int
    events: int


async def purge_idle_sessions(
    engine: AsyncEngine, idle_days: int, *, dry_run: bool = False, batch: int = 500
) -> PurgeResult:
    """Delete (or with ``dry_run`` only count) sessions idle for more than ``idle_days`` days."""
    if idle_days < 1:
        raise ValueError("idle_days must be >= 1")
    if batch < 1:
        raise ValueError("batch must be >= 1")
    async with engine.connect() as conn:
        row = (await conn.execute(_COUNT, {"days": idle_days})).one()
    sessions, events = int(row.sessions), int(row.events)
    if dry_run or sessions == 0:
        return PurgeResult(idle_days, dry_run, sessions, events)
    deleted = 0
    while True:
        async with engine.begin() as conn:
            n = (await conn.execute(_DELETE_BATCH, {"days": idle_days, "batch": batch})).rowcount
        deleted += n
        if n < batch:
            break
    log.info("purged idle sessions", extra={"sessions": deleted, "idle_days": idle_days})
    return PurgeResult(idle_days, dry_run, deleted, events)


def main(argv: list[str] | None = None) -> None:
    """CLI entry point (``tastegraph-api-purge``); prints the result as one JSON line."""
    settings = Settings()
    parser = argparse.ArgumentParser(description="Delete sessions idle for more than N days.")
    parser.add_argument("--idle-days", type=int, default=settings.retention_idle_days)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--batch", type=int, default=500)
    args = parser.parse_args(argv)

    async def run() -> PurgeResult:
        engine = create_engine(settings.database_url)
        try:
            return await purge_idle_sessions(
                engine, args.idle_days, dry_run=args.dry_run, batch=args.batch
            )
        finally:
            await engine.dispose()

    print(json.dumps(asdict(asyncio.run(run()))))


if __name__ == "__main__":  # pragma: no cover
    main()
