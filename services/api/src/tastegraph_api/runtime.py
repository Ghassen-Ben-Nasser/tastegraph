"""Process-wide runtime: settings, DB engine, loaded catalogs, metrics and the session service."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from functools import cached_property

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from tastegraph_api.catalog_store import CatalogStore
from tastegraph_api.compute import ComputePool, SessionLocks
from tastegraph_api.db.engine import create_engine
from tastegraph_api.example import FIXTURE_PATH
from tastegraph_api.insights import Insights
from tastegraph_api.metrics import Metrics
from tastegraph_api.ratelimit import TokenBucketLimiter
from tastegraph_api.schemas import Readiness, ReadinessChecks
from tastegraph_api.service import SessionService
from tastegraph_api.settings import Settings

__all__ = ["Runtime", "migration_heads"]

log = logging.getLogger("tastegraph.runtime")


def migration_heads(alembic_ini: str) -> frozenset[str]:
    """Head revision(s) of the Alembic scripts next to ``alembic_ini`` (empty if unreadable)."""
    try:
        from alembic.config import Config  # noqa: PLC0415 - only needed for readiness
        from alembic.script import ScriptDirectory  # noqa: PLC0415

        return frozenset(ScriptDirectory.from_config(Config(alembic_ini)).get_heads())
    except Exception as exc:  # misconfigured path: readiness reports migrations=fail
        log.warning("cannot read alembic heads", extra={"error": str(exc)})
        return frozenset()


@dataclass
class Runtime:
    """Everything a request needs, built once per app (see :func:`tastegraph_api.main.lifespan`)."""

    settings: Settings
    engine: AsyncEngine
    metrics: Metrics = field(default_factory=Metrics)

    def __post_init__(self) -> None:
        self.catalogs = CatalogStore(
            self.settings.embedding_space_map,
            self.settings.media_base_url,
            retry_s=self.settings.catalog_retry_s,
            refresh_s=self.settings.catalog_refresh_s,
            on_loaded=lambda cat: self.metrics.catalog_items.labels(embedding=cat.name.value).set(
                cat.view.size
            ),
        )
        self.pool = ComputePool(self.settings.strategy_workers, self.settings.strategy_queue)
        self.service = SessionService(
            self.engine,
            self.catalogs,
            self.metrics,
            default_strategy=self.settings.default_strategy,
            default_embedding=self.settings.default_embedding,
            stage_targets=self.settings.stage_target_map,
            max_session_events=self.settings.max_session_events,
            max_session_evidence=self.settings.max_session_evidence,
            strict_served_check=self.settings.strict_served_check,
            pool=self.pool,
            locks=SessionLocks(self.settings.session_max_waiters),
            example_fixture=self.settings.example_fixture or FIXTURE_PATH,
        )
        self._readiness: tuple[float, Readiness] | None = None
        self.insights = Insights(
            self.service,
            cache_size=self.settings.lab_cache_size,
            workers=self.settings.lab_workers,
        )
        self.limiter = TokenBucketLimiter(
            self.settings.rate_limit_per_s, self.settings.rate_limit_burst
        )
        self.session_limiter = TokenBucketLimiter(
            self.settings.session_rate_per_s, self.settings.session_rate_burst
        )
        self.lab_limiter = TokenBucketLimiter(
            self.settings.lab_rate_per_s, self.settings.lab_rate_burst
        )
        self.example_limiter = TokenBucketLimiter(
            self.settings.example_rate_per_s, self.settings.example_rate_burst
        )

    @classmethod
    def from_settings(cls, settings: Settings) -> Runtime:
        """Create the engine from settings."""
        engine = create_engine(
            settings.database_url,
            pool_size=settings.db_pool_size,
            max_overflow=settings.db_max_overflow,
            statement_timeout_ms=settings.db_statement_timeout_ms,
        )
        return cls(settings=settings, engine=engine)

    @cached_property
    def heads(self) -> frozenset[str]:
        """Alembic head revision(s) this build expects."""
        return migration_heads(str(self.settings.alembic_ini))

    async def startup(self) -> None:
        """Try to load the catalogs (the app also starts with an empty / unreachable DB)."""
        await self.catalogs.ensure_loaded(self.engine)
        if not self.catalogs.loaded:
            log.warning(
                "no catalog loaded yet (run `make seed`); retrying on demand",
                extra={"error": self.catalogs.last_error},
            )

    async def shutdown(self) -> None:
        """Stop the Lab and strategy pools and dispose the connection pool."""
        await self.catalogs.wait_for_reload()
        self.insights.close()
        self.pool.close()
        await self.engine.dispose()

    async def readiness(self) -> Readiness:
        """DB reachable, migrations at head, catalog loaded (cached ``readiness_cache_s``)."""
        now = time.monotonic()
        if (
            self._readiness is not None
            and now - self._readiness[0] < self.settings.readiness_cache_s
        ):
            return self._readiness[1]
        result = await self._check_readiness()
        self._readiness = (time.monotonic(), result)
        return result

    async def _check_readiness(self) -> Readiness:
        database = migrations = "fail"
        try:
            async with self.engine.connect() as conn:
                await conn.execute(text("SELECT 1"))
                database = "ok"
                rows = (await conn.execute(text("SELECT version_num FROM alembic_version"))).all()
                if self.heads and {r.version_num for r in rows} == set(self.heads):
                    migrations = "ok"
        except Exception as exc:
            log.warning("readiness check failed", extra={"error": f"{type(exc).__name__}: {exc}"})
        catalog = "ok" if await self.catalogs.ensure_loaded(self.engine) else "fail"
        checks = ReadinessChecks(database=database, migrations=migrations, catalog=catalog)
        ok = database == migrations == catalog == "ok"
        return Readiness(status="ready" if ok else "not_ready", checks=checks)
