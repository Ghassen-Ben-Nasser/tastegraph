"""API test fixtures: a throwaway pgvector container, a seeded synthetic catalog, app clients.

The container (``tg-p2-api-pg`` on port 55530, override with ``TG_API_TEST_PG_PORT``) is started
once per test session, migrated with ``alembic upgrade head`` (exactly as ops does it), seeded
with :func:`tastegraph_ml.testing.synthetic_catalog` and removed at the end. If Docker is not
available, the DB-backed tests are skipped cleanly. Set ``TG_API_TEST_DATABASE_URL`` to run
against an existing, already-migrated empty database instead.
"""

from __future__ import annotations

import asyncio
import os
import shutil
import subprocess
import sys
import time
import uuid
from collections.abc import AsyncIterator, Callable, Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import FastAPI

from tastegraph_api.db.engine import create_engine
from tastegraph_api.dev_seed import seed_catalog
from tastegraph_api.main import create_app
from tastegraph_api.runtime import Runtime
from tastegraph_api.settings import Settings
from tastegraph_ml.testing import synthetic_catalog

API_ROOT = Path(__file__).resolve().parents[1]
CONTAINER = os.environ.get("TG_API_TEST_PG_NAME", "tg-p2-api-pg")
PORT = int(os.environ.get("TG_API_TEST_PG_PORT", "55530"))
IMAGE = "pgvector/pgvector:pg16"
CATALOG_N = 60
SYNTHETIC_SPACES = "siglip2-base=synthetic/random-unit"
METRICS_TOKEN = "test-metrics-token"  # noqa: S105 - test-only value
METRICS_AUTH = {"Authorization": f"Bearer {METRICS_TOKEN}"}


def _docker_ok() -> bool:
    if shutil.which("docker") is None:
        return False
    try:
        result = subprocess.run(
            ["docker", "info", "--format", "{{.ServerVersion}}"],  # noqa: S607
            capture_output=True,
            check=False,
            timeout=20,
        )
    except subprocess.TimeoutExpired:  # a hung Docker Desktop: skip, as if it were absent
        return False
    return result.returncode == 0


def _wait_for_pg(url: str, timeout_s: float = 60.0) -> None:
    async def probe() -> None:
        engine = create_engine(url)
        try:
            async with engine.connect() as conn:
                await conn.exec_driver_sql("SELECT 1")
        finally:
            await engine.dispose()

    deadline = time.monotonic() + timeout_s
    while True:
        try:
            asyncio.run(probe())
            return
        except Exception:
            if time.monotonic() > deadline:
                raise
            time.sleep(0.5)


def _migrate(url: str) -> None:
    # Both names: alembic/env.py prefers the migration URL, which the shell may also set.
    env = {**os.environ, "TASTEGRAPH_DATABASE_URL": url, "TASTEGRAPH_MIGRATION_DATABASE_URL": url}
    subprocess.run(  # noqa: S603 - fixed argv
        [sys.executable, "-m", "alembic", "-c", str(API_ROOT / "alembic.ini"), "upgrade", "head"],
        check=True,
        env=env,
        capture_output=True,
    )


@pytest.fixture(scope="session")
def database_url() -> Iterator[str]:
    """A migrated, seeded Postgres + pgvector database for the whole test session."""
    external = os.environ.get("TG_API_TEST_DATABASE_URL")
    started = False
    if external:
        url = external
    else:
        if not _docker_ok():
            pytest.skip("Docker is not available: DB-backed API tests skipped")
        subprocess.run(["docker", "rm", "-f", CONTAINER], capture_output=True, check=False)  # noqa: S603, S607
        subprocess.run(  # noqa: S603 - fixed argv
            [  # noqa: S607
                "docker",
                "run",
                "-d",
                "--rm",
                "--name",
                CONTAINER,
                "-e",
                "POSTGRES_USER=tastegraph",
                "-e",
                "POSTGRES_PASSWORD=tastegraph",
                "-e",
                "POSTGRES_DB=tastegraph",
                "-p",
                f"127.0.0.1:{PORT}:5432",
                IMAGE,
            ],
            check=True,
            capture_output=True,
        )
        started = True
        url = f"postgresql+asyncpg://tastegraph:tastegraph@127.0.0.1:{PORT}/tastegraph"
    try:
        _wait_for_pg(url)
        _migrate(url)

        async def seed() -> None:
            engine = create_engine(url)
            try:
                await seed_catalog(engine, synthetic_catalog(n=CATALOG_N))
            finally:
                await engine.dispose()

        asyncio.run(seed())
        yield url
    finally:
        if started:
            subprocess.run(["docker", "stop", CONTAINER], capture_output=True, check=False)  # noqa: S603, S607


@pytest.fixture
async def fresh_database(database_url: str) -> AsyncIterator[Callable[..., Any]]:
    """Factory: ``await fresh_database()`` -> URL of a new, migrated, seeded database.

    For tests that change the catalog (version flips, deactivated items), so the shared
    session database stays untouched. Each database is dropped at the end of the test.
    """
    admin = create_engine(database_url).execution_options(isolation_level="AUTOCOMMIT")
    created: list[str] = []
    base = database_url.rsplit("/", 1)[0]

    async def make(n: int = CATALOG_N) -> str:
        name = f"tg_p5_{uuid.uuid4().hex[:12]}"
        async with admin.connect() as conn:
            await conn.exec_driver_sql(f'CREATE DATABASE "{name}"')
        created.append(name)
        url = f"{base}/{name}"
        await asyncio.to_thread(_migrate, url)
        engine = create_engine(url)
        try:
            await seed_catalog(engine, synthetic_catalog(n=n))
        finally:
            await engine.dispose()
        return url

    yield make
    async with admin.connect() as conn:
        for name in created:
            await conn.exec_driver_sql(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')
    await admin.dispose()


@pytest.fixture
def anyio_backend() -> str:
    """Run async tests on asyncio only (asyncpg)."""
    return "asyncio"


@pytest.fixture
def make_settings(database_url: str, tmp_path: Path) -> Callable[..., Settings]:
    """Factory for test settings (synthetic embedding space, generous rate limit)."""

    def make(**overrides: Any) -> Settings:
        values: dict[str, Any] = {
            "database_url": database_url,
            "embedding_spaces": SYNTHETIC_SPACES,
            "default_embedding": "siglip2-base",  # the one synthetic space seeded here
            "default_strategy": "random",
            "rate_limit_per_s": 10_000.0,
            "rate_limit_burst": 10_000,
            "session_rate_per_s": 10_000.0,
            "session_rate_burst": 10_000,
            "lab_rate_per_s": 10_000.0,
            "lab_rate_burst": 10_000,
            "media_root": tmp_path / "media",
            "log_json": True,
            "db_pool_size": 5,
            "db_max_overflow": 5,
            "metrics_token": METRICS_TOKEN,
            # Most tests post evidence on arbitrary catalog ids; the served checks for swipe /
            # feed (SEC-P4-02) have their own tests, which turn them on.
            "strict_served_check": False,
        }
        values.update(overrides)
        return Settings(**values)

    return make


class AppClient:
    """An app with its lifespan running plus an httpx client bound to it."""

    def __init__(self, app: FastAPI, client: httpx.AsyncClient) -> None:
        self.app = app
        self.http = client

    @property
    def runtime(self) -> Runtime:
        rt: Runtime = self.app.state.runtime
        return rt

    async def new_session(self, **body: Any) -> tuple[str, dict[str, str]]:
        """Create a session; returns ``(session_id, auth headers)``."""
        resp = await self.http.post("/v1/sessions", json=body)
        assert resp.status_code == 201, resp.text
        data = resp.json()
        return data["session"]["id"], {"Authorization": f"Bearer {data['resume_token']}"}

    async def swipe(
        self,
        sid: str,
        auth: dict[str, str],
        item_id: str,
        verdict: str = "like",
        *,
        key: str | None = None,
        **extra: Any,
    ) -> httpx.Response:
        """POST one swipe event."""
        return await self.http.post(
            f"/v1/sessions/{sid}/events",
            json={"event": {"kind": "swipe", "item_id": item_id, "verdict": verdict}, **extra},
            headers={**auth, "Idempotency-Key": key or str(uuid.uuid4())},
        )


@pytest.fixture
async def make_client(
    make_settings: Callable[..., Settings],
) -> AsyncIterator[Callable[..., Any]]:
    """Factory: ``await make_client(**settings_overrides)`` -> :class:`AppClient`."""
    stack: list[tuple[Any, httpx.AsyncClient]] = []

    async def make(**overrides: Any) -> AppClient:
        app = create_app(make_settings(**overrides))
        lifespan = app.router.lifespan_context(app)
        await lifespan.__aenter__()
        client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        )
        stack.append((lifespan, client))
        return AppClient(app, client)

    yield make
    for lifespan, client in reversed(stack):
        await client.aclose()
        await lifespan.__aexit__(None, None, None)


@pytest.fixture
async def api(make_client: Callable[..., Any]) -> AppClient:
    """Default app client."""
    client: AppClient = await make_client()
    return client


def _load_facet_double() -> Any:
    import importlib.util  # noqa: PLC0415 - tests run with --import-mode=importlib

    spec = importlib.util.spec_from_file_location(
        "tastegraph_api_tests_facet_double", Path(__file__).with_name("facet_double.py")
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


FACET_DOUBLE = _load_facet_double()


@pytest.fixture
def facet_double() -> Iterator[Any]:
    """Register the two-facet test double as ``multifacet`` (registry restored afterwards)."""
    with FACET_DOUBLE.use_facet_double():
        yield FACET_DOUBLE
