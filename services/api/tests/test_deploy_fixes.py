"""Phase 7 review fixes (deployment prep): DS-P7-01, -04, -05, -06, -08.

The pure tests (client key, migrate / role scripts with stubbed tools, grant lists, the wait
helper) need no database. The ``make_client`` / ``database_url`` ones use the throwaway Postgres
of ``conftest.py`` like the rest of the API suite.
"""

from __future__ import annotations

import os
import re
import stat
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import text

from tastegraph_api.db import grants
from tastegraph_api.db.base import Base
from tastegraph_api.db.engine import create_engine
from tastegraph_api.db.wait import asyncpg_dsn, migration_url, wait_for_database
from tastegraph_api.middleware import client_key

pytestmark = pytest.mark.anyio

ROOT = Path(__file__).resolve().parents[3]
MIGRATE_SH = ROOT / "infra" / "docker" / "api" / "migrate.sh"
ROLES_SH = ROOT / "infra" / "db" / "init" / "002_roles.sh"


# ------------------------------------------------------------------ DS-P7-01: Fly client key


def _scope(peer: str, headers: dict[str, str]) -> dict[str, Any]:
    return {
        "type": "http",
        "client": (peer, 1234),
        "headers": [(k.lower().encode(), v.encode()) for k, v in headers.items()],
    }


def test_ds01_fly_client_ip_header_is_the_key() -> None:
    # What Fly sends: the client wrote a spoofed XFF entry; Fly appended the client's address
    # and then the app's own shared IP (77.83.142.33), and set Fly-Client-IP.
    fly = _scope(
        "172.16.0.2",
        {
            "x-forwarded-for": "1.2.3.4, 198.51.100.7, 77.83.142.33",
            "fly-client-ip": "198.51.100.7",
        },
    )
    assert client_key(fly, 1) == "77.83.142.33"  # the bug: every visitor shares this bucket
    assert client_key(fly, 2) == "198.51.100.7"  # the fallback in fly.toml
    assert client_key(fly, 2, "fly-client-ip") == "198.51.100.7"
    assert client_key(fly, 0, "Fly-Client-IP") == "198.51.100.7"  # header names are case-blind
    # Header configured but absent (or empty): the hop rule applies.
    no_header = _scope("172.16.0.2", {"x-forwarded-for": "198.51.100.7, 77.83.142.33"})
    assert client_key(no_header, 2, "fly-client-ip") == "198.51.100.7"
    empty = _scope("10.0.0.1", {"fly-client-ip": "  "})
    assert client_key(empty, 0, "fly-client-ip") == "10.0.0.1"


async def test_ds01_two_fly_clients_get_independent_buckets(make_client: Any) -> None:
    api = await make_client(
        session_rate_per_s=0.01,
        session_rate_burst=2,
        trusted_proxy_hops=2,
        client_ip_header="fly-client-ip",
    )

    async def create(client_ip: str) -> int:
        headers = {
            "X-Forwarded-For": f"{client_ip}, 77.83.142.33",
            "Fly-Client-IP": client_ip,
        }
        return (await api.http.post("/v1/sessions", headers=headers)).status_code

    first = [await create("198.51.100.7") for _ in range(3)]
    second = [await create("203.0.113.9") for _ in range(3)]
    assert first == [201, 201, 429]
    assert second == [201, 201, 429], "a second client must not share the first one's bucket"


# ------------------------------------------------------------------ DS-P7-06: routing probe


async def test_ds06_serving_probe_needs_only_the_catalog(
    make_client: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    api = await make_client(rate_limit_per_s=0.01, rate_limit_burst=1)
    for _ in range(3):  # exempt from the rate limit, like /v1/health and /v1/ready
        response = await api.http.get("/v1/serving")
        assert response.status_code == 200
        assert response.json() == {"status": "serving", "catalog": "ok"}

    class _DownEngine:
        def connect(self) -> Any:
            raise OSError("database down")

    # A database outage: /v1/ready fails, the routing probe keeps the machine in rotation.
    monkeypatch.setattr(api.runtime, "engine", _DownEngine())
    monkeypatch.setattr(api.runtime, "_readiness", None)
    assert (await api.http.get("/v1/ready")).status_code == 503
    assert (await api.http.get("/v1/serving")).status_code == 200
    monkeypatch.undo()
    paths = (await api.http.get("/openapi.json")).json()["paths"]
    assert "/v1/serving" not in paths, "an internal probe, not part of the public contract"


# ------------------------------------------------------------------ DS-P7-08: migrate.sh


def _stub(directory: Path, name: str, body: str) -> None:
    path = directory / name
    path.write_text(f"#!/bin/sh\n{body}\n", encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)


def _run_migrate(tmp_path: Path, wait_rc: int, alembic_rc: int) -> subprocess.CompletedProcess[str]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    log = tmp_path / "calls.log"
    # `python -m <module>` and `alembic ...`: record argv (and whether the URL is in the env).
    _stub(
        bin_dir,
        "python",
        f'echo "python $*" >> "{log}"\n'
        f'case "$2" in tastegraph_api.db.wait) exit {wait_rc} ;; esac\nexit 0',
    )
    _stub(
        bin_dir,
        "alembic",
        f'echo "alembic $* env=${{TASTEGRAPH_MIGRATION_DATABASE_URL:+set}}" >> "{log}"\n'
        f"exit {alembic_rc}",
    )
    env = {
        "PATH": f"{bin_dir}{os.pathsep}/usr/bin{os.pathsep}/bin",
        "TASTEGRAPH_MIGRATION_DATABASE_URL": "postgresql+asyncpg://owner:s3cret@db:5432/tg",
        "TASTEGRAPH_ALEMBIC_INI": "/x/alembic.ini",
    }
    result = subprocess.run(  # noqa: S603 - fixed argv
        ["/bin/sh", str(MIGRATE_SH)], env=env, capture_output=True, text=True, check=False
    )
    result.stdout += log.read_text(encoding="utf-8") if log.exists() else ""
    return result


def test_ds08_migrate_never_puts_the_url_on_a_command_line(tmp_path: Path) -> None:
    result = _run_migrate(tmp_path, wait_rc=0, alembic_rc=0)
    assert result.returncode == 0, result.stderr
    calls = [line for line in result.stdout.splitlines() if line.startswith(("python", "alembic"))]
    assert calls == [
        "python -m tastegraph_api.db.wait",
        "alembic -c /x/alembic.ini upgrade head env=set",
        "python -m tastegraph_api.db.grants",
    ]
    assert "s3cret" not in result.stdout


def test_ds08_a_migration_error_fails_at_once(tmp_path: Path) -> None:
    result = _run_migrate(tmp_path, wait_rc=0, alembic_rc=1)
    assert result.returncode != 0
    assert result.stdout.count("alembic -c") == 1, "a real error is not retried"
    assert "tastegraph_api.db.grants" not in result.stdout


def test_ds08_an_unreachable_database_never_runs_alembic(tmp_path: Path) -> None:
    result = _run_migrate(tmp_path, wait_rc=1, alembic_rc=0)
    assert result.returncode == 1
    assert "alembic" not in result.stdout


class _Connect:
    def __init__(self, *outcomes: BaseException | None) -> None:
        self.outcomes = list(outcomes)
        self.calls: list[str] = []

    async def __call__(self, dsn: str) -> None:
        self.calls.append(dsn)
        outcome = self.outcomes.pop(0)
        if outcome is not None:
            raise outcome


async def test_ds08_wait_retries_only_while_unreachable() -> None:
    import asyncpg  # noqa: PLC0415

    url = "postgresql+asyncpg://u:pw@h:5432/d"
    refused = _Connect(ConnectionRefusedError(), asyncpg.CannotConnectNowError("starting"), None)
    messages: list[str] = []
    assert await wait_for_database(url, 5, 0, connect=refused, log=messages.append) == 0
    assert refused.calls == ["postgresql://u:pw@h:5432/d"] * 3
    assert all("pw" not in m for m in messages)

    bad_password = _Connect(asyncpg.InvalidPasswordError("nope"), None)
    assert await wait_for_database(url, 5, 0, connect=bad_password, log=messages.append) == 2
    assert len(bad_password.calls) == 1, "a wrong password is not retried"

    down = _Connect(*[OSError("refused")] * 3)
    assert await wait_for_database(url, 3, 0, connect=down, log=messages.append) == 1
    assert len(down.calls) == 3


def test_ds08_migration_url_prefers_the_owner_url() -> None:
    owner, app = "postgresql://owner@h/d", "postgresql://app@h/d"
    assert (
        migration_url({"TASTEGRAPH_MIGRATION_DATABASE_URL": owner, "TASTEGRAPH_DATABASE_URL": app})
        == owner
    )
    assert migration_url({"TASTEGRAPH_DATABASE_URL": app}) == app
    assert (
        migration_url({"TASTEGRAPH_MIGRATION_DATABASE_URL": "", "TASTEGRAPH_DATABASE_URL": app})
        == app
    )
    assert asyncpg_dsn("postgres://u@h/d") == "postgresql://u@h/d"
    env_py = (ROOT / "services" / "api" / "alembic" / "env.py").read_text(encoding="utf-8")
    assert "migration_url()" in env_py


# ------------------------------------------------------------------ DS-P7-04 / -05: DB role


def _run_roles(tmp_path: Path, **env: str) -> tuple[subprocess.CompletedProcess[str], str]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    sql = tmp_path / "psql.stdin"
    _stub(bin_dir, "psql", f'cat > "{sql}"; echo "psql $*" >> "{tmp_path}/psql.args"')
    result = subprocess.run(  # noqa: S603 - fixed argv
        ["/bin/bash", str(ROLES_SH)],
        env={"PATH": f"{bin_dir}{os.pathsep}/usr/bin{os.pathsep}/bin", **env},
        capture_output=True,
        text=True,
        check=False,
    )
    return result, sql.read_text(encoding="utf-8") if sql.exists() else ""


def test_ds04_roles_script_refuses_to_run_without_a_password(tmp_path: Path) -> None:
    result, sql = _run_roles(tmp_path, POSTGRES_USER="owner")
    assert result.returncode != 0
    assert "TASTEGRAPH_APP_DB_PASSWORD" in result.stderr
    assert sql == "", "psql must not run (no role created or ALTERed with a known password)"


def test_ds05_roles_script_grants_dml_on_the_session_tables_only(tmp_path: Path) -> None:
    result, sql = _run_roles(tmp_path, POSTGRES_USER="owner", TASTEGRAPH_APP_DB_PASSWORD="pw")  # noqa: S106
    assert result.returncode == 0, result.stderr
    assert "ON ALL TABLES IN SCHEMA public TO" not in sql, "no blanket table grant"
    assert "REVOKE ALL ON ALL TABLES IN SCHEMA public FROM" in sql
    assert "REVOKE ALL ON TABLES FROM" in sql, "old default privileges are revoked"
    assert "GRANT SELECT, INSERT, UPDATE, DELETE ON TABLES" not in sql
    # The script's lists are grants.py's lists.
    read_only = re.search(r"unnest\(ARRAY\[(.*?)\]\)", sql, flags=re.DOTALL)
    assert read_only is not None
    assert tuple(re.findall(r"'([a-z_]+)'", read_only.group(1))) == grants.READ_ONLY_TABLES
    read_write = dict(re.findall(r"\('([a-z_]+)', '([A-Z, ]+)'\)", sql))
    assert read_write == grants.READ_WRITE_TABLES


def test_ds05_every_table_is_classified() -> None:
    tables = set(Base.metadata.tables) | {"alembic_version"}
    listed = set(grants.READ_ONLY_TABLES) | set(grants.READ_WRITE_TABLES)
    assert tables == listed, "list a new table in tastegraph_api.db.grants and 002_roles.sh"
    assert grants.READ_WRITE_TABLES["events"] == "SELECT, INSERT"  # append-only
    statements = grants.grant_statements("tastegraph_app", {"items", "events"})
    assert statements[0] == 'REVOKE ALL ON ALL TABLES IN SCHEMA public FROM "tastegraph_app"'
    assert 'GRANT SELECT ON TABLE "items" TO "tastegraph_app"' in statements
    assert 'GRANT SELECT, INSERT ON TABLE "events" TO "tastegraph_app"' in statements
    assert not any('"sessions"' in s for s in statements), "absent tables are skipped"
    with pytest.raises(ValueError, match="unsafe"):
        grants.grant_statements('x"; DROP TABLE items; --', set())


async def test_ds05_grants_narrow_an_over_privileged_role(database_url: str) -> None:
    role = "tg_ds05_app"
    engine = create_engine(database_url)
    try:
        async with engine.begin() as conn:
            await conn.execute(text(f"DROP ROLE IF EXISTS {role}"))
            await conn.execute(text(f"CREATE ROLE {role} NOLOGIN"))
            # What the old 002_roles.sh granted.
            await conn.execute(
                text(
                    f"GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA public TO {role}"
                )
            )
        await grants.apply_grants(asyncpg_dsn(database_url), role)

        async def can(table: str, privilege: str) -> bool:
            async with engine.connect() as conn:
                value = await conn.scalar(
                    text("SELECT has_table_privilege(:r, :t, :p)"),
                    {"r": role, "t": f"public.{table}", "p": privilege},
                )
            return bool(value)

        for table in grants.READ_ONLY_TABLES:
            assert await can(table, "SELECT"), table
            for privilege in ("INSERT", "UPDATE", "DELETE", "TRUNCATE"):
                assert not await can(table, privilege), (table, privilege)
        assert await can("sessions", "DELETE")
        assert await can("strategy_states", "UPDATE")
        assert not await can("strategy_states", "DELETE")
        assert await can("events", "INSERT")
        assert not await can("events", "UPDATE")
        assert not await can("events", "DELETE")
    finally:
        async with engine.begin() as conn:
            await conn.execute(text(f"REVOKE ALL ON ALL TABLES IN SCHEMA public FROM {role}"))
            await conn.execute(text(f"REVOKE ALL ON ALL SEQUENCES IN SCHEMA public FROM {role}"))
            await conn.execute(text(f"DROP ROLE IF EXISTS {role}"))
        await engine.dispose()


def test_grants_and_wait_modules_run_as_scripts() -> None:
    # `python -m` entry points used by migrate.sh resolve (no database needed for --help-less
    # import; the module main() is not called here).
    for module in ("tastegraph_api.db.wait", "tastegraph_api.db.grants"):
        result = subprocess.run(  # noqa: S603 - fixed argv
            [sys.executable, "-c", f"import runpy; runpy.run_module('{module}', run_name='x')"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stderr
