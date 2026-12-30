"""Phase 7: the deploy templates stay complete and consistent with the code.

* ``infra/deploy/env.production.example`` lists every variable the code reads (API settings,
  container scripts, DB role script, pipeline, web) and is exactly what the generator writes, so a
  new setting without a regenerated example fails here.
* ``infra/deploy/fly.toml`` parses, sets only real variables, and keeps the production invariants
  (internal port, readiness check, migration release step, one warm machine).
* ``apps/web/vercel.json`` (where Vercel reads it: the project's Root Directory) parses and
  builds the web app from ``apps/web``.
* The example is safe to import: each active name appears once and no value carries a comment.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import tomllib
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[3]
DEPLOY = ROOT / "infra" / "deploy"


def _load_generator() -> ModuleType:
    spec = importlib.util.spec_from_file_location("gen_env_example", DEPLOY / "gen_env_example.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


gen = _load_generator()


def test_example_is_generated_and_current() -> None:
    assert gen.main(["--check"]) == 0, "run `make env-example` and commit the result"


def test_every_variable_the_code_reads_is_listed() -> None:
    listed = gen.listed_names(gen.EXAMPLE.read_text(encoding="utf-8"))
    missing = gen.all_vars() - listed
    assert not missing, f"missing from env.production.example: {sorted(missing)}"


def test_discovery_covers_each_source() -> None:
    names = gen.all_vars()
    # One known name per source: a broken scanner would silently list nothing.
    for name in (
        "TASTEGRAPH_CORS_ORIGINS",  # settings.py
        "TASTEGRAPH_MIGRATION_DATABASE_URL",  # entrypoint.sh / migrate.sh
        "TASTEGRAPH_APP_DB_PASSWORD",  # 002_roles.sh
        "TASTEGRAPH_S3_ENDPOINT_URL",  # pipeline blobstore
        "NEXT_PUBLIC_MEDIA_URL",  # web config + CSP
    ):
        assert name in names, name


def test_a_new_setting_missing_from_the_example_fails_the_check(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    stale = tmp_path / "env.production.example"
    stale.write_text(gen.EXAMPLE.read_text(encoding="utf-8"), encoding="utf-8")
    monkeypatch.setattr(gen, "EXAMPLE", stale)
    real = gen.api_settings
    monkeypatch.setattr(gen, "api_settings", lambda: {**real(), "TASTEGRAPH_BRAND_NEW": "1"})
    assert gen.main(["--check"]) == 1
    assert "TASTEGRAPH_BRAND_NEW" in capsys.readouterr().err


def test_fly_toml_production_invariants() -> None:
    with (DEPLOY / "fly.toml").open("rb") as fh:
        fly = tomllib.load(fh)
    settings = gen.api_settings()
    unknown = set(fly["env"]) - set(settings) - gen.container_vars()
    assert not unknown, f"fly.toml [env] sets variables nothing reads: {sorted(unknown)}"
    secrets = set(gen.API_SECRETS)
    assert not secrets & set(fly["env"]), "secrets belong in `fly secrets`, not fly.toml"

    image = gen.image_env()
    http = fly["http_service"]
    assert http["internal_port"] == int(image["TASTEGRAPH_API_PORT"]) == 8000
    assert http["force_https"] is True
    assert http["auto_stop_machines"] == "off"
    assert http["min_machines_running"] >= 1
    # Routing needs only the catalog in memory; full readiness is a monitoring check (DS-P7-06).
    assert [c["path"] for c in http["checks"]] == ["/v1/serving"]
    assert fly["checks"]["ready"]["path"] == "/v1/ready"
    assert fly["checks"]["ready"]["port"] == http["internal_port"]
    assert fly["deploy"]["release_command"] == "tastegraph-migrate"
    assert fly["env"]["TASTEGRAPH_MIGRATE_ON_START"] == "0"
    # Fly appends the client's and then the app's own IP to X-Forwarded-For; Fly-Client-IP is
    # the client (review DS-P7-01). hops=1 would put every visitor in one bucket.
    assert fly["env"]["TASTEGRAPH_CLIENT_IP_HEADER"] == "fly-client-ip"
    assert fly["env"]["TASTEGRAPH_TRUSTED_PROXY_HOPS"] == "2"
    assert fly["env"]["TASTEGRAPH_MEDIA_BACKEND"] == "s3"
    assert fly["env"]["TASTEGRAPH_EXPOSE_DOCS"] == "false"
    assert "*" not in fly["env"]["TASTEGRAPH_CORS_ORIGINS"]
    # Fly's edge must not send more than uvicorn admits (it answers 503 above its limit), with
    # room left for the routing check at saturation (DS-P7-06).
    assert int(http["concurrency"]["hard_limit"]) < int(settings["TASTEGRAPH_LIMIT_CONCURRENCY"])
    assert int(http["concurrency"]["soft_limit"]) <= int(http["concurrency"]["hard_limit"])
    assert fly["vm"][0]["memory"] == "1gb"


def test_release_command_is_installed_by_the_image() -> None:
    dockerfile = (ROOT / "infra" / "docker" / "api" / "Dockerfile").read_text(encoding="utf-8")
    assert "infra/docker/api/migrate.sh /usr/local/bin/tastegraph-migrate" in dockerfile
    entrypoint = (ROOT / "infra" / "docker" / "api" / "entrypoint.sh").read_text(encoding="utf-8")
    # The entrypoint must hand the release command over before it drops the owner URL.
    assert entrypoint.index("tastegraph-migrate) exec") < entrypoint.index(
        "unset TASTEGRAPH_MIGRATION_DATABASE_URL"
    )
    assert "COPY docs/eval/report.json /app/docs/eval/report.json" in dockerfile


def test_vercel_json_builds_the_web_app() -> None:
    assert not (DEPLOY / "vercel.json").exists(), "Vercel reads apps/web/vercel.json only"
    config = json.loads((ROOT / "apps" / "web" / "vercel.json").read_text(encoding="utf-8"))
    assert config["framework"] == "nextjs"
    assert "--frozen-lockfile" in config["installCommand"]
    # Commands run in the Vercel project's root directory, apps/web.
    assert (ROOT / "apps" / "web" / config["installCommand"].split()[1]).resolve() == (
        ROOT / "scripts" / "ci" / "install-pnpm.sh"
    )
    web = json.loads((ROOT / "apps" / "web" / "package.json").read_text(encoding="utf-8"))
    assert config["buildCommand"] == "pnpm build"
    assert "build" in web["scripts"]
    assert "env" not in config, "NEXT_PUBLIC_* values belong in the Vercel project env"


def _active(text: str) -> list[tuple[str, str]]:
    return [
        tuple(line.split("=", 1))  # type: ignore[misc]
        for line in text.splitlines()
        if line and not line.startswith("#")
    ]


def test_example_is_safe_to_source_or_import() -> None:
    """Review DS-P7-09: `docker --env-file` / `fly secrets import` take the whole rest of the
    line as the value, and the last duplicate wins."""
    active = _active(gen.EXAMPLE.read_text(encoding="utf-8"))
    names = [name for name, _ in active]
    assert len(names) == len(set(names)), "a name is set twice"
    for name, value in active:
        assert "#" not in value, f"{name} carries an inline comment"
    # The owner URL of the seed section must never be an active line next to the API's.
    with (DEPLOY / "fly.toml").open("rb") as fh:
        fly_env = set(tomllib.load(fh)["env"])
    assert set(names) <= set(gen.API_SECRETS) | fly_env


def test_role_script_has_no_default_password() -> None:
    """Review DS-P7-04: an unset TASTEGRAPH_APP_DB_PASSWORD must fail, never fall back."""
    text = (ROOT / "infra" / "db" / "init" / "002_roles.sh").read_text(encoding="utf-8")
    assert "TASTEGRAPH_APP_DB_PASSWORD:?" in text
    assert "TASTEGRAPH_APP_DB_PASSWORD:-" not in text
