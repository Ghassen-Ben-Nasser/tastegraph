"""Generate ``infra/deploy/env.production.example``: every environment variable Tastegraph reads.

Sources, so that a new variable cannot be missed (``services/api/tests/test_env_example.py``):

* the API settings model (``tastegraph_api.settings.Settings``: one ``TASTEGRAPH_<FIELD>`` each);
* the API container scripts (``infra/docker/api/*.sh``) and the DB role script
  (``infra/db/init/002_roles.sh``);
* the pipeline (``services/pipeline/src``: every ``"TASTEGRAPH_..."`` string literal);
* the web (``apps/web/src`` and ``next.config.ts``: every ``NEXT_PUBLIC_*`` it reads).

Non-secret API values for production are read from ``infra/deploy/fly.toml`` ``[env]``, so the
example and the Fly config cannot disagree. Secrets are listed with an empty value.

    uv run python infra/deploy/gen_env_example.py --write   # regenerate (make env-example)
    uv run python infra/deploy/gen_env_example.py --check   # exit 1 if stale
"""

from __future__ import annotations

import argparse
import re
import sys
import tomllib
from collections.abc import Iterable
from pathlib import Path

from tastegraph_api.settings import Settings

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / "infra" / "deploy" / "env.production.example"
FLY_TOML = ROOT / "infra" / "deploy" / "fly.toml"

_TG = re.compile(r"\bTASTEGRAPH_[A-Z0-9_]*[A-Z0-9]\b")
# Pipeline: only quoted literals ("TASTEGRAPH_X"), i.e. what os.environ.get / _path_env read.
_TG_LITERAL = re.compile(r"[\"'](TASTEGRAPH_[A-Z0-9_]*[A-Z0-9])[\"']")
_DOCKER_ENV = re.compile(r"\b(TASTEGRAPH_[A-Z0-9_]*[A-Z0-9])=(\S+)")
_NEXT_PUBLIC = re.compile(r"\benv\.(NEXT_PUBLIC_[A-Z0-9_]+)\b")

# --- production guidance -------------------------------------------------------------------
# API secrets: set with `fly secrets set` (never in fly.toml, never committed).
API_SECRETS: dict[str, str] = {
    "TASTEGRAPH_DATABASE_URL": "DML-only role: postgresql+asyncpg://tastegraph_app:<pw>@<host>:5432/tastegraph",
    "TASTEGRAPH_MIGRATION_DATABASE_URL": "schema owner; only tastegraph-migrate reads it",
    "TASTEGRAPH_METRICS_TOKEN": "bearer token for GET /metrics (openssl rand -hex 32); unset = 404",
}
# Container-only variables (entrypoint / migrate script), with their production value.
CONTAINER: dict[str, tuple[str, str]] = {
    "TASTEGRAPH_MIGRATE_ON_START": (
        "0",
        "fly.toml [env]: servers never migrate; release_command does",
    ),
    "TASTEGRAPH_MIGRATE_ATTEMPTS": (
        "30",
        "tastegraph-migrate: connection attempts while the database is not reachable yet",
    ),
    "TASTEGRAPH_MIGRATE_RETRY_S": ("2", "tastegraph-migrate: seconds between those attempts"),
    "TASTEGRAPH_APP_DB_USER": (
        "tastegraph_app",
        "role whose table grants tastegraph-migrate narrows (tastegraph_api.db.grants)",
    ),
}
# Database setup, run once from a workstation (infra/db/init/002_roles.sh against the managed DB).
DB_SETUP: dict[str, str] = {
    "POSTGRES_USER": "owner role of the managed database (the provider's admin user)",
    "POSTGRES_DB": "database name, e.g. tastegraph",
    "TASTEGRAPH_APP_DB_USER": "DML-only role to create, default tastegraph_app",
    "TASTEGRAPH_APP_DB_PASSWORD": "its password (openssl rand -hex 24), used in the API URL",
}
# Pipeline, run once from a workstation against production (docs/DEPLOY.md, step "Seed").
PIPELINE: dict[str, tuple[str, str]] = {
    "TASTEGRAPH_DATABASE_URL": (
        "",
        "schema owner URL of the managed database (the load migrates and writes)",
    ),
    "TASTEGRAPH_MIGRATION_DATABASE_URL": (
        "",
        "not needed: the load migrates TASTEGRAPH_DATABASE_URL (it passes it under both names)",
    ),
    "TASTEGRAPH_MEDIA_BACKEND": ("s3", "R2 speaks the S3 API"),
    "TASTEGRAPH_MEDIA_BASE_URL": (
        "",
        "public bucket URL, same value as the API's (fly.toml [env])",
    ),
    "TASTEGRAPH_S3_ENDPOINT_URL": ("", "https://<account_id>.r2.cloudflarestorage.com"),
    "TASTEGRAPH_S3_BUCKET": ("", "bucket name, e.g. tastegraph-images"),
    "TASTEGRAPH_S3_ACCESS_KEY_ID": ("", "R2 API token (Object Read & Write, this bucket only)"),
    "TASTEGRAPH_S3_SECRET_ACCESS_KEY": ("", "its secret"),
    "TASTEGRAPH_S3_REGION": ("auto", "R2 takes `auto`"),
}
PIPELINE_LOCAL_ONLY = (
    "workstation paths / tuning, defaults are fine: ABO download, stage caches, local media root, "
    "torch device, encoder processes"
)
# Web: Vercel project environment (Production), inlined by `next build`.
WEB: dict[str, str] = {
    "NEXT_PUBLIC_API_URL": "https://<fly-app>.fly.dev (API origin; CSP connect-src)",
    "NEXT_PUBLIC_MEDIA_URL": "media origin, e.g. https://media.<your-domain> (CSP img-src)",
    "NEXT_PUBLIC_REPO_URL": "optional repo URL; empty hides the footer's license link",
}


# --- discovery -----------------------------------------------------------------------------
def _scan(paths: Iterable[Path], pattern: re.Pattern[str]) -> set[str]:
    found: set[str] = set()
    for path in paths:
        for match in pattern.finditer(path.read_text(encoding="utf-8")):
            found.add(match.group(match.lastindex or 0))
    return found


def api_settings() -> dict[str, str]:
    """``TASTEGRAPH_<FIELD>`` -> default (as text) for every field of the API settings model."""
    out: dict[str, str] = {}
    for name, field in Settings.model_fields.items():
        default = field.get_default()
        if isinstance(default, Path):
            text = "<image path>"
        elif default is None:
            text = ""
        elif isinstance(default, bool):
            text = str(default).lower()
        else:
            text = str(default)
        out[f"TASTEGRAPH_{name.upper()}"] = text
    return out


def container_vars() -> set[str]:
    scripts = sorted((ROOT / "infra" / "docker" / "api").glob("*.sh"))
    return _scan(scripts, _TG)


def db_setup_vars() -> set[str]:
    text = (ROOT / "infra" / "db" / "init" / "002_roles.sh").read_text(encoding="utf-8")
    return set(re.findall(r"\$\{([A-Z][A-Z0-9_]+):[-?]", text))


def pipeline_vars() -> set[str]:
    return _scan(sorted((ROOT / "services" / "pipeline" / "src").rglob("*.py")), _TG_LITERAL)


def image_env() -> dict[str, str]:
    """``TASTEGRAPH_*`` values the API image sets (``ENV`` in its Dockerfile)."""
    text = (ROOT / "infra" / "docker" / "api" / "Dockerfile").read_text(encoding="utf-8")
    return dict(_DOCKER_ENV.findall(text))


def web_vars() -> set[str]:
    web = ROOT / "apps" / "web"
    files = [
        web / "next.config.ts",
        *sorted((web / "src").rglob("*.ts")),
        *sorted((web / "src").rglob("*.tsx")),
    ]
    return _scan([f for f in files if ".test." not in f.name], _NEXT_PUBLIC)


def fly_env() -> dict[str, str]:
    with FLY_TOML.open("rb") as fh:
        return {k: str(v) for k, v in tomllib.load(fh).get("env", {}).items()}


def all_vars() -> set[str]:
    """Every variable name the code reads (what the example must list)."""
    return set(api_settings()) | container_vars() | db_setup_vars() | pipeline_vars() | web_vars()


# --- rendering -----------------------------------------------------------------------------
def _line(name: str, value: str, note: str = "", commented: bool = False) -> list[str]:
    """``NAME=value`` (or ``# NAME=value``), its note on the line ABOVE (review DS-P7-09).

    ``docker --env-file`` and ``fly secrets import`` take everything after ``=`` as the value,
    so an inline ``  # note`` would become part of it.
    """
    out = [f"# {note}"] if note else []
    out.append(f"{'# ' if commented else ''}{name}={value}")
    return out


def _lines(rows: Iterable[list[str]]) -> list[str]:
    return [line for row in rows for line in row]


def render() -> str:
    settings = api_settings()
    fly = fly_env()
    container = container_vars()
    unknown_fly = sorted(set(fly) - set(settings) - container)
    if unknown_fly:
        raise SystemExit(f"fly.toml [env] sets unknown variables: {unknown_fly}")
    missing = sorted(
        (container - set(settings) - set(CONTAINER) - set(API_SECRETS))
        | (db_setup_vars() - set(DB_SETUP))
        | (web_vars() - set(WEB))
    )
    if missing:
        raise SystemExit(f"no production guidance for {missing}: add them to gen_env_example.py")

    out: list[str] = [
        "# Tastegraph production environment: EVERY variable the code reads, by where it is set.",
        "# GENERATED by infra/deploy/gen_env_example.py from settings.py, the container",
        "# scripts, the pipeline and the web; do not edit by hand (`make env-example`).",
        "# services/api/tests/test_env_example.py fails when it is stale.",
        "# Secrets have empty values here. Never commit real values: set them as Fly secrets,",
        "# Vercel project env or a git-ignored shell env file. Walkthrough: docs/DEPLOY.md.",
        "#",
        "# Only the API's runtime variables are active lines; each name appears once. The",
        "# workstation sections (database setup, pipeline seed) and the Vercel section are",
        "# commented out: they reuse names with other meanings (TASTEGRAPH_DATABASE_URL is the",
        "# DML role for the API but the owner for the seed), so never source or import them",
        "# together with the API lines. Notes sit on the line above each NAME=.",
        "",
        "# ===== API secrets (Fly.io: fly secrets set NAME=value ...)",
    ]
    out += _lines(_line(n, "", API_SECRETS[n]) for n in API_SECRETS)

    out += [
        "",
        "# ===== API non-secret settings (infra/deploy/fly.toml [env]; values read from it)",
    ]
    for name in sorted(set(fly) & set(settings)):
        out += _line(name, fly[name])

    image = {k: v for k, v in image_env().items() if k in settings and k not in fly}
    out += [
        "",
        "# ===== API settings the image sets (infra/docker/api/Dockerfile ENV; shown commented)",
    ]
    out += _lines(_line(n, image[n], commented=True) for n in sorted(image))

    rest = sorted(set(settings) - set(fly) - set(API_SECRETS) - set(image))
    out += [
        "",
        "# ===== API settings left at their code defaults in production (shown commented, default)",
        "# Set one in fly.toml [env] to change it.",
    ]
    out += _lines(_line(n, settings[n], commented=True) for n in rest)

    out += [
        "",
        "# ===== API container only (entrypoint.sh / migrate.sh); uncommented = fly.toml [env]",
    ]
    for name in sorted(container - set(settings) - set(API_SECRETS)):
        value, note = CONTAINER[name]
        out += _line(name, fly.get(name, value), note, commented=name not in fly)

    out += [
        "",
        "# ===== Database setup, once from a workstation (infra/db/init/002_roles.sh, PGHOST=...)",
        "# Workstation only, commented out: export these in that shell, not on Fly.",
    ]
    out += _lines(_line(n, "", DB_SETUP[n], commented=True) for n in sorted(db_setup_vars()))

    pipeline = pipeline_vars()
    out += [
        "",
        "# ===== Pipeline seed, once from a workstation (infra/scripts/seed.sh against production)",
        "# Workstation only, commented out: TASTEGRAPH_DATABASE_URL here is the OWNER URL.",
    ]
    out += _lines(
        _line(n, PIPELINE[n][0], PIPELINE[n][1], commented=True) for n in PIPELINE if n in pipeline
    )
    local_only = sorted(pipeline - set(PIPELINE))
    if local_only:
        out.append(f"# {PIPELINE_LOCAL_ONLY}:")
        out += _lines(_line(n, "", commented=True) for n in local_only)
    unused = sorted(set(PIPELINE) - pipeline)
    if unused:
        raise SystemExit(
            f"gen_env_example.py documents pipeline variables the code no longer reads: {unused}"
        )

    out += [
        "",
        "# ===== Web (Vercel project env, Production AND Preview; inlined at build time)",
        "# Set in the Vercel dashboard, commented out here.",
    ]
    out += _lines(_line(n, "", WEB[n], commented=True) for n in sorted(web_vars()))
    return "\n".join(out) + "\n"


def listed_names(text: str) -> set[str]:
    """Names that appear as ``NAME=`` or ``# NAME=`` lines in an env example."""
    return set(re.findall(r"^(?:#\s*)?([A-Z][A-Z0-9_]+)=", text, flags=re.MULTILINE))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true", help="regenerate the example")
    mode.add_argument("--check", action="store_true", help="exit 1 if the example is stale")
    args = parser.parse_args(argv)
    text = render()
    if args.write:
        EXAMPLE.write_text(text, encoding="utf-8")
        print(f"wrote {EXAMPLE.relative_to(ROOT)} ({len(listed_names(text))} variables)")
        return 0
    current = EXAMPLE.read_text(encoding="utf-8") if EXAMPLE.exists() else ""
    missing = sorted(all_vars() - listed_names(current))
    if missing:
        print(f"env.production.example misses {missing}; run `make env-example`", file=sys.stderr)
        return 1
    if current != text:
        print("env.production.example is stale; run `make env-example`", file=sys.stderr)
        return 1
    print(f"env.production.example is current ({len(listed_names(current))} variables)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
