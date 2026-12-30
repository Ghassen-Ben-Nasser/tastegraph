"""Tests for the CI helper scripts (review COR-05 / P4-ML-08, SEC-P4-05)."""

from __future__ import annotations

import base64
import copy
import hashlib
import http.server
import importlib.util
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import threading
import uuid
from types import ModuleType
from typing import Any

import psycopg
import pytest

CI_DIR = pathlib.Path(__file__).resolve().parents[1]
REPO = CI_DIR.parents[1]


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"ci_{name}", CI_DIR / f"{name}.py")
    assert spec
    assert spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


smoke = _load("smoke_compare")
skips = _load("check_skips")


def _report(**over: Any) -> dict[str, Any]:
    rep: dict[str, Any] = {
        "generated_at": "2026-12-30T00:00:00Z",
        "command": "tastegraph-eval run --out /tmp/a",
        "git_sha": "abc",
        "git_dirty": False,
        "code_hash": "h1",
        "run_key": "k1",
        "timings": {"total_s": 6.1, "workers": 4},
        "latency": {"main": {"x": {"recommend": {"p50_ms": 0.8}}}},
        "n_errors": 0,
        "errors": [],
        "cells": [{"strategy": "bayes_bt", "metrics": {"ndcg@24": {"mean": 0.4642, "n": 16}}}],
        "comparisons": [{"mean": 0.1024, "p": 0.01}],
    }
    rep.update(over)
    return rep


def _write(tmp: pathlib.Path, name: str, rep: dict[str, Any]) -> pathlib.Path:
    d = tmp / name
    d.mkdir()
    (d / "report.json").write_text(json.dumps(rep))
    return d


# ------------------------------------------------------------------------------ smoke_compare


def test_identical_runs_with_different_provenance_and_timings_pass(tmp_path: pathlib.Path) -> None:
    a = _write(tmp_path, "a", _report())
    other = _report(
        generated_at="later",
        command="other",
        git_sha="def",
        git_dirty=True,
        code_hash="h2",
        run_key="k2",
        timings={"total_s": 9.9, "workers": 4},
        latency={"main": {"x": {"recommend": {"p50_ms": 1.7}}}},
    )
    b = _write(tmp_path, "b", other)
    assert smoke.main([str(a), str(b), "--committed", str(a)]) == 0


def test_a_metric_change_between_runs_fails(tmp_path: pathlib.Path) -> None:
    rep = _report()
    changed = copy.deepcopy(rep)
    changed["cells"][0]["metrics"]["ndcg@24"]["mean"] = 0.4643
    a, b = _write(tmp_path, "a", rep), _write(tmp_path, "b", changed)
    assert smoke.main([str(a), str(b)]) == 1


def test_last_ulp_noise_is_ignored_but_the_fourth_digit_is_not() -> None:
    x = _report()
    y = copy.deepcopy(x)
    y["comparisons"][0]["mean"] = 0.1024 + 1e-15
    assert smoke.diff(smoke.normalize(x), smoke.normalize(y)) == []
    y["comparisons"][0]["mean"] = 0.1159  # the stale committed value of review COR-05
    assert smoke.diff(smoke.normalize(x), smoke.normalize(y)) == [
        "$.comparisons[0].mean: 0.1024 != 0.1159"
    ]


def test_errors_fail_even_when_deterministic(tmp_path: pathlib.Path) -> None:
    bad = _report(n_errors=1, errors=[{"task": 3, "error": "boom"}])
    a, b = _write(tmp_path, "a", bad), _write(tmp_path, "b", bad)
    assert smoke.main([str(a), str(b)]) == 1


def test_stale_committed_report_fails(tmp_path: pathlib.Path) -> None:
    fresh = _report()
    stale = _report(comparisons=[{"mean": 0.1159, "p": 0.01}], bundle={"format_version": 1})
    a, b = _write(tmp_path, "a", fresh), _write(tmp_path, "b", fresh)
    c = _write(tmp_path, "c", stale)
    assert smoke.main([str(a), str(b), "--committed", str(c)]) == 1
    assert smoke.main([str(a), str(b)]) == 0


def test_cross_platform_blas_noise_in_the_committed_report_is_tolerated(
    tmp_path: pathlib.Path,
) -> None:
    """Phase 6: the committed smoke report comes from macOS, CI runs Linux. The largest
    macOS/Linux difference measured was 2.6e-5 absolute; a real change (1e-3 here) still fails,
    and integers must match exactly."""
    fresh = _report()
    a, b = _write(tmp_path, "a", fresh), _write(tmp_path, "b", fresh)
    noisy = copy.deepcopy(fresh)
    noisy["cells"][0]["metrics"]["ndcg@24"]["mean"] = 0.4642 + 2.6e-5
    noisy["comparisons"][0]["mean"] = 0.1024 - 2.6e-5
    assert smoke.main([str(a), str(b), "--committed", str(_write(tmp_path, "c", noisy))]) == 0
    # Same noise between the two fresh runs (one machine) is still non-determinism.
    assert smoke.main([str(a), str(_write(tmp_path, "d", noisy))]) == 1
    changed = copy.deepcopy(fresh)
    changed["comparisons"][0]["mean"] = 0.1034
    assert smoke.main([str(a), str(b), "--committed", str(_write(tmp_path, "e", changed))]) == 1
    count = copy.deepcopy(fresh)
    count["cells"][0]["metrics"]["ndcg@24"]["n"] = 17
    assert smoke.main([str(a), str(b), "--committed", str(_write(tmp_path, "f", count))]) == 1
    assert smoke.diff({"x": 1}, {"x": 2}, rel_tol=1.0, abs_tol=1.0) == ["$.x: 1 != 2"]


def test_structural_differences_are_reported() -> None:
    assert smoke.diff({"a": [1, 2]}, {"a": [1]}) == ["$.a: length 2 != 1"]
    assert smoke.diff({"a": 1}, {"b": 1}) == ["$.a: only in a", "$.b: only in b"]
    assert len(smoke.diff({"a": list(range(50))}, {"a": [-1] * 50}, limit=5)) == 5


def test_load_report_accepts_a_file_and_rejects_non_objects(tmp_path: pathlib.Path) -> None:
    p = tmp_path / "r.json"
    p.write_text(json.dumps(_report()))
    assert smoke.load_report(p)["n_errors"] == 0
    p.write_text("[]")
    with pytest.raises(ValueError, match="JSON object"):
        smoke.load_report(p)


# -------------------------------------------------------------------------------- check_skips

DB_SKIP = (
    '<skipped type="pytest.skip" message="set TG_TEST_DATABASE_URL (throwaway pgvector Postgres)"/>'
)


def _junit(tmp: pathlib.Path, *, db_skipped: bool) -> pathlib.Path:
    db_case = (
        '<testcase classname="services.pipeline.tests.test_load_integration" name="test_load">'
        + (DB_SKIP if db_skipped else "")
        + "</testcase>"
    )
    text = (
        '<?xml version="1.0" encoding="utf-8"?><testsuites><testsuite name="pytest">'
        + db_case
        + '<testcase classname="services.pipeline.tests.test_embedders" name="test_real_model">'
        '<skipped type="pytest.skip" message="set TG_TEST_MODELS=1 (loads SigLIP 2)"/></testcase>'
        '<testcase classname="packages.ml.tests.test_x" name="test_ok"/>'
        "</testsuite></testsuites>"
    )
    p = tmp / "pytest.xml"
    p.write_text(text)
    return p


def test_model_skips_are_allowed(tmp_path: pathlib.Path) -> None:
    p = _junit(tmp_path, db_skipped=False)
    assert [m for _, m in skips.skipped_tests(p)] == ["set TG_TEST_MODELS=1 (loads SigLIP 2)"]
    assert skips.main([str(p)]) == 0


def test_a_skipped_db_test_fails_the_job(tmp_path: pathlib.Path) -> None:
    p = _junit(tmp_path, db_skipped=True)
    names = [n for n, _ in skips.skipped_tests(p)]
    assert "services.pipeline.tests.test_load_integration::test_load" in names
    assert skips.main([str(p)]) == 1
    assert skips.main([str(p), "--allow", "TG_TEST_MODELS", "--allow", "TG_TEST_DATABASE"]) == 0


# --------------------------------------------------------------------------- workflow wiring

WORKFLOW = REPO / ".github" / "workflows" / "ci.yml"


def _workflow() -> dict[str, Any]:
    yaml = pytest.importorskip("yaml")
    data = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


def _run_lines(job: dict[str, Any]) -> str:
    return "\n".join(str(s.get("run", "")) for s in job["steps"])


def test_every_action_is_pinned_to_a_full_commit_sha() -> None:
    """SEC-P4-05: no mutable tags (`@v4`) in `uses:`."""
    text = WORKFLOW.read_text(encoding="utf-8")
    uses = re.findall(r"uses:\s*([^\s#]+)", text)
    assert uses
    for u in uses:
        assert re.fullmatch(r"[\w.-]+/[\w.-]+(/[\w./-]+)?@[0-9a-f]{40}", u), u


def test_no_open_todo_remains_in_the_workflow() -> None:
    assert "TODO" not in WORKFLOW.read_text(encoding="utf-8")


def test_ci_runs_every_gate_of_the_brief() -> None:
    """COR-05: lint, types, tests with the DB services, eval smoke, both Playwright jobs."""
    jobs = _workflow()["jobs"]
    py = jobs["python-test"]
    env = py.get("env", {})
    assert "TG_TEST_DATABASE_URL" in env
    assert "TG_API_TEST_DATABASE_URL" in env
    assert "TG_TEST_S3_ENDPOINT" in env
    assert "pgvector/pgvector" in py["services"]["postgres"]["image"]
    assert "@sha256:" in py["services"]["postgres"]["image"]
    assert "check_skips.py" in _run_lines(py)
    assert "--cov=tastegraph_ml" in _run_lines(py)
    assert "make eval-smoke-check" in _run_lines(jobs["eval-smoke"])
    mock = jobs["e2e-mock"]
    assert "E2E_MOCK" in str(mock)
    assert "e2e-container.sh" in _run_lines(mock)
    assert "mcr.microsoft.com/playwright" in mock["container"]["image"]
    stack = jobs["e2e-stack"]
    lines = _run_lines(stack)
    assert "e2e-stack-seed" in lines
    assert "e2e-stack-test" in lines
    assert "make audit" in _run_lines(jobs["audit"])
    for name in ("python-lint", "python-typecheck", "web-lint-typecheck", "web-test-build"):
        assert name in jobs


def test_playwright_image_matches_the_installed_playwright_version() -> None:
    pkg = json.loads((REPO / "apps" / "web" / "package.json").read_text(encoding="utf-8"))
    version = pkg["devDependencies"]["@playwright/test"]
    image = _workflow()["jobs"]["e2e-mock"]["container"]["image"]
    assert f"playwright:v{version}-" in image
    makefile = (REPO / "Makefile").read_text(encoding="utf-8")
    assert f"playwright:v{version}-" in makefile


def test_eval_smoke_default_output_is_untracked() -> None:
    """P4-ML-08: `make eval-smoke` must not dirty the tracked docs/eval/smoke."""
    out = subprocess.run(
        ["make", "-n", "eval-smoke"],  # noqa: S607
        cwd=REPO,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert "--out docs/eval/smoke" not in out
    assert "--out data/derived/" in out


# ------------------------------------------------------------------------------ pnpm pinning


def test_pnpm_integrity_pin_matches_package_manager() -> None:
    """SEC-P4-05: the verified pnpm bootstrap pins the version package.json declares."""
    pkg = json.loads((REPO / "package.json").read_text(encoding="utf-8"))
    version = pkg["packageManager"].split("@", 1)[1]
    script = (CI_DIR / "install-pnpm.sh").read_text(encoding="utf-8")
    assert f'PNPM_VERSION="${{PNPM_VERSION:-{version}}}"' in script
    m = re.search(r'PNPM_SHA512="\$\{PNPM_SHA512:-([A-Za-z0-9+/=]+)\}"', script)
    assert m
    assert len(m.group(1)) == 88  # base64 of a 64-byte digest


def _verify_only(tarball: pathlib.Path, digest_of: bytes) -> subprocess.CompletedProcess[str]:
    pinned = base64.b64encode(hashlib.sha512(digest_of).digest()).decode()
    return subprocess.run(  # noqa: S603 - fixed argv
        ["bash", str(CI_DIR / "install-pnpm.sh"), "--verify-only", str(tarball)],  # noqa: S607
        env={"PATH": "/usr/bin:/bin:/usr/sbin:/sbin", "PNPM_SHA512": pinned},
        capture_output=True,
        text=True,
        check=False,
    )


def test_install_pnpm_rejects_a_tampered_tarball(tmp_path: pathlib.Path) -> None:
    tarball = tmp_path / "pnpm.tgz"
    tarball.write_bytes(b"not the real pnpm")
    res = _verify_only(tarball, b"the real pnpm")
    assert res.returncode != 0
    assert "integrity mismatch" in res.stderr
    res = _verify_only(tarball, b"not the real pnpm")
    assert res.returncode == 0, res.stderr


# -------------------------------------------------------------------------------- wait_ready

ready = _load("wait_ready")


def test_wait_ready_polls_until_200_and_times_out_otherwise() -> None:
    calls = {"n": 0}

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            calls["n"] += 1
            code = 200 if calls["n"] >= 3 else 503
            body = b'{"status": "ready"}' if code == 200 else b'{"status": "no catalog"}'
            self.send_response(code)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args: object) -> None:
            return

    srv = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}/v1/ready"
    try:
        ok, body = ready.wait(url, timeout=10, interval=0.05)
        assert ok
        assert "ready" in body
        assert calls["n"] == 3
        calls["n"] = -10_000  # never ready again
        ok, body = ready.wait(url, timeout=0.2, interval=0.05)
        assert not ok
        assert body.startswith("HTTP 503")
    finally:
        srv.shutdown()
    ok, body = ready.wait("http://127.0.0.1:9/nothing", timeout=0, interval=0)
    assert not ok
    assert body.startswith("HTTP 0")


# ---------------------------------------------------------------------------- seed_synthetic

DB_URL = os.environ.get("TG_TEST_DATABASE_URL")


@pytest.mark.integration
@pytest.mark.skipif(not DB_URL, reason="set TG_TEST_DATABASE_URL (throwaway pgvector Postgres)")
def test_seed_synthetic_loads_a_servable_catalog(tmp_path: pathlib.Path) -> None:
    """The E2E fixture path: real pipeline stages on the synthetic ABO, real load stage."""
    seeder = _load("seed_synthetic")
    assert DB_URL
    name = f"tg_ci_seed_{uuid.uuid4().hex[:8]}"
    with psycopg.connect(DB_URL, autocommit=True) as c:
        c.execute(f'CREATE DATABASE "{name}"')
    url = f"{DB_URL.rsplit('/', 1)[0]}/{name}"
    try:
        m = seeder.seed(
            work=tmp_path / "work",
            media_dir=tmp_path / "media",
            media_base_url="http://localhost:8000/media",
            database_url=url,
            per_type=8,
        )
        assert m["n_items"] >= 8 * 4  # at least half of the 8 categories survive curation
        assert m["db_rows_items"] == m["n_items"]
        assert [x["name"] for x in m["models"]] == ["siglip2-base", "dinov2-base", "hybrid"]
        webp = list((tmp_path / "media").rglob("*.webp"))
        assert len(webp) >= m["n_items"]
        with psycopg.connect(url) as c:
            active = c.execute("SELECT count(*) FROM projections WHERE is_active").fetchone()
            assert active is not None
            assert active[0] == 9  # pca / umap2d / kmedoids for each of the 3 served spaces
    finally:
        with psycopg.connect(DB_URL, autocommit=True) as c:
            c.execute(f'DROP DATABASE "{name}" WITH (FORCE)')


# ------------------------------------------------------------------- DB roles (SEC-P4-04)

ROLES_SCRIPT = REPO / "infra" / "db" / "init" / "002_roles.sh"
APP_PW = "app-secret"


@pytest.mark.integration
@pytest.mark.skipif(not DB_URL, reason="set TG_TEST_DATABASE_URL (throwaway pgvector Postgres)")
@pytest.mark.skipif(
    shutil.which("psql") is None, reason="needs the psql client (CI runners have it)"
)
def test_app_role_is_narrowed_to_the_api_tables_and_the_script_is_idempotent() -> None:
    """The API's role (SEC-P4-04, DS-P7-05): SELECT on the catalog, DML on the session tables
    only (events: SELECT and INSERT), nothing on unlisted tables, no DDL, not a superuser.

    Same order as a deploy: 002_roles.sh (twice: first start, then `make db-roles` on the
    existing volume), the owner creates the tables (a migration), then `tastegraph-migrate`
    applies `python -m tastegraph_api.db.grants` as the owner.
    """
    assert DB_URL
    info = psycopg.conninfo.conninfo_to_dict(DB_URL)
    db = f"tg_ci_roles_{uuid.uuid4().hex[:8]}"
    app = f"tg_app_{uuid.uuid4().hex[:8]}"
    with psycopg.connect(DB_URL, autocommit=True) as c:
        c.execute(f'CREATE DATABASE "{db}"')
    env = {
        "PATH": os.environ["PATH"],
        "PGHOST": str(info.get("host", "localhost")),
        "PGPORT": str(info.get("port", 5432)),
        "PGPASSWORD": str(info.get("password", "")),
        "POSTGRES_USER": str(info["user"]),
        "POSTGRES_DB": db,
        "TASTEGRAPH_APP_DB_USER": app,
        "TASTEGRAPH_APP_DB_PASSWORD": APP_PW,
    }
    owner_url = f"{DB_URL.rsplit('/', 1)[0]}/{db}"
    try:
        for _ in range(2):
            res = subprocess.run(  # noqa: S603 - fixed argv
                ["bash", str(ROLES_SCRIPT)],  # noqa: S607
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            assert res.returncode == 0, res.stderr
        with psycopg.connect(owner_url, autocommit=True) as c:  # a later migration, as the owner
            c.execute("CREATE TABLE items (id serial PRIMARY KEY, title text)")
            c.execute("INSERT INTO items (title) VALUES ('seeded')")
            c.execute("CREATE TABLE sessions (id serial PRIMARY KEY, note text)")
            c.execute(
                "CREATE TABLE events (id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY, "
                "kind text)"
            )
            c.execute("CREATE TABLE unlisted (i int)")
        res = subprocess.run(
            [sys.executable, "-m", "tastegraph_api.db.grants"],
            env={
                **os.environ,
                "TASTEGRAPH_MIGRATION_DATABASE_URL": owner_url,
                "TASTEGRAPH_APP_DB_USER": app,
            },
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, res.stderr
        assert "table unlisted is not listed" in res.stderr
        app_url = psycopg.conninfo.make_conninfo(owner_url, user=app, password=APP_PW)
        with psycopg.connect(app_url, autocommit=True) as c:
            assert c.execute("SELECT title FROM items").fetchall() == [("seeded",)]
            for stmt in (
                "INSERT INTO items (title) VALUES ('x')",
                "UPDATE items SET title = 'y'",
                "DELETE FROM items",
                "UPDATE events SET kind = 'z'",
                "DELETE FROM events",
                "SELECT * FROM unlisted",
                "CREATE TABLE evil (i int)",
                "COPY (SELECT 1) TO PROGRAM 'id'",
            ):
                with pytest.raises(psycopg.errors.InsufficientPrivilege):
                    c.execute(stmt)
            c.execute("INSERT INTO sessions (note) VALUES ('a')")
            c.execute("UPDATE sessions SET note = 'b'")
            assert c.execute("SELECT note FROM sessions").fetchall() == [("b",)]
            c.execute("DELETE FROM sessions")
            c.execute("INSERT INTO events (kind) VALUES ('swipe')")
            assert c.execute("SELECT kind FROM events").fetchall() == [("swipe",)]
            su = c.execute("SELECT rolsuper FROM pg_roles WHERE rolname = current_user").fetchone()
            assert su == (False,)
    finally:
        with psycopg.connect(DB_URL, autocommit=True) as c:
            c.execute(f'DROP DATABASE IF EXISTS "{db}" WITH (FORCE)')
            c.execute(f'DROP ROLE IF EXISTS "{app}"')


def test_every_compose_service_is_hardened_and_limited() -> None:
    """Review SEC-P4-07 (regression test added at the Phase 5 integration gate): every service
    runs with no-new-privileges and CPU / memory / PID limits; api and web also drop every
    capability and run on a read-only root."""
    import yaml  # noqa: PLC0415

    compose = yaml.safe_load((REPO / "infra" / "docker-compose.yml").read_text())
    services: dict[str, Any] = compose["services"]
    assert set(services) >= {"postgres", "minio", "api", "web"}
    for name, svc in services.items():
        assert "no-new-privileges:true" in svc.get("security_opt", []), name
        limits = svc.get("deploy", {}).get("resources", {}).get("limits", {})
        assert {"cpus", "memory", "pids"} <= set(limits), (name, limits)
    for name in ("api", "web"):
        assert services[name].get("read_only") is True, name
        assert services[name].get("cap_drop") == ["ALL"], name


# --------------------------------------------------------------- Phase 6: images and ci-sync


def _check_images(tmp_path: pathlib.Path, missing: str) -> subprocess.CompletedProcess[str]:
    """Run check_images.sh with a fake `docker` that reports `missing` as absent upstream."""
    fake = tmp_path / "bin"
    fake.mkdir(exist_ok=True)
    (tmp_path / "calls.log").unlink(missing_ok=True)
    (fake / "docker").write_text(
        "#!/usr/bin/env bash\n"
        'echo "$@" >> "$FAKE_DOCKER_LOG"\n'
        'if [[ -n "$FAKE_MISSING" && "$4" == *"$FAKE_MISSING"* ]]; then\n'
        '  echo "not found" >&2; exit 1\n'
        "fi\n"
        "echo ok\n",
        encoding="utf-8",
    )
    (fake / "docker").chmod(0o755)
    return subprocess.run(  # noqa: S603 - fixed argv
        ["bash", str(CI_DIR / "check_images.sh")],  # noqa: S607
        env={
            "PATH": f"{fake}:/usr/bin:/bin:/usr/sbin:/sbin",
            "FAKE_DOCKER_LOG": str(tmp_path / "calls.log"),
            "FAKE_MISSING": missing,
        },
        capture_output=True,
        text=True,
        check=False,
    )


def test_check_images_asks_the_registry_for_every_pinned_image(tmp_path: pathlib.Path) -> None:
    """Phase 6: a pinned image deleted upstream (minio/minio left Docker Hub) must fail CI."""
    import yaml  # noqa: PLC0415

    res = _check_images(tmp_path, missing="")
    assert res.returncode == 0, res.stdout + res.stderr
    asked = (tmp_path / "calls.log").read_text(encoding="utf-8")
    assert all(line.startswith("buildx imagetools inspect ") for line in asked.splitlines())
    compose = yaml.safe_load((REPO / "infra" / "docker-compose.yml").read_text())
    for name in ("postgres", "minio"):
        assert compose["services"][name]["image"] in asked, name
    wf = _workflow()["jobs"]
    assert wf["python-test"]["services"]["postgres"]["image"] in asked
    assert wf["e2e-mock"]["container"]["image"] in asked
    assert "node:" in asked
    assert "python:" in asked
    assert "ghcr.io/astral-sh/uv:" in asked

    res = _check_images(tmp_path, missing="pgvector/pgvector")
    assert res.returncode == 1
    assert "MISSING  pgvector/pgvector" in res.stdout


def test_ci_sync_skips_only_the_cuda_wheels() -> None:
    """Phase 6: CI skips torch's CUDA closure (about 2.6 GB a job) but keeps torch for mypy."""
    out = subprocess.run(
        ["make", "-n", "ci-sync"],  # noqa: S607
        cwd=REPO,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    skipped = set(re.findall(r"--no-install-package (\S+)", out))
    assert "uv sync --frozen" in out
    assert {"nvidia-cublas", "nvidia-cudnn-cu13", "triton"} <= skipped
    assert all(re.fullmatch(r"nvidia-[a-z0-9-]+|cuda-[a-z0-9-]+|triton", p) for p in skipped)
    assert "torch" not in skipped
    wf = _workflow()
    assert wf["env"]["UV_NO_SYNC"] == "1"
    for name in ("python-lint", "python-typecheck", "eval-smoke", "e2e-stack"):
        assert "make ci-sync" in _run_lines(wf["jobs"][name]), name
    # python-test needs an importable torch (the embed-stage test), so it installs everything.
    assert "uv sync --frozen\n" in _run_lines(wf["jobs"]["python-test"]) + "\n"


# ------------------------------------------------------------- Phase 7: Vercel upload list


def test_vercelignore_uploads_only_the_web_build_inputs(tmp_path: pathlib.Path) -> None:
    """Review VER-P7-03: a CLI deploy from the repository root uploads the web app, the
    api-client package, the pnpm installer and the workspace manifests, never data/, .venv,
    infra/ or an .env file."""
    vf = _load("vercel_files")
    files = {rel for rel, _ in vf.uploaded_files(REPO)}
    for needed in (
        "apps/web/package.json",
        "apps/web/vercel.json",
        "apps/web/next.config.ts",
        "packages/api-client/src/index.ts",
        "scripts/ci/install-pnpm.sh",
        "package.json",
        "pnpm-lock.yaml",
        "pnpm-workspace.yaml",
    ):
        assert needed in files, needed
    assert vf.forbidden(sorted(files)) == []
    assert not any(f.startswith(("services/", "docs/", "packages/ml/")) for f in files)

    # A tree with the files a workstation really has after `make up-prod` and a web build.
    shutil.copy(REPO / ".vercelignore", tmp_path / ".vercelignore")
    for rel in (
        "apps/web/package.json",
        "apps/web/.env.local",
        "apps/web/.next/server/x.js",
        "apps/web/node_modules/a/index.js",
        "infra/.env.prod",
        "data/raw/big.tar",
        ".venv/bin/python",
        ".env",
        "packages/ml/x.py",
    ):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text("x", encoding="utf-8")
    assert [rel for rel, _ in vf.uploaded_files(tmp_path)] == ["apps/web/package.json"]
    assert vf.forbidden(["infra/.env.prod", "apps/web/.env.local", "a/node_modules/b"]) == [
        "infra/.env.prod",
        "apps/web/.env.local",
        "a/node_modules/b",
    ]
