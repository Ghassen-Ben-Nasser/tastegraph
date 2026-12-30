"""`make seed` (infra/scripts/seed.sh) passes the right originals mode to the pipeline (UX2-06).

The script is run with a stub `uv` on PATH that records its arguments, and a fake ABO directory
whose archive has the expected size (a sparse file), so nothing is downloaded or extracted.
"""

from __future__ import annotations

import os
import pathlib
import subprocess

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[3]
SEED = ROOT / "infra" / "scripts" / "seed.sh"
IMAGES_TAR_SIZE = 3253381120


def _run(tmp_path: pathlib.Path, originals: str | None) -> subprocess.CompletedProcess[str]:
    abo = tmp_path / "abo"
    (abo / "listings" / "metadata").mkdir(parents=True)
    (abo / "listings" / "metadata" / "listings_0.json.gz").write_bytes(b"")
    with open(abo / "abo-images-small.tar", "wb") as f:
        f.truncate(IMAGES_TAR_SIZE)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    stub = bin_dir / "uv"
    stub.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$@" > "$UV_ARGS_OUT"\n')
    stub.chmod(0o755)
    env = {
        "PATH": f"{bin_dir}{os.pathsep}/usr/bin:/bin",
        "HOME": str(tmp_path),
        "TASTEGRAPH_ABO_DIR": str(abo),
        "UV_ARGS_OUT": str(tmp_path / "args.txt"),
    }
    if originals is not None:
        env["SEED_ORIGINALS"] = originals
    return subprocess.run(  # noqa: S603 - fixed script path, test-controlled env
        ["/bin/bash", str(SEED)], env=env, capture_output=True, text=True, check=False, timeout=60
    )


@pytest.mark.parametrize(
    ("originals", "expected"),
    [
        (None, ["run", "tastegraph-pipeline", "seed", "--limit", "0"]),
        ("", ["run", "tastegraph-pipeline", "seed", "--limit", "0"]),
        ("1", ["run", "tastegraph-pipeline", "seed", "--limit", "0", "--originals"]),
        ("0", ["run", "tastegraph-pipeline", "seed", "--limit", "0", "--no-originals"]),
    ],
)
def test_seed_originals_mode(
    tmp_path: pathlib.Path, originals: str | None, expected: list[str]
) -> None:
    proc = _run(tmp_path, originals)
    assert proc.returncode == 0, proc.stderr
    # Unset means auto: no flag at all (not an empty-string argument).
    assert (tmp_path / "args.txt").read_text().splitlines() == expected


def test_seed_rejects_unknown_originals_value(tmp_path: pathlib.Path) -> None:
    proc = _run(tmp_path, "yes")
    assert proc.returncode == 2
    assert "SEED_ORIGINALS" in proc.stderr
    assert not (tmp_path / "args.txt").exists()
