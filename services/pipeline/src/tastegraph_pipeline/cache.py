"""Content-addressed stage cache.

Every stage writes into ``<derived>/<stage>/<key>/`` where ``key`` is a SHA-256 over the stage
name, the stage's code version, its parameters and the keys of the upstream stages it read.
A stage directory is *complete* once ``manifest.json`` exists (written last, atomically), so an
interrupted run is simply recomputed. Re-running with the same inputs is a cache hit and does no
work; changing any parameter or upstream artifact yields a new key (old outputs are kept and can
be pruned by hand).
"""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import shutil
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from types import ModuleType
from typing import Any

MANIFEST = "manifest.json"


def stable_json(obj: Any) -> str:
    """Deterministic JSON (sorted keys, no whitespace) used for hashing."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def code_digest(*modules: ModuleType) -> str:
    """SHA-256 (12 hex) over the source of the modules that define a stage's behaviour, so
    editing a rule or threshold invalidates the cache without a manual version bump."""
    h = hashlib.sha256()
    for mod in modules:
        h.update(pathlib.Path(mod.__file__ or "").read_bytes())
    return h.hexdigest()[:12]


def stage_key(
    stage: str, code_version: str, params: Mapping[str, Any], inputs: Mapping[str, str]
) -> str:
    h = hashlib.sha256()
    h.update(
        stable_json(
            {"stage": stage, "code": code_version, "params": params, "inputs": inputs}
        ).encode()
    )
    return h.hexdigest()


def file_fingerprint(path: pathlib.Path, *, full: bool = True, chunk: int = 1 << 20) -> str:
    """SHA-256 of a file. With ``full=False`` only size + first/last MiB are hashed (for the
    3.25 GB image archive, which is append-free once complete)."""
    h = hashlib.sha256()
    size = path.stat().st_size
    h.update(str(size).encode())
    with path.open("rb") as fh:
        if full or size <= 2 * chunk:
            for block in iter(lambda: fh.read(chunk), b""):
                h.update(block)
        else:
            h.update(fh.read(chunk))
            fh.seek(size - chunk)
            h.update(fh.read(chunk))
    return h.hexdigest()


def write_json_atomic(path: pathlib.Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-", suffix=".json")
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=1, ensure_ascii=False, sort_keys=False, default=str)
        fh.write("\n")
    os.replace(tmp, path)


@dataclass(frozen=True)
class StageDir:
    stage: str
    key: str
    path: pathlib.Path

    @property
    def manifest_path(self) -> pathlib.Path:
        return self.path / MANIFEST

    @property
    def complete(self) -> bool:
        return self.manifest_path.is_file()

    def manifest(self) -> dict[str, Any]:
        data: dict[str, Any] = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        return data

    def prepare(self) -> None:
        """Start a fresh (re)computation: remove partial output and recreate the directory."""
        if self.path.exists():
            shutil.rmtree(self.path)
        self.path.mkdir(parents=True)

    def finish(self, manifest: dict[str, Any]) -> dict[str, Any]:
        manifest = {"stage": self.stage, "key": self.key, **manifest}
        write_json_atomic(self.manifest_path, manifest)
        write_json_atomic(self.path.parent / "latest.json", {"key": self.key})
        return manifest


def stage_dir(derived: pathlib.Path, stage: str, key: str) -> StageDir:
    return StageDir(stage=stage, key=key, path=derived / stage / key[:16])


def latest(derived: pathlib.Path, stage: str) -> StageDir | None:
    """The most recently *finished* directory of a stage, if any."""
    pointer = derived / stage / "latest.json"
    if not pointer.is_file():
        return None
    key = json.loads(pointer.read_text(encoding="utf-8"))["key"]
    sd = stage_dir(derived, stage, key)
    return sd if sd.complete else None
