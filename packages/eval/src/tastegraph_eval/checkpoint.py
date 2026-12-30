"""Resumable evaluation runs: an append-only JSONL checkpoint of finished tasks.

A full evaluation is thousands of independent tasks. If the process (or the machine) dies, the
work already done must not be lost. Each finished task is appended as one JSON line,

    {"run_key": ..., "task_id": "main|g2_heldout|unimodal|3|1", "rows": [...]}

to ``<root>/<run_id>/tasks.jsonl`` and flushed + fsynced. A restart with the same inputs finds
the same ``run_id``, skips the tasks already in the file and appends the rest. Aggregation always
reads rows back from the file, so a resumed run and an uninterrupted run produce the same report.

``run_key`` hashes everything that can change a session row: the simulation-relevant part of
the config (not workers, load cap, bootstrap or gate settings), the bundle identity, and the
source of the simulation code (``tastegraph_ml`` and the eval modules on the session path). Any
change there gives a new ``run_id`` and therefore a fresh run, never a mix of old and new rows.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any

__all__ = [
    "SIM_CONFIG_KEYS",
    "Checkpoint",
    "code_hash",
    "run_key",
    "task_id",
]

# Config keys that change what a session produces. Everything else (workers, max_load,
# bootstrap_*, compare_against, gates, charts, cka_sample, calibration_bins, thresholds, label)
# only changes aggregation or execution and may differ between a run and its resume.
SIM_CONFIG_KEYS: tuple[str, ...] = (
    "schedule",
    "responses",
    "users",
    "runs",
    "rec_k",
    "facet_n",
    "facet_theta",
    "facet_pool",
    "heldout_pairs",
)
# Eval modules on the simulation path (rows depend on them); report/stats/CLI are excluded.
_EVAL_SIM_MODULES: tuple[str, ...] = (
    "bundle.py",
    "config.py",
    "metrics.py",
    "personas.py",
    "responses.py",
    "session.py",
    "users.py",
)


def _hash_tree(h: Any, package: str, only: Iterable[str] | None = None) -> None:
    root = resources.files(package)
    names = set(only) if only is not None else None
    paths = sorted(
        (p for p in Path(str(root)).rglob("*.py") if names is None or p.name in names),
        key=lambda p: p.relative_to(Path(str(root))).as_posix(),
    )
    for p in paths:
        h.update(f"{package}/{p.relative_to(Path(str(root))).as_posix()}\0".encode())
        h.update(p.read_bytes())
        h.update(b"\0")


def code_hash() -> str:
    """SHA-256 over the source of ``tastegraph_ml`` and the eval simulation modules."""
    h = hashlib.sha256()
    _hash_tree(h, "tastegraph_ml")
    _hash_tree(h, "tastegraph_eval", _EVAL_SIM_MODULES)
    return h.hexdigest()


def run_key(config: Mapping[str, Any], bundle_manifest: Mapping[str, Any], code: str) -> str:
    """Stable hash of the inputs that determine every session row."""
    sim = {k: config.get(k) for k in SIM_CONFIG_KEYS}
    ident = {
        "bundle_key": bundle_manifest.get("bundle_key"),
        "projection_version": bundle_manifest.get("projection_version"),
        "synthetic": bundle_manifest.get("synthetic", False),
        "seed": bundle_manifest.get("seed"),
        "n_items": (bundle_manifest.get("counts") or {}).get("items"),
    }
    blob = json.dumps(
        {"sim": sim, "bundle": ident, "code": code}, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(blob.encode()).hexdigest()


def task_id(run: str, family: str, user_type: str, index: int, replicate: int) -> str:
    """Stable id of one task inside a run (the run key makes it globally unique)."""
    return f"{run}|{family}|{user_type}|{index}|{replicate}"


@dataclass
class Checkpoint:
    """Append-only JSONL store of finished tasks for one ``run_key``."""

    directory: Path
    key: str

    @classmethod
    def open(cls, root: Path | str, name: str, key: str, meta: Mapping[str, Any]) -> Checkpoint:
        """Create (or reopen) ``<root>/<name>-<key[:12]>/`` and write ``meta.json`` once."""
        directory = Path(root) / f"{name}-{key[:12]}"
        directory.mkdir(parents=True, exist_ok=True)
        meta_path = directory / "meta.json"
        if not meta_path.exists():
            tmp = meta_path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps({"run_key": key, **meta}, indent=2, sort_keys=True))
            tmp.replace(meta_path)
        return cls(directory, key)

    @property
    def path(self) -> Path:
        """The JSONL file."""
        return self.directory / "tasks.jsonl"

    def load(self) -> dict[str, list[dict[str, Any]]]:
        """Finished tasks: ``task_id -> rows``. A torn last line (crash mid-write) and lines of
        another run key are ignored; a later line for the same task wins."""
        done: dict[str, list[dict[str, Any]]] = {}
        if not self.path.exists():
            return done
        with self.path.open("r", encoding="utf-8") as fh:
            for line in fh:
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(rec, dict) or rec.get("run_key") != self.key:
                    continue
                done[str(rec["task_id"])] = list(rec["rows"])
        return done

    def repair(self) -> None:
        """Drop a torn trailing line so the next append starts on a fresh line."""
        if not self.path.exists():
            return
        data = self.path.read_bytes()
        if data and not data.endswith(b"\n"):
            cut = data.rfind(b"\n") + 1
            with self.path.open("r+b") as fh:
                fh.truncate(cut)

    def append(self, tid: str, rows: list[dict[str, Any]]) -> None:
        """Append one finished task durably (flush + fsync)."""
        line = json.dumps({"run_key": self.key, "task_id": tid, "rows": rows}, allow_nan=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
            fh.flush()
            os.fsync(fh.fileno())
