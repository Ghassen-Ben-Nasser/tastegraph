"""Compare two evaluation runs for determinism (EVALUATION.md section 2, review DC-8).

    uv run python scripts/eval/compare_runs.py docs/eval <rerun>/docs/eval \
        [--checkpoints data/derived/eval_runs/full-<key> <rerun>/data/derived/eval_runs/full-<key>]

Prints one line per check and ends with ``RESULT: MATCH`` (exit 0) or
``RESULT: DIFFERENCE`` (exit 1). Only machine-dependent or provenance values are masked:

* ``report.json``: ``command``, ``generated_at``, ``git_sha``, ``git_dirty``, ``timings`` and the
  milliseconds of ``latency`` (its call counts ``n`` must still be equal, as must the task,
  session and worker counts in ``timings``);
* ``RESULTS.md``: the ``- Command:``, ``- Git:`` and ``- Sessions:`` provenance lines and the
  "Latency per call" section;
* charts: ``latency.svg`` (it plots the latency); every other ``*.svg`` must be byte-identical;
* checkpoint ``tasks.jsonl`` (optional): rows keyed by ``task_id``, every ``latency_ms`` dropped.

The scratch script used for the Phase 7 clean-commit re-run did not mask the Sessions line and
counted ``latency.svg`` as a difference, so it printed DIFFERENCE although no result differed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

VOLATILE_REPORT_KEYS = ("command", "generated_at", "git_sha", "git_dirty", "timings", "latency")
TIMING_COUNTS = ("tasks", "planned_tasks", "sessions", "workers")
VOLATILE_SVGS = frozenset({"latency.svg"})
PROVENANCE_PREFIXES = ("- Command:", "- Git:", "- Sessions:")
LATENCY_HEADING = "## Latency per call"


def _strip_ms(value: Any) -> Any:
    """``latency`` with every millisecond value removed (counts kept)."""
    if isinstance(value, dict):
        return {k: _strip_ms(v) for k, v in value.items() if not k.endswith("_ms")}
    if isinstance(value, list):
        return [_strip_ms(v) for v in value]
    return value


def _drop_key(value: Any, key: str) -> Any:
    if isinstance(value, dict):
        return {k: _drop_key(v, key) for k, v in value.items() if k != key}
    if isinstance(value, list):
        return [_drop_key(v, key) for v in value]
    return value


def compare_reports(a: dict[str, Any], b: dict[str, Any]) -> list[str]:
    problems: list[str] = []
    keys = (set(a) | set(b)) - set(VOLATILE_REPORT_KEYS)
    problems += [f"report.json: key {k!r} differs" for k in sorted(keys) if a.get(k) != b.get(k)]
    if _strip_ms(a.get("latency")) != _strip_ms(b.get("latency")):
        problems.append("report.json: latency call counts differ")
    ta, tb = a.get("timings") or {}, b.get("timings") or {}
    problems += [
        f"report.json: timings.{k} differs" for k in TIMING_COUNTS if ta.get(k) != tb.get(k)
    ]
    return problems


def _stable_results_lines(text: str) -> list[str]:
    out: list[str] = []
    in_latency = False
    for line in text.splitlines():
        if line.startswith("## "):
            in_latency = line.startswith(LATENCY_HEADING)
        if in_latency or line.startswith(PROVENANCE_PREFIXES):
            continue
        out.append(line)
    return out


def compare_results_md(a: str, b: str) -> list[str]:
    la, lb = _stable_results_lines(a), _stable_results_lines(b)
    if la == lb:
        return []
    differing = sum(1 for x, y in zip(la, lb, strict=False) if x != y) + abs(len(la) - len(lb))
    return [f"RESULTS.md: {differing} non-provenance line(s) differ"]


def compare_charts(dir_a: Path, dir_b: Path) -> tuple[list[str], list[str]]:
    problems: list[str] = []
    volatile: list[str] = []
    names = sorted({p.name for p in dir_a.glob("*.svg")} | {p.name for p in dir_b.glob("*.svg")})
    for name in names:
        fa, fb = dir_a / name, dir_b / name
        if not (fa.exists() and fb.exists()):
            problems.append(f"{name}: missing on one side")
        elif fa.read_bytes() != fb.read_bytes():
            (volatile if name in VOLATILE_SVGS else problems).append(f"{name}: bytes differ")
    return problems, volatile


def _tasks(path: Path) -> dict[str, Any]:
    rows: dict[str, Any] = {}
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                row = json.loads(line)
                rows[row["task_id"]] = _drop_key(row, "latency_ms")
    return rows


def compare_checkpoints(ck_a: Path, ck_b: Path) -> tuple[list[str], int]:
    a, b = _tasks(ck_a / "tasks.jsonl"), _tasks(ck_b / "tasks.jsonl")
    problems: list[str] = []
    if set(a) != set(b):
        problems.append(f"tasks.jsonl: task ids differ ({len(set(a) ^ set(b))} not in both)")
    differing = [t for t in sorted(set(a) & set(b)) if a[t] != b[t]]
    if differing:
        problems.append(f"tasks.jsonl: {len(differing)} task row(s) differ, e.g. {differing[0]}")
    return problems, len(a)


def run(dir_a: Path, dir_b: Path, checkpoints: tuple[Path, Path] | None = None) -> int:
    problems: list[str] = []

    def load(d: Path) -> dict[str, Any]:
        data: dict[str, Any] = json.loads((d / "report.json").read_text(encoding="utf-8"))
        return data

    report = compare_reports(load(dir_a), load(dir_b))
    print(f"report.json (volatile keys masked): {'equal' if not report else 'DIFFERENT'}")
    problems += report
    results = compare_results_md(
        (dir_a / "RESULTS.md").read_text(encoding="utf-8"),
        (dir_b / "RESULTS.md").read_text(encoding="utf-8"),
    )
    print(f"RESULTS.md (provenance and latency masked): {'equal' if not results else 'DIFFERENT'}")
    problems += results
    charts, volatile = compare_charts(dir_a, dir_b)
    print(
        f"charts: {'equal' if not charts else 'DIFFERENT'}"
        + (f" (volatile, ignored: {', '.join(volatile)})" if volatile else "")
    )
    problems += charts
    if checkpoints is not None:
        tasks, n = compare_checkpoints(*checkpoints)
        print(
            f"tasks.jsonl ({n} tasks, latency_ms dropped): {'equal' if not tasks else 'DIFFERENT'}"
        )
        problems += tasks
    for problem in problems:
        print(f"  - {problem}")
    print(f"RESULT: {'MATCH' if not problems else 'DIFFERENCE'}")
    return 0 if not problems else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("a", type=Path, help="eval output directory (e.g. docs/eval)")
    parser.add_argument("b", type=Path, help="the re-run's output directory")
    parser.add_argument("--checkpoints", nargs=2, type=Path, metavar=("A", "B"))
    args = parser.parse_args(argv)
    ck = (args.checkpoints[0], args.checkpoints[1]) if args.checkpoints else None
    return run(args.a, args.b, ck)


if __name__ == "__main__":
    sys.exit(main())
