"""Compare eval-smoke reports for CI (review COR-05 / P4-ML-08).

Usage::

    python scripts/ci/smoke_compare.py RUN_A RUN_B [--committed docs/eval/smoke]

Each argument is a ``tastegraph-eval run --out`` directory (or its ``report.json``). The
script fails (exit 1) when

- any report has ``n_errors > 0`` or a non-empty ``errors`` list;
- the two fresh runs differ in any result-bearing field (the harness is non-deterministic);
- ``--committed`` is given and the committed report differs from the fresh run (the committed
  smoke output is stale: regenerate it with ``make eval-smoke-docs``).

Volatile fields are stripped before comparing: wall-clock provenance (``generated_at``,
``command``, ``git_sha``, ``git_dirty``, ``code_hash*``, ``run_key``), ``timings`` and
``latency``, and every key that ends in ``_ms`` or ``_s``. Floats are compared after rounding
to ``--digits`` significant digits (default 10) so that summation order noise in the last ulp
does not count, while any real metric change does.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
from typing import Any

VOLATILE_KEYS = frozenset(
    {
        "generated_at",
        "command",
        "git_sha",
        "git_dirty",
        "code_hash",
        "code_hash_end",
        "run_key",
        "timings",
        "latency",
    }
)
VOLATILE_SUFFIXES = ("_ms", "_s")


def load_report(path: pathlib.Path) -> dict[str, Any]:
    p = path / "report.json" if path.is_dir() else path
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{p}: expected a JSON object")
    return data


def _round(x: float, digits: int) -> float:
    if x == 0 or not math.isfinite(x):
        return x
    return round(x, digits - 1 - math.floor(math.log10(abs(x))))


def normalize(obj: Any, digits: int = 10) -> Any:
    """Drop volatile keys (recursively) and round floats to ``digits`` significant digits."""
    if isinstance(obj, dict):
        return {
            k: normalize(v, digits)
            for k, v in obj.items()
            if k not in VOLATILE_KEYS and not k.endswith(VOLATILE_SUFFIXES)
        }
    if isinstance(obj, list):
        return [normalize(v, digits) for v in obj]
    if isinstance(obj, float):
        return _round(obj, digits)
    return obj


def diff(a: Any, b: Any, path: str = "$", limit: int = 20) -> list[str]:
    """Paths where ``a`` and ``b`` differ (at most ``limit``)."""
    out: list[str] = []

    def walk(x: Any, y: Any, p: str) -> None:
        if len(out) >= limit:
            return
        if isinstance(x, dict) and isinstance(y, dict):
            for k in sorted(set(x) | set(y)):
                if k not in x or k not in y:
                    out.append(f"{p}.{k}: only in {'b' if k not in x else 'a'}")
                else:
                    walk(x[k], y[k], f"{p}.{k}")
                if len(out) >= limit:
                    return
        elif isinstance(x, list) and isinstance(y, list):
            if len(x) != len(y):
                out.append(f"{p}: length {len(x)} != {len(y)}")
                return
            for i, (u, v) in enumerate(zip(x, y, strict=True)):
                walk(u, v, f"{p}[{i}]")
        elif x != y:
            out.append(f"{p}: {json.dumps(x)[:80]} != {json.dumps(y)[:80]}")

    walk(a, b, path)
    return out


def errors_of(report: dict[str, Any]) -> list[str]:
    n = int(report.get("n_errors") or 0)
    errs = report.get("errors") or []
    if n > 0 or errs:
        return [f"n_errors={n}", *(json.dumps(e)[:200] for e in errs[:5])]
    return []


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run_a", type=pathlib.Path)
    ap.add_argument("run_b", type=pathlib.Path)
    ap.add_argument("--committed", type=pathlib.Path, default=None)
    ap.add_argument("--digits", type=int, default=10)
    args = ap.parse_args(argv)

    a, b = load_report(args.run_a), load_report(args.run_b)
    failed = False
    for name, rep in (("run A", a), ("run B", b)):
        errs = errors_of(rep)
        if errs:
            failed = True
            print(f"smoke: {name} has errors: {'; '.join(errs)}", file=sys.stderr)

    na, nb = normalize(a, args.digits), normalize(b, args.digits)
    d = diff(na, nb)
    if d:
        failed = True
        print("smoke: the two runs differ (non-deterministic harness):", file=sys.stderr)
        for line in d:
            print(f"  {line}", file=sys.stderr)

    if args.committed is not None:
        c = load_report(args.committed)
        dc = diff(normalize(c, args.digits), na)
        if dc:
            failed = True
            print(
                f"smoke: {args.committed} is stale (a = committed, b = fresh); "
                "regenerate it with `make eval-smoke-docs`:",
                file=sys.stderr,
            )
            for line in dc:
                print(f"  {line}", file=sys.stderr)

    if not failed:
        fresh = "; committed report fresh" if args.committed else ""
        print(f"smoke: 0 errors; deterministic{fresh}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
