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

The two fresh runs come from the same machine, so they are compared at those 10 digits. The
committed report was generated on another machine (a developer's macOS / Accelerate BLAS, while
CI runs Linux / OpenBLAS), and the BLAS libraries round differently: on the Phase 6 check, 45 of
47,253 floats of the smoke report differed between macOS and Linux, by at most 2.6e-5 absolute.
Floats are therefore compared with the committed report under a tolerance
(``math.isclose(rel_tol=1e-3, abs_tol=1e-4)``, ``--committed-rel-tol`` / ``--committed-abs-tol``),
while the structure, every integer (counts, sizes) and every string must match exactly. A
code or config change that leaves every metric within that tolerance is not detected here.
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


def _close(x: Any, y: Any, rel_tol: float, abs_tol: float) -> bool:
    """Equal, or both floats within the tolerance (ints, bools and strings must be equal)."""
    if x == y:
        return True
    if isinstance(x, float) and isinstance(y, float) and (rel_tol > 0 or abs_tol > 0):
        return math.isclose(x, y, rel_tol=rel_tol, abs_tol=abs_tol)
    return False


def diff(
    a: Any,
    b: Any,
    path: str = "$",
    limit: int = 20,
    *,
    rel_tol: float = 0.0,
    abs_tol: float = 0.0,
) -> list[str]:
    """Paths where ``a`` and ``b`` differ (at most ``limit``); floats within the tolerance match."""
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
        elif not _close(x, y, rel_tol, abs_tol):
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
    ap.add_argument("--committed-rel-tol", type=float, default=1e-3)
    ap.add_argument("--committed-abs-tol", type=float, default=1e-4)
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
        dc = diff(
            normalize(c, args.digits),
            na,
            rel_tol=args.committed_rel_tol,
            abs_tol=args.committed_abs_tol,
        )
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
