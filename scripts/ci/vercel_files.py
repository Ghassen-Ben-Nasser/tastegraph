"""List what a CLI `vercel deploy` from the repository root would upload (review VER-P7-03).

A local dry run of the repository-root ``.vercelignore`` (gitignore syntax, as the Vercel CLI
reads it), so the upload list can be checked without the CLI or an account:

    uv run python scripts/ci/vercel_files.py            # summary per top-level entry
    uv run python scripts/ci/vercel_files.py --list     # every file

It applies only ``.vercelignore``, not the CLI's own built-in ignores (``.git``,
``node_modules`` and others), so the real upload can only be smaller. Exits 1 when a forbidden
path would be uploaded: an ``.env`` file, or anything under ``data/``, ``.venv``,
``node_modules``, ``infra/`` or ``.git``.
"""

from __future__ import annotations

import argparse
import os
import pathlib
import sys
from collections import Counter

import pathspec

REPO = pathlib.Path(__file__).resolve().parents[2]
FORBIDDEN_PREFIXES = ("data/", ".venv/", "infra/", ".git/")


def load_spec(root: pathlib.Path) -> pathspec.GitIgnoreSpec:
    lines = (root / ".vercelignore").read_text(encoding="utf-8").splitlines()
    return pathspec.GitIgnoreSpec.from_lines(lines)


def uploaded_files(root: pathlib.Path) -> list[tuple[str, int]]:
    """``(relative posix path, size)`` of every file the ignore file lets through."""
    spec = load_spec(root)
    out: list[tuple[str, int]] = []
    for dirpath, dirnames, filenames in os.walk(root):
        rel_dir = pathlib.Path(dirpath).relative_to(root).as_posix()
        prefix = "" if rel_dir == "." else f"{rel_dir}/"
        # gitignore: a file inside an excluded directory cannot be re-included, so prune.
        dirnames[:] = sorted(d for d in dirnames if not spec.match_file(f"{prefix}{d}/"))
        for name in sorted(filenames):
            rel = f"{prefix}{name}"
            if not spec.match_file(rel):
                out.append((rel, (pathlib.Path(dirpath) / name).lstat().st_size))
    return out


def forbidden(paths: list[str]) -> list[str]:
    bad = []
    for p in paths:
        parts = p.split("/")
        if (
            p.startswith(FORBIDDEN_PREFIXES)
            or "node_modules" in parts
            or any(part == ".env" or part.startswith(".env.") for part in parts)
        ):
            bad.append(p)
    return bad


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=pathlib.Path, default=REPO)
    ap.add_argument("--list", action="store_true", help="print every file")
    args = ap.parse_args(argv)
    files = uploaded_files(args.root)
    if args.list:
        for rel, size in files:
            print(f"{size:>10}  {rel}")
    by_top: Counter[str] = Counter()
    bytes_top: Counter[str] = Counter()
    for rel, size in files:
        top = rel.split("/", 1)[0]
        by_top[top] += 1
        bytes_top[top] += size
    for top in sorted(by_top):
        print(f"{top:<24} {by_top[top]:>6} files {bytes_top[top] / 1e6:>9.2f} MB")
    total = sum(size for _, size in files)
    print(f"{'total':<24} {len(files):>6} files {total / 1e6:>9.2f} MB")
    bad = forbidden([rel for rel, _ in files])
    for p in bad:
        print(f"FORBIDDEN  {p}", file=sys.stderr)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
