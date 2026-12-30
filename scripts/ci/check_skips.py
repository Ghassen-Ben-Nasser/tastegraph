"""Fail CI when integration tests silently skip (review COR-05).

Usage::

    uv run pytest --junitxml=pytest.xml ...
    python scripts/ci/check_skips.py pytest.xml [--allow 'TG_TEST_MODELS']

The pipeline DB tests skip with "set TG_TEST_DATABASE_URL" and the API DB tests skip with
"Docker is not available" when their database is missing. In CI both databases are provided,
so any such skip means the wiring broke and the job must fail instead of going green with the
integration tests unrun. Skips whose message matches an ``--allow`` substring (default: the
opt-in real-model tests, ``TG_TEST_MODELS``) are reported and accepted; any other skip fails.
"""

from __future__ import annotations

import argparse
import pathlib
import sys
import xml.etree.ElementTree as ET

DEFAULT_ALLOW = ("TG_TEST_MODELS",)


def skipped_tests(junit: pathlib.Path) -> list[tuple[str, str]]:
    """``(test id, skip message)`` for every skipped test case in a JUnit XML file."""
    root = ET.parse(junit).getroot()  # noqa: S314 - our own pytest output
    out: list[tuple[str, str]] = []
    for case in root.iter("testcase"):
        skip = case.find("skipped")
        if skip is None:
            continue
        name = f"{case.get('classname', '')}::{case.get('name', '')}"
        msg = " ".join(filter(None, (skip.get("message"), skip.text))).strip()
        out.append((name, msg))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("junit", type=pathlib.Path)
    ap.add_argument(
        "--allow",
        action="append",
        default=None,
        help="Accept skips whose message contains this substring (repeatable).",
    )
    args = ap.parse_args(argv)
    allow = tuple(args.allow) if args.allow else DEFAULT_ALLOW

    skips = skipped_tests(args.junit)
    bad = [(n, m) for n, m in skips if not any(a in m for a in allow)]
    for n, m in skips:
        tag = "UNEXPECTED" if (n, m) in bad else "allowed"
        print(f"skip [{tag}] {n}: {m[:160]}")
    if bad:
        print(
            f"check_skips: {len(bad)} unexpected skip(s); the integration services are not wired",
            file=sys.stderr,
        )
        return 1
    print(f"check_skips: {len(skips)} skip(s), all allowed ({', '.join(allow)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
