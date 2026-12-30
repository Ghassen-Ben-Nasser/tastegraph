"""Wait until the API's readiness probe answers 200 (the catalog is loaded).

Usage: ``python scripts/ci/wait_ready.py http://localhost:8000/v1/ready [--timeout 120]``.
The API starts before the seed and picks the catalog up without a restart (``catalog_retry_s``),
so the E2E job polls ``/v1/ready`` instead of sleeping. Exit 1 with the last body on timeout.
"""

from __future__ import annotations

import argparse
import sys
import time
import urllib.error
import urllib.request


def probe(url: str) -> tuple[int, str]:
    try:
        with urllib.request.urlopen(url, timeout=5) as resp:  # noqa: S310 - CI-provided URL
            return resp.status, resp.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8", "replace")
    except (urllib.error.URLError, OSError) as exc:
        return 0, str(exc)


def wait(url: str, timeout: float, interval: float = 1.0) -> tuple[bool, str]:
    deadline = time.monotonic() + timeout
    body = ""
    while True:
        status, body = probe(url)
        if status == 200:
            return True, body
        if time.monotonic() >= deadline:
            return False, f"HTTP {status}: {body[:500]}"
        time.sleep(interval)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("url")
    ap.add_argument("--timeout", type=float, default=120.0)
    args = ap.parse_args(argv)
    ok, body = wait(args.url, args.timeout)
    print(f"wait_ready: {'ready' if ok else 'NOT ready'}: {body[:300]}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
