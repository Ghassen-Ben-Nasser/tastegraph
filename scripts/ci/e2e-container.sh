#!/usr/bin/env bash
# Playwright suite against the mock API, inside the pinned Playwright image (review COR-05).
#
# The CI job `e2e-mock` runs this script in mcr.microsoft.com/playwright:v<version>-noble, and
# `make e2e-linux` / `make e2e-baselines-linux` run the same script in the same image locally,
# so the Linux visual baselines (apps/web/e2e/__screenshots__/linux/) are rendered by the same
# Chromium, fonts and libraries that CI compares them with. Extra arguments go to
# `playwright test` (e.g. `visual.spec.ts --update-snapshots`).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

if ! command -v pnpm >/dev/null 2>&1; then
  bash scripts/ci/install-pnpm.sh
fi
export CI="${CI:-true}" E2E_MOCK=1 NEXT_TELEMETRY_DISABLED=1
pnpm install --frozen-lockfile
exec pnpm -C apps/web exec playwright test "$@"
