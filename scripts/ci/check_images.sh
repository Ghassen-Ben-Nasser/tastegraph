#!/usr/bin/env bash
# Fail when a pinned container image no longer resolves on its registry.
#
# `docker compose config` only checks syntax: a digest that was deleted upstream (or a whole
# repository that went away) passes it and then breaks `make up` on a fresh machine and the
# E2E job on a fresh runner. This collects every `name:tag@sha256:...` reference from the
# compose files, the Dockerfile `ARG *_IMAGE=` defaults, the CI workflow and the Makefile, and
# asks the registry for each manifest (anonymous, no pull, no disk use).
#
#   scripts/ci/check_images.sh            # all references
#   scripts/ci/check_images.sh IMAGE...   # only these
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

if [[ $# -gt 0 ]]; then
  images=("$@")
else
  images=()
  while IFS= read -r img; do images+=("$img"); done < <(
    grep -hoE '[a-z0-9./_-]+(:[A-Za-z0-9._-]+)?@sha256:[0-9a-f]{64}' \
      infra/docker-compose*.yml scripts/perf/docker-compose*.yml infra/docker/*/Dockerfile \
      .github/workflows/*.yml Makefile | sort -u
  )
fi

if [[ ${#images[@]} -eq 0 ]]; then
  echo "check_images: no pinned image references found" >&2
  exit 1
fi

failed=0
for img in "${images[@]}"; do
  if out="$(docker buildx imagetools inspect "$img" 2>&1)"; then
    echo "ok       $img"
  else
    echo "MISSING  $img"
    echo "         ${out//$'\n'/ }" | cut -c1-240
    failed=$((failed + 1))
  fi
done

if [[ $failed -gt 0 ]]; then
  echo "check_images: $failed of ${#images[@]} pinned image(s) do not resolve" >&2
  exit 1
fi
echo "check_images: all ${#images[@]} pinned images resolve"
