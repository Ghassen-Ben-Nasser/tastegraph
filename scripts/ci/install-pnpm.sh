#!/usr/bin/env bash
# Install pnpm from the npm registry tarball after verifying its SHA-512 (review SEC-P4-05).
#
# `npm install -g pnpm@X` does not verify a global install against a pinned digest, and
# corepack in Node 22.20 cannot run pnpm 12, so this downloads the tarball, checks it against
# the integrity value pinned below (from `npm view pnpm@<version> dist.integrity`), and only then
# installs the verified local file. Used by the web Dockerfile and the Playwright container job.
#
#   scripts/ci/install-pnpm.sh                      # download, verify, npm install -g
#   scripts/ci/install-pnpm.sh --verify-only FILE   # verify FILE only (tests)
#
# Bumping pnpm: change package.json "packageManager", then PNPM_VERSION and PNPM_SHA512 here
# (scripts/ci/tests/test_ci_scripts.py checks that they agree).
set -euo pipefail

PNPM_VERSION="${PNPM_VERSION:-12.18.0}"
PNPM_SHA512="${PNPM_SHA512:-nXiC1dyCFH7PxOBiqjSDTgrQKWcQoYN6ERWuASEn02txCeMhrBWYod0KZVl2gbHpmRfhLtDXSerpEYeUM2O+sw==}"

sha512_b64() {
  if command -v openssl >/dev/null 2>&1; then
    openssl dgst -sha512 -binary "$1" | base64 | tr -d '\n'
  elif command -v node >/dev/null 2>&1; then
    node -e 'const c=require("crypto"),f=require("fs");process.stdout.write(c.createHash("sha512").update(f.readFileSync(process.argv[1])).digest("base64"))' "$1"
  else
    echo "install-pnpm: need openssl or node to hash the tarball" >&2
    return 1
  fi
}

verify() {
  local got
  got="$(sha512_b64 "$1")"
  if [[ "$got" != "$PNPM_SHA512" ]]; then
    echo "install-pnpm: integrity mismatch for $1 (got sha512-$got, expected sha512-$PNPM_SHA512)" >&2
    return 1
  fi
}

if [[ "${1:-}" == "--verify-only" ]]; then
  verify "${2:?usage: install-pnpm.sh --verify-only FILE}"
  echo "install-pnpm: $2 verified"
  exit 0
fi

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
url="https://registry.npmjs.org/pnpm/-/pnpm-${PNPM_VERSION}.tgz"
if command -v curl >/dev/null 2>&1; then
  curl -fsSL --retry 5 --retry-delay 3 -o "$tmp/pnpm.tgz" "$url"
else  # node:*-slim images ship without curl; Node 22 has fetch
  node -e 'fetch(process.argv[1]).then(async r=>{if(!r.ok)throw new Error(r.status);require("fs").writeFileSync(process.argv[2],Buffer.from(await r.arrayBuffer()))}).catch(e=>{console.error(e);process.exit(1)})' "$url" "$tmp/pnpm.tgz"
fi
verify "$tmp/pnpm.tgz"
npm install -g --no-audit --no-fund "$tmp/pnpm.tgz"
echo "install-pnpm: pnpm $(pnpm --version) installed (sha512 verified)"
