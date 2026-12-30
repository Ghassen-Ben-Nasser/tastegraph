#!/usr/bin/env bash
# make seed: download ABO if needed, then run every pipeline stage (cached), write the eval
# bundle (data/derived/eval_bundle/<projection_version>/) and load the result into the compose
# Postgres (localhost:5432). Thumbnails go to data/media (served by the API at /media, the
# compose default) or, with TASTEGRAPH_MEDIA_BACKEND=s3, to the MinIO bucket.
#
# Environment (all optional):
#   TASTEGRAPH_ABO_DIR        ABO download dir (default: <repo>/data/raw/abo). Reuses an existing download.
#   SEED_LIMIT                category-balanced catalog size (default 0 = whole capped catalog;
#                             CI / quick runs use e.g. SEED_LIMIT=300)
#   SEED_ORIGINALS            unset (default) = auto: 512/1024 px variants are always built from
#                             ABO originals already on disk; missing originals are fetched only for
#                             the full catalog (SEED_LIMIT=0), when the ABO bucket answers a HEAD
#                             and >= 5 GiB stays free afterwards; a failed fetch falls back to what
#                             is on disk (ADR-0008 amendment, review UX2-06).
#                             1 = always fetch (errors fail the seed); 0 = 256 px variants only.
#   TASTEGRAPH_DATABASE_URL   target DB (default: compose Postgres on localhost:${POSTGRES_PORT:-5432})
#   TASTEGRAPH_MEDIA_BACKEND  local (default; must match the API's setting) | s3 (compose MinIO on :${MINIO_PORT:-9000})
#   TASTEGRAPH_S3_* / TASTEGRAPH_MEDIA_BASE_URL   see services/pipeline/README.md
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ABO_DIR="${TASTEGRAPH_ABO_DIR:-$ROOT/data/raw/abo}"
LIMIT="${SEED_LIMIT:-0}"
# Three-way: no flag = the pipeline's auto mode; --originals / --no-originals force it.
case "${SEED_ORIGINALS:-}" in
  "") ORIGINALS_FLAG="" ;;
  1) ORIGINALS_FLAG="--originals" ;;
  0) ORIGINALS_FLAG="--no-originals" ;;
  *) echo "seed: SEED_ORIGINALS must be unset, 0 or 1 (got '${SEED_ORIGINALS}')" >&2; exit 2 ;;
esac
BASE_URL="https://amazon-berkeley-objects.s3.amazonaws.com/archives"
LISTINGS_TAR_SIZE=87480320      # HEAD Content-Length, checked 2026-12-29
IMAGES_TAR_SIZE=3253381120      # HEAD Content-Length, checked 2026-12-29

# GNU first: on Linux, `stat -f` means "filesystem status", prints text and exits 0.
file_size() { stat -L -c %s "$1" 2>/dev/null || stat -L -f %z "$1"; }

# SHA-256 of the two archives, computed once (2026-12-29) with `shasum -a 256` over the
# size-verified downloads used for every Phase 1 measurement (review SEC-10). A fresh download
# must match before it is used.
LISTINGS_TAR_SHA256="b7f7ceacb328fa5ab6e143b88e1f948443a877cfc95b67ff09c8ebabd50644e3"
IMAGES_TAR_SHA256="b766c6585c0f882bc64b2315171a0f81c020fc2f46204b2781075198367a01a8"

sha256_of() {
  if command -v shasum >/dev/null 2>&1; then shasum -a 256 "$1"; else sha256sum "$1"; fi | cut -d' ' -f1
}

# Resumable download with retries; verifies size and SHA-256 before moving into place.
download() {
  local url="$1" dest="$2" expected="$3" expected_sha="$4" attempt
  mkdir -p "$(dirname "$dest")"
  for attempt in 1 2 3 4 5 6; do
    if curl -fL --retry 10 --retry-delay 5 --retry-all-errors --connect-timeout 30 \
         -C - -o "$dest.part" "$url"; then
      break
    fi
    echo "seed: download attempt $attempt failed for $url; resuming in 10 s" >&2
    sleep 10
  done
  local got
  got="$(file_size "$dest.part" 2>/dev/null || echo 0)"
  if [[ "$got" != "$expected" ]]; then
    echo "seed: $dest.part is $got bytes, expected $expected; re-run make seed to resume" >&2
    exit 1
  fi
  local sha
  sha="$(sha256_of "$dest.part")"
  if [[ "$sha" != "$expected_sha" ]]; then
    echo "seed: $dest.part has SHA-256 $sha, expected $expected_sha; deleting it" >&2
    rm -f "$dest.part"
    exit 1
  fi
  mv "$dest.part" "$dest"
}

if ! ls "$ABO_DIR"/listings/metadata/listings_*.json.gz >/dev/null 2>&1; then
  echo "seed: ABO listings not found under $ABO_DIR; downloading (~87 MB)"
  [[ -f "$ABO_DIR/abo-listings.tar" && "$(file_size "$ABO_DIR/abo-listings.tar")" == "$LISTINGS_TAR_SIZE" ]] \
    || download "$BASE_URL/abo-listings.tar" "$ABO_DIR/abo-listings.tar" "$LISTINGS_TAR_SIZE" "$LISTINGS_TAR_SHA256"
  # Extract only the expected members (untrusted archive: no absolute paths / traversal).
  tar -xf "$ABO_DIR/abo-listings.tar" -C "$ABO_DIR" LICENSE-CC-BY-4.0.txt listings
fi

if [[ ! -f "$ABO_DIR/abo-images-small.tar" || "$(file_size "$ABO_DIR/abo-images-small.tar")" != "$IMAGES_TAR_SIZE" ]]; then
  echo "seed: abo-images-small.tar missing or incomplete under $ABO_DIR; downloading (3.25 GB, resumable)"
  download "$BASE_URL/abo-images-small.tar" "$ABO_DIR/abo-images-small.tar" "$IMAGES_TAR_SIZE" "$IMAGES_TAR_SHA256"
fi

export TASTEGRAPH_ABO_DIR="$ABO_DIR"
export TASTEGRAPH_DATABASE_URL="${TASTEGRAPH_DATABASE_URL:-postgresql://${POSTGRES_USER:-tastegraph}:${POSTGRES_PASSWORD:-tastegraph}@localhost:${POSTGRES_PORT:-5432}/${POSTGRES_DB:-tastegraph}}"
export TASTEGRAPH_MEDIA_BACKEND="${TASTEGRAPH_MEDIA_BACKEND:-local}"
if [[ "$TASTEGRAPH_MEDIA_BACKEND" == "s3" ]]; then
  export TASTEGRAPH_S3_ENDPOINT_URL="${TASTEGRAPH_S3_ENDPOINT_URL:-http://localhost:${MINIO_PORT:-9000}}"
  export TASTEGRAPH_S3_BUCKET="${TASTEGRAPH_S3_BUCKET:-${S3_BUCKET:-tastegraph-images}}"
  export TASTEGRAPH_S3_ACCESS_KEY_ID="${TASTEGRAPH_S3_ACCESS_KEY_ID:-${MINIO_ROOT_USER:-tastegraph}}"
  export TASTEGRAPH_S3_SECRET_ACCESS_KEY="${TASTEGRAPH_S3_SECRET_ACCESS_KEY:-${MINIO_ROOT_PASSWORD:-tastegraph-dev-secret}}"
  export TASTEGRAPH_MEDIA_BASE_URL="${TASTEGRAPH_MEDIA_BASE_URL:-$TASTEGRAPH_S3_ENDPOINT_URL/$TASTEGRAPH_S3_BUCKET}"
fi

cd "$ROOT"
exec uv run tastegraph-pipeline seed --limit "$LIMIT" ${ORIGINALS_FLAG:+"$ORIGINALS_FLAG"}
