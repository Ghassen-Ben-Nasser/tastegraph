# Phase 1 gate: QA run (2026-12-29)

A clean copy of the working tree (`git ls-files -co --exclude-standard`, so no `data/`, no
`.venv`, no `node_modules`) was brought up with the compose stack, seeded, and driven with curl
and Playwright. Every number below is from that run.

Ports 5432, 9000/9001 and 8000 were held by other projects on the QA machine, so the stack ran on
overridden host ports. The compose file now derives the API's CORS origins and media base URL and the
web's `NEXT_PUBLIC_API_URL` from `API_PORT` / `WEB_PORT`, so overriding ports takes no other change:

```bash
export POSTGRES_PORT=55460 MINIO_PORT=59460 MINIO_CONSOLE_PORT=59461 API_PORT=58460 WEB_PORT=53460
make up                                   # postgres, minio, api, web: all (healthy)
TASTEGRAPH_ABO_DIR=<existing ABO download> make seed
```

## Results

| Step | Outcome |
|---|---|
| `make up` | exit 0 in 29.6 s (Docker layer cache warm from earlier builds); 4/4 services `(healthy)` |
| `make seed` (fresh `data/derived`) | Re-recorded from the clean-clone4 gate run (2026-12-29, after the review fixes, ports 55470/59470/58470/53470): exit 0; `time make seed` 2m33.6s wall, `[seed] done in 147.9s` in the log; 1,000 ingested, 6 non-product + 18 near-duplicates removed, 976 loaded; 1,952 media objects; 3 projections / 2,928 points. This QA run, before the review fixes, recorded 134.1 s and 11 + 24 removed, 965 loaded, 1,930 media objects, 2,895 points; those figures are superseded |
| `/v1/ready` after seed (no API restart) | `ready`: database ok, migrations ok, catalog ok |
| API smoke (`POST /sessions`, resume, 10 x `next` + `events`, `recommendations?n=24`, `profile`) | all 2xx; idempotent replay 200 + `Idempotency-Replayed: true`; no token is 401; swipe stage reached 10/10; 24 recommendations with absolute image URLs |
| Media | `256.avif` 200 `image/avif`; `256.webp` 200 `image/webp` (after the MIME fix below) |
| Playwright (`E2E_BASE_URL=http://localhost:53460`) | 4 passed, 2 skipped (each flow runs on one project only); `--repeat-each=3`: 12 passed |

Client-side timings seen in the curl smoke (one session, sequential, not a benchmark): `next`
4.0-15.7 ms, `events` 4.0-8.4 ms, `recommendations` 7.5 ms.

## Screenshots

Captured by the happy-path spec when `E2E_SCREENSHOT_DIR` is set:

```bash
cd apps/web && E2E_BASE_URL=http://localhost:53460 E2E_SCREENSHOT_DIR=../../docs/qa/phase1 pnpm exec playwright test
```

- `desktop-1-landing.png`, `mobile-1-landing.png`: the salon hang shows empty plinths because
  `GET /v1/catalog/map` is not implemented yet (404; Phase 2).
- `desktop-2-swipe-deck.png`, `mobile-2-swipe-deck.png`
- `desktop-3-recommendations.png`, `mobile-3-recommendations.png`

## Fixes made during integration

- Root `pyproject.toml`: declared the `integration` and `model` pytest markers. The root run reads only
  this file, and `--strict-markers` failed collection of three pipeline test modules.
- `services/api` `main.py`: registers `image/webp` and `image/avif`. The slim API image's MIME table
  lacks `.webp`, so `/media` served thumbnails as `application/octet-stream`. The test now asserts both types.
- `infra/docker-compose.yml`: CORS / media / web API URL defaults follow `API_PORT` / `WEB_PORT`.
- `.gitignore`: added `data/media/` (1,930 generated thumbnails would otherwise be untracked files).
- `apps/web/e2e/happy-path.spec.ts`: opt-in screenshots (`E2E_SCREENSHOT_DIR`).
