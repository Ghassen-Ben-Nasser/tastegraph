# Phase 2 gate: integration and QA run (2026-12-29)

What was checked: the whole tree's tooling; every registered strategy driven through the real
API; a clean copy of the working tree brought up with compose, seeded with the full capped
catalog and driven by curl and Playwright; and `make eval-smoke` run in that copy. Every number
below comes from a command run in this session. The machine was shared with other work (load
average 3.9–26 at the time), so treat timings as indicative, not as benchmarks.

## 1. Tooling (repo root)

| Command | Outcome |
|---|---|
| `uv lock --check`, `uv sync` | lock up to date, 137 packages resolved |
| `make lint` (ruff, ruff format, eslint) | clean; 172 files formatted |
| `make typecheck` (mypy --strict ml/eval/api, mypy pipeline, tsc) | clean (60 + 20 source files) |
| `make test-py` with `TG_API_TEST_PG_NAME=tg-p2-int-apitest TG_API_TEST_PG_PORT=55543 TG_TEST_DATABASE_URL=…:55540` | 768 passed, 2 skipped (MinIO endpoint unset; the real-model test is opt-in), 87.3 s; coverage of tastegraph_ml + tastegraph_eval 98.21 % (gate 85 %) |
| `pnpm install --frozen-lockfile` | lockfile up to date |
| `pnpm -C packages/api-client generate` | `schema.d.ts` byte-identical to the committed file |
| `make test-web` (vitest) | 19 files, 139 tests passed |
| `pnpm -C apps/web build` | 13 static pages, every Phase 2 route built |
| `E2E_MOCK=1 pnpm exec playwright test` (after the fixes below) | 10 passed, 2 skipped |

After the integration fixes, `make lint` and `make typecheck` were run again, together with
`pytest packages/ml packages/eval` (529 passed, coverage 98.21 %) and vitest (139 passed). All
were clean.

### Every strategy through the API

A throwaway Postgres (`tg-p2-int-pg`, port 55540) was loaded from the cached pipeline stages
(`tastegraph-pipeline load --limit 0`: 4,872 items, 14,616 embeddings across 3 spaces, 9 projections,
43,848 projection points, 19.0 s). The API ran natively against it with
`TASTEGRAPH_DEFAULT_EMBEDDING=hybrid`. A scripted smoke then went through these steps for each of
the six registered strategies:

1. Create a session.
2. 10 swipes (like, dislike and skip).
3. 12 pairs (left, right, both and neither).
4. One 3×3 grid with two picks.
5. `recommendations?n=24`.
6. Three feed events (like, save, dislike).
7. The explanation.
8. `GET profile`, then a `PATCH` with exploration, boost, mute and remove-item, then an undo and an unmute.
9. `next?mode=feed`.
10. `GET lab` and `POST lab` (all six strategies).
11. `PUT strategy` to another strategy and back.
12. Resume.

Global checks covered health, ready, the catalog map with its 304, an item and its image, and
the eval report.

| strategy | recs (unique) | facets | feed items | POST lab columns | switch replayed rows | stage after grid |
|---|---|---|---|---|---|---|
| random | 24 (24) | 0 | 6 | 6 × 12 | 54 | 4 (all three stages done) |
| popularity | 24 (24) | 0 | 6 | 6 × 12 | 54 | 4 |
| rocchio_mmr | 24 (24) | 1 | 6 | 6 × 12 | 57 | 4 |
| bayes_bt | 24 (24) | 1 | 6 | 6 × 12 | 57 | 4 |
| multifacet | 24 (24) | 5 | 6 | 6 × 12 | 57 | 4 |
| hybrid | 24 (24) | 5 | 6 | 6 × 12 | 57 | 4 |

Catalog map: 4,872 points and 48 cluster summaries; the `If-None-Match` request returned 304.
The same script against the compose stack (section 2) gave the same table. There the eval
report returned 404 until a report path was set (see below).

## 2. Clean copy: `make up` + `make seed`

The working tree was copied with `git ls-files -co --exclude-standard | rsync --files-from`
(399 files, 20 MB, so no `data/`, `.venv` or `node_modules`). It ran on its own compose project and
ports:

```bash
export COMPOSE_PROJECT_NAME=tg-p2int POSTGRES_PORT=55541 MINIO_PORT=59541 MINIO_CONSOLE_PORT=59542 \
       API_PORT=58541 WEB_PORT=53541
make up
TASTEGRAPH_ABO_DIR=<existing ABO download> TASTEGRAPH_DERIVED_DIR=<main tree>/data/derived make seed
```

The pipeline reads `TASTEGRAPH_DERIVED_DIR`, so the content-hashed stage caches from the data
agent's full-catalog run were reused. Every stage up to the eval bundle was a cache hit, so this
measures the clean-copy load path, not a cold pipeline. The cold per-stage costs are in the
stage manifests (`docs/data/pipeline_report.md`).

| Step | Outcome |
|---|---|
| `time make up` | exit 0, 1 m 44.4 s wall (both images built in the copy; base layers cached). postgres, minio, api: `(healthy)`; web became healthy right after |
| `time make seed` (full catalog, 256 px images only) | exit 0, 39.6 s wall; `[seed] done in 35.5s`; 6,440 candidates in, 4,872 kept; eval bundle `pv2-a9aca7b182b7` (4,872 items, 40 personas) cached; load 22.1 s (migrate 4.36, media 1.73, db 15.93 s): 9,744 media objects, 4,872 items, 14,616 embeddings, 9 projections, 43,848 points, 0 hi-res variants |
| `/v1/ready` (no API restart) | `ready`: database ok, migrations ok, catalog ok |
| New session default | strategy `hybrid`, embedding `hybrid:siglip2+dinov2` (1,536-d) |
| Media | `img/<sha>/256.webp` 200 through the API's `/media` |
| API log after the final rebuild | 1,285 × 200 and 217 × 201, no 4xx/5xx, 0 `ERROR` lines (Playwright runs included) |

## 3. Playwright against the compose stack

```bash
cd apps/web && E2E_BASE_URL=http://localhost:53541 pnpm exec playwright test --repeat-each=2
```

Final run on the rebuilt stack: 20 passed, 4 skipped (each single-device flow runs on its own
project only), 32.4 s. That covers the full journey on desktop (keyboard) and mobile (touch).
The journey runs landing → 10 swipes → pairs (left, right, both, neither) → 3×3 grid →
recommendations with "why" → profile (mute a facet, then reload) → Lab strategy switch →
evaluation. axe runs on every page, plus reduced motion, resume after refresh, and undo.

Earlier runs in this session found the two failures fixed below. Before those fixes they gave
9 passed / 1 failed and 18 passed / 2 failed.

### Screenshots

These are viewport-only JPEGs (quality 78), 30–211 KB each, captured by the full-flow spec
when `E2E_SCREENSHOT_DIR` is set:

```bash
E2E_BASE_URL=http://localhost:53541 E2E_SCREENSHOT_DIR=../../docs/qa/phase2 \
  pnpm exec playwright test e2e/full-flow.spec.ts -g "full journey"
```

`{desktop,mobile}-1-landing`, `-2-swipe`, `-3-interstitial`, `-4-pair`, `-5-grid`,
`-6-recommendations-why`, `-7-profile`, `-8-lab`, `-9-evaluation` (18 files). For the evaluation
screenshots the API was started with
`TASTEGRAPH_EVAL_REPORT_PATH=/app/docs/eval/smoke/report.json`. The page therefore shows the
**synthetic smoke** report, under its "Preliminary report on a synthetic catalog" banner. It is
not a real-catalog result.

## 4. `make eval-smoke` in the clean copy

`time make eval-smoke`: exit 0, 22.2 s wall (`sessions=528 errors=0 total=7.4s`, 4 workers).
These are G2 NDCG@24 gates on the synthetic bundle:

| gate | result | observed difference [95 % CI] |
|---|---|---|
| rocchio_mmr beats random | pass | 0.170 [0.115, 0.221] |
| bayes_bt beats random | pass | 0.186 [0.136, 0.240] |
| bayes_bt beats popularity | fail | 0.035 [-0.049, 0.126] |
| multifacet beats random | pass | 0.107 [0.065, 0.152] |
| multifacet beats popularity | fail | -0.044 [-0.121, 0.039] |
| hybrid beats random | pass | 0.119 [0.078, 0.159] |
| hybrid beats popularity | fail | -0.032 [-0.113, 0.059] |

The metric tables in `RESULTS.md` match the committed `docs/eval/smoke/RESULTS.md`. The full
real-catalog `make eval` was **not** run in this step: real numbers are TBD (Phase 2, eval step).

## 5. Teardown

- `docker compose … down -v --rmi local` removed the `tg-p2int` containers, volumes, network and
  the `tg-p2int-api` / `tg-p2int-web` images.
- `tg-p2-int-pg` was stopped (it ran with `--rm`).
- The API test container `tg-p2-int-apitest` was removed by the test fixture.
- The clean copy and the scratch media directory were deleted.
- The natively run API was stopped by its PID.
- Free disk was 19 GiB before and 18 GiB after (`df -h /System/Volumes/Data`).

## Fixes made during integration

| Area | Change | Test |
|---|---|---|
| `infra/docker-compose.yml` | `TASTEGRAPH_DEFAULT_EMBEDDING` defaults to `hybrid`. ADR-0002 says Phase 2 serves the hybrid, but the API code default is `siglip2-base` | clean-copy session reports `hybrid:siglip2+dinov2` |
| `infra/docker-compose.yml` | `TASTEGRAPH_EVAL_REPORT_PATH` can be overridden (default unchanged) | evaluation screenshots |
| `services/api/README.md` | `DEFAULT_EMBEDDING` row notes the compose value | docs |
| `packages/ml` `facet_label` | Category and attribute slugs read as words: the map showed `media_console` | `test_facet_label_reads_slugs_as_words` |
| `apps/web` eval view and line chart | The wide metric and chart tables scroll inside a focusable, named region. axe `scrollable-region-focusable` (serious) failed on mobile with a real report; the mock report never triggered it | vitest assertion in `eval-view.test.tsx`; Playwright axe on `/evaluation` |
| `apps/web/e2e/full-flow.spec.ts` | Mobile taps tolerate the stage ending. The last answer's response can swap the deck for the interstitial after the next item rendered, and the test then waited 180 s for a button that was gone. The spec also gained opt-in screenshots | 4/4 full-journey runs green with `--repeat-each=2` |

## Observations for Phase 3 (not fixed here)

- **Profile map:** facet regions on the real catalog can be very large: one circle covered most
  of the map. Labels in dense regions overlap ("light fixture · media console", "cabinet").
- **Mobile profile:** each liked thumbnail on a facet card carries a large remove (×) button
  that covers about half the image.
- **Recommendation cards (desktop):** the "Not for me" button label is truncated to "Not for …".
- **Grid on desktop (720 px tall):** the third row and Continue sit below the fold. The
  frontend agent noted this already.
- **`apps/web/AGENTS.md`:** `next dev` writes this file. It is untracked and not ignored, so
  `git ls-files -co --exclude-standard` copies it. Decide whether to commit it or add it to
  `.gitignore`.
