# Performance (Phase 3)

**Date:** 2026-12-30 · **Owner:** perf agent · Every number below comes from a command in this
file, run on the machine described next. Raw outputs are in [`scripts/perf/results/`](../scripts/perf/results/).

## Summary

| Check | Target | Result |
|---|---|---|
| Lighthouse desktop, 6 pages (cold cache, median of 3) | ≥ 90 performance / accessibility / best practices | **97–99 / 100 / 100** on every page (after the fixes below; before them, `/evaluation` scored 83 and Lab 94, in a warm-cache single run that is not directly comparable) |
| Lighthouse re-check after Phase 5 (synthetic catalog, [details](#phase-6-re-check-after-the-phase-5-changes)) | same | 98 / 100 / 100 on five pages. `/evaluation` dropped to 90 (runs 89/90/90) because the Phase 5 report is 3.7× larger |
| Lighthouse after the report fix (synthetic catalog, [details](#phase-6-fix-the-evaluation-page-loads-a-summary-view)) | same | **97–99 / 100 / 100** on every page; **`/evaluation` 96** (runs 95/96/96) |
| Next-item selection p95, 50 concurrent sessions, 5 min steady (ADR-0006) | < 120 ms | **11.0–17.5 ms** (`GET …/next`), **14.2–23.4 ms** (event + next selection in one round trip) |
| Recommendations p95, same load | < 300 ms | **18.1 ms** (`bayes_bt`) · **34.4 ms** (`hybrid`) |
| Error rate, same load | — | **0** of 14,783 and 14,778 requests; 0 × 429 |
| Saturation (50 sessions, almost no think time) | — | one uvicorn worker tops out at ~197 req/s (95 % of one core); the pair-event p95 then reaches 121.3 ms. 4 workers: 224 req/s with p95 ≤ 41.5 ms on every endpoint |

Fixes made in this pass, each with a test:

1. **API: gzip.** The 2.2 MB evaluation report was sent uncompressed (Lighthouse "enable text compression", `/evaluation` LCP 2.2 s). It is now gzipped once per file version (343,512 bytes on the wire, `curl -H 'Accept-Encoding: gzip'`), and every other JSON body ≥ 1 KB goes through Starlette's `GZipMiddleware` at level 5. Images and bodies that set their own `Content-Encoding` (the pre-compressed catalog map) are skipped. Files: `services/api/src/tastegraph_api/{main,routes}.py`. Test: `services/api/tests/test_perf.py` (4 tests, each mutation-checked: removing the middleware fails 2, removing the pre-compressed report fails 1).
2. **Web: layout shift on `/evaluation` and Lab.** Both pages fetch their data on the client and grow to several screens, so the site footer jumped from the bottom of the first viewport (CLS 0.145 on both). Their `<main>` now reserves one viewport (`min-h-dvh`) from the first render. Files: `apps/web/src/components/eval/eval-view.tsx`, `apps/web/src/components/lab/lab-view.tsx`. Test: `apps/web/src/components/__tests__/perf-layout-shift.test.tsx` (mutation-checked: removing either class fails its test).
3. **API: immutable caching for `/media`.** ADR-0008 says media objects are content-addressed and get `Cache-Control: public, max-age=31536000, immutable`; the S3 backend sets it at upload, but the local `/media` mount sent no `Cache-Control`, and Lighthouse flagged 3–33 product images per page (0 on `/evaluation`, which shows none) for a short cache lifetime. The mount now sends the ADR-0008 header (`ImmutableStaticFiles` in `main.py`); after the fix the audit finds 0 such resources on every page. Test: `test_media_is_served_immutable` in `services/api/tests/test_perf.py` (mutation-checked).

No ADR-0006 budget was missed at the specified load, so no further server change was needed. The capacity limit found by the saturation run is the single API process's CPU, which is a deployment setting (`TASTEGRAPH_WORKERS`), not a code bottleneck (see [Load test](#2-load-test-k6)).

## Machine and stack

- Apple M3 Pro, 12 cores, 36 GiB (`sysctl -n machdep.cpu.brand_string hw.ncpu hw.memsize`), macOS 26.0.1. The machine is shared with other projects; their containers kept running throughout.
- Docker 29.2.1, VM with 12 CPUs and 7.65 GiB (`docker info`).
- Stack: a clean copy of the working tree (`git ls-files -co --exclude-standard | rsync --files-from`), compose project `tg-p3perf`, production builds (`next build` standalone server, API image with 1 uvicorn worker, BLAS pinned to 1 thread). Ports: Postgres 55620, MinIO 59620/59621, API 58620, web 53620.
- Catalog: `make seed`, full catalog: 4,447 items, hi-res variants for all 4,447, projection `pv2-6bf62ff330e9`. Default embedding `hybrid` (SigLIP 2 + DINOv2, 1,536-d); default strategy `bayes_bt` (the compose default when this was measured, Phase 3; Phase 5 serves `hybrid` on the revised 3,465-item catalog, not re-measured here).
- k6 runs on the same host as the stack and reaches it over loopback inside the Docker VM: there is no network round trip, and client and server share the CPU. The ms figures below are server plus loopback, not user-perceived latency on a deployment host (that host factor is TBD (Phase 7)).
- Tools: k6 v1.2.3, Lighthouse 12.8.2 (npm, scratch directory, not a project dependency), Chrome 159.0.8154.113 headless, Node 22.20.0. API container: Python 3.12.16, numpy 2.5.5.

```bash
export COMPOSE_PROJECT_NAME=tg-p3perf POSTGRES_PORT=55620 MINIO_PORT=59620 MINIO_CONSOLE_PORT=59621 \
       API_PORT=58620 WEB_PORT=53620
make up
TASTEGRAPH_DERIVED_DIR=<main tree>/data/derived TASTEGRAPH_ABO_DIR=<main tree>/data/raw/abo make seed
```

`make seed` took 364.3 s (`[seed] done in 364.3s`). The originals check (126.3 s) refreshed the originals manifest, which invalidated the hi-res cache, so the `hires` stage re-encoded all 4,447 images (213.8 s) with 11 worker processes; **the 1-min load average reached 68.5** (06:16). Every measurement below was taken only after the load had fallen back below 8. This matches the Phase 3 exploratory-QA note (`hires` re-encoding on a clean copy, load 58) and is reported to the pipeline owner.

## 1. Lighthouse (desktop)

Script: [`scripts/perf/lighthouse.mjs`](../scripts/perf/lighthouse.mjs). It creates two real sessions through the API: a fresh one for the swipe stage, and one that completed 10 swipes, 12 pairs and a grid for recommendations, profile and Lab. It writes their resume tokens into `localStorage` exactly as the web client does, then runs Lighthouse with the desktop preset. Lighthouse's own storage reset is off (it would delete the tokens), so the script clears the HTTP cache through CDP before every run instead: **every run is a cold load.**

```bash
npm i --prefix <scratch> lighthouse@12
source ~/.nvm/nvm.sh && nvm use 22
LH_NODE_MODULES=<scratch>/node_modules WEB=http://localhost:53620 API=http://localhost:58620 \
  node scripts/perf/lighthouse.mjs --out <scratch>/out-final --runs 3
```

### After the fixes: median of 3 cold runs

All three fixes deployed; 1-min load average 2.64 at the start and 2.69 at the end (07:00–07:02). Summary: [`lighthouse-after.json`](../scripts/perf/results/lighthouse-after.json).

| Page | URL | Performance | Accessibility | Best practices | SEO | FCP ms | LCP ms | TBT ms | CLS | Transfer |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Landing | `/` | 98 | 100 | 100 | 100 | 208 | 928 | 0 | 0.074 | 831,048 B |
| Swipe stage | `/s/:id/browse` | 99 | 100 | 100 | 100 | 209 | 1,028 | 0 | 0.035 | 794,678 B |
| Recommendations | `/s/:id/recommendations` | 97 | 100 | 100 | 100 | 209 | 1,209 | 0 | 0.021 | 910,107 B |
| Profile | `/s/:id/profile` | 98 | 100 | 100 | 100 | 207 | 1,198 | 0 | 0.007 | 908,436 B |
| Lab | `/s/:id/lab` | 98 | 100 | 100 | 100 | 207 | 1,108 | 0 | 0 | 932,607 B |
| Evaluation | `/evaluation` | 97 | 100 | 100 | 100 | 208 | 1,296 | 0 | 0 | 1,099,365 B |

Each column is that metric's median over the 3 runs, taken independently, so one row can mix
values from different runs (for example FCP from one run and LCP from another).

Per-run performance scores: landing 98/99/98, swipe 98/99/99, recommendations 97/97/97, profile 97/98/98, Lab 98/98/98, evaluation 96/97/97. An earlier run with fixes 1 and 2 only (load 4.51 → 2.64, 06:27–06:29; [`lighthouse-mid.json`](../scripts/perf/results/lighthouse-mid.json)) gave medians 98 / 99 / 97 / 97 / 98 / 98 in the same page order; fix 3 does not change a cold load, it only removes the cache-lifetime warning and helps repeat visits.

### Before the fixes: one run per page

1-min load average 3.82 at the start and 5.09 at the end (06:20–06:21). Summary: [`lighthouse-before.json`](../scripts/perf/results/lighthouse-before.json). This first version of the script did not clear the HTTP cache between pages, so only the landing page was a cold load; the other pages reused its cached fonts and scripts and are **not** directly comparable with the table above, except where noted.

| Page | Performance | Accessibility | Best practices | LCP ms | CLS | Transfer | Finding |
|---|---:|---:|---:|---:|---:|---:|---|
| Landing (cold) | 98 | 100 | 100 | 1,111 | 0 | 830,671 B | — |
| Swipe stage | 100 | 100 | 100 | 412 | 0.035 | 111,249 B | — |
| Recommendations | 100 | 100 | 100 | 448 | 0.021 | 168,479 B | — |
| Profile | 100 | 100 | 100 | 329 | 0.007 | 74,594 B | — |
| Lab | **94** | 100 | 100 | 621 | **0.145** | 253,688 B | footer shift (fix 2) |
| Evaluation | **83** | 100 | 100 | **2,191** | **0.145** | 2,271,607 B | eval report 2,228,464 B uncompressed (fix 1); footer shift (fix 2) |

Even with a warm cache for fonts and scripts, `/evaluation` scored 83; after the fixes it scores 97 on a fully cold load (median of 3 cold runs: 96/97/97), with CLS 0 on both fixed pages.

### What is left (not fixed: not cheap, or not ours to change)

- **Fonts are ~380 KiB of every cold load** (389,223 B in 5 preloaded files). Newsreader with its `opsz` axis is 280,334 B of that (italic 147,773 B, normal 132,561 B). Albert Sans is 67,698 B (normal plus italic) and JetBrains Mono 41,191 B. The fonts are the largest item on every page and the main reason LCP is ~1 s cold. Dropping the `opsz` axis, or not preloading the Newsreader italic, would change or delay the typography in `docs/DESIGN.md` §3, so that is a design decision, not a cheap perf fix.
- Lighthouse reports 51–83 KiB of unused JavaScript per page. The scores are already ≥ 96 on every run.
- Landing CLS 0.057–0.074 on a cold load (inside the "good" threshold of 0.1).

### Phase 6 re-check (after the Phase 5 changes)

Phase 5 changed the web app and regenerated the evaluation report, so Lighthouse was run again on commit `156e31f`, same script, same Lighthouse 12.8.2 and Chrome 159.0.8154.113, desktop preset, median of 3 cold runs. 1-min load average 3.58 at the start and 4.34 at the end (17:14–17:16, 2026-12-30). Summary: [`lighthouse-phase6.json`](../scripts/perf/results/lighthouse-phase6.json).

The stack differs from the Phase 3 run above in one way that matters: it is the CI E2E stack (`make e2e-stack-up` + `make e2e-stack-seed`, production `next build`, 1 API worker) with the **synthetic 322-item catalog**, not the full ABO catalog, so product images are small generated thumbnails. Accessibility and best practices are comparable with the table above. Performance on the image pages is not directly comparable. The Evaluation page shows no product images, so its numbers are comparable.

```bash
make e2e-stack-up e2e-stack-seed E2E_STACK_PROJECT=tg-p6ci E2E_STACK_PG_PORT=55920 \
  E2E_STACK_MINIO_PORT=55921 E2E_STACK_MINIO_CONSOLE_PORT=55922 E2E_STACK_API_PORT=55923 E2E_STACK_WEB_PORT=55924
LH_NODE_MODULES=<scratch>/node_modules WEB=http://localhost:55924 API=http://localhost:55923 \
  node scripts/perf/lighthouse.mjs --out <scratch>/lh-out --runs 3
```

The run also passed `E2E_STACK_COMPOSE_EXTRA="-f <scratch>/minio-override.yml"`, which swaps the MinIO image for `pgsty/minio:RELEASE.2026-08-04T00-00-00Z`, because `minio/minio` is no longer on Docker Hub (see `make check-images`; since then `infra/docker-compose.yml` pins `pgsty/minio` itself, so the override is no longer needed). The pages never touch MinIO: media is served by the API's local backend.

| Page | Performance | Accessibility | Best practices | SEO | FCP ms | LCP ms | TBT ms | CLS | Transfer |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Landing | 98 | 100 | 100 | 100 | 212 | 930 | 0 | 0.083 | 793,215 B |
| Swipe stage | 98 | 100 | 100 | 100 | 207 | 1,139 | 0 | 0.002 | 792,040 B |
| Recommendations | 98 | 100 | 100 | 100 | 209 | 1,109 | 0 | 0.021 | 831,057 B |
| Profile | 98 | 100 | 100 | 100 | 210 | 1,166 | 0 | 0.007 | 799,379 B |
| Lab | 98 | 100 | 100 | 100 | 208 | 1,183 | 0 | 0 | 873,191 B |
| Evaluation | **90** | 100 | 100 | 100 | 209 | **2,146** | 0 | 0 | **2,194,415 B** |

Per-run performance scores: landing 98/98/98, swipe 98/98/98, recommendations 98/98/97, profile 98/98/98, Lab 98/98/98, evaluation **89**/90/90. Accessibility and best practices were 100 on every run of every page.

**The Evaluation page regressed, from 97 to 90.** One of its three runs scored 89, below the ≥ 90 target. The cause is the payload: Phase 5's `docs/eval/report.json` is 8,318,750 B (Phase 3: 2,228,464 B). `GET /v1/eval/report` now transfers 1,423,788 B gzipped (Phase 3: 343,512 B), and the page cannot paint its largest element until that response has arrived and been parsed (LCP 2.1 s). The page renders only a summary of the report, so the fix is on the app side. It is described in the next section.

### Phase 6 fix: the Evaluation page loads a summary view

`GET /v1/eval/report` takes an optional `view` parameter. `view=full` (the default) still returns the file byte for byte. `view=summary` returns only what the page reads (`apps/web/src/lib/eval-report.ts`):

- In `cells`, it drops calibration tables, counts, facet segmentation and per-estimate `n`.
- In `comparisons`, it drops wins, losses, ties and group counts.
- In those two sections, floats are written with 6 significant digits. Where that would change a number as the page prints it (3 or 4 decimals, or 2 significant digits), the original float is kept.
- Everything else, such as provenance, config, gates and latency, is unchanged.

The web client asks for `view=summary`. Code: `services/api/src/tastegraph_api/eval_summary.py`. Tests: `services/api/tests/test_eval_summary.py`. One of them checks, against the committed `docs/eval/report.json`, that every value the summary keeps prints the same as in the full report and that nothing the page reads is dropped. Strategy and evaluation code are untouched (code hash still `fe5dff08a865`).

Size of the committed report (gzip level 6, measured with `curl -s -o /dev/null -w '%{size_download}' -H 'Accept-Encoding: gzip' "$API/v1/eval/report?view=…"` on the stack below):

| View | On the wire (gzip) |
|---|---:|
| `full` | 1,423,300 B |
| `summary` | 605,373 B |

Lighthouse was run again with the same script, Lighthouse 12.8.2 and desktop preset, median of 3 cold runs. The stack was the same kind as the re-check above: the CI E2E stack with the synthetic 322-item catalog, production `next build`, on commit `156e31f` plus the uncommitted Phase 6 tree. The 1-min load average was 3.51 at the start and 2.10 at the end (18:32–18:34, 2026-12-30). Summary: [`lighthouse-phase6-fix.json`](../scripts/perf/results/lighthouse-phase6-fix.json).

```bash
make e2e-stack-up e2e-stack-seed E2E_STACK_PROJECT=tg-p6fix E2E_STACK_WORK=$PWD/data/derived/ci_seed_p6fix \
  E2E_STACK_PG_PORT=55640 E2E_STACK_MINIO_PORT=55641 E2E_STACK_MINIO_CONSOLE_PORT=55642 \
  E2E_STACK_API_PORT=55643 E2E_STACK_WEB_PORT=55644
LH_NODE_MODULES=<scratch>/node_modules WEB=http://localhost:55644 API=http://localhost:55643 \
  node scripts/perf/lighthouse.mjs --out <scratch>/lh-out --runs 3
```

| Page | Performance | Accessibility | Best practices | SEO | FCP ms | LCP ms | TBT ms | CLS | Transfer |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Landing | 98 | 100 | 100 | 100 | 209 | 929 | 0 | 0.083 | 793,749 B |
| Swipe stage | 99 | 100 | 100 | 100 | 208 | 1,012 | 0 | 0.004 | 791,915 B |
| Recommendations | 97 | 100 | 100 | 100 | 210 | 1,216 | 0 | 0.025 | 830,402 B |
| Profile | 98 | 100 | 100 | 100 | 208 | 1,164 | 0 | 0.007 | 802,277 B |
| Lab | 98 | 100 | 100 | 100 | 208 | 1,181 | 0 | 0 | 875,006 B |
| Evaluation | **96** | 100 | 100 | 100 | 210 | **1,420** | 0 | 0 | **1,377,016 B** |

Per-run performance scores: landing 97/98/98, swipe 99/98/99, recommendations 97/98/97, profile 98/98/98, Lab 98/98/98, evaluation 95/96/96. Accessibility, best practices and SEO were 100 on every run of every page. The Evaluation page went from 90 to 96, and its LCP from 2,146 ms to 1,420 ms. It still waits for the report before its largest element paints, so a much larger future report would bring the problem back. Splitting the per-cell curves out of the first response would be the next step. The run was on the synthetic catalog, which does not change the Evaluation page (it shows no product images). A run on the full ABO catalog is TBD.

Teardown: `make e2e-stack-down` with the same variables removed the `tg-p6fix` containers, volumes, network and locally built images. The seed directory and the scratch Lighthouse install were deleted.

## 2. Load test (k6)

Script: [`scripts/perf/journey.js`](../scripts/perf/journey.js). Each virtual user runs the realistic journey in a loop, one anonymous session per iteration, sending exactly what the web client sends:

create session → `GET next?mode=swipe&k=3` → 10 swipes (`POST events?next_mode=swipe&next_k=3`, 45 % likes) → `GET next?mode=pair&k=1` → 12 pairs (`next_mode=pair`; left/right/both/neither) → `GET next?mode=grid&k=9` → one grid answer (2 picks) → `GET recommendations?n=24` → one explanation → `GET profile` → `GET catalog/map` (ETag revalidation after the first fetch) → one `PATCH profile` (boost the first facet ×1.5, or set exploration) → `GET recommendations?n=24` again.

Every evidence event carries an `Idempotency-Key`, and every interaction is followed by a random think time (exponential, mean `THINK` × a per-step factor, floor 0.2 s). Load profile: ramp 0 → 50 VUs over 1 min, 5 min steady at 50, 20 s ramp-down. k6 thresholds encode the ADR-0006 budgets on the client side (`p(95)<120` on next/event, `p(95)<300` on recommendations, error rate < 1 %).

The load tests ran with fixes 1 and 2 deployed; fix 3 only touches `/media`, which the journey does not request (images are fetched by browsers, not by the API client).

Resources come from [`scripts/perf/sample.sh`](../scripts/perf/sample.sh) (every 5 s: `docker stats` for the API and Postgres containers, `pg_stat_activity` for the app database, host load). Server-side latencies come from the API's own Prometheus histogram, scraped before and after each run; its buckets include 0.12 s and 0.3 s exactly, so "share within budget" is exact. [`scripts/perf/summarize.py`](../scripts/perf/summarize.py) turns one run directory into the tables below (tested by `scripts/perf/tests/test_summarize.py`).

### Rate limits used

All k6 users reach the API from the same Docker bridge address, so the per-client token buckets would throttle the test instead of measuring the service. The test raises them with [`scripts/perf/docker-compose.perf.yml`](../scripts/perf/docker-compose.perf.yml); production keeps the defaults.

| Setting | Default | Load test |
|---|---|---|
| `TASTEGRAPH_RATE_LIMIT_PER_S` / `_BURST` | 20 / 60 | 2000 / 4000 |
| `TASTEGRAPH_SESSION_RATE_PER_S` / `_BURST` | 0.5 / 30 | 200 / 400 |
| `TASTEGRAPH_LAB_RATE_*` | 1 / 5 | unchanged (the journey does not call Lab) |
| `TASTEGRAPH_WORKERS` | 1 | 1 (runs 1–3), 4 (run 4) |

### Commands

```bash
docker compose -f infra/docker-compose.yml -f scripts/perf/docker-compose.perf.yml up -d --build api web
R=<run dir>; mkdir -p $R; uptime | tee $R/uptime-start.txt
T="Authorization: Bearer ${PERF_METRICS_TOKEN:-perf-local-metrics}"   # SEC-P4-03: /metrics is 404 without it
curl -sf -H "$T" localhost:58620/metrics > $R/metrics-before.txt
scripts/perf/sample.sh tg-p3perf $R/samples.csv 5 &   # stopped by its PID after the run
k6 run -e API=http://localhost:58620 -e VUS=50 -e RAMP=1m -e STEADY=5m [-e STRATEGY=hybrid] \
  -e SUMMARY=$R/k6-summary.json scripts/perf/journey.js
curl -sf -H "$T" localhost:58620/metrics > $R/metrics-after.txt; uptime | tee $R/uptime-end.txt
python3 -I scripts/perf/summarize.py $R --json $R/summary.json
```

Run 3 used `-e RAMP=30s -e STEADY=2m -e THINK=0.01 -e STRATEGY=hybrid`; run 4 the same with `PERF_API_WORKERS=4` on the compose command.

| Run | Strategy | Think | Workers | Load avg (1 min) start → end | Requests | Mean req/s (whole run) | Errors | Journeys completed |
|---|---|---|---|---|---:|---:|---:|---:|
| 1 | `bayes_bt` (default) | mean 1 s | 1 | 2.25 → 3.86 | 14,783 | 36.1 | 0 | 441 |
| 2 | `hybrid` | mean 1 s | 1 | 2.86 → 3.62 | 14,778 | 36.1 | 0 | 437 |
| 3 | `hybrid` | floor 0.2 s | 1 | 3.01 → 3.52 | 34,552 | 197.2 | 0 | 1,047 |
| 4 | `hybrid` | floor 0.2 s | 4 | 2.71 → 4.29 | 39,073 | 224.4 | 0 | 1,184 |

"Journeys completed" counts the final recommendations call; in runs 1 and 2 a few journeys finished during the 30 s graceful stop (k6: 437 complete and 13 interrupted iterations each). Mean req/s is over the whole run including the ramps.

### Run 1: 50 sessions, served default `bayes_bt`, 5 min steady

Client side (k6 `http_req_duration`, ms):

| Endpoint | Requests | Failed | p50 | p95 | p99 | max |
|---|---:|---:|---:|---:|---:|---:|
| POST /v1/sessions | 450 | 0 | 3.5 | 11.0 | 15.9 | 18.9 |
| GET …/next?mode=swipe&k=3 | 450 | 0 | 4.5 | 11.3 | 13.5 | 22.8 |
| POST …/events (swipe, next_mode=swipe) | 4,500 | 0 | 7.1 | 16.5 | 23.3 | 55.0 |
| GET …/next?mode=pair&k=1 | 450 | 0 | 6.8 | 12.4 | 16.8 | 22.5 |
| POST …/events (pair, next_mode=pair) | 5,387 | 0 | 9.5 | 20.0 | 27.2 | 135.7 |
| GET …/next?mode=grid&k=9 | 446 | 0 | 8.4 | 14.3 | 17.2 | 21.9 |
| POST …/events (grid) | 445 | 0 | 6.2 | 14.2 | 20.9 | 27.3 |
| GET …/recommendations?n=24 | 886 | 0 | 8.7 | 18.1 | 25.0 | 30.8 |
| GET …/items/{id}/explanation | 443 | 0 | 4.5 | 11.8 | 16.0 | 24.1 |
| GET …/profile | 442 | 0 | 4.4 | 10.7 | 15.6 | 22.8 |
| GET /v1/catalog/map (ETag) | 442 | 0 | 1.1 | 4.3 | 6.4 | 11.5 |
| PATCH …/profile (1 edit) | 441 | 0 | 7.3 | 15.2 | 20.9 | 26.3 |

All requests: p50 7.7, p95 17.3, p99 25.0 ms. Server side (API histogram): 100.0 % of `next`, `events` and `recommendations` requests within budget; 99.5 % of events and 99.9 % of recommendations under 25 ms. Of the 442 catalog-map requests, 392 were `304 Not Modified`.

Resources (59 samples): API CPU mean 19.6 % / max 37.8 % of one core, memory 438.2 / 448.1 MiB. Postgres CPU 4.2 / 7.9 %, memory 178.9 / 181.9 MiB, **connections 4.9 mean / 6 max** (at most 1 active at a sample; pool size 10 + overflow 10). Host load 2.6 / 4.3.

### Run 2: 50 sessions, `hybrid` (multi-facet), 5 min steady

| Endpoint | Requests | Failed | p50 | p95 | p99 | max |
|---|---:|---:|---:|---:|---:|---:|
| POST /v1/sessions | 450 | 0 | 3.6 | 12.3 | 20.6 | 105.0 |
| GET …/next?mode=swipe&k=3 | 450 | 0 | 4.6 | 11.0 | 16.1 | 40.4 |
| POST …/events (swipe, next_mode=swipe) | 4,500 | 0 | 7.7 | 20.0 | 29.6 | 205.0 |
| GET …/next?mode=pair&k=1 | 450 | 0 | 6.9 | 12.6 | 16.1 | 19.8 |
| POST …/events (pair, next_mode=pair) | 5,396 | 0 | 10.0 | 23.4 | 33.2 | 173.1 |
| GET …/next?mode=grid&k=9 | 448 | 0 | 10.0 | 17.5 | 27.2 | 49.4 |
| POST …/events (grid) | 444 | 0 | 6.1 | 17.8 | 31.1 | 174.4 |
| GET …/recommendations?n=24 | 879 | 0 | 20.1 | 34.4 | 42.8 | 204.2 |
| GET …/items/{id}/explanation | 441 | 0 | 5.7 | 15.1 | 25.2 | 57.9 |
| GET …/profile | 441 | 0 | 5.9 | 16.9 | 24.5 | 34.5 |
| GET /v1/catalog/map (ETag) | 441 | 0 | 1.0 | 5.0 | 9.7 | 19.6 |
| PATCH …/profile (1 edit) | 437 | 0 | 9.5 | 20.6 | 28.0 | 160.9 |

All requests: p50 8.6, p95 23.2, p99 33.3 ms. Server side: 100.0 % of `next` and `events` within 120 ms; recommendations 99.9 % ≤ 120 ms and 100.0 % ≤ 300 ms (83.2 % ≤ 25 ms; `hybrid` recommend is the costliest call, see ADR-0006 *Phase 3 re-measurement*). Resources: API CPU 24.3 / 42.5 %, memory 439.4 / 488.4 MiB; Postgres CPU 4.7 / 26.0 %, memory 189.0 / 200.7 MiB, **connections 7.1 / 10**; host load 3.3 / 4.9.

### Runs 3 and 4: saturation (50 sessions, think-time floor only, `hybrid`)

| Endpoint p95 (p99), ms | 1 worker (run 3) | 4 workers (run 4) |
|---|---:|---:|
| GET …/next swipe / pair / grid | 68.5 (147.5) / 84.0 (134.4) / 89.0 (137.6) | 23.5 (49.6) / 27.9 (38.1) / 31.3 (54.3) |
| POST …/events swipe / pair / grid | 111.2 (190.2) / **121.3** (202.0) / 104.3 (169.3) | 31.4 (60.5) / 35.1 (69.6) / 27.7 (55.5) |
| GET …/recommendations | 110.7 (195.6) | 41.5 (63.0) |
| PATCH …/profile | 98.8 (183.1) | 30.9 (49.8) |
| All requests p50 / p95 / p99 | 26.6 / 107.5 / 186.7 | 8.8 / 32.4 / 60.3 |
| Throughput (mean over the run) | 197.2 req/s | 224.4 req/s |
| API CPU mean / max (100 % = one core) | 76.8 / 94.9 % | 102.4 / 144.8 % |
| API memory mean / max | 441.5 / 491.9 MiB | 1,685.5 / 1,743.9 MiB |
| Postgres CPU mean / max · connections mean / max | 17.6 / 26.9 % · 10.4 / 15 | 15.9 / 23.9 % · 18.4 / 22 |

Run 3 is about 5.5× the request rate of the realistic runs. Its only threshold crossing was the pair-event p95 (121.3 ms against 120 ms; k6 exit code 99); there were still 0 errors. Server side in run 3, 96.4 % of events and 97.1 % of recommendations finished within 120 ms. Run 4's server-side histogram is not reported, because with several workers `/metrics` answers from whichever process takes the request.

### Reading the results against ADR-0006

- **Budgets.** At 50 concurrent realistic sessions, the slowest p95 is 23.4 ms (pair event plus the next pair) against the 120 ms selection budget, and 34.4 ms (`hybrid` recommendations) against the 300 ms recommendation budget. The ADR's Phase 0 estimate for the math alone at this scale was ~9 ms (next pair) and ~1 ms (recommendations); the rest is the DB round trips, state (de)serialisation and HTTP.
- **Bottleneck.** Postgres is not the limit: ≤ 27 % CPU, at most 2 active connections in any sample, ≤ 22 open connections even with 4 workers. The limit is the API process's CPU: one uvicorn worker reached ~95 % of a core at ~197 req/s, and its tail latency grew from queueing. Four workers cut every p95 by a factor of 2.7–3.8 at a higher request rate, while k6 itself became the limit (50 users with a 0.2 s think-time floor). Each worker holds its own catalog copy (~440 MiB here, ADR-0003), so the worker count should follow the host's cores and memory. Choosing it for the deployment host is **TBD (Phase 7, ADR-0009)**, together with ADR-0006's host slowdown factor.
- **Compression.** With fix 1, JSON responses ≥ 1 KB are gzipped for clients that accept it. k6 sends `Accept-Encoding: gzip` by default, so these runs include the compression cost.

## 3. Benchmarks re-measured (ML-8)

On the quiet machine (load 3.72 → 2.55), single BLAS thread: `scripts/bench/per_request_bench.py`, `packages/ml/benchmarks/bench_laplace.py` and `bench_strategies.py --repeats 50`. The tables and commands are in [ADR-0006 *Phase 3 re-measurement*](adr/ADR-0006-realtime-vs-async.md); raw output is in [`scripts/perf/results/bench/`](../scripts/perf/results/bench/). In short:
- synthetic next-pair p95 is 6.27 ms and recs p95 0.71 ms at N = 10k, d = 128;
- the Laplace update p95 is 0.173 / 0.216 / 0.417 ms at d = 32 / 64 / 128 with numpy 2.5.5;
- the worst real-strategy p95s are 18.8 ms for selection (`rocchio_mmr` grid, 10k, 1536 × 64) and 30.1 ms for recommend (`hybrid`, 10k, 1536 × 128).

## Teardown

`docker compose -p tg-p3perf … down -v --rmi local` removed the containers, volumes, network and the `tg-p3perf-api` / `tg-p3perf-web` images. The clean copy, the scratch Lighthouse install and the API test database (in the same Postgres) went with them. Only processes started for this run were stopped, by PID.
