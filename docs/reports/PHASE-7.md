# Phase 7 report: deployment prep (local only)

**Date:** 2026-12-30 · **Plan day:** 12 · **Status:** done; the container re-run and the remaining k6 runs were done in Phase 7b (see "Phase 7b update" below) · **Commit:** 6f85370

Nothing was deployed, pushed or paid for, and no cloud account was created or logged into.

## Delivered
- **Production-mode stack**
  - `infra/docker-compose.prod.yml` runs with `make up-prod`, `seed-prod`, `smoke-prod` and `down-prod`.
  - Containers run as non-root with read-only root filesystems. Migrations run as a one-shot `migrate` job.
  - The API role cannot change the schema, and its grants are narrowed to the API's tables.
  - CORS allows only the web origin, `/docs` is off, `/metrics` needs a token, and rate limits are on.
  - Media is served from S3-compatible storage the same way R2 will serve it.
  - The first container run passed 30 of 30 smoke checks and the full Playwright suite (102 passed, 0 failed).
- **Deploy templates** (`infra/deploy`)
  - `fly.toml`:
    - The release command migrates the database. A real bug is fixed here: Fly runs the ENTRYPOINT before the release command, so the migration would have run as the restricted role and failed.
    - Fly routes on `/v1/serving`.
    - The rate limiter keys on `Fly-Client-IP`. Before the fix, every request would have shared one rate bucket.
  - `vercel.json` validates against Vercel's schema, and its build was run locally.
  - A repo-root `.vercelignore` allowlist keeps `data/` (11 GB), `.venv`, `node_modules` and `.env*` out of a CLI upload. `scripts/ci/vercel_files.py` is a dry-run check of what would upload.
  - `env.production.example` lists all 63 variables. It is generated from the code, and a test fails if it goes stale.
- **Catalog to production**, both ways tested locally:
  - the seed job: 3,465 items and 20,542 images in 209.5 s;
  - dump and restore: a 58 MB dump restores in 9.7 s.
  - Media sync: 415 MB in 63.7 s, with the Cache-Control header passed explicitly.
- **docs/DEPLOY.md**
  - Accounts to create, costs, ordered commands, how to verify, and rollback.
  - Every step that needs your approval is marked **[GO-AHEAD]**.
  - Estimated cost, from the vendors' pricing pages: **about $10.70/month** (Fly machine $6.70 + Fly Managed Postgres $4.00; R2 and Vercel Hobby $0), before Fly's $5 usage allowance.
- **DoD 4 proven: the evaluation reproduces.** A fresh clone of `cf35913` ran plain `make eval` with an empty checkpoint: 19,000 tasks, 76,000 sessions, 0 errors, 12/12 gates, same run key `bc91abbd2044`.
  - Every non-volatile field of `report.json` matches the committed report.
  - The learning-curve, NDCG-by-family and facet-recovery charts are byte-identical.
- **Load test on the current 3,465-item catalog with `hybrid` served** (k6, 50 sessions):
  - 0 errors in 14,530 requests;
  - next-item p95 16–39 ms (budget 120);
  - recommendations p95 131 ms (budget 300; p99 436 ms).

  Recommendations are slower than Phase 3's 34 ms, because the Phase 5 serving rules (coverage, family cap) add work. This is written up in `perf.md`.

## Review loop
- Two reviewers, deploy/security and docs consistency, raised 21 findings. The fixer fixed all of them, including the proxy IP key, grant narrowing, and stale docs.
- The verifier found 3 majors:
  - the narrowed grants broke a CI DB test, which would have turned the first push red;
  - the prod stack had not run in containers since the fixes;
  - the CLI deploy would have uploaded the whole repo, including `.env.prod`.
- The final fixer fixed the first and third. The DB parts were checked against a throwaway Postgres outside Docker.

## Still open
Items 1 and 2 of the original list are done (Phase 7b, after Docker Desktop was restarted and disk freed):

- ~~VER-P7-02: the post-fix images have not run in containers.~~ **Done.** The post-fix images ran on a clean copy as compose project `tg-p7b` (`make up-prod`, `seed-prod`, `smoke-prod`, `down-prod`: all smoke checks passed, results in the DEPLOY.md §0 table), and the verifier repeated the container check as `tg-p7bv`.
- ~~The k6 runs for `bayes_bt`, C, A, popularity and random were cut short.~~ **Done.** P7-3 to P7-9 ran in a second sitting: two `hybrid` repeats (P7-3, P7-4) and one run each of `bayes_bt`, `multifacet` (C), `rocchio_mmr` (A), `popularity` and `random` (P7-5 to P7-9). Numbers: perf.md "Phase 7 re-run"; raw files `scripts/perf/results/k6-p7r-*.json`.

Still open:
1. **`hybrid` recommendations p95 spread.** Three runs of the same build and load gave 131.3, 420.4 and 172.1 ms (budget 300 ms; P7-3 was over). Tighter numbers need repeated runs on a quiet or deployment host: TBD.
2. **C (`multifacet`) is over the recommendations budget:** p95 351.7 ms in its one run (P7-6). C is not served.
3. **Cause of the recommendations regression** against Phase 3 (`hybrid` 34.4 → 131.3 ms, `bayes_bt` 18.1 → 109.2 ms p95): not isolated, TBD.
4. **Lighthouse on the full catalog:** not run, TBD. The latest scores are still the Phase 6 ones on the synthetic catalog.
5. **`API_CPU_LIMIT=0.0625 make up-prod`** (the local stand-in for a spent Fly burst balance, DEPLOY.md §8): not run, TBD.
6. CI green on GitHub (DoD 6) and the actual deploys need your go-ahead.
7. QA3-X06 is still deferred, as disclosed.

## My verification (Docker was hung, so the DB-backed tests skipped)
| Check | Result |
|---|---|
| `make lint`, `make typecheck` | clean |
| `make test-py` | at the time: 1,174 passed, 132 skipped (125 more skips than Phase 6: the Docker-backed DB tests could not start). With Docker back: see "Phase 7b update" below |
| `make test-web` | 265 passed |
| `next build` | passes |
| `.vercelignore` dry run | passes |
| `code_hash()` | fe5dff08a865 (unchanged) |
| Client-name grep / secret scan / `infra/.env.prod` git-ignored | 0 / 0 / yes |

## Phase 7b update (2026-12-30, after Docker Desktop was restarted and disk freed)
- **Containers:** the post-fix images ran on a clean copy (`tg-p7b`; DEPLOY.md §0), and the verifier ran the check again (`tg-p7bv`). VER-P7-02 is closed.
- **k6:** P7-3 to P7-9 completed: the two `hybrid` repeats and one run each of the other five strategies, all with 0 errors (perf.md "Phase 7 re-run").
  - Next-item p95 was 12.9–66.1 ms in the one-run-each table, and 12.9–81.8 ms over all runs (`hybrid` repeat P7-3, grid).
- **Docs:**
  - DEPLOY.md now says flyctl and the Vercel CLI are installed but have not been run against an account or project.
  - The next-item p95 claims in perf.md, README.md and EVALUATION.md are now scoped to "one run each" and give the P7-3 repeat.
- **Still running, not ours:** two Postgres containers that this verification did not start, `tg-deploy-pg` (published on `0.0.0.0:55990`, all interfaces) and `competent_payne` (both `pgvector/pgvector:pg16`), were left alone. Whoever started them should bind them to `127.0.0.1` and remove them with `down -v` when done. The five `tastegraph-e2e-*` cache volumes from earlier phases also remain.

| Check (Phase 7b, Docker answering) | Result |
|---|---|
| `make lint`, `make typecheck` | clean (exit 0) |
| `make test-py` | 1,299 passed, 7 skipped, 118.4 s, coverage 98.14%. The 7 skips are opt-in: `TG_TEST_DATABASE_URL` (5), `TG_TEST_S3_ENDPOINT` (1), `TG_TEST_MODELS=1` (1) |
| `make test-web` | 265 passed (34 files) |
| `next build` (`apps/web`, `pnpm build`) | exit 0 |
| `.vercelignore` dry run (`scripts/ci/vercel_files.py`) | 194 files, 2.02 MB, exit 0 |
| `code_hash()` | fe5dff08a865 (unchanged; no change under `packages/ml` or the eval simulation) |
| Client-name grep (tracked files) / `infra/.env.prod` git-ignored | 0 / yes |
