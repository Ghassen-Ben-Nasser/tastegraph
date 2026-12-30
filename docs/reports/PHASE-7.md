# Phase 7 report: deployment prep (local only)

**Date:** 2026-12-30 · **Plan day:** 12 · **Status:** done, with one check still open (needs Docker) · **Commit:** 6f85370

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
1. **VER-P7-02: the post-fix images have not run in containers.** Docker Desktop stopped answering during the load test, and the disk is at about 3 GiB free.
   - Once Docker answers and the disk has ≥ 5 GiB free, run `make up-prod && make seed-prod && make smoke-prod && make down-prod` on a clean copy, then update the DEPLOY.md §0 table.
2. The k6 runs for `bayes_bt`, C, A, popularity and random were cut short by the same Docker failure. Only hybrid has full numbers on the current catalog.
3. CI green on GitHub (DoD 6) and the actual deploys need your go-ahead.
4. QA3-X06 is still deferred, as disclosed.

## My verification (Docker was hung, so the DB-backed tests skipped)
| Check | Result |
|---|---|
| `make lint`, `make typecheck` | clean |
| `make test-py` | 1,174 passed, 132 skipped (125 more skips than Phase 6: the Docker-backed DB tests could not start) |
| `make test-web` | 265 passed |
| `next build` | passes |
| `.vercelignore` dry run | passes |
| `code_hash()` | fe5dff08a865 (unchanged) |
| Client-name grep / secret scan / `infra/.env.prod` git-ignored | 0 / 0 / yes |
