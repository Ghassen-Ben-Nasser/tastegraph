# Phase 3 report: QA

**Date:** 2026-12-30 · **Plan day:** 8 · **Status:** done. All code majors are fixed. Three content/method majors are deliberately carried into Phase 5 (see the decisions below).

## What was done
- **ML/eval:**
  - **Pre-registered rule.** The served-default and exploration rules were written as a dated ADR-0007 amendment (SHA-256 7c4320dce65a…) before any Phase 3 run on evaluation users.
  - **Catalog.** Near-duplicate cut lowered to cosine 0.96, chosen from contact sheets. The catalog went from 4,664 to **4,447 items**.
  - **hybrid v2.** Ranks with B's posterior and takes facets, profile and slots from C.
  - **Score parts.** Every strategy now reports its score components.
  - **Exploration default.** Changed 0.5 → 0.3, chosen on tuning users.
  - **Imputation check.** The ADR-0007 sensitivity run was done.
- **Decision rule outcome.** On G2, hybrid − B = −0.015 [−0.023, −0.006]. That misses the −0.01 non-inferiority margin, so **`bayes_bt` is now the served default**. `hybrid` stays in Lab, where it is the better facet finder: multimodal recovery 0.510 vs B's 0.372.
- **Automated QA:**
  - A Playwright suite on the real stack, desktop Chromium plus Pixel 7. It covers the full journey, gestures, a keyboard-only flow, profile edit → recommendations change, refresh-resume, the Lab switch and network failures.
  - axe runs on every page and state, plus visual snapshots.
  - `--repeat-each=3`: 285 passed, 0 failed.
  - It found 4 web bugs (missing h1s, two serious axe violations and a third), all fixed with tests.
- **Exploratory QA** in Claude in Chrome and on an iPhone 13 profile:
  - Performance: one 76 ms long task, zero layout shift except on Evaluation (0.091), and no console errors.
  - GIFs and notes are in `docs/qa/phase3/explore/`.
  - It surfaced state-consistency bugs (two different lists for one session, no Profile refresh after a Lab switch, inconsistent facet names), all fixed.
- **Performance** (`docs/perf.md`):
  - **Lighthouse desktop:** 97–99 performance and 100 for accessibility and best practices on all 6 pages. Evaluation was 83 before the gzip and layout-shift fixes.
  - **k6, 50 concurrent sessions, 5 min steady:** 0 errors; p95 at most 23 ms for selection and 34 ms for recommendations (budgets 120 / 300 ms).
  - **Saturation:** about 197 req/s on 1 worker and about 224 req/s on 4 workers.
  - The ADR-0006 budgets are met.

## Final evaluation (sixth run, key 63c9007cfdc3)
- **G2 NDCG@24:** B 0.435 · hybrid 0.420 · C 0.419 · Rocchio 0.249 · popularity 0.079 · random 0.028. 9/9 gates pass.
- The sixth run repeated the fifth after a hybrid fix. Only hybrid's pairwise-accuracy and calibration cells changed.
- The verifier caught one stale calibration figure in ANALYSIS.md and the claims that called the runs identical (VER3-01). Both were corrected from the checkpoint rows.

## Review loop
- Two reviewers (code, evaluation integrity) raised 16 findings: 6 major, 10 minor. Exploratory QA raised 7 major items.
- All 6 review majors are fixed, each with a regression test. The verifier found one major (VER3-01), which the second pass fixed.
- Tracker: `docs/review/phase3-findings.md`.

## My own checks
- `make lint` and `make typecheck`: clean.
- `make test-py`: 1,077 passed. `make test-web`: 207 passed. `next build`: OK.
- Client-name grep: 0 hits. No `tg-*` containers left.
- Removed 4 superseded eval checkpoints (about 1.5 GB). Their numbers stay in the committed reports.

## Carried into Phase 5 (my decision; the user can override)
- **QA3-X01:** off-brief items still in the catalog, e.g. a wall clock, jewellery box, shower caddy, bath rug.
- **QA3-X02:** colour/size variants. 1,018 of 4,447 items share a title.

  Both get **one catalog revision in Phase 5**: a furniture allowlist, a logo-in-photo filter and variant collapse. It is followed by a re-seed and **a fresh pre-registered eval run**. The demo video must not show off-brief items or duplicates, and one revision followed by one honest re-run is cleaner than patching twice.
- **QA3-X06:** C under-segments users with several tastes. The UI mitigation is kept: lone-facet copy, and muting every facet no longer empties the strip. The limit is documented as a known, measured finding in ANALYSIS.md. One more pre-registered tuning round for C is attempted in Phase 5 only if time allows.
