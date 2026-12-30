# Phase 5 report: fix loop

**Date:** 2026-12-30 · **Plan days:** 9–11 · **Status:** done · **Commit:** d690245

## Scope
Phase 4 left 33 verified findings (15 major, 18 minor). Phase 5 fixed them in one loop:
1. Five owners fixed in parallel: pipeline, api, web, ci, ml-eval.
2. A fresh tuning run and evaluation.
3. An integration gate.
4. A re-check by the original reviewers.
5. A second fixer pass.
6. An adversarial verifier.
7. A final fixer pass.

Each fix has a regression test, and the agents mutation-checked them: with the fix reverted, the test fails.

## What changed
- **Catalog revision `pv2-af83dde02a35` (3,465 items, previously 4,664).** These changes fix QA3-X01, QA3-X02 and the catalog side of UX4-01:
  - a furniture and design-decor allowlist removes frames, throw pillows, jewellery storage, artificial plants and utility goods;
  - variants are now grouped by design family (brand + title stem, cosine ≥ 0.85) and by model line;
  - each family keeps at most 3 items;
  - items whose images carry a brand mark are removed;
  - near-duplicates are excluded from the onboarding medoids.

  The "70 copies of one wall clock" problem is gone. Every threshold was chosen from contact sheets, and the choices are recorded in ADR-0001/0002 and DECISIONS_LOG.
- **API:**
  - Catalog-version robustness: COR-01/02/03.
  - SEC-P4-01: strategy compute no longer blocks the event loop.
  - SEC-P4-02: the API rejects reactions on items it never served.
  - NEW-01: the token is checked before the per-session lock is taken.
  - Display-title clean-up (N5, N6).
- **Served-page category coverage (UX4-04, N1).** When likes span two or more categories, every 12 recommendations are shared across those categories. A pass lowers its category's weight but no longer wipes it out.
  - The verifier found that coverage cancelled Boost ×2 and partly undid Mute (P5V-01). Now a boost scales the category quotas, and a mute switches coverage off.
  - Offline check: the boosted facet's share grew in 97 of 97 sessions.
- **Web:**
  - the Phase 4 UX fixes;
  - the recommendations grid and the Lab wait out one 429 (honouring Retry-After) and use rate-limit wording on the error;
  - the Evaluation page reads both conditions of the served-default rule.
- **CI:** eval-smoke, the Playwright compose job and the pipeline DB tests are now wired in.
- **Evaluation method:**
  - metrics are measured at the served diversity of 0.3 (COR-04);
  - several reading budgets (P4-ML-01);
  - category-balanced relevance (P4-ML-02);
  - A tuned (P4-ML-03);
  - the ADR-0007 tuning round has run (P4-ML-04);
  - all of it pre-registered in ADR-0007 before the run.

## Evaluation (7th run, `bc91abbd2044`, 76,000 sessions, 0 errors, 12/12 gates pass)
G2 held-out CLIP users, NDCG@24 at budget 23:

| Strategy | NDCG@24 [95% CI] |
|---|---|
| bayes_bt (B) | 0.232 [0.223, 0.241] |
| hybrid | 0.230 [0.221, 0.239] |
| multifacet (C) | 0.224 [0.215, 0.233] |
| rocchio_mmr (A) | 0.206 [0.197, 0.216] |
| popularity | 0.135 [0.124, 0.147] |
| random | 0.028 [0.027, 0.028] |

Reproduce with `make eval`. The tables are in `docs/eval/RESULTS.md`.

- **These numbers cannot be compared with Phase 3's 0.435.** The catalog changed, metrics are now measured at diversity 0.3, and the relevant sets are category-balanced. The ranking order of the six strategies is the same.
- **The served default is now `hybrid`, chosen by the pre-registered rule:**
  - Condition 1: hybrid − B = −0.0017 [−0.0088, +0.0054]. The lower bound is above the −0.01 margin, by 0.0012.
  - Condition 2: G2 multimodal facet recovery is 0.387 for hybrid against 0.325 for B.
  - Disclosed: hybrid trails B slightly at budgets 10/20/40, by −0.011, −0.008 and −0.017.
- The tuning round, a separate user split, changed `g1_tau` from 0.5 to 0.4 (the rule-L remedy). Exploration stays at 0.3.

## Review loop
- **Re-check:** the original reviewers confirmed 18 old majors fixed. They left 5 majors/blockers and 16 minors open:
  - UX4-04 and QA3-X06, still open;
  - N1, N-01 and NEW-01, new.
- **Second fixer:** fixed UX4-04, N1, N-01 and NEW-01, plus 12 of the 17 minors. 3 minors are disclosed rather than measured, and 5 are deferred with reasons in `docs/review/phase5-fixes.md`.
- **Verifier:** the gate failed on one new major (P5V-01, boost vs coverage) and 2 minors (P5V-02 e2e flakes from 429s, P5V-03 doc drift).
  - The verifier also ran mutation samples on ~13 earlier fixes, and all failed as intended.
  - It re-derived every doc number from `report.json`.
- **Final fixer:** fixed P5V-01/02/03. The full gate is green: tooling, a clean clone, and real-stack Playwright on the full catalog and on the synthetic one.
- **Deferred:** QA3-X06, C under-segments. No pre-registered tuning variant qualified, so this stays a documented limit. Served-page coverage softens it in the UI.

## My own verification (on the working tree, before commit)
| Check | Result |
|---|---|
| `make lint`, `make typecheck` | clean |
| `make test-py` (after clearing `__pycache__`) | 1,264 passed, 7 skipped (DB-gated) |
| `make test-web` | 33 files, 263 tests passed |
| `next build` | passes |
| Case-insensitive client-name grep (tracked + untracked) | 0 hits |
| Secret-pattern scan of the staged diff | 0 hits |
| Leftover `tg-*` containers | none |
| Machine | load ~5, 22 GiB free |

The agents' clean-copy run with throwaway pgvector + MinIO gave 1,270 passed, 1 skipped, coverage 98.14%.

## Open items for Phase 6
- `report.json` and `results.json` are byte-identical aliases: 8 MB main, 24 MB tuning, 2.8 MB smoke. Deduplicate them.
- C under-segmentation (QA3-X06) goes into EVALUATION as a known limit.
- The README, ARCHITECTURE, EVALUATION, RUNBOOK, WALKTHROUGH_SCRIPT and PROPOSAL_NOTES docs, and CI green on the remote, which waits for the user's go on pushing.
