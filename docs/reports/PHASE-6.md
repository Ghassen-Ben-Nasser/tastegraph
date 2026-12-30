# Phase 6 report: polish & documentation

**Date:** 2026-12-30 · **Plan day:** 11 · **Status:** done · **Commit:** d740804

## Delivered
- **README.md**
  - One-paragraph pitch and a journey GIF (3.3 MB, a real session).
  - 14 WebP screenshots covering every page, desktop and mobile. All were captured from a real `make up && make seed` stack with the full 3,465-item catalog.
  - Quickstart with the time and disk use we measured.
  - Mermaid architecture diagram (renders with mermaid-cli).
  - Results table read from `docs/eval/report.json`, with a one-line command to reproduce it.
  - The served-default decision, with every budget disclosed, and a "what this shows and what it does not" box.
- **docs/EVALUATION.md** (new) covers:
  - the algorithms and their math, and the three embeddings;
  - the G1/G2/G3 simulated users, pre-registration and the statistics;
  - results with CIs, what we chose, what we rejected and why;
  - the run history, the limits of simulation, and C's under-segmentation (QA3-X06) as a known limit.
- **docs/ARCHITECTURE.md** and **docs/RUNBOOK.md** are final.
  - ARCHITECTURE cites code paths for each claim and has component and sequence diagrams.
  - RUNBOOK covers troubleshooting we actually hit (ports, disk, load guard, stale `__pycache__`, 429s), operating procedures, and an env-var table.
- **docs/PROPOSAL_NOTES.md** and **docs/WALKTHROUGH_SCRIPT.md** (new), following brief §5.
  - PROPOSAL_NOTES has the 5-bullet summary, the results table, 3 surprises, 3 points on what changes "with your real catalog", and both screening answers grounded in the real pipeline counts.
  - WALKTHROUGH_SCRIPT is 6–8 minutes and timestamped, with click paths checked against the live app.
- **DATA_LICENSE.md** checked: ABO, CC BY 4.0, credit to Amazon.com. The app footer now carries the credit.
- **infra/deploy/** holds `fly.toml`, `vercel.json` and `env.production.example`. They are templates only and have not been run.
- **Alias dedupe:** the byte-identical `results.json` copies are removed (6 files, about 1.7 M lines). Only `report.json` is written and served.

## Fixes made along the way
- **MinIO image pinned by digest (P6C-01).** The old image had left Docker Hub, so a truly fresh clone would have failed `make up`.
- **Linux `stat` in `seed.sh` (P6C-02).** The CI runner would have failed on it.
- **Smaller Evaluation-page payload.** `GET /v1/eval/report?view=summary` cuts the gzip payload from 1.42 MB to 0.61 MB, and the Evaluation page's Lighthouse performance went from 90 to 96.
  - The six pages now score 97–99 performance, 100 accessibility and 100 best practices. These scores are from the synthetic CI catalog.
- **Embedding default.** The code default embedding now matches compose (`hybrid`), and a test checks they stay equal.
- **Mobile stage pages.** The footer now starts below the fold.

The code hash is still `fe5dff08a865`, so the committed eval reports stay valid.

## Review loop
| Reviewer | Findings |
|---|---|
| Accuracy (traced every number and ran every command) | 11 (5 major) |
| Newcomer (followed only the README and RUNBOOK on a fresh clone) | 10 (2 major) |
| Client lens + DoD audit | 13 (2 blocker, 4 major) |

- The newcomer reviewer's run worked end to end from the docs:
  - `make up`: 30 s;
  - `make seed`: 128 s for 3,465 items;
  - `make test`: 1,264 passed;
  - `eval-smoke`: passed.
  - Every walkthrough click path exists in the app.
- The first fixer fixed both blockers and the majors. The adversarial verifier then passed the gate with 4 minors and a nit left. The final fixer closed all of those.

## My verification
| Check | Result |
|---|---|
| `make lint`, `make typecheck` | clean |
| `make test-py` | 1,277 passed, 7 skipped |
| `make test-web` | 264 passed |
| `next build` | passes |
| `code_hash()` | fe5dff08a865… (matches reports) |
| Client-name grep over staged tree | 0 hits |
| Secret-pattern scan | 0 hits |
| docs/media | 3.7 MB |
| Leftover containers | none |
| Load / free disk | ~3 / 12 GiB |

## DoD status
**Met:**
- 2: pages work on desktop and mobile;
- 3: strategies are live and the reasoning is visible;
- 5: latency is measured;
- 7: Lighthouse is ≥ 90;
- 9: no branding, the license is documented, no secrets;
- 10: all six docs are written.

**Partly met, needing local work in Phase 7:**
- **4:** re-run `make eval` from the clean commit to prove determinism.
- **5:** re-run the k6 load test on the current catalog.
- **1:** time a cold-cache `make up`.

**Needs the user's go-ahead:**
- **6:** CI green on GitHub needs a push.

**Disclosed deferral:**
- **8:** QA3-X06 is a major that stays deferred under the pre-registered rule.
