# Phase 4 report: independent reviews

**Date:** 2026-12-30 · **Plan days:** 8–9 · **Status:** done. Findings are in `docs/review/findings.md`.

## Method
- Four independent reviewers covered the whole codebase: correctness/architecture, security, ML/eval methodology, and UX of the running app. The UX reviewer drove the app in Claude in Chrome plus Playwright on mobile.
- Each was told **not** to read the builders' reports, reviews or QA notes before forming findings: they got the code, not the conclusions.
- An adversarial verifier per reviewer then tried to refute every finding by reproducing it.

## Result
- 36 raw findings: **35 confirmed by reproduction, 1 refuted**. After merging duplicates, **33 remain: 15 major, 18 minor**, no blockers.
- By owner: web 11, ml-eval 10, api 8, docs-infra 4.
- Main themes among the majors:
  - **Robustness of catalog versioning (api).** A re-embed or re-seed leaves older sessions answering 503 (COR-01/02). The Lab's "active" list is not the list that was served (COR-03). Strategy compute runs on the event loop, which is a DoS vector (SEC-P4-01).
  - **Evaluation methodology (ml-eval):**
    - metrics are computed at diversity 0, not the served value (COR-04);
    - the headline is read at a single budget, although A leads earlier (P4-ML-01);
    - the relevant sets are dominated by one category (P4-ML-02);
    - A was never tuned (P4-ML-03);
    - the tuning listed in ADR-0007 was never run (P4-ML-04);
    - one Evaluation-page sentence is wrong for a paired design (P4-ML-05).
  - **CI (docs-infra):** eval-smoke and the Playwright compose job are still TODO, and the pipeline DB tests never run in CI (COR-05).
  - **Demo content and UX:**
    - 70 copies of "12-inch Wall Clock", one of them an onboarding medoid (UX4-01);
    - the stage interstitials repeat the same 4 items (UX4-03);
    - lighting dominates B's profile after mixed likes (UX4-04);
    - the remove button covers mobile thumbnails (UX4-07).

## Next: Phase 5
Fix everything in one loop:
- the catalog revision deferred from Phase 3 (QA3-X01/X02 + UX4-01);
- the evaluation-method changes, pre-registered before a **fresh** tuning and evaluation run;
- API robustness, web fixes and CI.

The reviewers then re-check the changed areas.
