# Phase 3 QA: automated end-to-end suite

**Date:** 2026-12-30 · **Plan:** Phase 3, bullets 1–2 (Playwright on desktop and mobile, axe, visual
regression) · **Owner:** QA (e2e)

## How to run

```bash
make up && make seed            # the real compose stack
make e2e                        # every spec, desktop Chromium + Pixel 7, one worker
make e2e E2E_ARGS="--repeat-each=3"
make e2e WEB_PORT=53600 API_PORT=58600   # a stack on other host ports
```

`make e2e` points Playwright at `http://localhost:${WEB_PORT:-3000}` (`E2E_BASE_URL`) and seeds
sessions through `http://localhost:${API_PORT:-8000}` (`E2E_API_URL`). It always uses one worker:
the API rate-limits per client IP, and every worker shares the same IP.

Visual baselines live in `apps/web/e2e/__screenshots__/<platform>/<project>/` (14 PNGs, 468 KB).
Refresh them on purpose:
`pnpm -C apps/web exec playwright test visual.spec.ts --update-snapshots`.

## What is covered

Every spec runs on both projects (`desktop-chromium` and `mobile-chromium`, a Pixel 7 viewport
with touch) unless it says otherwise. No assertion depends on what a strategy picks: specs read
ids, `facet_id`, progress counts and request bodies from the real API's answers.

| Spec | What it proves |
|---|---|
| `full-flow.spec.ts` (Phase 2, kept) | Full journey: landing → 10 swipes → pairs → grid → recommendations ("why" popover) → profile mute → Lab switch → evaluation, with axe at each page |
| `happy-path.spec.ts` (Phase 1, kept) | Keyboard swipes (desktop), CDP touch swipes (mobile), refresh keeps the session, undo on the real API |
| `gestures.spec.ts` | Drag right / left / down sends exactly `like` / `dislike` / `skip` for the card on top (mouse on desktop, real touch events on mobile); a short slow drag snaps back and sends nothing; an upward drag never reacts |
| `keyboard.spec.ts` (desktop) | Every stage and page with the keyboard only: Tab to Start, arrows + U (undo), interstitials, B / N pairs, grid arrows + Space + digits + Enter, Y and W on a recommendation, `?` sheet, header links, Space / Enter on Mute, backtick Lab drawer, "Full Lab", radio arrows + Enter + confirm, footer Evaluation link, wordmark home. An init script counts trusted mouse and pointer events; the test asserts 0. The skip link is the first Tab stop and moves focus into `main` |
| `profile-recs.spec.ts` | Muting a facet: the live strip's refetch (the first request sent after the PATCH was confirmed), the API list and the recommendations page hold no item with that `facet_id`; unmuting brings it back. Boosting a facet ×2 raises its share of the top 24. Sessions get two separate tastes (likes from two categories, dislikes from a third); a single-facet default strategy is switched to C for this spec |
| `resume.spec.ts` | Refresh keeps the top card and the count (Stage 1), the same pair (Stage 2), the same nine pieces (Stage 3); `/s/{id}` routes to the current stage; a reacted recommendation is not offered again after a refresh (checked by item id); a mute survives a reload; a new tab offers "Resume where you left off" and lands on the same card |
| `lab.spec.ts` | Switch away and back: the PUT body, `previous_strategy`, `replayed_events > 0`, `GET /session`, and a reload all agree each way; Cancel sends nothing; a switch from the Lab drawer applies to the live stage |
| `network.spec.ts` | Every event attempt aborted → the card leaves, comes back after the 2 automatic retries (3 attempts), the toast says "That reaction didn't save. The connection dropped. Try again.", and "Try again" saves the same reaction (201, same item and verdict). A lost response is retried with the same Idempotency-Key and never shown. One 503 on an event is retried silently. 503 on the first selection shows "Couldn't load the next pair." and "Try again" recovers. Offline: the banner, disabled buttons, no request from the keyboard path, and reactions resume on reconnect. A failed profile edit rolls back with a toast and nothing reaches the server. A failed recommendation reaction offers "Try again" and then saves |
| `a11y.spec.ts` | axe (WCAG 2.0/2.1/2.2 A and AA tags; serious + critical fail) and "exactly one visible `<h1>` in `main`" on: landing, landing with resume, swipe, shortcut sheet, each of the 3 interstitials, pair, grid, grid with picks, recommendations, reacted recommendations + refresh nudge, why popover, profile, profile list view, muted facet, Lab page, Lab switch confirm, Lab drawer, evaluation (every disclosure open), 404, session gone, selection error, recommendations error, rollback toast, offline banner (plus the 503 and rollback states in `network.spec.ts`) |
| `visual.spec.ts` | `toHaveScreenshot` (viewport, CSS scale, animations off, ≤1% pixel ratio) of landing, swipe, pair, grid, recommendations, session gone, 404. Product photos and wall labels are masked; `e2e/visual.css` (screenshot-only) pins the few boxes that size themselves from the photo or the title |
| `layout.spec.ts` (Phase 2, kept) | UX2-01 / 02 / 04 / 05 / 08 / 09 / 14 layout regressions and the CSP |

## Bugs found and fixed (apps/web)

Each fix has a vitest regression in `apps/web/src/components/__tests__/phase3-qa.test.tsx`. Each
was mutation-checked: putting the old code back makes the test fail. The Playwright spec that
found it also passes now.

| id | found by | problem | fix |
|---|---|---|---|
| QA3-01 | `a11y.spec.ts` (one-`<h1>` check), `network.spec.ts` | Screens that are only a panel had no `<h1>`: the 404 page, "That session isn't available any more.", "Couldn't open your session.", "Couldn't load your profile.", and the Stage 1/2/3 load-failure, empty and session-full panels (the stage's own `<h1>` is not rendered in those states). Screen-reader users navigating by heading found nothing at level 1 | `ErrorPanel` / `EmptyState` / `SessionFullPanel` take `level` (default 2); whole-screen panels pass `level={1}`. Panels inside a page that keeps its own `<h1>` (the recommendations grid, profile sections) stay `<h2>` |
| QA3-02 | `a11y.spec.ts` (axe `scrollable-region-focusable`, serious) | The taste map's list view is a scroll box (`max-h-[32rem]`) that a keyboard user could not focus or scroll | The box is a named region ("Pieces you reacted to") with `tabIndex=0` and the plinth focus ring |
| QA3-03 | `a11y.spec.ts` (axe `label-content-name-mismatch`, serious) | A muted facet's toggle showed "Muted" but was named "Mute {label}" (WCAG 2.5.3 Label in Name) | The name starts with the visible word: "Mute {label}" / "Muted {label}" |
| QA3-04 | `layout.spec.ts` UX2-01 (failed once in the first full run) | Opening the profile right after a burst of requests from the same client got `429`; the profile showed "Couldn't load your profile. The server didn't respond." at once, although reading is safe to repeat and DESIGN.md 12 says a rate limit means "wait a few seconds" | The profile read and the live recommendations strip wait out `429` (Retry-After, capped at 5 s) and `503` up to twice, through the existing `withBusyRetry`, before showing the error |

## Run results

Final run: `make e2e WEB_PORT=53600 API_PORT=58600 E2E_ARGS="--repeat-each=3 --reporter=list"`
on the stack described below, after the last code change: **285 passed, 27 skipped, 0 failed in
13.2 min** (104 tests × 3 repetitions = 312; Playwright retries are 0 outside CI, so no test passed
on a retry). The 9 skips per repetition are device-specific tests on the other project (for example
the keyboard-only flow is desktop-only and the touch swipe mobile-only).

Earlier runs, kept for the record:

1. First full run (1 repetition): 89 passed, 2 failed, 9 skipped. The failures were QA3-04 (a 429
   on the profile read) and a visual mask whose width followed the title length (fixed in
   `visual.css`).
2. First `--repeat-each=3`: 283 passed, 2 failed, 27 skipped. Both failures were the same test
   matching a recommendation by title after a refresh; another item with an identical title was in
   the new list (see "Findings"). The test now compares item ids; that test alone then passed 10 of 10
   (`--repeat-each=5`, both projects).
3. A second `--repeat-each=3` was stopped after a Lab switch got `429` from the Lab's own rate bucket
   (burst 5, then 1/s, shared with the page's comparisons) when tests ran back to back. The page
   handled it as designed ("The Lab is busy; wait 1 second and try again"); the specs now wait it
   out and switch again, and assert that toast when it happens.

Unit tests: `pnpm -C apps/web test` 195 passed (185 before this phase, plus 10 in
`phase3-qa.test.tsx`). `pnpm -C apps/web lint` and `pnpm -C apps/web typecheck` clean.

## Findings outside apps/web (reported, not fixed here)

- **Pipeline: `make seed` rebuilds every hi-res variant on each run.** The `hires` stage key
  includes `file_fingerprint(abo_originals/manifest.jsonl)`, and the `originals` stage rewrites that
  manifest on every run (per-row `status` becomes `skipped` on reuse), so the key changes even when
  no image changed. Repro: run `make seed` twice on a full catalog; the second run creates a new
  `data/derived/hires/<key>/` and re-encodes 4,664 originals with `cpu_count - 1` (11) workers. With a second checkout's seed
  doing the same at once, the 1-minute load average on the 12-core M3 Pro reached 94. Because the
  manifest lives in the shared `data/raw/abo_originals/`, one checkout's seed also invalidates every
  other checkout's `hires` cache. This suite's stack was therefore seeded with `SEED_ORIGINALS=0`
  (256 px variants).
- **Catalog: 1,085 of 4,664 active items share their title with another item** (428 distinct
  titles; "12-inch Wall Clock" ×70, "Wall Planter" ×9, "Storage Basket" ×8), measured on the seeded
  database. Recommendation cards are named by their title, so identical neighbours are
  indistinguishable to screen-reader users, and a test that matched a card by title after a refresh
  failed intermittently (fixed in the test by matching item ids). Related to UX2-17 (near-duplicate
  threshold, Phase 3 pipeline / ML).
- **The served default strategy's profile is often a single facet for ordinary sessions.** With the
  seeding used by `layout.spec.ts` (mixed likes over 3 rounds of swipes and 16 pairs) both `hybrid`
  and `multifacet` return one facet; two facets appear only for clearly separate tastes (12 lamps +
  12 rugs liked). This is MLR-04-residual (C under-segments) seen from the product side.
- **`make help` does not list `e2e`:** its target regex is `^[a-zA-Z_-]+:` (no digits). The target
  works; the help line is not shown.

## Environment of the recorded runs

Clean copy of the tree: `HEAD` (ff63ba3) for services, packages, infra and docs, plus this phase's
`apps/web` working tree. Compose project `tg-p3e2e` (Postgres 55600, MinIO 59600/59601, API 58600,
web 53600), `make seed` with `SEED_ORIGINALS=0`: 4,664 items loaded (`[seed] done in 23.0s`, every
stage but `load` from cache). Served default strategy `hybrid`, embedding `hybrid`.
