# @tastegraph/web

Next.js 16 (App Router) front end for Tastegraph. TypeScript strict, Tailwind CSS v4 with the tokens
from `docs/DESIGN.md`, shadcn/ui primitives (re-skinned), Framer Motion, `next/font` (Albert Sans,
Newsreader, JetBrains Mono). All API types come from the generated `@tastegraph/api-client`.

## Routes (Phase 1 slice)

| Route | What it is |
|---|---|
| `/` | Landing: value proposition, "Start discovering" (anonymous session, no sign-up), salon hang from `/v1/catalog/map` (empty plinths until that endpoint exists) |
| `/s/{sessionId}/browse` | Stage 1 swipe deck. Keys ← dislike, → like, ↓ not sure, U / Ctrl+Z undo; drag or touch swipe; buttons |
| `/s/{sessionId}/recommendations` | Ranked grid with Like / Not for me / Save (feed events), "Why this?", Refresh list, Show 12 more |

The resume token lives in `localStorage` (`tastegraph.sessions.v1`), never in the URL; the session id
is in the URL, so a refresh resumes. Compare and Pick arrive in Phase 2; for now Browse leads to
recommendations when the API's `progress` says the swipe stage is complete.

## Configuration

| Variable | Default | Notes |
|---|---|---|
| `NEXT_PUBLIC_API_URL` | `http://localhost:8000` | Inlined at build time (Docker build arg) |
| `NEXT_PUBLIC_MEDIA_URL` | API URL | Base for root-relative image URLs only |
| `NEXT_PUBLIC_REPO_URL` | unset | When set, the footer links `DATA_LICENSE.md` there |

## Commands

```bash
source ~/.nvm/nvm.sh && nvm use 22
pnpm -C apps/web dev            # http://localhost:3000 (needs the API on :8000)
pnpm -C apps/web mock-api       # schema-typed mock API on :8100 (MOCK_API_PORT)
pnpm -C apps/web test           # vitest + Testing Library, MSW handlers typed from the OpenAPI paths
pnpm -C apps/web lint
pnpm -C apps/web typecheck
pnpm -C apps/web build          # standalone output for infra/docker/web/Dockerfile
pnpm -C apps/web e2e            # Playwright against http://localhost:3000 (make up && make seed)
pnpm -C apps/web e2e:mock       # Playwright against the mock API (starts mock + next dev on :3100)
```

`E2E_BASE_URL` overrides the Playwright target and `E2E_API_URL` the API that specs seed sessions
through (default `http://localhost:8000`). From the repo root, `make e2e` runs the suite against the
running compose stack, following `WEB_PORT` / `API_PORT`; pass extra flags with
`E2E_ARGS="--repeat-each=3"`. Browsers: `pnpm -C apps/web exec playwright install chromium`.

The Phase 3 suite (`docs/qa/phase3/e2e/README.md`) covers the full journey, swipe gestures, a
keyboard-only flow, profile edits against the recommendations, resume after refresh, the Lab
switch, network failures, axe on every page and state, and visual baselines
(`e2e/__screenshots__/`; refresh them on purpose with `--update-snapshots`). Run it with one worker
on the real stack: the API rate-limits per client IP.

## Tests and mocks

`src/test/fake-backend.ts` is an in-memory stand-in for the `/v1` contract (typed by the generated
schema). Vitest serves it through MSW (`src/test/msw/handlers.ts`, `openapi-msw`), and
`e2e/mock-api.mts` serves it over HTTP for frontend-only Playwright runs. Its ranking is a trivial
category match and says nothing about the real strategies.
