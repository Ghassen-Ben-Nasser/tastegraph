# Tastegraph — Build Plan (full brief, ~2 weeks)

Source brief: the original build brief (kept outside the repo). This plan implements it in full: all phases, gates and the Definition of Done.
Start: 2026-12-29 (Day 1). Target: demo-ready on Day 12, with Days 13–14 as buffer and video recording.

Machine: Apple M3 Pro, 36 GiB RAM (`sysctl -n hw.memsize` -> 38654705664 bytes), 44 GiB free on the data volume (`df -h /System/Volumes/Data` -> 90% used, 44Gi avail; measured 2026-12-29 after the ABO metadata download, image archive still downloading). Docker up, uv / pnpm / gh present.
Embeddings run locally on MPS. No GPU rental needed.

---

## Timeline at a glance

| Day | Phase | Main output | Gate evidence |
|---|---|---|---|
| 1 | 0 — Discovery & architecture | Monorepo scaffold, ADRs 0001–0009, frozen interfaces, DESIGN.md, dataset download started | ADRs committed; `Strategy` protocol + DB schema + OpenAPI draft frozen |
| 2–3 | 1 — Vertical slice | 1k items → SigLIP → Strategy A → API → swipe UI → recs | `make up` from clean clone; 1 Playwright happy path green |
| 4–7 | 2 — Full build (parallel worktrees) | All strategies, full pipeline, eval harness, all pages, Lab, instrumentation | Unit/property/E2E green; `make eval` produces real `report.json` |
| 8 | 3 — QA | Playwright matrix, axe, visual snapshots, exploratory browser QA, Lighthouse, load test | `docs/qa/` defect list triaged |
| 8–9 | 4 — Independent reviews (×4, parallel) | Correctness/arch, security, ML methodology, UX | `docs/review/findings.md` |
| 9–10 | 5 — Fix loop | Blockers/majors fixed, each with a regression test | QA re-run green; reviewers re-check diffs |
| 11 | 6 — Polish & docs | README, EVALUATION, WALKTHROUGH_SCRIPT, RUNBOOK, PROPOSAL_NOTES | All docs use only real numbers + reproduce commands |
| 12 | 7 — Deployment prep (+ deploy on approval) | Prod build, deploy configs, env docs | Prod-mode stack runs locally; deploy after explicit OK |
| 13–14 | Buffer + video | You record the walkthrough; proposal sent | — |

---

## Phase 0 — Day 1: Discovery & architecture

**Orchestrator + Architect agent**

- `git init`, monorepo layout per brief §2.1, `Makefile` skeleton (`up`, `seed`, `eval`, `test`, `lint`), uv workspace, pnpm workspace, pre-commit (ruff, eslint).
- **Dataset**: verify the Amazon Berkeley Objects (ABO) license myself (expected CC BY 4.0) → `DATA_LICENSE.md`. Start the download in the background: `abo-listings` metadata + `abo-images-small` (~3 GB). Filter to furniture/lighting/decor product types.
- **ADRs** (`docs/adr/`):
  1. Dataset choice + license
  2. Embedding models (SigLIP + DINOv2, versions, normalization, hybrid)
  3. Vector store (pgvector HNSW vs in-memory brute force: **measured**, not argued)
  4. Posterior method (Laplace on Bradley–Terry/logistic in PCA-reduced space; dims chosen by ablation)
  5. State persistence (JSONB + schema version + optimistic concurrency)
  6. Real-time vs async split (offline embed/UMAP/medoids; in-process posterior; numbers filled in Phase 2)
  7. Simulation ground truth (see the eval design below)
  8. Image storage (local → MinIO in compose → S3/R2 + CDN in prod)
  9. Deployment target (draft options; final choice needs your OK)
- **Frozen interfaces**: `packages/ml` `Strategy` protocol + `State`/`InteractionEvent`/`Selection`/`TasteProfile` types (RNG is carried in state for determinism); SQL schema (`items`, `embeddings` with model+version, `sessions`, `strategy_state`, `events`); OpenAPI `/v1` draft.
- `docs/DESIGN.md`: visual direction (gallery-like, image-first, type scale, palette, motion rules, reduced-motion).
- `docs/DECISIONS_LOG.md` started.

**Gate**: ADRs + interfaces committed. Status report to you.

---

## Phase 1 — Days 2–3: Vertical slice

Parallel agents in git worktrees, each with a self-contained brief:

| Agent | Owns | Slice deliverable |
|---|---|---|
| Data/Pipeline | `services/pipeline` | Typer CLI: ingest 1k ABO items → basic clean → SigLIP embeddings → thumbnails (AVIF/WebP + blur hash) → load Postgres/pgvector |
| ML | `packages/ml` | Random baseline + Strategy A (Rocchio + MMR), first Hypothesis tests |
| Backend | `services/api`, `packages/api-client` | Session create/resume, next items, post event (idempotency key), recommendations; OpenAPI → generated TS client |
| Frontend | `apps/web` | Landing + SwipeDeck (keyboard/touch/buttons) + recommendations grid, using generated client |
| QA | `apps/web/e2e` | Docker compose (Postgres+pgvector, MinIO, API, web) + 1 Playwright happy path |

**Gate**: fresh clone → `make up && make seed` → swipe → recommendations; Playwright green. I run it myself before accepting.

---

## Phase 2 — Days 4–7: Full build

### Data/Pipeline (Days 4–5)
- Scale to 3k–10k items. Cleaning, each step logged with counts and thresholds into `docs/data_report.md`:
  - broken / low-res removal
  - perceptual-hash + embedding-cosine near-dup removal
  - zero-shot non-furniture / non-product-shot filter (thresholds reported, sample rejects saved)
  - category balance report + caps
  - metadata normalization (category, material, color)
- DINOv2 embeddings + hybrid; version column + backfill job.
- UMAP 2D, k-medoids coverage set, PCA bases per model.

### ML (Days 4–6)
- Baseline 1 (popularity/centroid), **B** (Bayesian Bradley–Terry/logistic, Laplace, EIG pair selection, Thompson recs, handles like/dislike/skip/both/neither), **C** (multi-facet mixture, penalized K growth, slot allocation + wildcard slots), **Hybrid** (coverage → B pairs → C facets).
- Every selection returns reasoning strings. State serializable + versioned.
- Hypothesis property tests: order invariance where expected, likes move the vector toward the item, probabilities in [0,1], serialization round-trip, seed determinism. Coverage ≥ 85%; mypy --strict.
- Stretch only if Day 6 is on track: LinUCB.

### Eval (Days 4–7)
- Simulated designers: unimodal, multi-modal (2–3 centroids), text-persona, noisy (5–20% flips), fatigued, drifting; logistic response model.
- **Ground truth independence**: hidden tastes are defined in a space no tested strategy runs in (metadata attributes + a held-out third embedding model), plus in-space users reported separately as an upper bound. This keeps the SigLIP vs DINOv2 comparison fair.
- Metrics: P@10, NDCG@10, held-out pairwise AUC, interactions-to-threshold, intra-list diversity, coverage, facet recovery (Hungarian matching), latency p50/p95.
- Protocol: ≥50 users/type × ≥5 seeds, 95% CIs, budgets 5/10/20/30/40, tuning vs eval users split. Ablations: embedding, PCA dim, exploration rate.
- Outputs: `docs/eval/report.json`, charts (SVG/PNG), `docs/EVALUATION.md` draft. `make eval` deterministic; `make eval-smoke` for CI.

### Backend (Days 4–6)
- All `/v1` endpoints: profile get/edit (remove item, mute/boost facet, exploration slider), explanation, Lab state, health/readiness, `/metrics`.
- Append-only `events` table, structured JSON logs + request ids, Prometheus histograms per endpoint/strategy, rate limiting, strict CORS, optimistic concurrency on state.
- Live strategy switch for Lab mode.

### Frontend (Days 4–7)
- PairChooser (both/neither), PickGrid (wildcard tags), StageProgress, TasteMap (canvas/WebGL, zoom, hover thumbs), FacetCard (editable), RecommendationGrid with "why" popovers + continued feedback, LabPanel (algorithm switch, posterior state, selection reasoning, latency), Evaluation page from `report.json`.
- Prefetch next 2–3 images, optimistic UI with rollback, undo last swipe, designed empty/loading/error states, dwell-time capture.
- License attribution footer. Vitest + Testing Library.

**Gate (end Day 7)**: all tests green, real eval report, status report with the first real numbers. This is the earliest "credible version."

---

## Phase 3 — Day 8: QA
- Playwright: desktop Chromium + mobile viewport. Full journey, swipe gestures, keyboard-only flow, profile edit → recs change, refresh resumes, Lab switch, network-failure scenario.
- axe on every page; visual regression snapshots of key screens.
- Exploratory QA in a real browser (Claude in Chrome): jank, layout shift, copy, focus order. Screenshots/GIFs → `docs/qa/`.
- Lighthouse desktop (≥90 perf/a11y/best practices); Locust/k6 50 concurrent sessions → `docs/perf.md`.

## Phase 4 — Days 8–9: Independent reviews (4 parallel agents, given code not conclusions)
1. Correctness & architecture 2. Security 3. ML methodology (leakage, unfair baselines, cherry-picking, stats) 4. UX/design critique of the running app → `docs/review/findings.md` with severities.

## Phase 5 — Days 9–10: Fix loop
- Fixer agent: each fix references a finding id + adds a regression test. QA re-runs; reviewers re-check changed areas. Loop until gates pass; minors fixed or deferred with a reason.

## Phase 6 — Day 11: Polish & documentation
- README (screenshots/GIF, quickstart, architecture diagram, results table with reproduce commands), ARCHITECTURE, EVALUATION final, RUNBOOK, WALKTHROUGH_SCRIPT (6–8 min, timestamped), PROPOSAL_NOTES (5-bullet summary, results table, surprises, "with your real catalog", both screening answers).
- CI (`.github/workflows/ci.yml`) green: lint, types, unit, property, build, E2E vs compose, eval smoke.

## Phase 7 — Day 12: Deployment prep
- Multi-stage Dockerfiles (non-root, healthchecks), prod-mode local run, env var docs, deploy templates (Vercel web + API host + managed Postgres + R2/S3).
- **Stop and ask** before creating accounts, pushing to GitHub or deploying.

## Days 13–14: Buffer
- Slack for slipped work, final re-run of `make eval` + CI, you record the video, proposal sent with real numbers.

---

## Operating rules
- Developer agents work in git worktrees; I integrate and verify every "done" claim by running commands myself.
- Conventional commits, `main` stays green.
- Every number in docs/UI comes from a committed harness run, with its command.
- Status report to you at each gate: done / evidence / next / risks.

## Decisions I need from you
1. **Dataset**: OK to download ABO metadata + small images (~3 GB, expected CC BY 4.0; I verify before use)?
2. **Hosting target** for Day 12 (free tiers only, or a small monthly cost OK?). Not needed until Day 12, but it affects configs written on Day 1.
3. **GitHub**: repo name and public/private, for when we push (only on your go-ahead).

## Risks
| Risk | Mitigation |
|---|---|
| ABO image quality (lifestyle shots, multiple angles) | Zero-shot product-shot filter + main-image only; reported in the data report |
| Eval results unflattering for the "expected winner" | Report honestly; it's walkthrough material |
| Disk nearly full (`df -h /System/Volumes/Data`: 90% used, 44Gi free on 2026-12-29) | ABO small images only; thumbnails generated once; no full-res set |
| Job may be filled before Day 12 | Phase 2 gate (Day 7) gives a credible, honest version early |
