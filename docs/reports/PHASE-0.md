# Phase 0 report: Discovery & architecture

Date: 2026-12-29 (Day 1). Status: **gate passed**.

## What was done

| Area | Output |
|---|---|
| Repo | Monorepo with a uv workspace (Python 3.12) and a pnpm workspace (Node 22). Makefile, pre-commit, CI skeleton (`.github/workflows/ci.yml`), docker-compose (Postgres 16 + pgvector, MinIO, api, web), MIT `LICENSE`. |
| ML interfaces (`packages/ml`) | Frozen `Strategy` protocol: `init_state`, `select_next`, `update`, `recommend`, `profile`, `diagnostics`. Typed events, including `undo`, `unmute_facet` and the non-evidence `served` event. Versioned JSON serialization with the RNG carried in the state. `CatalogView` with a fingerprint. Replay helpers. `RandomStrategy` as the reference implementation. |
| DB + API contracts | Alembic migration `0001_initial` (sessions, strategy_states with optimistic concurrency, append-only events with idempotency, embeddings with per-model HNSW). SQLAlchemy models. OpenAPI 3.1 draft (`docs/api/openapi.yaml`) for every `/v1` endpoint. Generated TS client with compile-time contract assertions. |
| ADRs | 0001 dataset · 0002 embedding models · 0003 vector store · 0004 posterior method · 0005 state persistence · 0006 real-time vs async · 0007 simulation ground truth · 0008 image storage · 0009 deployment target |
| Docs | `ARCHITECTURE.md`, `DESIGN.md`, `DATA_LICENSE.md`, `docs/data/abo_survey.md`, `DECISIONS_LOG.md` |

## Key decisions

- **Dataset:** Amazon Berkeley Objects, CC BY 4.0. The license was checked on the official dataset page.
  - The survey selects **6,440** furniture, lighting and decor items after dedupe and category caps.
  - That count comes before image filtering. Reproduce with `python3 -I scripts/survey/abo_survey.py data/raw/abo/listings/metadata`.
- **Embeddings:**
  - `google/siglip2-base-patch16-256` for semantics and style.
  - `facebook/dinov2-base` (CLS token) for visual structure.
  - A served `hybrid` that concatenates the two.
  - `laion/CLIP-ViT-B-32-laion2B-s34B-b79K` is held out for simulation ground truth only and is never served.
- **Vector search:** decided by measurement (ADR-0003), against the brief's assumption.
  - **Result:** exact numpy scoring in memory is faster than pgvector HNSW at every size tested.
  - **At 10k×768:** numpy p95 is 0.80 ms. HNSW at ef=100 is 3.03 ms with recall@50 of 0.635 on synthetic vectors.
  - **Setup:** pgvector stays the system of record, and HNSW stays for the similar-items endpoint and future scale.
- **Posterior:** Laplace approximation with Newton/IRLS under a Gaussian prior, refit from the full observation list.
  - That refit gives exact `remove_item`/`undo` and order invariance.
  - **Measured cost** at d=32/64/128 with 40 observations: p95 0.19 / 0.25 / 0.51 ms. Reproduce with `uv run python packages/ml/benchmarks/bench_laplace.py`.
- **Per-request budget** (synthetic benchmark, ADR-0006):
  - next-pair p95 is 9.34 ms against a 120 ms budget.
  - recommendations p95 is 1.11 ms against a 300 ms budget.
  - Reproduce with the commands in ADR-0006.
- **Replay:** every served selection is logged as a `served` event, which is also the impression log. Replaying the event log reproduces the state bit for bit, and a Hypothesis property test proves it.
- **Fair evaluation (ADR-0007):** simulated designers' hidden tastes come from ABO metadata attributes and the held-out CLIP model. Users whose taste lives in the served embedding spaces are reported separately as an upper bound.
- **Baseline `popularity`:** ABO has no popularity signal, so this baseline is a proxy, stated as such. It uses a cluster-density prior and blends in the centroid of likes once the user has liked something.
- **Deployment:** web on **Vercel Hobby** (your decision). The proposed API, DB and storage stack is Fly.io + Fly Managed Postgres + Cloudflare R2, at about $10.70/mo from list prices. No accounts are created until you approve.

## Evidence (re-run by the orchestrator before commit)

| Check | Result |
|---|---|
| `uv run ruff check .` / `ruff format --check .` | pass / 68 files formatted |
| `uv run mypy` (strict: ml, eval, api, alembic, benchmarks) | no issues in 25 files |
| `uv run pytest --cov=tastegraph_ml --cov=tastegraph_eval` | 238 passed, coverage 99.86% (gate 85%) |
| `pnpm -C packages/api-client typecheck`, `pnpm -C apps/web lint/test/build` | all pass |
| Alembic upgrade → downgrade → upgrade on pgvector:pg16 (verifier) | pass, `alembic check` clean |
| OpenAPI spec validation (verifier) | pass |
| Client-name grep over the repo | 0 hits |

## Review loop

- **First review:** an independent gate review found **19 issues** (1 blocker, 9 major, 9 minor). All 19 are fixed.
  - The blocker was the client's name in PLAN.md.
  - The majors included missing undo/unmute, replay that would not reproduce state, a mismatch over what `k` means for pairs, two evaluation-design flaws that would have made results meaningless, and an undefined baseline.
- **Second check:** an adversarial verifier found **6 more minors** (stale ADR text, OpenAPI examples showing image sizes the pipeline won't produce, and a few similar). All 6 are fixed. Gate: **pass**.

## Open risks / carried forward

1. **Image resolution:** ABO small images are at most 256 px.
   - **Phase 1 plan:** build an index of the 110 GB originals archive using HTTP range reads of its file headers, then fetch only the selected items' originals (expected to be far under 20 GB).
   - **Fallback:** design around ~320 CSS px cards.
2. **Image archive download:** it's in progress and keeps getting slowed by network timeouts. It resumes automatically.
3. **Real-data numbers are still TBD:** HNSW recall on real embeddings, embedding throughput on MPS, and the API process's memory. They get measured in Phases 1–2.
4. **Vercel Hobby terms:** they restrict use to personal, non-commercial projects. You accepted this.

## Next: Phase 1, vertical slice (Days 2–3)

Pipeline loads about 1k items → SigLIP embeddings → Rocchio strategy → API → swipe UI → recommendations.

Gate: `make up && make seed` works from a clean clone, and one Playwright happy-path test passes.
