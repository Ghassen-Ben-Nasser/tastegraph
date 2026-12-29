# Decisions log

A running record of surprises, trade-offs and small decisions too minor for an ADR. It feeds the
"what surprised me" part of the walkthrough. Newest entries at the bottom. Every number here
comes from a command that was actually run (the command is included) or is marked TBD.

## 2026-12-29 — Day 1 (Phase 0)

- **Monorepo tooling.** One uv workspace at the repo root (members `packages/ml`, `packages/eval`,
  `services/api`, `services/pipeline`; root is a virtual project with `package = false`) and one
  pnpm workspace (`apps/web`, `packages/api-client`). Rationale: a single lockfile per language,
  and one `uv sync` / `pnpm install` from a clean clone.
- **Shared Python config at the root.** ruff (line length 100) and mypy config live in the root
  `pyproject.toml` so every package is linted and type-checked the same way. mypy `--strict`
  covers `ml`, `eval` and `api`; the pipeline is checked with relaxed settings, because the brief
  only requires strict mode for the first three.
- **pytest `--import-mode=importlib`.** Each package has a `tests/test_smoke.py`. With the default
  import mode, same-named test modules in different packages collide when run from the root.
- **Next.js version surprise.** `create-next-app@16.5.3` generated a Turbopack-first config with
  `cacheComponents`, the `@tailwindcss/turbopack` loader, and an `AGENTS.md` that says this Next.js
  differs from older conventions. We keep the generated defaults and read the bundled docs in
  `node_modules/next/dist/docs/` before building UI.
- **No Google Fonts on Day 1.** The `next/font/google` Geist import was removed so that
  `next build` works without network access (CI, Docker). Typography is chosen in `docs/DESIGN.md`
  and will be self-hosted.
- **API dependencies.** The DB layer written in parallel imports SQLAlchemy, asyncpg, Alembic and
  pgvector, so those were added to `services/api` dependencies so that `mypy --strict` resolves
  them.
- **Node 22 LTS is the frozen web runtime.** vitest 5 and jsdom 31 need it, so `.nvmrc` says 22
  and `package.json` has `engines.node >= 22.12`. Surprise: the machine's default nvm alias is
  still Node 20 (`node --version` in a fresh shell printed v20.20.2 on 2026-12-29), so every
  shell needs `nvm use 22` (or `nvm alias default 22`) before `pnpm`. The README quickstart says
  so.
- **Challenged assumption: "ANN retrieval in pgvector" on the request path.** The brief puts
  retrieval in pgvector. ADR-0003 measured that exact numpy scoring over the whole catalog is
  fast enough at this scale and that every strategy needs whole-catalog scores, which an HNSW
  top-k cannot give. Accepted deviation: pgvector is the system of record and serves HNSW for
  similar-items queries and the scale-out path; the hot path scores in-process with numpy
  (ADR-0003, numbers and commands there).
- **Phase 0 review fixes, before the interface freeze.**
  - Undo and unmute: the frozen vocabulary gains `unmute_facet(facet_id)` and
    `undo(target_seq)`. Undo is an ordinary `update` input: the state keeps its observation list
    (`InteractionLedger.history`) and refits without the target, which is exact because ADR-0004
    refits from the full list anyway. The old "reversible with a boost of 1.0" claim was wrong
    (boost multiplies) and is gone.
  - Exact replay: a non-evidence `served` event is logged whenever the API serves a selection or
    a page of recommendations (it doubles as the impression log). Applying it re-keys the RNG to
    `RngState.for_served(seed, seq)`, and `select_next` / `recommend` may change only the RNG, so
    replaying the full log reproduces the live state bit-for-bit. A Hypothesis property test
    (`packages/ml/tests/test_replay.py`) checks this for `RandomStrategy`. The first review draft
    had weakened the claim to "evidence only"; logging `served` made the strong claim true.
  - Facet ids are strategy-specific. A facet edit naming an unknown facet is a no-op in `update`
    (never raises), so a Lab switch can replay any log into any strategy. The API still rejects
    unknown facets of the *active* strategy with 422 before appending a live edit.
  - Surprise: a Postgres CHECK that evaluates to NULL passes. The first `mode_matches_kind` CHECK
    accepted a `served` row without a mode, and also a `swipe` row with a NULL mode.
    `scripts/bench/schema_checks.py` caught it; explicit `mode IS NOT NULL` terms fix it.
    Migration `0001_initial` was edited in place, because nothing had been released.
  - Pair-mode `k` counts pairs everywhere (ML and OpenAPI; default 1, at most 3).
  - `Strategy.diagnostics(state)` feeds `LabState.state_summary`. `SelectedItem` has `slot`
    (`SelectionSlot` StrEnum) and `facet_id`, matching the OpenAPI schema. `Session` and
    `Selection` carry per-stage targets (`progress`; defaults 10 / 12 / 1, server-configurable).
  - `popularity` keeps its name but is defined as a proxy: ABO has no popularity signal, so it is
    a cluster-size (embedding-density) prior plus a centroid-of-likes re-rank (ADR-0004
    amendment).
  - `CatalogView` gains `projection_version`, and the fingerprint covers it and the PCA
    coordinates, so a re-fitted basis cannot load an old `bayes_bt` posterior. `hybrid` is a
    served embedding space (OpenAPI `EmbeddingModelName`).
  - ADR-0007: G1 users had a percentile threshold that made most simulated likes noise, and
    facet recovery used a Jaccard capped near 0.05. Both are replaced before any results exist.
  - ABO small images are 256 px max. Phase 1 designs for that; ADR-0008 records an investigation
    item (index the originals tar with HTTP range requests over its 512-byte headers and fetch
    only the selected items' originals).
  - The ADR-0005 DB measurements were re-run from committed scripts (`scripts/bench/schema_checks.py`,
    `scripts/bench/state_persistence_bench.py`) after the migration change. Earlier and
    scratch-run numbers were dropped.
  - Env vars: everything server-side uses the `TASTEGRAPH_` prefix (`TASTEGRAPH_DATABASE_URL`,
    `TASTEGRAPH_S3_*`). `NEXT_PUBLIC_API_URL` is a web build argument, because Next.js inlines
    `NEXT_PUBLIC_*` at build time.
  - Source code license: MIT (`LICENSE`). `packages/api-client/src/schema.d.ts` is generated from
    `docs/api/openapi.yaml`, so `tsc` checks the frozen contract.
