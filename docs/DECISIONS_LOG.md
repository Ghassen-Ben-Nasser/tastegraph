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

## 2026-12-29 — Phase 1 review fixes

The full finding table, with the regression test for each fix, is in
`docs/review/phase1-findings.md`.

- **`popularity` prior is a cluster round robin (ML-1).** Before the first like, the old tie-break
  served every item of the largest cluster first, so the baseline walked one cluster. It now
  serves each cluster's most typical item, largest cluster first, then every cluster's second
  item (ADR-0004 implementation notes).
- **Pairs are relative evidence in `rocchio_mmr` (ML-2).** A strict left/right outcome adds
  `c*(x_win - x_lose)` with `c = pair_weight_total = 1.0` and never counts as a like. Surprise:
  with `beta = 1` and `gamma = 0.25`, the old ±0.5 split made a pair about 80 % "like the
  winner". The state `SCHEMA_VERSION` is now 2, and the API rebuilds old snapshots from the log.
- **Server key namespaces (C6, SEC-05).** Served keys are `served:<uuid4>:<seq>`, no longer built
  from the client-suppliable request id. Client keys may not start with `served:` or `edit:`
  (ADR-0005 amendment).
- **`PATCH /v1/sessions/{id}/profile` is implemented (C2)**, a Phase 2 item brought forward
  because the deck's "Undo" called it and every undo failed. The OpenAPI operation was already
  in the frozen contract, so no contract change.
- **Unknown sessions are 401 (SEC-07)**, the same as a wrong token.
- **Proxy trust is a hop count (SEC-03).** `TASTEGRAPH_TRUSTED_PROXY_HOPS` (default 0) replaces
  `TASTEGRAPH_TRUST_FORWARDED_FOR`. The old flag used the leftmost `X-Forwarded-For` entry,
  which the client controls, so rotating it escaped the rate limit. uvicorn `proxy_headers` is
  off.
- **Request size and concurrency limits (SEC-02, SEC-04).** Bodies over `MAX_BODY_BYTES`
  (64 KiB) are 413 before parsing; `POST /v1/sessions` has a stricter bucket (0.5/s, burst 30);
  uvicorn `limit_concurrency` is 200.
- **GET retry budget (C3).** State-serving GETs retry 7 times with jittered backoff. The
  regression test (16 rounds of 3 POSTs + 5 GETs on one session) failed in 1 of 3 to 2 of 4 runs
  with the old budget and no backoff, and passed 10 of 10 runs with the new one
  (`uv run pytest services/api/tests/test_review_fixes.py -k c3`, run on 2026-12-29).
- **Compose binds to 127.0.0.1 and pins images by digest (SEC-01).** `BIND_ADDR` overrides it.
  MinIO is pinned to `RELEASE.2025-09-07T16-13-09Z`, the image already in the local cache.
- **ABO archives are checked by SHA-256 (SEC-10).** The hashes in `infra/scripts/seed.sh` came
  from `shasum -a 256` over the size-verified archives in `data/raw/abo` (8.5 s for 3.3 GB).

## 2026-12-29 — Phase 2: evaluation harness (`packages/eval`)

- **Eval bundle format v1 is owned by `tastegraph_eval.bundle`.** It is the shared contract
  with the data pipeline: `bundle.npz` + `attributes.json` + `manifest.json` under
  `data/derived/eval_bundle/<projection_version>/`. Additive optional arrays: `reduced_<space>`,
  `medoid_indices`, `umap_xy` (what the API serves) and `persona_text_emb`, the CLIP text
  embeddings of the 40 committed persona prompts in `packages/eval/configs/personas.toml`. No
  frozen interface changed.
- **`report.json` is the served file, and `results.json` is an identical copy.** The brief and
  OpenAPI name `docs/eval/report.json`; the Phase 2 task named `results.json`. Both are written.
  The detailed schema (`docs/eval/SCHEMA.md`, `schema_version` 1) lives under the existing
  `EvalReport` (`additionalProperties: true`, and the provenance fields are top level), so the
  OpenAPI file did not change.
- **Surprise: seen-item exclusion makes NDCG fall with more interactions.** Every strategy
  excludes seen items from `recommend` by product design. On a 300-item synthetic catalog,
  Rocchio's in-space NDCG@24 went down as the session went on (the relevant top 5% is 15 items,
  and the session shows them). The fix is in the metric, not the strategies: the ideal DCG is
  computed over the items not yet seen in that session. The smoke config also moved to a
  1,500-item synthetic bundle (ADR-0007, "Implementation").
- **Gate failures do not fail `make eval`.** The report records `pass` / `fail` / `skipped`,
  and `--strict-gates` turns a failure into exit code 1 for CI if wanted. A crashed session
  always fails the command, and crashed sessions are listed in `errors`.

## 2026-12-29 — Phase 2: API completion (`services/api`)

- **Every OpenAPI path is served.** This covers pair / grid `next` and events, stage
  orchestration, multi-facet profile edits, explanation, Lab state, the strategy switch, the
  catalog map and the eval report. `test_openapi_equivalence` now also asserts that the set of
  draft operations equals the set of implemented operations.
- **Additive interface changes** (ADR-0005, amendment "Phase 2"):
  - `POST /v1/sessions/{id}/lab` for the side-by-side strategy comparison.
  - `Explanation.score_parts`.
  - `CatalogMap.thumbnail_urls` / `clusters` + `ClusterSummary`.
  - `304` on `/v1/eval/report`.
  - Problem types `session-event-limit` and `not-served`.
  - There is no migration `0002`.
- **The default strategy is `hybrid`.** If it is missing, the fallback is `rocchio_mmr`, then
  `random`, with a warning, never a crash.
- **SEC-04.**
  - The per-session log cap is 2,000 rows (422 problem).
  - `tastegraph-api-purge` purges sessions idle for more than `RETENTION_IDLE_DAYS` (30).
- **Pair and grid events must answer a served selection, once.** The check reads the log's
  `served` rows, not only the pending selection, so every pair of a `k>1` selection can be
  answered.
- **Surprise: the strategy switch deadlocked under concurrency.**
  - Cause: `SELECT … FOR UPDATE` on `sessions` conflicts with the FK `KEY SHARE` lock that
    event inserts hold.
  - Fix: `FOR NO KEY UPDATE`.
  - A second race could also lose an update: a writer that had read the session before a
    switch committed into the old strategy's state. The writer's session touch now requires
    the strategy to be unchanged.
  - Found by `test_concurrent_switches_and_events_keep_the_log_replayable`, which passes 6 of
    6 runs after the fix.
- **The eval report path is `docs/eval/report.json`.** Compose mounts `docs/eval`
  read-only and sets `TASTEGRAPH_EVAL_REPORT_PATH`. `results.json` is the fallback when the
  path is unset.

## 2026-12-29 — Phase 2: strategies B, C and hybrid (`packages/ml`)

The details and measurements are in ADR-0004 "Implementation (Phase 2)" and "Phase 2 measurements".

- **Registered names: `bayes_bt`, `multifacet`, `hybrid`.** These are the frozen `STRATEGY_NAMES` and OpenAPI `StrategyName` values. The C module file is `multi_facet.py`, but the strategy name has no underscore. All six canonical strategies are now implemented. No frozen interface changed: there are no new event kinds or OpenAPI fields, and no migration.
- **Grid unpicked = "picked ≻ unpicked" comparisons at 0.25.** This is the ADR-0004 ablation alternative, made the default. Unary weak negatives remain for grids with no pick and behind `grid_pairwise=False`.
- **B's state persists the observation list only.** `ŵ` and the Cholesky factor are derived lazily, which departs from the ADR text. A refit is cheaper than decoding the arrays, and a stale cache is impossible.
- **Recommendations rank by posterior mean, not a Thompson draw**, with MMR and a slider-controlled share of Thompson wildcards. A sampled ranking would re-shuffle on every load.
- **EIG uses 32 Gauss–Hermite nodes.** The measured error is below 1e-3 bits for `sd ≤ 4`, at 0.7 ms per 48-row shortlist.
- **C's facet ids are a hash of the founding item**, so they are stable while evidence is appended. Removing the founder dissolves the facet.
- **Surprise (Hypothesis):** the ledger drops a pair outright when either item was removed earlier, but the first evidence fold kept the surviving item's "both" row. The fold now mirrors the ledger.
- **ML-8 stays deferred.** The load average was 9.6–48 during this work.

## 2026-12-29 — Phase 2: data pipeline (`services/pipeline`)

The numbers and commands are in [docs/data/pipeline_report.md](data/pipeline_report.md) and in
the measurement sections of ADR-0001, ADR-0002 and ADR-0008.

- **The served catalog is the whole capped catalog.** `make seed` defaults to `SEED_LIMIT=0`, and
  `SEED_LIMIT=N` still takes a balanced slice. Result: 6,440 candidates → **4,872** kept.
  - The Phase 1 brief expected about 5.6k kept items, but that figure predates the variant
    collapse below, which removes 942 more.
- **Hybrid is the served default.** The hybrid is `[√w·SigLIP ; √(1−w)·DINOv2]`, re-normalised,
  1,536-d, with `w = 0.5`.
  - `w = 0.5` holds until the ADR-0002 ablation on tuning users picks `w`.
  - Pairwise cosine std: DINOv2 0.1476, SigLIP 0.0803. So at `w = 0.5` the ranking leans
    towards DINOv2, and a spread-matched weight would be about `w = 0.65`.
  - The API must run with `TASTEGRAPH_DEFAULT_EMBEDDING=hybrid`. That setting belongs to the
    API; its code default is still `siglip2-base`.
- **The held-out CLIP is embedded but never served.** CLIP B/32 has its own spec with
  `served = False`. The load stage refuses it, so it goes into the eval bundle only, together
  with the 40 persona prompts embedded by its text tower.
- **The pipeline depends on `tastegraph-eval`.** The eval bundle is written with
  `tastegraph_eval.bundle.write_bundle`, and the personas come from
  `tastegraph_eval.personas.load_personas`. The eval package owns that format, so the pipeline
  does not keep a second writer.
- **ML-4: leader dedupe replaces union-find.** On the same duplicate relation, union-find would
  remove 1,756 items, through components of up to 62 items. The leader pass removes 1,523, and
  every removal has a direct duplicate among the kept items.
- **UX-08: colour and size variants collapse.** Two items are variants when they have the same
  canonical brand, the same display-title key and a SigLIP cosine ≥ 0.92.
  - The threshold comes from contact sheets. The 0.92–0.95 band was all variants; 0.88–0.92
    mixed in distinct Solimo clock designs.
  - Titles v2 changed 1,101 of 6,440 titles.
- **ML-6: the zero-shot score is a class-mean logit.** A kind's logit is the mean of its prompts'
  logits, then `p_non_product = sigmoid(max non-product kind − max(product, room scene))`. It no
  longer grows with the number of prompts.
  - **Surprise:** the first version counted room scenes as non-product. Its ≥ 0.9 band was mostly
    real sofas and beds photographed in a room. The prompts were rewritten (option grid,
    placeholder, logo, dimension drawing, swatch), and room scenes now count on the product
    side.
- **Flat-graphic categories are exempt from the non-product filter.** These are wall art, frames
  and clocks. Zero-shot cannot tell a print from a placeholder, and most of their high scores
  were real products.
  - The threshold is 0.95: 45 removals, all option grids, placeholders and logos. 23 items in
    flat-graphic categories were above it and were kept.
- **UX-09: lifestyle photos are tagged, not filtered.** Each item gets
  `photo_kind ∈ {studio_white, studio_tinted, lifestyle}`.
  - `lifestyle` means `p_scene ≥ 0.3`. The contact sheets show room shots down to 0.3 and studio
    cut-outs below it.
  - Only `studio_white` items can be k-medoids medoids, so the onboarding cards are clean
    cut-outs: 3,342 eligible items out of 4,872.
  - The tag is stored in `items.attributes.photo`. That is additive JSONB, with no schema change.
  - Filtering was rejected because lifestyle shots are real products. 513 of the kept items are
    lifestyle shots, and rugs are often shot on a floor.
- **C7: one active projection version per model.** Activation deactivates every other active
  projection of the same `(model, kind)` across model versions, in the same transaction. The
  API can then rely on `is_active` alone and never needs `created_at`.
  - `tastegraph-pipeline activate <version>` is the rollback.
- **SEC-09 was relaxed for image ids.** The Phase 1 fix applied the item-id pattern to image ids
  as well. That silently dropped 17,226 listings whose ABO image ids contain `+`: 111 items of
  the capped catalog.
  - Image ids now have their own allow-list, `[A-Za-z0-9+_-]{1,64}`. The ingest funnel matches
  the survey again.
  - **Surprise:** a security fix changed the dataset, and no test or count flagged it until the
    funnel was compared to the survey.
- **UX-13: the blur placeholder is a 12 px lossless WebP.** Phase 1 used 16 px q40 lossy, which
  showed chroma noise. The p50 is now 241 bytes (345 characters) on a 400-image sample.
- **Hi-res widths are 512 and 1024, with 256 kept as the fallback.** This is an ADR-0008
  amendment, which listed 320/640/1024.
  - Originals stay opt-in: `SEED_ORIGINALS=1`.
  - A disk guard requires ≥ 5 GiB free after the projected download plus variants.
- **Per-model vector cache.** The embed stage caches each model's vectors by spec, embedder code
  and images stage. Retuning prompts took 7.3 s instead of about 8 minutes for three networks.
- **Surprise: the Hugging Face xet download stalled.** The 605 MB CLIP weights stopped at
  156 MB, and a retry started again from zero. With `HF_HUB_DISABLE_XET=1` (plain HTTP) the
  download finished in 910 s. Network throughput on the day was about 0.3–0.5 MB/s, against
  2.92 MB/s for ABO originals in Phase 1.

## 2026-12-29 — Phase 2: integration and QA gate

Full record: `docs/qa/phase2/README.md`.

- **Compose serves the hybrid space.** The API code default stays `siglip2-base` (single-space
  test catalogs rely on it). `infra/docker-compose.yml` now sets
  `TASTEGRAPH_DEFAULT_EMBEDDING=${TASTEGRAPH_DEFAULT_EMBEDDING:-hybrid}`, as ADR-0002 states for
  Phase 2. Sessions created on the compose stack report `hybrid:siglip2+dinov2` (1,536-d).
- **The compose eval report path can be overridden.** `TASTEGRAPH_EVAL_REPORT_PATH` defaults to
  `/app/docs/eval/report.json`. Pointing it at `/app/docs/eval/smoke/report.json` shows the
  synthetic smoke report, which the page labels as preliminary and synthetic.
- **Facet labels read catalog slugs as words.** `facet_label` (B, C and hybrid) turned
  `media_console` into the map label "media_console". It now turns it into "media console".
  This is a label only and does not affect ranking or replay.
- **Wide evaluation tables scroll inside focusable regions.** On the real report, axe flagged
  `scrollable-region-focusable` on mobile. The mock report never triggered it.
- **e2e: mobile taps tolerate the stage ending.** On the real stack, the last swipe's response
  can replace the deck with the interstitial after the next card has rendered. The old test
  then waited for a button that no longer existed. This was a test race, not a product bug.

## 2026-12-29 — Phase 2: evaluation run (`make eval`)

- **The first full-run attempt crashed the machine.** 11 workers, no checkpoint, and other
  projects on the same laptop pushed the load average to about 180; the machine rebooted at
  about 2,000 of 7,990 tasks and everything was lost, because the log was in `/private/tmp`.
  Fix (`tastegraph_eval.checkpoint`, `runner.execute`): finished tasks are appended (fsync) to
  `data/derived/eval_runs/<config>-<run key>/tasks.jsonl`, keyed by a hash of the simulation
  inputs (config, bundle and code); restarts skip finished tasks, and aggregation always reads
  the file, so resumed = uninterrupted (`tests/test_checkpoint.py`). Workers default to
  `min(6, cpus − 1)`, and submission pauses while the 1-minute load average exceeds 16. In
  the real run the guard paused 8 times (310 s in total; peak load 19.0), because other
  projects were busy.
- **N doubled after a power probe.** A 100-task probe (4.47 tasks/s; per-user SDs of paired
  NDCG@24 differences 0.08–0.36) showed that 50 users per type could not resolve differences
  under about 0.03–0.05 on pooled G2. The main run went to 100 users per type (ADR-0007
  amendment). Only variance and throughput were used.
- *(Superseded 2026-12-30: the numbers in this bullet are the first run's; the third run on the
  curated catalog is in `docs/eval/ANALYSIS.md` and the 2026-12-30 entry below.)*
- **Result that surprised me: B, not the hybrid, wins on accuracy.** `bayes_bt − hybrid` on G2
  NDCG@24 = +0.069 [0.061, 0.077], and B leads for every G2 user type. The hybrid is within
  ±0.015 of `multifacet` in all three families. Its final top 24 equals C's in 38–44% of
  sessions, because it recommends with C. C and the hybrid win facet recovery (0.59–0.60 vs
  0.37 on multi-modal G2 users). Recommendation in `docs/eval/ANALYSIS.md`: serve `bayes_bt`
  by default. The API default was **not** changed here; that decision goes to the orchestrator.
- **The exploration slider is the largest lever in the run.** Exploration 0.1 adds about +0.16
  to +0.17 G2 NDCG@24 over the default 0.5 for B / C / hybrid, at the cost of diversity. Not
  adopted: that would be tuning on evaluation users. It belongs on the tuning split (Phase 3).
- **The progress log was block-buffered when redirected to a file**, so a detached run showed no
  progress until it exited. The runner now flushes each progress line.

## 2026-12-30 — Phase 2 review fixes and post-fix integration gate

Findings table: `docs/review/phase2-findings.md` (50 findings: 44 fixed, 4 partly fixed, 2
deferred).

- **Evaluation.** Grid evidence is normalized per grid: each unpicked cell carries 0.25 in
  total, split over the picks (MLR-05). C merges drifted clusters and only facets with ≥ 2
  likes hold slots (`merge_quantile` 0.95, `min_facet_mass` 2, `min_like_share` 0; chosen on
  the tuning split, MLR-04). The ablations moved from `full.toml` to `tuning.toml`
  (`make eval-tuning`); the 9 gates are unchanged. The schedule keeps 4 grids although the
  product shows 1, and the Evaluation page now says so (P2-COR-06). Report schema 2 adds
  provenance (dirty flag, code hash, run key, split hashes), taste-group cluster CIs and Holm
  p-values (MLR-06, -08, -09).
- **Per-space geometry in the eval bundle (MLR-01).** Bundle format 2 carries
  `cluster_<space>`, `medoid_indices_<space>` and `umap_xy_<space>` for every served space, and
  `EvalBundle.catalog_view(space)` uses them. A format 1 bundle still loads; for a non-cluster
  space it falls back to the shared arrays with a "confounded" warning. The earlier space
  ablations are void.
- **Ingest.** Curation rules exclude non-furniture (bulbs, string / security / night lights,
  bedding, cushion covers) and fix head-noun categories (UX2-07, UX2-24). The gate read the
  full catalog and added three rules after spotting leftovers: wattage-only bulbs ("40 Watt
  Equivalent", GU10), patio / party lights and bed skirts. `images.csv.gz` is pinned by
  SHA-256 and originals by their ETag MD5 (SEC-P2-03). The unpinned survey script is deleted
  (SEC-P2-05).
- **Hi-res is automatic.** `seed` decides on its own whether to fetch originals; `make seed`
  passes no flag unless `SEED_ORIGINALS=1` (force) or `0` (skip), and any other value exits 2
  (UX2-06). The clean-clone seed fetched the 1,106 missing originals (495.9 MB planned) and
  encoded variants for 4,819 of 4,819 items. The web needed no change: Plinth already builds
  its `srcset` from every variant.
- **Facet labels reach the product (UX2-03).** A cached pipeline stage (`labels/v1`) embeds the
  98 label phrases with the SigLIP 2 text tower. `load` (now `load/v3`) stores them as
  `label_vocabulary` inside the SigLIP 2 `kmedoids` projection artifact (JSONB), so no
  migration was needed. The API decodes it, checks the dimension and passes a vocabulary to B,
  C and the hybrid; a missing or broken artifact falls back to category labels. Labels only
  name facets and never rank. On the real catalog the labels cover all 48 SigLIP 2 clusters
  with 35 distinct phrases.
- **API.** One cache snapshot per Lab request and a log tail bounded by the event count
  (P2-COR-01, -02). Evidence that lands exactly on the event cap is accepted with
  `next: null` (P2-COR-03). Undo is linear in the history (P2-COR-04). The Lab has its own
  per-client bucket (1/s, burst 5, 429) and a bounded pool (503 with `Retry-After: 1`), and
  diversity is rounded to 0.01 in the cache key (SEC-P2-01). On a full session,
  `GET …/recommendations` is now served read-only: nothing is appended or saved, and repeats
  return the same page (SEC-P2-02). `Explanation.score_parts` stays null for every strategy
  (P2-COR-05, Phase 3).
- **Web.** A full session gets a terminal "Start a new session" state (SEC-P2-02). The Lab
  comparison waits out 429 / 503 (`Retry-After`, at most 5 s, 2 attempts), and a refused switch
  names the busy Lab instead of a generic error. The CSP is built from the API and media
  origins; in S3 media mode `NEXT_PUBLIC_MEDIA_URL` must be set at build time (SEC-P2-04). The
  Evaluation page shows the taste-group interval and Holm p per gate, names the facet-recovery
  population, and states the 4-grid caveat.
- **e2e against the real stack.** The layout spec seeds sessions straight through the API. With
  the default parallel workers that drained the per-client rate bucket: 9 responses were 429
  (1,784 requests in the API log, both e2e runs). The seeding helpers now wait out `Retry-After` and resend with the same
  Idempotency-Key. The upscale check reads the photo inside `<picture>`, not the blurred
  placeholder. The gate ran the suite with `--workers=1`: 19 passed, 7 skipped (each test runs
  on only one of the two device projects).
- **Catalog and evaluation rerun.** After curation the catalog is 4,819 items (projection
  `pv2-23bd83d6c991`), down from 4,872. `make eval` (28 m 12 s) and `make eval-tuning`
  (6 m 38 s) were re-run on it. All 9 gates pass. B's lead over the hybrid on G2 grew to −0.050
  [−0.059, −0.041] from −0.021 in the second run; the run cannot separate the catalog change
  from the code change. The recommendation stays: rank with `bayes_bt`, show C's facets
  (`docs/eval/ANALYSIS.md`). The API / compose default (`hybrid`) was not changed; that call
  belongs to the orchestrator.


## 2026-12-30 — Phase 2 second fixer pass (UX2-07, MLR-04 residual, flaky property test, UX2-17)

- **Studio photos only in the pools (UX2-07).** Ingest keeps up to 8 ABO `other_image_id`
  alternates per listing. The images stage scores every main photo that is not on white with
  SigLIP 2 zero-shot prompts. For lifestyle mains, and tinted mains outside the flat-graphic
  categories (wall art, frames, clocks), it serves the first alternate, in ABO order, that is
  on white and passes the zero-shot product check (top kind "product", p_non_product < 0.5,
  p_scene < 0.3); diagrams and infographics fail that check. A photo is a room shot
  (lifestyle) when p_scene ≥ 0.3, or when its white background fraction is < 0.5 and
  p_scene ≥ 0.05 outside the flat-graphic categories. Dedupe drops lifestyle mains that have no usable alternate
  (`lifestyle_photo`); tinted studio photos stay, since the contact sheets showed them to be
  clean product shots and full-frame art. Real run: 1,014 of 1,550 candidate mains swapped,
  164 lifestyle items removed, 717 served items use an alternate photo. The catalog is 4,664
  items (`pv2-9554f8297ba5`): studio_white 4,030, studio_tinted 634, lifestyle 0. Figures and
  the reasons for the rule are in `docs/data/pipeline_report.md` and the ADR-0001 amendment.
- **More curation (UX2-07).** New ingest rules `bed_pillow` (36 listings) and
  `device_holder` (9: phone / tablet / monitor / speaker stands and holders). Throw,
  decorative and lumbar pillows, pillow-top furniture, TV / plant / night stands and "laptop
  stand desk" stay; the keep cases are tests.
- **Titles (UX2-17, partial).** Title normalisation strips leading punctuation and unbalanced
  trailing brackets. Raising the dedupe threshold for visible near-duplicates is Phase 3.
- **MLR-04 residual.** The Evaluation page shows a "C under-segments" caveat whenever
  `multifacet` is in the report; ANALYSIS.md keeps it with the new counts (388 of 500 G2
  multimodal sessions). The facet-count fix is Phase 3.
- **Flaky property test.** The smooth round-robin bound in `test_multi_facet.py` is now
  `min(2, max(1, active − 1))` slots, with the failing case pinned as a Hypothesis `@example`.
- **Lab on phones.** The clean-clone e2e found the Lab 3 px wider than a 412 px viewport when a
  nested diagnostics number was long. Numbers in the diagnostics table may now wrap anywhere.
- **Evaluation rerun on the new catalog.** `make eval` (26 m 59 s) and `make eval-tuning`
  (5 m 56 s), code hash unchanged. All 9 gates pass. G2 `hybrid − bayes_bt` = −0.036
  [−0.045, −0.027] (third run −0.050). The recommendation stays: rank with `bayes_bt`, show C's
  facets.
- **Interfaces.** No frozen interface changed. Additive only: `items.attributes.image` (JSONB)
  gains `image_id` and `source` (`main` / `alternate`); internal stage versions `images/v3` and
  `dedupe/v3`.

## 2026-12-30 — Phase 3 (ML / eval)

- **Pre-registration first.** The served-default rule and the exploration rule were written
  as a dated ADR-0007 amendment before any Phase 3 run on evaluation users. The amendment
  block's SHA-256 prefix is `7c4320dce65a`. Both rules were applied mechanically, as written.
- **Visible near-duplicates (UX2-17-dup-visible).** `COSINE_STRICT` 0.98 → 0.96
  (`dedupe/v4`), chosen from labelled contact sheets of SigLIP 2 pair bands. Same design among
  18 shown pairs: 0.97–0.98 18/18, 0.96–0.97 14/18, 0.95–0.96 6/18. The catalog drops from
  4,664 to **4,447** items (`pv2-6bf62ff330e9`). Details are in
  `docs/data/pipeline_report.md`. The DB needs a `make seed` to serve the new catalog.
- **Score parts for every strategy (P2-COR-05).** `Scored.tags` now carry
  `score_part:<name>=<value>` entries; read them with `tastegraph_ml.score_parts(scored)`.
  - `bayes_bt` / `multifacet` / `hybrid`: `taste_match` + `uncertainty`, which sum to the
    score.
  - `rocchio_mmr`: `prior` / `likes` / `dislikes` / `pairs`.
  - `popularity`: `similarity` / `popularity_prior`.
  - `random`: `random`.
  - Additive: no frozen field changed. The API still has to read them (open item for the API
    owner).
- **hybrid v2.** Facets, profile and slot counts come from C; ranking inside each facet's region blends B's posterior with the facet's own (`facet_blend` 0.5, chosen on tuning users), so ranking is half B, half C (wording corrected at the Phase 3 gate, review P3-INT-07).
  Each candidate goes to its nearest facet, and B's top items in each region fill that facet's
  slots. Wildcards are B Thompson draws. Scoring blend `facet_blend` = 0.5 and selections from
  C were both picked on the tuning split.
- **C's under-segmentation (MLR-04 residual): not fixed.** A penalised split / merge pass
  (`facet_penalty`, DP-means SSE + λK, Ward merge cost) was tuned in two pre-registered
  stages on tuning users.
  - Stage 2 (run key `374c92045c15`): no penalty raised multi-modal recovery without costing
    more than 0.01 NDCG. Example: penalty 1.25 gave 0.561–0.578 vs 0.512, at −0.026 NDCG.
  - The default stays 0, so the pass is off. 388 of 500 G2 `multimodal` sessions still end
    with fewer facets than modes.
- **Exploration default 0.5 → 0.3.** Source: `make eval-tuning`, run key `51ee172b21c5`,
  tuning users, G2, paired vs 0.5.
  - 0.3: NDCG@24 `bayes_bt` +0.094 [+0.056, +0.133], `hybrid` +0.070 [+0.030, +0.109]. ILD
    ratio 0.903 / 0.905. Multi-modal recovery 0.356 / 0.503 vs 0.311 / 0.489.
  - 0.1 gained more (+0.133 / +0.092) but failed the diversity condition (ILD ratio 0.847 /
    0.855 < 0.9).
  - Applied as `tastegraph_ml.ledger.DEFAULT_EXPLORATION` = 0.3, so every strategy's
    initial slider moves to 0.3. A stored snapshot keeps its own value. A session rebuilt from its event log (as every `multifacet` / `hybrid` session is after the schema-3 bump) starts again from 0.3 unless it logged a `set_exploration`.
- **Fifth full run** (`make eval`): run key `afca9453e4f4`, code hash `87e7ec75822a`, 57,000
  sessions, 0 errors, `total=1313.3s`. **9 of 9 gates pass.**
  - G2 NDCG@24: `bayes_bt` 0.435, `hybrid` 0.420, `multifacet` 0.419, `rocchio_mmr` 0.249,
    `popularity` 0.079, `random` 0.028.
  - `hybrid − bayes_bt` = −0.015 [−0.023, −0.006] (cluster CI [−0.030, +0.002]). The fourth
    run had hybrid v1 at −0.036.
  - G2 multimodal facet recovery: `hybrid` 0.510, `bayes_bt` 0.372.
- **Served default: `bayes_bt`** (was `hybrid`), by the pre-registered rule.
  - Condition (2) holds: recovery 0.510 ≥ 0.372.
  - Condition (1) fails: the CI lower bound −0.023 is not > −0.01.
  - Set in `services/api` settings (`default_strategy`) and `infra/docker-compose.yml`
    (`TASTEGRAPH_DEFAULT_STRATEGY`). The repo has no `.env.example`.
  - `hybrid` stays registered and available in the Lab.
  - The served space stays `hybrid` (SigLIP 2 + DINOv2), and the exploration default is 0.3.
- **Confounds.** The catalog, the exploration default and the hybrid code all changed between
  the fourth and fifth runs. The cross-run differences are descriptive. Only the within-run
  paired comparisons feed the decision.
- **Interfaces (additive only).**
  - New ML exports: `tastegraph_ml.score_parts`, `score_part_tags` and `SCORE_PART_PREFIX`.
  - New parameters: `MultiFacetParams.facet_penalty`, and `HybridParams.facet_blend` /
    `facet_selection`.
  - State schemas 3 for `multifacet` and `hybrid`: old snapshots are rebuilt from the event
    log.
  - Eval config: `[users] g1_impute` / `g1_impute_k`.
  - Internal stage version `dedupe/v4`.

## 2026-12-30 — Phase 3 QA gate (fixer)

Review and QA findings, their status and tests: `docs/review/phase3-findings.md`.

- **Score parts reach the API (RV3-01, P2-COR-05 closed end to end).** `service.score_parts`
  reads the `score_part:` tags of `Scored` (`tastegraph_ml.score_parts`) when there is no
  `reasons` attribute, so `Explanation.score_parts` is set for every shipped strategy.
  OpenAPI and schema: description only.
- **One recommendation page per state version (QA3).** `GET …/recommendations` computes
  `max(n, 24)` items, memoises them per `diversity`, and answers any `n` up to the memoised size
  with its first `n` items. The profile strip (6), the grid (12) and the Lab (8) now show
  prefixes of one Thompson draw. A `served` event carries no evidence, so the larger page
  changes nothing else. OpenAPI: description only; `n` in the response is the requested `n`.
- **Gzip negotiation (RV3-07).** `Accept-Encoding` is parsed with q-values (`gzip;q=0` is a
  refusal, for the pre-compressed report / map and the middleware alike), and the gzip variant
  of `/v1/eval/report` and `/v1/catalog/map` has its own strong ETag (`…-gz"`). Either tag
  answers 304.
- **Default strategy drift check (RV3-02).** A test parses `infra/docker-compose.yml` and
  checks that `TASTEGRAPH_DEFAULT_STRATEGY`'s fallback equals the settings default
  (`bayes_bt`).
- **hybrid v2 list length (RV3-03).** Exploit slots that the active facets' regions cannot fill
  are topped up with Thompson wildcards, so `recommend` returns `min(n, candidates)` items. With
  no shortfall the lists and RNG draws are unchanged. This changed hybrid's held-out pairwise
  accuracy and its predictive calibration (ECE / expected Brier) in the evaluation, both
  computed on long lists, so `make eval` was re-run: **sixth full run**, run key
  `63c9007cfdc3`, code hash `54507dbc9b94`, 57,000 sessions, 0 errors, 9 of 9 gates. G2
  hybrid predictive ECE 0.156 → 0.172, expected Brier 0.232 → 0.243. NDCG, precision, ILD,
  coverage, facet recovery, facet-confidence ECE and `analysis.json` are identical to the
  fifth run (ADR-0007 "Results (sixth full run)"). The served-default decision's inputs are
  unchanged, so it stands.
- **Facet-id stability under the penalised split / merge (RV3-04).** A merge keeps the founder
  that is an input founder, then the older one; a split part holding an input founder is
  founded by it. Off by default (`facet_penalty` 0); the Phase 3 penalised tuning rows were
  produced by the old code and are not re-run.
- **Facet names across strategies (QA3).** `bayes_bt` and `multifacet` / `hybrid` label a facet
  from all of its member likes with the shared `facet_label`, so one taste gets one name after
  a Lab switch. Labels never rank (unchanged `test_labels_never_rank`).
- **Eval provenance (P3-INT-01).** `evaluate()` takes `code_hash` and `run_key` once at the
  start (the checkpoint's key) and adds `code_changed_during_run` (and `code_hash_end` when
  true) to `report.json`; RESULTS.md prints a warning then. Additive report fields. The Phase 3
  scoping and stage-2 reports carry end-of-run values; their checkpoint keys `d060eaae06da` /
  `374c92045c15` are authoritative (ADR-0004 note). Process rule: never mutation-test in the
  live tree while an evaluation runs; use a copy.
- **Tuning study pinned (P3-INT-02).** `tuning.toml` sets `exploration = 0.5` in every run that
  is not an `explore_*` run, so a re-run measures the published design. Rows are not
  byte-identical (the pin is a `set_exploration` event that re-keys the RNG); ADR-0004 says
  so.
- **Evaluation page (P3-INT-03, P3-INT-07, QA3).** Findings judge the leader on the report's
  paired comparison (and its taste-group CI), not on overlapping marginal intervals, and state
  the served default from the comparison row's lower bound. The page opens on G2 (labelled
  headline) and NDCG@24; metric keys, user types and latencies are worded; the git line says
  "uncommitted changes" when `git_dirty`.
- **Pipeline (QA3).** The hires stage keys on the selected originals (item, image, relative
  path, size) instead of `abo_originals/manifest.jsonl`, which the originals stage rewrites on
  every run, and caps its encoders at `min(cpu_count − 1, 6)` (`TASTEGRAPH_PIPELINE_WORKERS`
  overrides). The hires code changed, so the next `make seed` in an existing checkout
  re-encodes the hi-res variants once.
- **Stored sessions (RV3-05).** Sessions stored before Phase 3 are not migrated: `multifacet`
  and `hybrid` snapshots (schema 2) are rebuilt from their logs and pick up the new 0.3
  exploration default unless they logged a `set_exploration`. The demo has no deployed data;
  reset local databases (`make down` with volumes, `make up`, `make seed`).

## 2026-12-30 — Phase 5 (ml-eval): review fixes and the Phase 5 pre-registration

These decisions were written before any Phase 5 tuning or evaluation run. No number comes from
a Phase 5 run yet; every Phase 5 result is **TBD**.

- **Pre-registration (ADR-0007 amendment 2026-12-30, Phase 5).** It covers:
  - the product schedule (1 grid) and a headline budget of 23, the end of Stage 3 (P4-ML-01);
  - the served diversity 0.3, with diversity 0 kept as a secondary metric (COR-04 /
    P4-ML-06);
  - the category references and three liked-category gates (P4-ML-02);
  - a tuning grid that gives A the same budget (P4-ML-03), and the prior variance, the hybrid
    weight `w` and the like-rate band (P4-ML-04);
  - 48 dense seed clusters (P4-ML-07) and a fresh evaluation-user salt (P3-INT-06);
  - rules E / A / P / S-W / C / H / R / L for the defaults, and the Phase 3 served-default
    rule re-read at budget 23.
- **Commit protocol (P4-ML-09).** The pre-registration is committed on its own before the
  tuning run, and the chosen defaults on their own before the evaluation run. The
  `tastegraph-eval run` CLI refuses a non-preliminary config on a dirty tree unless
  `--allow-dirty` is passed (exit 2).
- **Harness interface (additive, `report.json` schema version 2 kept).** New keys:
  - config: `measure_diversity`, `secondary_diversity`, `headline_budget`,
    `comparison_budgets`, `category_reference`, `like_rate_bands`, `users.evaluation_salt`;
  - cells: `metrics_budget`;
  - curves: `<metric>|div=<d>`, `catadj_precision@K`, `category_oracle:*`,
    `liked_category:*`;
  - comparisons: rows at every comparison budget, `category_oracle` / `liked_category`
    baselines, and cluster CIs on per-type rows;
  - ablations: `budget`;
  - users: `relevant_top_category_share_median`;
  - top level: `like_rate_checks`;
  - spaces: re-mixed hybrid spaces `hybrid_w<w>`, built from the bundle's SigLIP 2 / DINOv2
    parts. The served hybrid equals the `w = 0.5` mix to 1.5e-8 on bundle `pv2-6bf62ff330e9`.

  With the defaults (no `headline_budget`, and so on), old configs measure the same budgets as
  before. Recommendation metrics are now taken at 0.3 instead of 0.
- **`tastegraph_ml.defaults.DEFAULT_DIVERSITY = 0.3` (additive).** It is the one constant for
  the served MMR diversity. The API route default and the web client should use it, but they
  still carry their own literal 0.3 (owners: api, web).
- **UX4-04: B's single taste is shown honestly.**
  - `bayes_bt` keeps one facet.
  - Its profile note names how many catalog clusters the likes span.
  - Its diagnostics report `liked_clusters`.
  - The ranking is unchanged (ADR-0004 amendment, Phase 5). The UI copy belongs to the web
    owner.
- **COR-06 (ml part).** Rocchio explore recommendations carry `facet_id = None`, as B's do.
- **DINOv2 pooling is a fixed design choice (P4-ML-04).** Testing it needs a re-embedding, so
  it is not tuned. ADR-0002's wording needs its owner's correction.

## 2026-12-30 — Phase 5 catalog revision (pipeline: QA3-X01, QA3-X02, UX4-01 catalog part)

One catalog revision covers every pipeline-owned finding. Code: `curation.py` (allowlist),
`normalize.py` (title stem, design family, model line), `ingest.py` (`ingest/v4`),
`zeroshot.py` (prompt set v4), `dedupe.py` (`dedupe/v5`), `project.py` (`project/v3`).
Counts, commands and contact-sheet evidence: `docs/data/pipeline_report.md` ("Phase 5 catalog
revision"), ADR-0001 amendment (Phase 5). The new projection version is `pv2-af83dde02a35`
(3,465 items). It replaces `pv2-6bf62ff330e9` (4,447 items), so every evaluation number
measured on the old bundle is out of date until the next pre-registered run.

- **Scope: furniture plus design decor (QA3-X01).** The brief lists
  "chairs, tables, sofas, lighting, storage, decor", so decor stays in scope. "Decor" here means
  what a designer styles a room with and judges on looks: mirrors, wall art, vases, planters,
  candle holders, decorative baskets and objects, and **clocks** (wall clocks are decor; the
  problem was one generic clock repeated 70 times, which the family cap fixes). **Rugs and
  lamps** stay too: they are ADR-0001 super-categories. **Out:**
  - Picture / photo frames. The photo in a frame belongs to the user, and the shots carry
    printed brand inserts.
  - Throw pillows. They are textiles, like the curtains, bedding and cushions ADR-0001 and the
    Phase 2 curation already reject.
  - Jewellery storage, artificial plants and bath rugs.
  - Utility goods: laundry, bath / shower, kitchen racks, storage containers, camping and
    zero-gravity chairs, device mounts, utility and solar lights, blank boards, pet goods,
    mats, alarm clocks, storage bags, shopping carts and box springs.

  Framed art that the keyword router filed under "frame" moves to `wall_art`. A title rule only
  fires when the title head names no furniture noun (the furniture-noun guard: "Plastic
  Stackable Kids Chairs" and "Sofa with Storage Basket" stay). Kids' furniture, gaming chairs,
  bar / kitchen carts and outdoor furniture stay: they are furniture.
- **Brand marks in the photo (QA3-X01).** Two zero-shot margins, kept apart from
  `p_non_product` so the non-product filter does not move: a badge-strip margin (rows of
  warranty / certification seals under one seller's furniture) and a logo-overlay margin.
  Items at badge ≥ 3.75, or logo ≥ 2.0 outside wall art (where lettering is the art), are
  removed. Thresholds come from contact sheets.
- **Variant collapse (QA3-X02).** The duplicate relation's variant rule now joins items of one
  *design family* (brand + title stem: digit tokens, sizes, pack words and plurals dropped) at
  SigLIP 2 cosine ≥ 0.85 (was the exact display title at ≥ 0.92). It also joins one *model
  line* (brand + a capitalised first word used by only one brand + fine category: "Decatur …
  Bar Stool") at ≥ 0.88. Each removal is still a direct relation with a kept leader.
- **Family cap (UX4-01, catalog part).** A branded design family or a model line keeps at most
  3 items (dedupe), and a branded design family at most 4 listings before the category caps
  (ingest), so freed quota slots go to other pieces. The printed-dial clocks have cosines as low
  as unrelated products, which is why the cap is needed on top of the cosine rule. The
  serving-time cap in the recommendation page builder (UX4-01 api part) is the api owner's.
- **Onboarding medoid eligibility (UX4-01).** A kept item may not be a k-medoids medoid when
  another kept item shares its design family or model line, or when its nearest kept neighbour
  has cosine ≥ 0.95 (`medoid_exclusions.json`). The 0.95 cut is the band where the Phase 3
  sheets still found the same design in a third of pairs.
- **Interfaces.** No frozen interface changed: Strategy protocol, event kinds, migrations,
  OpenAPI and the eval bundle format (v2) are untouched. Additive, non-frozen stage artifacts:
  `items.jsonl` fields `design_family` / `model_line`; `zeroshot.json` fields `badge_margin` /
  `logo_margin`; dedupe `medoid_exclusions.json` and manifest counts; project manifest
  `kmedoids_excluded_near_duplicates`; `fake_embed_stage(marks=...)` in the test helpers.
- **Not in this revision.** QA3-X06 (C under-segmentation) belongs to ml-eval and needs a
  pre-registered tuning round; no pipeline change fixes it.

## 2026-12-30 — Phase 5 (docs-infra / CI): COR-05 + P4-ML-08, SEC-P4-04, SEC-P4-05, SEC-P4-07

- **CI covers every gate of the brief (COR-05).** New jobs: `eval-smoke`, `e2e-mock`,
  `e2e-stack`, `audit`; `python-test` gained a pgvector service (`TG_TEST_DATABASE_URL`,
  `TG_API_TEST_DATABASE_URL`) and MinIO (`TG_TEST_S3_ENDPOINT`), so the 7 integration tests that
  skipped at `13d3c88` now run (clean copy: 1,083 passed, 1 skipped, the opt-in real-model
  test). `scripts/ci/check_skips.py` fails the job if any of them skips again. Each job is a
  make target (`docs/RUNBOOK.md`).
- **E2E fixture for the compose stack.** `make seed` cannot run in CI (3.25 GB image archive,
  model weights). `scripts/ci/seed_synthetic.py` runs the real ingest / images / dedupe /
  project / load stages on the synthetic ABO of `tastegraph_pipeline.testing` with the
  torch-free `fake_embed_stage`: 322 items, a 1.7 MB tar, 5.2 s locally. Rejected: a cached real
  slice (needs the whole tar once, several GB of cache, redistribution of ABO images) and the
  API's `dev_seed` (its image keys do not exist). Recommendations on this stack are random by
  construction; the job tests behaviour, not taste.
- **Visual baselines per OS.** The stack job runs Playwright with `--ignore-snapshots`; the
  `e2e-mock` job runs the whole suite in `mcr.microsoft.com/playwright:v1.66.1-noble` (digest
  pinned) against committed Linux baselines rendered by `make e2e-baselines-linux` in the same
  image. They must be re-rendered after any deliberate UI change.
- **Smoke output (P4-ML-08).** `make eval-smoke` now writes the untracked
  `data/derived/eval_smoke`; `make eval-smoke-docs` regenerates the committed
  `docs/eval/smoke` (regenerated at `13d3c88`: bundle format 2, comparisons[0].mean 0.1024).
  `make eval-smoke-check` runs it twice and fails on errors, on any difference between the runs
  (timings and provenance stripped) and on a stale committed report.
- **Least-privilege DB role (SEC-P4-04).** `infra/db/init/002_roles.sh` creates
  `tastegraph_app` (NOSUPERUSER, DML + sequence usage, default privileges for future tables).
  The api serves as it; the entrypoint migrates as the owner through
  `TASTEGRAPH_MIGRATION_DATABASE_URL` (alembic `-x db_url=`, so `alembic/env.py` is unchanged)
  and unsets it before `exec`. Existing volumes need `make db-roles` once.
- **Pinning (SEC-P4-05).** Actions pinned to commit SHAs (latest release of the major already
  in use: checkout v4.4.0, setup-uv v5.4.2, pnpm/action-setup v4.4.0, setup-node v4.4.0,
  upload-artifact v4.6.2); python, uv and node build images pinned by index digest; pnpm
  installed from the registry tarball after a SHA-512 check (`scripts/ci/install-pnpm.sh`,
  value from `npm view pnpm@12.18.0 dist.integrity`). The compose header comment is corrected.
- **Container hardening (SEC-P4-07).** no-new-privileges and CPU / memory / PID limits on every
  service; api and web also `cap_drop: [ALL]`, read-only root, tmpfs `/tmp` (web: also the
  Next.js cache). The api memory limit is 2g, not the review's 1g: one worker peaked at
  491.9 MiB with the full catalog (docs/perf.md) and a catalog hot reload briefly holds two
  copies. Limits are env-overridable (`API_MEM_LIMIT`, ...) for the perf override.
- **Interfaces.** No frozen interface changed (Strategy protocol, event kinds, migrations,
  OpenAPI untouched). New, non-frozen: env vars `TASTEGRAPH_MIGRATION_DATABASE_URL` (entrypoint
  only), `TASTEGRAPH_APP_DB_USER` / `TASTEGRAPH_APP_DB_PASSWORD`, `CI_MEDIA_DIR` (CI override);
  make targets listed in the RUNBOOK.

## 2026-12-30 — Phase 5 (api): COR-01, COR-02, COR-03 (api), SEC-P4-01, SEC-P4-02, SEC-P4-03, UX4-01 (serving), COR-07

Details and tests: ADR-0005 amendment (Phase 5, api) and ADR-0006 amendment (Phase 5, api).
Settings: `services/api/README.md`. Tests: `services/api/tests/test_phase5_fixes.py`. Every fix
was mutation-checked: its test fails with the fix reverted.

- **Catalog flips without a restart (COR-01).**
  - A periodic signature check (`TASTEGRAPH_CATALOG_REFRESH_S`, 30 s) reloads in the
    background and swaps the catalog in atomically.
  - A session of a version that is no longer loaded is replayed on its model's loaded version
    and migrated. Events on vanished items become no-op `ServedEvent(k=0)` placeholders in the
    replay, never in the log.
  - A stale replica answers 503 instead of moving a session back.
  - Rejected: re-keying the strategy state in place. It needs private state layouts, and the
    task allows only the public protocol.
- **Inactive items (COR-02).** They stay in the `CatalogView`, so old evidence replays, behind a
  served mask. Read endpoints (`GET` session, profile, explanation, lab) now decode like the
  write paths, so an unrebuildable state answers 503 on all of them.
- **Lab = served page (COR-03, api part).**
  - The active entry of `POST …/lab` is the memoised recommendation page when it matches the
    request, and is built by the same page builder otherwise.
  - `diversity` is quantised to 0.01 on both endpoints.
  - Web part (owner: web): `LabBody` must await the recommendations call before compare.
- **Event-loop safety (SEC-P4-01).**
  - Strategy compute runs in a bounded thread pool (`TASTEGRAPH_STRATEGY_WORKERS` 4 /
    `TASTEGRAPH_STRATEGY_QUEUE` 16, then 503 with `Retry-After`), under a per-session lock (429
    past 16 waiters).
  - Work caps: grid k ≤ 12, and grid `shown_ids` / `picked_ids` ≤ 12. Both were 48: a
    tightening, not an additive change, as the finding asked ("caps on k").
  - At most 500 interactions per session.
  - Replays are charged against the rate limit: 1 token per 200 events.
  - Measured with `services/api/scripts/loop_blocking.py`. With a 500-swipe session hammered by
    3 threads, `/v1/health` went from p95 19.6 ms (`13d3c88`) to 6.22 ms, and the bystander's
    `GET …/next` from p95 45.64 ms to 9.43 ms. The full table is in the ADR-0006 amendment.
- **Served checks for swipe and feed (SEC-P4-02).** 422 `not-served` unless the card or item
  was served (and, for a swipe, not answered yet). `TASTEGRAPH_STRICT_SERVED_CHECK=false` is
  for synthetic load scripts only (the api test fixtures default to it, and the Phase 5 tests
  turn it on).
- **Ops surface (SEC-P4-03).**
  - `/metrics` needs `Authorization: Bearer $TASTEGRAPH_METRICS_TOKEN`, and is 404 without it.
    `scripts/perf` (owner: docs-infra) must send it.
  - `/docs` and `/redoc` are served only with `TASTEGRAPH_EXPOSE_DOCS=true`; `/openapi.json`
    stays.
  - `/v1/ready` caches its DB check for 1.5 s.
- **Family cap at serving (UX4-01 serving part, partly QA3-X02).**
  - At most 2 items of one design family per 24 recommendation ranks, with capped items
    deferred, not dropped.
  - Onboarding medoids skip families of more than 10.
  - The offline evaluation calls `Strategy.recommend` directly, so its metrics are measured
    before the cap (the served page can differ; review NEW-02, Phase 5 re-review entry).
- **`DEFAULT_DIVERSITY`.** The route default of `GET …/recommendations` and the Lab request
  default now import `tastegraph_ml.defaults.DEFAULT_DIVERSITY` (0.3) instead of a literal.
- **Draft bounds (COR-07).** The equivalence test compares length, range, item-count and
  pattern bounds. The draft gained `selection_id` maxLength 128, `target_seq` maximum 2^53 - 1
  and the `item_id` path bounds.
- **Interfaces (OpenAPI; ADR-0005 / ADR-0006 amendments).**
  - Additive:
    - 503 `Unavailable` on the session operations `getSession`, `getNextItems`, `postEvent`,
      `getProfile`, `editProfile`, `getRecommendations`, `getExplanation` and `getLabState`;
    - the description changes above (the `/metrics` token, the not-served cases, and the
      evidence cap under `session-event-limit`);
    - 429 for the per-session waiter cap;
    - new settings.
  - Tightened (requested by the finding): grid `k` and the `GridEvent` arrays, 48 → 12.
  - Behaviour: `/metrics` and `/docs` are off by default. No Strategy-protocol, event-kind or
    migration change. `packages/api-client` was regenerated.
- **Not in this change (need a user decision; not api-owned).**
  - QA3-X01 and QA3-X02 (catalog content) are pipeline items, handled in the Phase 5 catalog
    revision. The serving cap above only mitigates QA3-X02 for whatever families remain.
  - QA3-X06 (C under-segmentation) needs a pre-registered ml-eval tuning round.

## 2026-12-30 — Phase 5 (ml-eval): fresh pre-registered tuning and evaluation on the revised catalog

- **Pre-registration.** The ADR-0007 Phase 5 amendment, lines 477–713, has SHA-256
  `962759344904734b06debdf6ecf0011217b83c9083b132f24a05c466152e522a`.
  - It was recomputed before the first Phase 5 run and again after every ADR edit.
  - The file's mtime was 09:47:41 CET, and the first run started at 10:52:42 CET.
  - Bundle: `pv2-af83dde02a35` (3,465 items).
- **Deviation from the commit protocol.** Agents may not commit in Phase 5. All three runs used
  `--allow-dirty` at git `13d3c88` plus the Phase 5 tree, with code hash `fe5dff08a865`
  (unchanged mid-run). The orchestrator's commit should carry the configs and this code
  unchanged, so that a re-run at that commit reproduces the rows.
- **Rule L fired (response default changed, pre-registered).**
  - First tuning pass (`901d62f5fd00`): the G1 `unimodal` swipe like-rate was 0.0955, below
    the [0.10, 0.60] band.
  - `g1_tau` 0.5 → 0.4 in `tuning.toml` and `full.toml`.
  - Re-run (`5ae05c0d1434`, 27,000 sessions, 0 errors): every check passes, G1 unimodal
    0.115.
- **Tuning rules E, A, P, S / W, C, H and R adopt nothing** (`docs/eval/tuning/rules.json`,
  produced by `tastegraph_eval.phase5_rules` (`packages/eval/src/tastegraph_eval/phase5_rules.py`)).
  - Exploration stays **0.3**, because `bayes_bt` at 0.1 gives +0.036 [−0.002, +0.076] and
    does not qualify.
  - The space stays hybrid at w 0.5.
  - No A, B, C or hybrid parameter changes, and `tastegraph_ml` is unchanged.
  - C and hybrid qualify at 0.1, so `full.toml` gains the secondary run `own_exploration`
    (rule E).
- **Evaluation** (`bc91abbd2044`): 76,000 sessions, 0 errors, **12 of 12 gates pass at
  budget 23**.
- **Served default: `bayes_bt` → `hybrid`.** This is the section 4 rule, applied mechanically
  at budget 23:
  - (1) `hybrid − bayes_bt` on G2 NDCG@24 is −0.0017 [−0.0088, +0.0054], and −0.0088 > −0.01;
  - (2) G2 `multimodal` facet recovery is 0.387 for hybrid and 0.325 for B.

  The change is in `services/api` `Settings.default_strategy` and in the
  `infra/docker-compose.yml` fallback; the repo has no `.env.example`. The exploration default
  stays 0.3.
  - **Caveat, reported with the decision:** the margin is 0.0012. At budgets 10, 20 and 40,
    hybrid is significantly behind B (−0.011, −0.008, −0.017).
- **Needs other owners** (done at the Phase 5 integration gate, entry below): the api unit
  test and `services/api/README.md` now name `hybrid`.

## 2026-12-30 — Phase 5 integration gate

Per-finding status of all 33 Phase 4 findings and QA3-X01 / X02 / X06:
[docs/review/phase5-fixes.md](review/phase5-fixes.md).

- **Cross-area follow-ups applied** (each with a mutation-checked test):
  - api unit test and README name the Phase 5 served default `hybrid`; the README documents
    `TASTEGRAPH_MIGRATION_DATABASE_URL` and the `tastegraph_app` role. The web Hybrid explainer
    no longer says "B is the default".
  - FakeBackend parity with the real API (review COR-05 part 5): swipe / feed `not-served` 422
    (`strictServedCheck`, default on like `TASTEGRAPH_STRICT_SERVED_CHECK`; the vitest MSW
    backend turns it off because unit tests seed reactions on arbitrary ids), grid k ≤ 12 and
    k ≤ 48, a memoised recommendation page, and boost modelled in its ranking. The mock API
    serves 240 items (was 120).
  - `seedTwoTastes` (e2e support) reacted with swipes on items that were never served, which
    the real API rejects since SEC-P4-02; it now gives feed verdicts on items of served
    recommendation pages, and has a category triple for the mock catalog.
  - UX4-04 (web part): profile notes are not in the API's `TasteProfile`, so B's new
    "one overall taste" note never reached the UI. The profile page now shows a fixed note for
    the single-taste models (A, B) when they show one facet. No API change.
  - Perf: `scripts/perf/docker-compose.perf.yml` sets `TASTEGRAPH_METRICS_TOKEN` and
    `docs/perf.md` sends it, since `/metrics` is 404 without it (SEC-P4-03).
  - SEC-P4-07 gained a regression test (every compose service hardened and limited).
- **Recorded decisions the web agent asked for:**
  - **Grid pick cap removed (UX4-08):** any of the nine tiles can be picked, as the brief's
    "pick any you love" says; the API allows up to 12 `picked_ids`. The eval simulation still
    caps picks at 4 (`responses.max_grid_picks`); not changed for the Phase 5 runs, which were
    pre-registered with it.
  - **Nonce CSP deferred (SEC-P4-06):** a per-request nonce would make every route dynamic and
    lose static / partial prerendering; the app has no HTML-injection sink. CSP keeps
    `'unsafe-inline'` for scripts; Permissions-Policy is added. Revisit with hash-based SRI.
- **Gate results** (merged working tree on HEAD 13d3c88; nothing committed):
  - `make lint`, `make typecheck` clean; `make api-client` gives no diff; `next build` passes
    (every route static or partial prerender).
  - `make test-py` with the CI services (pgvector + MinIO in throwaway containers):
    1,240 passed, 1 skipped (the opt-in model smoke test), coverage 98.14 % on
    `tastegraph_ml` + `tastegraph_eval`; the no-skip check passes. `make test-ci-scripts`:
    52 passed, 0 skipped (psql through the throwaway container).
  - `make test-web`: 32 files, 249 tests passed.
  - `make eval-smoke-check`: 0 errors, deterministic, committed `docs/eval/smoke` fresh.
    `make audit`: no known vulnerabilities, 1 ignored (GHSA-rr9w-vmjp-9cg9). The three
    compose configs validate.
  - e2e-mock: `E2E_MOCK=1` on darwin 101 passed, 13 skipped (project-specific); `make
    e2e-linux` (the CI job's image) 101 passed, 13 skipped, after `make e2e-baselines-linux`
    re-rendered 4 Linux baselines (landing desktop + mobile, grid and recommendations mobile:
    the intended Phase 5 UI changes).
  - Clean copy (compose project `tg-p5g`): `make up`, `make seed` on the full revised catalog
    (`pv2-af83dde02a35`, 3,465 items, all stages from cache, 345.2 s), the API connects as
    `tastegraph_app` (not a superuser), new sessions get `hybrid`; the full Playwright suite on
    the real stack, desktop + mobile: 101 passed, 13 skipped (visual baselines included);
    `make eval-smoke`: 528 sessions, 0 errors. CI-sized path (`make e2e-stack`, synthetic seed
    of 322 items): 101 passed, 13 skipped. Both stacks torn down with `down -v --rmi local`; the
    copy is deleted.
  - Not run locally: actionlint (not installed here; the docs-infra agent ran 1.7.7 clean).
- **Environment note:** the web image build and the Linux baseline render fetch Google Fonts at
  build time. On this machine fonts.gstatic.com took about 12 s per file, which failed one
  `make up` (`next build` timed out on the fonts; the retry passed) and made one baseline render
  fall back to system fonts (redone, and the result checked by eye). A CI run on a slow network can fail the same way.

## 2026-12-30 — Phase 5 re-review fixes (fixer)

Source: the Phase 5 re-review of `docs/review/phase5-fixes.md` (open majors QA3-X06, N-01,
UX4-04, N1; minors listed there). Details and tests per finding are in
`docs/review/phase5-fixes.md`, section "Phase 5 re-review".

- **Category coverage on served recommendation pages (UX4-04, N1; ADR-0005 amendment).**
  `serving.recommend_page` shares every 12 ranks across the categories the user liked
  (weight = positives − 0.5 × passes per category, from weight 2, active with two or more
  such categories; at least 1 and at most 6 slots per category, at most 6 of any category per
  block). Chosen over the alternative "a second hybrid facet once likes span two clusters",
  which changes the strategy and so the evaluation, and which the QA3-X06 deferral (user
  decision) leaves open. Passes lower only the passed category's share, which is the
  serving-side answer to N1; down-weighting feed passes inside the strategies would change
  the evaluated strategies and is left for a pre-registered Phase 6 change.
- **Metrics are measured before the serving rules (NEW-02).** Stated in ADR-0007 (Phase 5
  re-review note), ANALYSIS caveat 9 and on the Evaluation page; how often the rules fire and
  their effect on NDCG@24 / ILD@24 is not measured (TBD).
- **Auth before the session lock (NEW-01; ADR-0005 amendment).** One extra primary-key read
  per session request.
- **Display titles and serving family keys (N5, N6 API side).** Display only; the catalog-side
  fixes (N4 category routing, N5 title cleaning, N6 dedupe family cap) are deferred to the next
  catalog revision because they change the bundle and so the evaluation numbers.
- **Docs: eval README now quotes the seventh run (N-01)**, guarded by
  `test_eval_readme_quotes_the_committed_reports`. ANALYSIS gains the SigLIP 2 point estimates
  and a power note (N-04), the grid-pick cap caveat (N-05 a), the commit-order and
  rule-code deviations (P4-ML-09, N-02). ADR-0002 gains its Phase 5 status amendment (N-03).
- **Not changed, on purpose:** nothing under `packages/ml` or the eval simulation modules, so
  the code hash `fe5dff08a865` of the committed reports still matches the tree and no eval
  re-run is needed. The stale docstrings of P4-ML-10 live in `tastegraph_ml` and are deferred
  for that reason (editing them changes the code hash the reports are pinned to).
- **Interfaces:** none of the frozen interfaces changed (Strategy protocol, event kinds,
  migrations, OpenAPI). `reactions_of` moved from `service.py` to `serving.py` (internal).
- **Gate results** (working tree on HEAD 13d3c88, clean clone + working-tree overlay at
  `p5-gate2`, nothing committed):
  - `make lint`, `make typecheck` clean; `make api-client` gives no diff.
  - `pytest` with coverage, against throwaway pgvector + MinIO containers (`tg-p5g2-test-*`,
    ports 55860 / 59860): 1,259 passed, 1 skipped (the opt-in model smoke test; first logged as
    1,258, corrected by the Phase 5 verification recount, P5V-03), coverage
    98.14 % on `tastegraph_ml` + `tastegraph_eval`; the no-skip check passes. After the last
    serving change (catalog-exhausted top-up) the API suite was re-run there: 206 passed.
    `make test-ci-scripts`: 52 passed, 0 skipped (psql through the throwaway container).
  - `make test-web`: 33 files, 258 tests passed. `make eval-smoke-check`: 0 errors,
    deterministic, committed `docs/eval/smoke` fresh.
  - `make e2e-mock` (darwin): 101 passed, 13 skipped. `make e2e-stack` (compose project
    `tg-p5g2`, ports 55860 / 59860 / 59861 / 58860 / 53860, synthetic seed of 322 items):
    101 passed, 13 skipped, then `down -v --rmi local`. The Linux visual baselines were not
    re-rendered: no screen they cover changed.
  - The clean copy is deleted.

## 2026-12-30 — Phase 5 verification fixes (final fixer)

Source: the Phase 5 verification findings P5V-01 (major), P5V-02 and P5V-03 (minor). Details
and tests per finding are in `docs/review/phase5-fixes.md`, section "Phase 5 verification".

- **Facet edits on top of coverage (P5V-01; ADR-0005 P5V-01 amendment).** A boost scales the
  boosted categories' coverage weight and per-block cap (mean boost of the facets behind each
  category's best-ranked items). A mute turns coverage off while it lasts. This was chosen over
  "coverage off for any edit", which was tried first and rejected: it let a boost lower its
  facet's share when coverage had been giving that facet extra slots. That variant failed the
  full-catalog e2e boost test 2 of 6 times, and the boosted share did not grow in 5 of 97
  offline sessions. Per-category quotas from a facet → category map were not possible, because
  the protocol exposes no facet membership.
- **Busy reads are retried in the web (P5V-02).** Recommendations grid: one wait on 429 / 503
  (Retry-After, capped at 5 s), and rate-limit wording when it still fails. Lab drawer: up to two
  waits on its reads. In the e2e helpers, `adopt` waits for the mirrored per-client bucket to
  refill, and `seedTwoTastes` tries 6 real-catalog category pairs instead of 3.
- **The Evaluation page reads both served-default conditions (P5V-03).** If the report has no
  facet-recovery cells for Hybrid and B, it names no default. The Phase 5 re-review fixer
  entry's pytest count is corrected to 1,259 passed.
- **Not changed, on purpose:** nothing under `packages/ml` or the eval simulation modules, so
  the committed reports' code hash `fe5dff08a865` still matches and no eval re-run is needed.
- **Interfaces:** none of the frozen interfaces changed (Strategy protocol, event kinds,
  migrations, OpenAPI). Internal additions: `serving.facet_boosts`,
  `serving.facet_edits_in_effect`, an optional `caps` argument of `serving.coverage_quotas`,
  and optional `busyWait` props on `RecommendationGrid` and `LabBody` (for tests).
- **Gate results.** Clean clone of HEAD 13d3c88 plus a working-tree overlay at `p5-gate3`;
  nothing committed; ports 55880 / 59880 / 59881 / 58880 / 53880, compose project `tg-p5r`.
  - `make lint`, `make typecheck` clean; `make api-client` gives no diff.
  - `pytest` with coverage, against throwaway pgvector + MinIO containers (`tg-p5r-test-*`):
    1,270 passed, 1 skipped (the opt-in model smoke test), coverage 98.14 % on
    `tastegraph_ml` + `tastegraph_eval`; the no-skip check passes. An earlier run on the same
    tree had 1 failure, in `test_phase2.py::test_concurrent_switches_and_events_keep_the_log_replayable`:
    a 503 from "PostgreSQL server … rejected SSL upgrade" on a container started seconds
    before. The API suite then passed alone (217 passed), and the full re-run on a fresh
    database is the result above. `make test-ci-scripts`: 52 passed, 0 skipped (psql through
    the throwaway container).
  - `make test-web`: 33 files, 263 tests passed. `make eval-smoke-check`: 0 errors,
    deterministic, committed `docs/eval/smoke` fresh.
  - `make e2e-mock` (darwin): 101 passed, 13 skipped. `make e2e-stack` (synthetic seed of
    322 items): 101 passed, 13 skipped, then `down -v --rmi local`.
  - Full-catalog stack (bundle `pv2-af83dde02a35`, 3,465 items, `make seed` path, served
    default `hybrid`), no retries. `profile-recs.spec.ts` `--repeat-each=3`: 12 passed, then
    `--repeat-each=6`: 24 passed. Whole suite `--repeat-each=2`: 202 passed, 26 skipped,
    0 failed. The API log over these runs holds 89 responses of 429, and none surfaced as a test
    failure. Then `down -v --rmi local`.
  - The clean copy is deleted.

## 2026-12-30 — Phase 6 fixer: infra blockers, doc accuracy, deploy templates

- **MinIO image swapped.** `minio/minio` left Docker Hub (repository 404), so `make up` failed
  on any machine without a cached copy. `infra/docker-compose.yml` now pins
  `pgsty/minio:RELEASE.2026-08-04T00-00-00Z@sha256:b6bf…2372`, the community build CI already
  used (same `server /data` command, env and curl healthcheck). `make check-images`: all 6
  pinned images resolve. ADR-0008 has a note. A cold-cache `make up` on a fresh machine is
  still to be timed.
- **`seed.sh` on Linux.** `file_size()` tried BSD `stat -f %z` first; on GNU it prints
  filesystem info and exits 0, so the archive size never matched (4 seed-script tests timed out
  in CI, and a Linux `make seed` re-downloaded 3.25 GB). GNU `stat -c %s` now goes first;
  `services/pipeline/tests/test_seed_script.py` 5 passed on macOS.
- **Default embedding.** `TASTEGRAPH_DEFAULT_EMBEDDING` now defaults to `hybrid` in
  `settings.py`, the space the evaluation ran in and compose serves; a unit test keeps the
  compose and code defaults equal. The API test fixture sets `siglip2-base` explicitly for its
  single synthetic space.
- **`results.json` alias removed.** The six `docs/eval/**/results.json` copies (identical to
  `report.json`, see the Phase 2 entry above) are deleted, and the API no longer falls back to
  `results.json`. The Phase 2 and Phase 3 entries that mention it are historical.
- **Reproducibility evidence.** Re-aggregating the main run from its checkpoint gave a report
  equal to the committed one in every key except provenance and timings, byte-identical
  charts, and a `RESULTS.md` that differs only in its provenance lines. Re-applying the tuning
  rules gave a byte-identical `rules.json`. A full re-simulation from a commit is still owed
  (EVALUATION.md §2 and limitation 10).
- **Deploy templates** for ADR-0009 are in `infra/deploy/` (Fly.io `fly.toml`, Vercel
  `vercel.json`, `env.production.example`), never executed. ADR-0009's draft names were
  corrected (`/v1/ready`, `NEXT_PUBLIC_MEDIA_URL`). Compose now passes `NEXT_PUBLIC_REPO_URL`
  to the web build.
- **Doc accuracy.** The hybrid ranks with `facet_blend = 0.5` (a 50/50 blend of B's and the
  facet's posterior), not B alone; C's like-share prune is off. Lighthouse and API latency
  claims now carry the Phase 6 re-check (`/evaluation` 90) and the earlier-catalog caveat; the
  budget disclosure lists every budget; the CI claims say the workflow has not run on GitHub.

## 2026-12-30 — Phase 6 final fixer: Evaluation summary view, mobile footer, credit line

- **`GET /v1/eval/report?view=summary` (additive).** The Evaluation page scored 90 in Lighthouse
  (one run 89) because it waited for the whole 8.3 MB report. The summary view keeps only what
  `apps/web/src/lib/eval-report.ts` reads. Floats in `cells` and `comparisons` are written with
  6 significant digits, unless that would change a number as the page prints it; then the
  original float is kept. `view=full` stays the default and is byte for byte. Gzipped size:
  1,423,300 B → 605,373 B. Lighthouse `/evaluation`: 96 (runs 95/96/96, LCP 1,420 ms; synthetic
  catalog, [perf.md](perf.md#phase-6-fix-the-evaluation-page-loads-a-summary-view)). The OpenAPI
  draft and the generated TS client carry the parameter. No strategy or evaluation code changed
  (code hash `fe5dff08a865`).
- **Mobile footer on stage pages (P6C-13).** On a phone the pair was shorter than the screen,
  so the site footer sat between the pair and the fixed action bar. On pages with the bar, the
  page area is now at least one screen tall (`100svh`), so the footer starts below the fold and
  stays one scroll away. The footer is not hidden, because the CC BY attribution belongs on every
  page. E2E: `P6C-13` in `apps/web/e2e/phase5.spec.ts`. Visual baselines re-rendered (darwin and
  `make e2e-baselines-linux`). `docs/media/mobile-compare.webp` was recaptured on a
  `make up && make seed` stack of this working tree (full 3,465-item catalog, own project name
  and ports, torn down after). The session was real: 10 swipes and 1 pair sent through the API,
  then the compare page shot with Playwright at the iPhone 13 viewport.
- **Footer credit (P6C-10).** The footer now carries the dataset README's credit line, "Credit
  for the data, including all images: Amazon.com", as `DATA_LICENSE.md` does.
- **ADR-0007 link.** The 2026-12-29 power-check amendment linked to a heading ANALYSIS.md does
  not have. It now points to `#what-was-run`. The pinned amendment range (lines 477–713) and its
  SHA-256 are unchanged.

## 2026-12-30 — Phase 7: `make eval` re-simulated from a clean commit (DoD 4)

- **What was run.** A fresh `git clone` of `cf35913` (clean tree, code hash `fe5dff08a865`)
  ran plain `make eval`, with no `--allow-dirty`, an empty checkpoint directory inside the clone,
  and the eval bundle `pv2-af83dde02a35` symlinked in at its usual relative path. It ran
  19,000 tasks, 76,000 sessions and 0 errors, and all 12 gates passed. Wall time was 1,992 s,
  with 6 workers and the load guard at 16, which paused submission 9 times.
- **Result.** The run key is `bc91abbd2044`, the same as the committed run. With
  `generated_at`, `timings`, `git_sha`, `git_dirty`, `command` and `latency` masked, the new
  `report.json` is identical to the committed one. All 19,000 checkpoint tasks match once
  `latency_ms` is dropped. Three of the four charts are byte-identical; `latency.svg` is not.
  `RESULTS.md` differs only in its provenance lines and the latency table. The commands and
  the comparison are in EVALUATION.md section 2.
- **Decision.** The committed `docs/eval` was kept as it is. Swapping in the clean-commit
  output would change only the provenance fields (`git_sha` `cf35913`, `git_dirty` false) and
  the latency numbers, and it would rewrite the file that `GET /v1/eval/report` serves. That
  swap can be a separate, deliberate step.
- **Surprise.** On the busier machine the re-run was faster than the original (1,992 s
  against 2,574 s). Wall time is not a stable figure here, so it stays a volatile field.

## 2026-12-30 — Phase 7 fix pass: deployment-prep review findings

- **Rate-limit key on Fly (DS-P7-01).** Fly appends the client's address and then the app's
  own shared IP to `X-Forwarded-For`, so `TASTEGRAPH_TRUSTED_PROXY_HOPS=1` would have put every
  visitor in one bucket. New setting `TASTEGRAPH_CLIENT_IP_HEADER` (`fly-client-ip` in
  fly.toml) wins when present; hops=2 is the fallback. Fly's docs do not say whether a
  client-sent `Fly-Client-IP` is overwritten, so DEPLOY.md §8 tests it on the first deploy.
- **Routing on the catalog, not the database (DS-P7-06).** With one machine, a database blip
  must not take the API out of routing while the in-memory catalog can still answer reads.
  New internal probe `GET /v1/serving` (not in the public OpenAPI); `/v1/ready` becomes a
  monitoring check. Trade-off: during an outage, session writes fail with 5xx at the API
  instead of at the edge. `hard_limit` 190 < uvicorn's 200 keeps a slot for the probe.
- **Narrow DB grants (DS-P7-05), no default password (DS-P7-04).** The API role reads the
  catalog and `alembic_version` only, writes the session tables, and may only append to
  `events`. Because the init script runs before the tables exist, the table grants live in
  `tastegraph_api.db.grants` and run after every migration; a test fails if a model table is
  not classified.
- **Migration step (DS-P7-08).** The owner URL no longer goes on alembic's command line
  (`alembic/env.py` reads `TASTEGRAPH_MIGRATION_DATABASE_URL`). Only "not reachable yet" is
  retried; a real migration error fails the release at once.
- **CPU is not the same size (DS-P7-02).** The local stack's 1 CPU is a full core; a Fly
  shared vCPU has a 6.25% baseline once its burst balance is spent. Production latency stays
  TBD until the sustained-load check in DEPLOY.md §8 has run.
- **Not re-run.** Docker Desktop was not answering and the shared disk was at 3.3 GiB free, so
  the prod stack was not brought up again after these changes (TBD).

## 2026-12-31 — Early results after stage 1, example result on the landing page

- **Why.** Evaluators stopped after the 10 swipes of stage 1 and never saw recommendations or a
  profile.
- **Early results.** The stage 1 → 2 pause now shows the top 6 recommendations (the same
  `GET .../recommendations` and "Why this?"), the first look if one has formed, and two actions:
  "Refine with quick comparisons" (stage 2, as before) and "Skip to my recommendations". The
  recommendations page offers the open stage again ("Refine with quick comparisons" / "Refine
  with a quick pick"), on mobile too. The later interstitials (2 → 3, 3 → done) are unchanged.
- **Example result.** "See an example result →" on the landing page clones a pre-filled session
  for each visitor (`POST /v1/sessions/example`) and opens its profile. Cloning per visitor was
  chosen over a read-only shared session: every page then works as for any session, and nobody
  can change what another visitor sees.
- **Events.** Both actions are logged in a new `journey_events` table, not in the strategy
  log, so replay, strategies and evaluation are untouched (ADR-0005 amendment 2026-12-31,
  migration `0002_journey_events`). The deploy must run the migration before the new API serves.
- **Not changed.** `packages/ml`, `packages/eval` and the strategies (`code_hash` fe5dff08a865).
  Resuming a skipped session from the landing page still opens the current stage (Compare),
  not the recommendations.
- **Review follow-ups.** The early-results screen has no route of its own, so the browser
  remembers it until the visitor picks Refine or Skip: a reload or a resume shows it again, and
  /browse never serves swipes past the target meanwhile. On phones its two actions stick to the
  bottom of the screen. The stage rail shows no current stage while the choice is open. An
  example clone never takes over "Resume" from the visitor's own session, its profile is titled
  "An example taste profile", and its note ("a sample set of reactions") shows on the
  recommendations page too. The recommendations page drops "Keep browsing" while stage 2 or 3 is
  open; its refine link is the way on. The journey-event cap is exact under concurrency (row lock
  on the session), the example draws from its own small rate bucket (0.1/s, burst 5) and no
  bucket is charged when another refuses, and the CI stack clones a fixture made on its
  synthetic catalog (`TASTEGRAPH_EXAMPLE_FIXTURE`).
