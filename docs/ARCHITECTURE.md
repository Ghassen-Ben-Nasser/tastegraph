# Tastegraph architecture

Tastegraph learns a person's furniture taste from how they react to product images: swipes,
pairwise choices and grid picks. It turns those reactions into an editable taste profile and
explained recommendations. This document covers the components, the data flow, the session
model, the strategy contract, the rules that shape a served page, catalog versioning, security,
measured latency, and what would change for a real catalog with real traffic.

Every claim names the file that implements it. Every number names the report or command it
comes from. Anything not measured says **TBD**.

**Contents**

1. [Components](#1-components)
2. [Data flow](#2-data-flow)
3. [Storage model](#3-storage-model)
4. [Sessions are an event log](#4-sessions-are-an-event-log)
5. [One swipe, end to end](#5-one-swipe-end-to-end)
6. [The strategy protocol](#6-the-strategy-protocol)
7. [Served-page rules](#7-served-page-rules)
8. [Catalog versioning and re-embedding without downtime](#8-catalog-versioning-and-re-embedding-without-downtime)
9. [Concurrency and load shedding](#9-concurrency-and-load-shedding)
10. [Security posture](#10-security-posture)
11. [Latency budget and measurements](#11-latency-budget-and-measurements)
12. [Deployment view](#12-deployment-view)
13. [Production considerations](#13-production-considerations)
14. [Decision index](#14-decision-index)

## 1. Components

| Component | Path | Stack | Role |
|---|---|---|---|
| Web app | `apps/web/` | Next.js App Router, TypeScript strict, Tailwind | Swipe deck, pair chooser, pick grid, profile with taste map, recommendations, Lab, Evaluation page |
| API client | `packages/api-client/` | openapi-typescript + openapi-fetch | Types generated from the API's OpenAPI schema. The web has no hand-written fetch types. |
| API | `services/api/` | FastAPI, Pydantic v2, SQLAlchemy 2 Core on asyncpg, Alembic | `/v1` sessions, events, profile, recommendations, Lab, catalog map, eval report, health, readiness, metrics |
| Strategies | `packages/ml/` | numpy + scipy only | The six preference-learning strategies, the frozen `Strategy` protocol and the replay helpers |
| Evaluation | `packages/eval/` | numpy, imports `packages/ml` | Simulated designers, metrics, bootstrap CIs, pre-registered gates, `report.json` and charts |
| Pipeline | `services/pipeline/` | Typer CLI, torch (MPS), transformers, Pillow | Offline ingest, cleaning, embedding, projection, thumbnails, load |
| Infra | `infra/` | docker compose, multi-stage Dockerfiles | Local stack and CI stack ([`infra/README.md`](../infra/README.md)) |

```mermaid
flowchart LR
  subgraph Browser
    WEB["apps/web<br/>Next.js + api-client"]
  end
  subgraph Online["Online (request path)"]
    API["services/api<br/>FastAPI /v1"]
    ML["packages/ml<br/>strategies, in-process"]
    CAT["CatalogView per space<br/>in memory"]
    PG[("PostgreSQL 16<br/>+ pgvector")]
    MEDIA[("Media store<br/>local /media or S3 / MinIO")]
  end
  subgraph Offline
    ABO[["ABO listings + images<br/>CC BY 4.0"]]
    PIPE["services/pipeline<br/>Typer CLI"]
    BUNDLE[("eval bundle<br/>data/derived")]
    EVAL["packages/eval<br/>make eval"]
    REPORT[("docs/eval/report.json")]
  end
  ABO --> PIPE
  PIPE -- "items, embeddings,<br/>projections" --> PG
  PIPE -- "AVIF / WebP variants" --> MEDIA
  PIPE --> BUNDLE --> EVAL --> REPORT
  EVAL -. imports .-> ML
  PG -- "loaded at start-up,<br/>hot-reloaded" --> CAT
  API -- "sessions, states,<br/>events" --> PG
  API --> ML
  ML --> CAT
  API -- "GET /v1/eval/report" --> REPORT
  WEB -- "JSON /v1" --> API
  WEB -- "image GETs" --> MEDIA
```

**Dependency rules.** Each package's `pyproject.toml` enforces these. No import-linter contract
exists, so a violation surfaces as a failing install or import.

- `packages/ml` depends on numpy and scipy only. No web, database, torch or pydantic code
  (`packages/ml/pyproject.toml`). Strategies see only a `CatalogView`
  (`packages/ml/src/tastegraph_ml/catalog.py`): item ids, the L2-normalised embedding matrix of
  one space, PCA coordinates, UMAP xy, cluster labels, medoids and categories.
- `packages/eval` depends on `packages/ml`, never on the API or the database. The code the API
  serves is the code the evaluation scored.
- `services/api` depends on `packages/ml` and never imports torch or a model
  (`services/api/pyproject.toml`). It owns the schema
  (`services/api/alembic/versions/0001_initial.py`) and the HTTP contract
  (`docs/api/openapi.yaml`).
- `services/pipeline` writes the database and the media store. It shares only the schema with
  the API.

**Two things are both called "hybrid".** The *embedding space* `hybrid` is SigLIP 2 and DINOv2
concatenated (1,536-d, ADR-0002). The *strategy* `hybrid` is Bayesian ranking plus facet
allocation (§6). Compose serves the hybrid strategy on the hybrid space
(`infra/docker-compose.yml`: `TASTEGRAPH_DEFAULT_STRATEGY=hybrid`,
`TASTEGRAPH_DEFAULT_EMBEDDING=hybrid`).

## 2. Data flow

```text
ABO tarballs ──► ingest ─► images ─► embed ─► dedupe ─► project ─► [originals] ─► load ──► Postgres + media store
                                                          │                                         │
                                                          └─► eval bundle ─► make eval ─► docs/eval  ▼
                                                                                       API start-up: CatalogView
                                                                                                    │
                                                                       browser ◄── JSON + image URLs┘
```

**Offline** (`services/pipeline/src/tastegraph_pipeline/`, run by `make seed` →
`infra/scripts/seed.sh` → `tastegraph-pipeline seed`). Each stage writes a content-hashed cache
under `data/derived/<stage>/<key16>/`, so re-runs are incremental.

| Stage | Module | Output |
|---|---|---|
| ingest | `ingest.py`, `curation.py`, `abo_rules.py`, `normalize.py` | English listings with a main image, a furniture and design-decor allowlist, normalised category / material / colour, family and category caps |
| images | `images.py`, `tarindex.py` | Decoded 256 px images read by offset from the unextracted tar, broken and low-res images dropped, 256 px AVIF / WebP variants, blur placeholders, studio alternates for room-scene mains |
| embed | `embed.py`, `embedders.py`, `zeroshot.py` | SigLIP 2 and DINOv2 vectors (768-d each), L2-normalised, tagged `model_version = <revision[:12]>+<preprocessing>`; zero-shot product-shot and brand-mark scores |
| dedupe | `dedupe.py` | pHash and cosine near-duplicates, design-family and model-line variants, brand-mark removals |
| project | `project.py` | PCA bases, UMAP 2-D, k-medoids clusters per served space; `projection_version` |
| originals | `hires.py` | 512 / 1024 px variants from ABO originals, fetched for the kept items only |
| load | `load.py` | Upserts items, images, embeddings and projections, then builds HNSW indexes |

The current catalog is `projection_version = pv2-af83dde02a35` with **3,465 items**
([`docs/data/pipeline_report.md`](data/pipeline_report.md), "Phase 5 catalog revision"). Every
cleaning threshold and count is in that report.

**Online.** At start-up the API loads every configured embedding space into one immutable
`LoadedCatalog` (`services/api/src/tastegraph_api/catalog_store.py`). That covers the
embedding matrix, PCA coordinates, UMAP points, clusters, item summaries and the prebuilt
catalog-map payload. `GET /v1/ready` reports `catalog: ok` only after that load. Nothing on the
request path reads the embeddings table again: strategies score the whole catalog in process
(ADR-0003). One worker holding all three spaces of the 4,447-item Phase 3 catalog used 438–492
MiB ([`docs/perf.md`](perf.md), runs 1–3). On the current 3,465-item catalog, one worker used
481.2 MiB on average and 490.4 MiB at most under the 50-session `hybrid` test (perf.md, "Phase 7
re-run", run P7-1).

**Images** never pass through the strategies. The API returns absolute variant URLs built from
`TASTEGRAPH_MEDIA_BASE_URL`. With the default `local` backend the API serves `data/media` at
`/media` with `Cache-Control: public, max-age=31536000, immutable`
(`services/api/src/tastegraph_api/main.py`, `ImmutableStaticFiles`). With `s3` the pipeline
uploads to MinIO, S3 or R2 and the browser fetches from there (`blobstore.py`, ADR-0008). Keys
are content-addressed (`img/{sha256[:16]}/{w}.{fmt}`), so every object is immutable.

## 3. Storage model

```mermaid
erDiagram
  items ||--o{ item_images : has
  items ||--o{ embeddings : "1 per (model, model_version)"
  projections ||--o{ projection_points : contains
  items ||--o{ projection_points : placed
  sessions ||--o{ strategy_states : "1 per strategy"
  sessions ||--o{ events : "append-only log"
  items {
    text id PK
    text category
    bool is_active
  }
  embeddings {
    bigint id PK
    text model
    text model_version
    int dim
    vector vec
  }
  projections {
    bigint id PK
    text model
    text model_version
    text kind
    text version
    bool is_active
  }
  sessions {
    uuid id PK
    bytea resume_token_hash
    text strategy
    text embedding_model_version
    bigint seed
  }
  strategy_states {
    uuid session_id PK
    text strategy PK
    int version
    jsonb state
    jsonb pending_selection
    bigint last_event_id
  }
  events {
    bigint id PK
    int seq
    text mode
    text kind
    jsonb payload
    text idempotency_key
    bytea request_hash
    float latency_ms
  }
```

Constraints that carry weight, all in `services/api/alembic/versions/0001_initial.py`:

- `events` is unique on `(session_id, seq)` and on `(session_id, idempotency_key)`. A CHECK
  ties `mode` to `kind`: interactions have `mode = kind`, edits have `mode IS NULL`, and
  `served` rows carry the served mode.
- A trigger (`trg_events_append_only`) rejects every `UPDATE` on `events`. `DELETE` stays
  allowed, so a session delete cascades and the retention purge works.
- `uq_projections_one_active` allows one active projection per `(model, model_version, kind)`.
  The pipeline's activation also deactivates other versions of the same `(model, kind)`
  (`load.py`, `_activate`), so each served model has exactly one active version.
- `embeddings.vec` is a dimensionless `vector`. Each `(model, model_version)` gets a partial
  expression HNSW index from `tastegraph_ensure_embedding_hnsw()`.

## 4. Sessions are an event log

A session is anonymous: a UUID plus a resume token. Its state is a function of its log, and
the stored snapshot is a cache of that function (ADR-0005 decision 1).

| Property | How | Where |
|---|---|---|
| **Append-only log** | Every interaction (`swipe`, `pair`, `grid`, `feed`), every profile edit (`remove_item`, `mute_facet`, `unmute_facet`, `boost_facet`, `set_exploration`, `undo`) and every impression (`served`) is one `events` row with a gap-free `seq` per session. An update trigger enforces append-only. | `0001_initial.py`; `service.py` `_append` |
| **Edits and undo are events** | `undo {target_seq}` drops the target from the state's observation list, and the strategy refits from what remains. Nothing is deleted from the log. | ADR-0005 decision 7; `packages/ml/src/tastegraph_ml/ledger.py` |
| **Idempotency** | Each client request carries an `Idempotency-Key`. The API stores it with `request_hash = sha256(canonical JSON body)`. A retry with the same key and body returns the stored result with `200` and `Idempotency-Replayed: true`. The same key with a different body is `422 idempotency-key-reused`. A concurrent duplicate that loses the unique-key race is replayed, or answered `409 idempotency-in-flight`. Server-written keys use reserved prefixes (`served:`, `edit:`, `example:`) that clients cannot send. UI choices (early results, example sessions) go in `journey_events`, which is never replayed. | `service.py` `post_event`, `_replayed`, `RESERVED_KEY_PREFIXES`; `security.py` `request_hash` |
| **Optimistic concurrency** | `strategy_states.version` is the lock. The write is `UPDATE … WHERE version = :v`. Zero rows, or a `(session_id, seq)` unique violation, rolls back and retries the whole transaction with jittered backoff: 4 attempts for writes, 8 for the serving `GET`s. After that the answer is `409 version-conflict`. A client may send `expected_state_version` for an explicit check. The web client does not, and relies on the retry. | `service.py` `_run`, `MAX_ATTEMPTS`, `MAX_GET_ATTEMPTS`, `_save` |
| **Served events** | Every selection and recommendation page the API shows is logged as a `served` row with the item ids actually shown. Applying `served` re-keys the strategy's RNG to a pure function of `(seed, seq)`. | `serving.py` `serve_select`, `serve_page`; `packages/ml/src/tastegraph_ml/serialization.py` `RngState.for_served` |
| **Deterministic replay** | Replaying the full log, `served` rows included, from `init_state(catalog, seed)` reproduces the stored state bit-for-bit, RNG position included. A Hypothesis property test checks this. Replay serves Lab strategy switches, recovery after a catalog change, and audits. | `packages/ml/src/tastegraph_ml/replay.py`; `packages/ml/tests/test_replay.py`; `service.py` `replay_log` |
| **Repeatable reads** | A served selection is memoised in `strategy_states.pending_selection` per `(mode, k)`, and recommendations per `(n, diversity)`. A refresh shows the same cards without another `served` row. The next client event or edit clears the memo. | ADR-0005 decision 5; `service.py` `_save` |
| **Bounded logs** | 2,000 rows per session (`TASTEGRAPH_MAX_SESSION_EVENTS`) and 500 interactions (`TASTEGRAPH_MAX_SESSION_EVIDENCE`). Past either cap the answer is `422 session-event-limit`. Both caps bound the cost of a replay. | `settings.py` |
| **Served-item check** | A swipe or feed event must answer an item this session was served. A pair or grid answer must match a served pair or grid that has no live answer yet. Otherwise `422 not-served`, and nothing is appended. | `service.py` `_check_served`; `TASTEGRAPH_STRICT_SERVED_CHECK` |

## 5. One swipe, end to end

1. **The card is already in the browser.** The deck fetched
   `GET /v1/sessions/{id}/next?mode=swipe&k=3`: the current card plus two more
   (`apps/web/src/components/deck/use-swipe-deck.ts`, `SWIPE_K = 3`). It warms the image
   variants of the next three queued cards (`warmImage` in `apps/web/src/lib/media.ts`).
2. **The user swipes right**, by gesture, the → key or the button. The deck advances
   optimistically and sends
   `POST /v1/sessions/{id}/events?next_mode=swipe&next_k=3` with
   `Authorization: Bearer <resume token>`, a fresh `Idempotency-Key` that is reused on retry,
   and the body `{event: {kind: "swipe", item_id, verdict: "like", dwell_ms}, selection_id, client_ts}`.
3. **Middleware**, outermost first: request context (assigns or echoes `X-Request-ID`, binds
   log context, times the request) → CORS → rate limit → body-size limit
   (`services/api/src/tastegraph_api/middleware.py`).
4. **Validation.** Pydantic v2 checks the body against the event union, discriminated by `kind`.
   Unknown fields are rejected (`extra = "forbid"` in `schemas.py`). An invalid body is a `422`
   problem.
5. **Authentication before queueing.** `sha256(token)` is compared in constant time with
   `sessions.resume_token_hash` on a short connection *before* the per-session lock is taken.
   A wrong token is `401` and never waits behind the owner's requests (`service.py` `hold`,
   `security.py` `tokens_match`).
6. **One transaction** (`service.py` `post_event`), under the session's lock:
   1. look up `(session_id, Idempotency-Key)`; a hit returns the stored result;
   2. read the active strategy's `strategy_states` row (version `v`);
   3. check that the item is in the catalog, was served to this session, and that the caps
      allow another interaction;
   4. decode the state and run `strategy.update(state, event)` on the strategy thread pool,
      timed into `events.latency_ms` and the per-strategy histogram;
   5. insert the swipe row (`seq = n`);
   6. build the next selection through `serving.serve_select` (inactive items masked, §7) and
      insert its `served` row (`seq = n + 1`);
   7. `UPDATE strategy_states SET state, pending_selection, version = v + 1 WHERE version = v`;
      zero rows means a concurrent writer, and the transaction is retried;
   8. commit.
7. **Response `201`**: `{event_id, seq, kind, strategy, state_version, replayed, latency_ms, next}`.
   The deck appends `next` to its queue. On an error it rolls back the optimistic step and shows
   a designed error state.

```mermaid
sequenceDiagram
  autonumber
  actor U as Designer
  participant W as apps/web
  participant A as services/api
  participant P as strategy pool
  participant D as Postgres
  participant M as media store

  W->>A: GET /v1/sessions/{id}/next?mode=swipe&k=3
  A->>D: read strategy_states (pending_selection)
  alt nothing pending for (swipe, 3)
    A->>P: serve_select(state, swipe, 3)
    P-->>A: Selection + served event + re-keyed state
    A->>D: INSERT served row, UPDATE state WHERE version = v
  end
  A-->>W: 200 Selection (3 cards, reasoning)
  W->>M: warm image variants of the queued cards
  U->>W: swipe right (like)
  W->>W: advance to the next card optimistically
  W->>A: POST /v1/sessions/{id}/events?next_mode=swipe&next_k=3 (Idempotency-Key)
  A->>D: check token hash (own short connection)
  A->>A: take the per-session lock
  A->>D: BEGIN, look up the Idempotency-Key
  alt key already stored with the same body
    A-->>W: 200 stored result (Idempotency-Replayed: true)
  else new key
    A->>D: read strategy_states (version v), check served item
    A->>P: update(state, swipe like)
    P-->>A: new state
    A->>D: INSERT swipe row (seq n)
    A->>P: serve_select(new state, swipe, 3)
    P-->>A: next Selection + served event
    A->>D: INSERT served row (seq n+1)
    A->>D: UPDATE strategy_states SET version = v+1 WHERE version = v
    alt 0 rows: concurrent writer
      A->>A: roll back, retry (up to 4 attempts), else 409
    else 1 row
      A->>D: COMMIT
      A-->>W: 201 EventAccepted + next Selection
    end
  end
```

The other session endpoints follow the same recipe (`docs/api/openapi.yaml`):

- **Pair and grid** answers take the same path, with a different `kind` and mode.
- **Profile edits** (`PATCH …/profile`) append one row per edit, validated against the live
  state first: unknown item, unknown facet of the active strategy, or invalid undo is `422`.
- **Recommendations** (`GET …/recommendations`, default `n = 24`, `diversity = 0.3`) go through
  `serving.serve_page`, append a `served` row and are memoised.
- **Strategy switch** (`PUT …/strategy`) catches the target strategy's state up with the log
  tail (`seq > state.event_count`), or replays the full log into a fresh state.
- **Lab comparison** (`POST …/lab`) replays the log into every strategy on a separate, bounded
  pool and appends nothing (`insights.py`).

## 6. The strategy protocol

`packages/ml/src/tastegraph_ml/protocol.py` defines the frozen protocol. Changing it requires an
ADR amendment.

| Method | Contract |
|---|---|
| `init_state(catalog, seed)` | Equal seeds give equal states. |
| `select_next(state, mode, k)` | Pure. Returns `(Selection, new_state)`, where only the RNG may differ. Never returns removed items. Every item carries a non-empty `reasoning` and a slot (and a `facet_id` for faceted strategies). |
| `update(state, event)` | Pure. Accepts every event kind and advances `event_count` by one. A facet edit naming an unknown facet is a no-op, so any log replays into any strategy. `served` changes no evidence and re-keys the RNG. |
| `recommend(state, n, diversity)` | Pure. `diversity` in [0, 1] (MMR, `lambda = 1 - diversity`). Only the RNG may change. |
| `profile(state)` | Deterministic. Returns the editable taste profile (facets, weights, confidence). |
| `diagnostics(state)` | Deterministic, small, JSON-compatible. This is what the Lab shows. |

State is a frozen, versioned JSON envelope (`to_dict` / `from_dict`) that carries its own RNG
(`serialization.py`). A strategy object is stateless configuration, so one instance is safely
shared across sessions and threads. The registry (`registry.py`) holds six names:

| Name | What it is | File |
|---|---|---|
| `random` | Uniform baseline | `strategies/random_baseline.py` |
| `popularity` | Cluster-density prior plus the centroid of likes. ABO has no sales signal, so this is a proxy. | `strategies/popularity.py` |
| `rocchio_mmr` (A) | One Rocchio taste vector, MMR-diversified | `strategies/rocchio_mmr.py` |
| `bayes_bt` (B) | Bayesian Bradley–Terry / logistic model on PCA coordinates, Laplace posterior, information-gain pairs, Thompson grids (ADR-0004) | `strategies/bayes_bt.py` |
| `multifacet` (C) | Mixture of taste facets (online DP-means over likes), one posterior each | `strategies/multi_facet.py` |
| `hybrid` | C's facets allocate slots and drive the profile; inside each facet, a 50/50 blend of B's posterior and the facet's own ranks the items (`facet_blend = 0.5`) | `strategies/hybrid.py` |

New sessions get `hybrid`. The pre-registered rule in ADR-0007 chose it on the Phase 5
evaluation run. The numbers and the rule are in [`docs/EVALUATION.md`](EVALUATION.md),
[`docs/eval/RESULTS.md`](eval/RESULTS.md) and [`docs/eval/ANALYSIS.md`](eval/ANALYSIS.md). If the configured name is not registered, the API
falls back to `rocchio_mmr`, then `random`, and logs it (`settings.py`, `default_strategy`).

## 7. Served-page rules

Strategies rank the whole catalog. `services/api/src/tastegraph_api/serving.py` decides what a
page actually shows. Every selection, recommendation page and Lab entry goes through it, so the
Lab's active entry is the page the user saw. The rules only filter or reorder strategy output.
Every served item keeps the strategy's own score and reasoning, and the `served` row records the
ids actually shown, so replay stays exact.

| Rule | Applies to | Behaviour | Constants |
|---|---|---|---|
| **Inactive mask** | everything served | Items the pipeline deactivated stay in the in-memory catalog, so old evidence still replays, but they are never served. The strategy is asked again for a longer list when the mask leaves a page short. | `MAX_REFILLS = 3` |
| **Family cap** | recommendation pages | At most 2 items of one design family (brand plus title stem, `catalog_store.family_key`) per 24 ranks, cumulative. A capped item comes back as soon as a later window allows it. | `FAMILY_CAP = 2`, `FAMILY_WINDOW = 24` |
| **Category coverage** | recommendation pages | Coverage turns on when likes span two or more categories, each with weight ≥ 2 (a like adds 1, a pass subtracts 0.5). Each block of 12 ranks is then shared across those categories in proportion to their weight, with at least 1 and at most 6 slots per category. The strategy's ranking is read 240 deep. Inside a block, items keep the strategy's order. | `COVERAGE_WINDOW = 12`, `CATEGORY_CAP = 6`, `MIN_GROUP_WEIGHT = 2.0`, `PASS_WEIGHT = 0.5`, `COVERAGE_DEPTH = 240` |
| **Boost on top of coverage** | recommendation pages | A category's weight and cap are scaled by the mean boost of the facets behind its best-ranked items, up to a whole block. A boosted look gains slots, and every other liked category keeps at least one. | `serving._boosted` |
| **Mute turns coverage off** | recommendation pages | While any facet is muted, the page is the strategy's own ranking, which already leaves the muted facet out. Unmuting, undoing, or boosting every facet equally restores coverage. | `serving.facet_boosts` |
| **Onboarding medoids** | swipe onboarding | A medoid that is inactive, or whose family has more than 10 items, is replaced by the nearest eligible item of its cluster. | `catalog_store.MEDOID_MAX_FAMILY = 10` |

With likes in at most one category and no facet edits, the strategy is called once with the
requested size. The page then equals the strategy's output minus inactive items and family
repeats. The offline evaluation calls the strategies directly, so its metrics are measured
before these page rules (ADR-0007, Phase 5 re-review note). The page rules are tested in
`services/api/tests/test_phase5_verify.py` and `test_phase5_fixes.py`.

## 8. Catalog versioning and re-embedding without downtime

The served version of each embedding space is selected by `projections.is_active`, never by a
timestamp (`catalog_store.py` module docstring). An embedding row's `model_version` encodes the
model revision and the preprocessing version (`embedders.py`), so a new model revision, or a
preprocessing change, produces new rows next to the old ones.

**Publishing a new catalog** (`tastegraph-pipeline seed` or `load`):

1. The load stage upserts items, embeddings and the three projections (`pca`, `umap2d`,
   `kmedoids`) of each served space. It deactivates items that dropped out (`items.is_active =
   false`, never deleted) and activates the new projection version, all in **one commit**
   (`load.py`, `run`).
2. After the commit it builds the partial HNSW index for each new `(model, model_version)`. The
   request path does not use HNSW, so the index can lag without effect.
3. Each API process checks a cheap signature at most every `TASTEGRAPH_CATALOG_REFRESH_S`
   seconds (default 30). The signature covers the active projections of the configured models
   plus an md5 of the active item ids. When it changes, the process loads the new catalog in a
   background task while requests keep using the old one, then swaps it in with one dict
   assignment. A space that fails to load keeps its old catalog (`CatalogStore.refresh`).
4. A session pinned to an old version is served from its model's active version on first use.
   Its log is replayed into the new view; events naming items the new version lacks become
   no-evidence placeholders in the replay, never in the log. The session row then moves to the
   new version (`service.py` `replay_log`, `_migrate`; ADR-0005 Phase 5 amendment).

**Rollback:** `tastegraph-pipeline activate <projection_version>` re-activates an older loaded
version (`load.py`, `activate_projection_version`). It switches projections only. Items that the
newer load deactivated stay inactive, and are masked from what is served
([RUNBOOK](RUNBOOK.md#catalog-version-flip-and-rollback)).

**Costs and limits.**

- During a swap a process briefly holds two catalogs in memory. That is why the compose memory
  limit is 2 GiB for one worker whose steady state was 438–492 MiB
  (`infra/docker-compose.yml`; [`docs/perf.md`](perf.md)).
- Behind a load balancer, replicas can disagree for up to one refresh interval. A session that
  one replica has migrated cannot be read by a replica that has not reloaded yet, and that
  replica answers `503` until it does.

## 9. Concurrency and load shedding

All in `services/api/src/tastegraph_api/compute.py`, `ratelimit.py` and `middleware.py`. The
defaults come from `settings.py`.

- **Strategy work runs off the event loop**, on a bounded thread pool:
  `TASTEGRAPH_STRATEGY_WORKERS = 4` threads plus `TASTEGRAPH_STRATEGY_QUEUE = 16` waiting
  calls. Any call beyond that gets `503` with `Retry-After`. numpy releases the GIL in its
  kernels, so `/v1/health` stays responsive while a large replay computes.
- **One session, one request at a time.** A per-session `asyncio.Lock` serialises a session's
  requests. Up to 16 may wait (`TASTEGRAPH_SESSION_MAX_WAITERS`); more get `429` with
  `Retry-After`. One hammered session therefore occupies at most one pool thread.
- **Lab comparisons** replay the log into six strategies. They run on a separate 2-thread pool
  with at most twice that many in flight, and have their own rate bucket.
- **Rate limits**, token buckets per client: 20 req/s with a burst of 60 overall; session
  creation 0.5/s, burst 30; Lab and strategy switch 1/s, burst 5. Requests that read a long log
  are charged extra tokens in proportion to its length. The client key is the TCP peer, or the
  `TASTEGRAPH_TRUSTED_PROXY_HOPS`-th `X-Forwarded-For` entry from the right, or, when
  `TASTEGRAPH_CLIENT_IP_HEADER` is set and present, that header (Fly: `Fly-Client-IP`; Fly
  appends its own app IP to `X-Forwarded-For`, so a hop count of 1 would put every visitor in
  one bucket). The buckets are in process memory (see §13).
- **uvicorn** answers `503` above 200 in-flight requests (`TASTEGRAPH_LIMIT_CONCURRENCY`).
- **BLAS is pinned to one thread per process** (`OPENBLAS_NUM_THREADS`, `VECLIB_MAXIMUM_THREADS`,
  `OMP_NUM_THREADS`, `MKL_NUM_THREADS` = 1 in `infra/docker/api/Dockerfile`). With default
  threading, p95 tail latencies were worse in the ADR-0006 benchmark (next-pair p95 53.65 ms
  against 26.63 ms at N = 50k).

## 10. Security posture

| Area | Measure | Where |
|---|---|---|
| Session auth | Anonymous sessions. The resume token is 32 random bytes, returned once and kept in `localStorage`, never in a URL. Only its SHA-256 is stored, and the comparison is constant-time. | `security.py`; `apps/web/src/lib/session-store.ts` |
| Input | Pydantic v2 models with `extra = "forbid"`; request bodies capped at 64 KiB (`413` beyond); `k`, `n` and grid sizes bounded. | `schemas.py`, `middleware.py` `BodyLimitMiddleware`, `routes.py` |
| Errors | RFC 9457 `application/problem+json` with stable `urn:tastegraph:problem:*` types and the request id. No stack traces in responses. | `problems.py` |
| CORS | Exact-origin allowlist; `*` is rejected at start-up. | `settings.py` `cors_origin_list` |
| Abuse | Per-client token buckets, per-session lock, bounded pools, log caps, served-item check (§9, §4). | `ratelimit.py`, `compute.py`, `service.py` |
| Ops endpoints | `/metrics` answers 404 unless `TASTEGRAPH_METRICS_TOKEN` is set, then needs that bearer token. `/docs` and `/redoc` are off by default; `/openapi.json` is public. | `routes.py`, `settings.py` |
| Database | The API connects as `tastegraph_app`: DML and sequence use only, no DDL, no superuser. Migrations run as the owner role through `TASTEGRAPH_MIGRATION_DATABASE_URL`, which the entrypoint unsets before starting the server. | `infra/db/init/002_roles.sh`, `infra/docker/api/entrypoint.sh` |
| Containers | Non-root users (`app` uid 10001, `node`); api and web drop all capabilities and run on a read-only root filesystem; `no-new-privileges`; CPU, memory and PID limits; published ports bind to 127.0.0.1. | `infra/docker/*/Dockerfile`, `infra/docker-compose.yml` |
| Supply chain | Base images and pulled images pinned by digest; GitHub Actions pinned to commit SHAs (a test fails on any tag); `pnpm audit` and `pip-audit` in CI, with each accepted advisory justified in the Makefile. | `infra/docker-compose.yml`, `.github/workflows/ci.yml`, `scripts/ci/tests/test_ci_scripts.py`, `Makefile` |
| Web | CSP built from the build-time API and media origins, `X-Frame-Options: DENY`, `nosniff`, `Referrer-Policy`, `Permissions-Policy`. | `apps/web/next.config.ts` |
| Downloads | ABO archives verified by size and SHA-256 before use; only expected tar members extracted; originals' paths validated against a strict pattern and bodies against the S3 ETag. | `infra/scripts/seed.sh`, `scripts/originals/fetch_selected.py` |
| Secrets | None in the repo. Every credential comes from the environment; the compose defaults are for local development only. | `.gitignore`, `infra/docker-compose.yml` |
| Retention | `tastegraph-api-purge` deletes sessions idle for more than 30 days, cascading to their states and events. | `services/api/src/tastegraph_api/purge.py` |

Not in place: user accounts, TLS termination (the hosting platform's job), and a shared rate
limit store for more than one replica.

## 11. Latency budget and measurements

Brief budgets: next-item selection p95 < 120 ms and recommendations p95 < 300 ms server-side,
FCP < 1.5 s. Measured on an Apple M3 Pro, with k6 and the stack on the same host over loopback,
50 concurrent sessions, 5 minutes steady. The first rows are the Phase 7 re-run on the current
build (images from commit `cf35913`; the serving-code changes since then are off the measured
request path, perf.md) and the 3,465-item catalog (`pv2-af83dde02a35`). The rows marked
"Phase 3" are from the earlier 4,447-item catalog (`pv2-6bf62ff330e9`). Source:
[`docs/perf.md`](perf.md), which has the commands, raw outputs and machine details.

| Path | Budget | Measured p95 | Source |
|---|---|---|---|
| `GET …/next` (swipe / pair / grid), `hybrid`, current build | < 120 ms | 16.0–39.0 ms | perf.md "Phase 7 re-run", P7-1 |
| `POST …/events` plus the next selection, one round trip, `hybrid`, current build | < 120 ms | 19.1–33.5 ms | perf.md P7-1 |
| `GET …/recommendations?n=24`, `hybrid`, current build | < 300 ms | 131.3 ms (p99 435.7 ms; 98.4% within 300 ms server side). Repeats: 420.4 ms (89.9% within 300 ms) and 172.1 ms (98.6%) | perf.md P7-1, P7-3, P7-4 |
| Errors, `hybrid`, current build | — | 0 of 14,530 requests | perf.md P7-1 |
| Other strategies, current build, one run each: slowest next / slowest event + next / recommendations | as above | `bayes_bt` 41.4 / 54.7 / 109.2 ms; `multifacet` 66.1 / 64.6 / **351.7 ms (over budget)**; `rocchio_mmr` 43.9 / 35.2 / 61.9 ms; `popularity` 19.0 / 23.9 / 49.8 ms; `random` 17.0 / 20.6 / 17.3 ms; 0 errors in every run | perf.md P7-5 to P7-9 |
| `GET …/next` (swipe / pair / grid), Phase 3 | < 120 ms | 11.0–17.5 ms | perf.md runs 1–2 |
| `POST …/events` plus the next selection, Phase 3 | < 120 ms | 14.2–23.4 ms | perf.md runs 1–2 |
| `GET …/recommendations?n=24`, Phase 3 | < 300 ms | 18.1 ms (`bayes_bt`), 34.4 ms (`hybrid`) | perf.md runs 1–2 |
| Saturation, one uvicorn worker, Phase 3 | — | about 197 req/s at about 95% of one core; pair-event p95 121.3 ms | perf.md run 3 |
| Saturation, four workers, Phase 3 | — | 224 req/s, every p95 ≤ 41.5 ms | perf.md run 4 |
| Lighthouse desktop, 6 pages, cold (earlier full catalog) | ≥ 90 | performance 97–99, accessibility 100, best practices 100; FCP 207–209 ms, LCP 928–1,296 ms | perf.md §1 |
| Lighthouse re-check on the current build (synthetic catalog, commit `156e31f`) | ≥ 90 | 98 / 100 / 100 on five pages; `/evaluation` 90 (runs 89, 90, 90; LCP 2,146 ms) because it waited for the 8.3 MB report | perf.md, "Phase 6 re-check" |
| Lighthouse after the report fix (synthetic catalog; `GET /v1/eval/report?view=summary`) | ≥ 90 | 97–99 / 100 / 100 on all six pages; **`/evaluation` 96** (runs 95, 96, 96; LCP 1,420 ms) | perf.md, "Phase 6 fix" |
| Strategy math alone, synthetic N = 10k, d = 128, 40 events (p95) | — | next pair 6.27 ms, recommendations 0.71 ms (numpy 2.5.5 re-measurement; the first measurement gave 9.34 and 1.11 ms) | ADR-0006 "Phase 3" table, perf.md §3, `scripts/bench/per_request_bench.py` |
| In-process strategy calls in the evaluation run, current catalog (p95) | — | `hybrid`: `select_next` 3.8 ms, `recommend` 50.4 ms; `bayes_bt`: 3.6 / 14.2 ms | [EVALUATION §6.9](EVALUATION.md#69-latency) |

What these numbers do not cover:

- On the current build, `hybrid` recommendations p95 rose from 34.4 ms (Phase 3) to 131.3 ms
  in the best run, and about 1.6% of them took longer than 300 ms server side. That is in line
  with the in-process `hybrid` recommend p95 of 50.4 ms. The slowdown is not `hybrid`-only:
  `bayes_bt` recommendations also went from p95 18.1 ms (Phase 3) to 46.3 ms (P7-2) and
  109.2 ms (P7-5). That points at work common to every strategy, such as the served-page rules
  (category coverage reads 240 ranks deep), but no run isolates it: **TBD**.
- The same `hybrid` run repeated three times gave a recommendations p95 of 131.3, 420.4 and
  172.1 ms on the shared laptop, so the 300 ms budget is not reliably met at 50 sessions there,
  and one run per strategy cannot rank strategies that are close. `multifacet` (C, not served)
  was over budget in its one run (351.7 ms). The saturation rows were not repeated on the
  current build: **TBD**.
- There is no network round trip, and client and server share the CPU. Every number is from a
  full M3 Pro core; a Fly `shared-cpu-1x` has a 6.25% CPU baseline once its burst balance is
  spent (docs/DEPLOY.md §8). Latency on a deployment host is **TBD (after deployment)**.
- Postgres was not the bottleneck: at most 27% CPU and at most 22 open connections even with
  four workers (perf.md). The limit is API CPU per process.

## 12. Deployment view

```mermaid
flowchart TB
  subgraph Local["Local: make up, make seed"]
    lweb["web: next start"] --> lapi["api: uvicorn"]
    lapi --> lpg[("postgres 16 + pgvector")]
    lapi --> lmedia[("data/media served at /media")]
    lminio[("MinIO, used with TASTEGRAPH_MEDIA_BACKEND=s3")]
    lpipe["pipeline: make seed"] --> lpg
    lpipe --> lmedia
    lpipe -.-> lminio
  end
  subgraph Prod["Production target (ADR-0009, not deployed)"]
    vercel["Vercel: apps/web"] -->|"HTTPS /v1"| papi["API host: Fly.io Machine"]
    papi --> ppg[("Managed Postgres + pgvector")]
    vercel -->|"image GETs"| cdn[("Cloudflare R2 + CDN")]
  end
```

- **Web on Vercel** is the user's decision (ADR-0009). **API host, managed Postgres and object
  storage** are proposed in ADR-0009 (one always-on Fly.io Machine, Fly Managed Postgres in the
  same region, an R2 public bucket) and need the user's approval before any account exists.
- Live demo URL: **TBD (after deployment)**.
- The API container is stateless; session state lives in Postgres. Run migrations once as a
  release step (`TASTEGRAPH_MIGRATE_ON_START=0` on the servers), never from several replicas at
  start-up (`infra/docker/api/entrypoint.sh`).
- The pipeline runs on a developer machine (MPS) and loads the production database and bucket
  once per catalog version. Point `TASTEGRAPH_DATABASE_URL` and `TASTEGRAPH_S3_*` at production.
- **Deploy guide:** [`docs/DEPLOY.md`](DEPLOY.md) has every step in order, with the ones that
  need the user's go-ahead marked. `infra/docker-compose.prod.yml` (`make up-prod`, `seed-prod`,
  `smoke-prod`, `down-prod`) runs the production images with production settings locally.
- **Routing vs readiness:** Fly routes on `GET /v1/serving` (the catalog is in memory; no
  database query once loaded), so a database blip does not take the only machine out of
  rotation. `GET /v1/ready` (database, migrations, catalog) is a monitoring check.

## 13. Production considerations

What would change for a real catalog and real traffic. None of this is built.

| Topic | Now (demo) | For a real catalog and traffic |
|---|---|---|
| Catalog size | 3,465 items, whole-catalog numpy scoring in every process | Exact scoring stays cheap up to tens of thousands of items (ADR-0006: next pair 26.63 ms p95 at N = 50k, synthetic). Beyond that, retrieve a candidate set with pgvector HNSW or a dedicated ANN index, then score candidates exactly. The partial HNSW indexes already exist (ADR-0003, ADR-0005 decision 6). |
| Memory per process | Every worker holds every space (438–492 MiB here) | Serve one space per deployment, or share the matrix across workers (memory-mapped `.npy`), so worker count follows CPU, not RAM. |
| Catalog updates | Batch re-seed and a version flip | New inventory arrives continuously. Embed new items incrementally, insert them into the active version, and give new items an exploration bonus (cold start). Re-projection (UMAP, medoids) stays a batch job. |
| Photos | Studio product shots; room scenes replaced or dropped | Real catalogs mix lifestyle and studio photos. Embed a studio crop, or keep both embeddings and learn which one carries taste. |
| Duplicates | Family keys from brand plus title stem, cosine thresholds | Use the maker's own product and variant ids for family grouping, and keep the cosine rules as a fallback. |
| Signals | Swipes, pairs, grid picks, profile edits; `dwell_ms` is recorded but not used by any strategy | Use dwell, saves, add-to-board and purchase events as weaker implicit signals; measure their value offline from the event log first. |
| Evaluation | Simulated designers with held-out ground truth (ADR-0007) | A/B tests on real designers: interactions to a first save, save rate per served page, and return visits. The event log already has the impression (`served`) rows these metrics need. |
| Replicas | One process holds rate limits and per-session locks | Put rate limits in a shared store (Redis); route a session to one replica, or move the per-session lock into Postgres (advisory lock); keep replicas on one catalog version, or drain before flipping. |
| Accounts | Anonymous resume tokens | Real accounts, session merge on sign-in, deletion on request (the cascade already exists). |
| Observability | JSON logs, Prometheus `/metrics`, `events.latency_ms` | Scrape `/metrics`, alert on p95 per route and strategy, on 409 and 503 rates, and on catalog reload failures (`CatalogStore.last_error`). |

## 14. Decision index

| ADR | Topic |
|---|---|
| [ADR-0001](adr/ADR-0001-dataset.md) | Dataset (ABO, CC BY 4.0) and catalog scope |
| [ADR-0002](adr/ADR-0002-embedding-models.md) | Embedding models (SigLIP 2, DINOv2, hybrid), versions, normalisation |
| [ADR-0003](adr/ADR-0003-vector-store.md) | pgvector as system of record; in-process exact scoring on the hot path (measured) |
| [ADR-0004](adr/ADR-0004-posterior-method.md) | Posterior method (Bradley–Terry / logistic, Laplace) |
| [ADR-0005](adr/ADR-0005-state-persistence.md) | Session state, event log, idempotency, concurrency, catalog-version amendments |
| [ADR-0006](adr/ADR-0006-realtime-vs-async.md) | What runs offline, per request and in the background (measured) |
| [ADR-0007](adr/ADR-0007-simulation-ground-truth.md) | Simulation ground truth and the pre-registered served-default rule |
| [ADR-0008](adr/ADR-0008-image-storage.md) | Image variants and storage |
| [ADR-0009](adr/ADR-0009-deployment-target.md) | Deployment target (web decided, the rest proposed) |

Operations: [`docs/RUNBOOK.md`](RUNBOOK.md). Day-by-day trade-offs:
[`docs/DECISIONS_LOG.md`](DECISIONS_LOG.md).
