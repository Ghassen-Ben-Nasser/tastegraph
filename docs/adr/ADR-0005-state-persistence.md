# ADR-0005: Session, strategy-state and event persistence

- **Status:** Accepted
- **Date:** 2026-12-29
- **Implements:** `services/api/alembic/versions/0001_initial.py`, `services/api/src/tastegraph_api/db/`, `docs/api/openapi.yaml`, `packages/ml/src/tastegraph_ml/replay.py`
- **Amended:** 2026-12-29 (Phase 0 review, before the interface freeze): `served` event and bit-for-bit replay (decision 1), `undo` applied by `update` (decision 7), facet edits on unknown facets are no-ops (decision 4). No migration was released before the amendment, so `0001_initial` was edited in place.

## Context

The brief requires:

- server-persisted session state, so a refresh never loses progress (§1.2);
- strategy state that is "serializable (persist per session in Postgres as JSONB/bytea with a schema version)" (§2.3);
- an append-only `events` table (session_id, ts, mode, payload, strategy, latency_ms) as the instrumentation layer (§2.5);
- an idempotency key on interaction POSTs, so a mobile double-tap does not double-count (§2.5);
- optimistic concurrency on strategy state via a version column (§2.5);
- a live strategy switch in Lab mode (§1.1.7);
- embeddings for at least two models with different versions in pgvector with an HNSW index, re-embeddable without downtime (§2.2).

Frozen orchestrator decisions that constrain this ADR:

- Strategy state is a JSON-compatible dict with `schema_version`. Numpy arrays are encoded as `{"dtype","shape","b64"}`.
- The numpy `Generator` (PCG64) state lives inside `State`, so `select_next` and `recommend` return a new state.
- `update` is pure.

The questions this ADR answers:

1. How is state stored and versioned?
2. How are concurrent writes handled?
3. How is idempotency implemented?
4. How does a strategy switch keep its evidence?
5. What does a state-mutating `GET` mean?
6. How does one `embeddings` table hold vectors of different dimensions behind HNSW?

## Options considered

### A. State storage format

| Option | Pros | Cons |
|---|---|---|
| **A1. JSONB document (arrays as base64 inside it)** | Matches the frozen `to_dict` format exactly. It can be read with `psql` and `jsonb_path_query` for debugging and Lab. One column, one codec. | Base64 adds 4/3 size overhead. JSONB is rewritten whole on each update. Random float bytes do not compress (see Measurements). |
| A2. `bytea` (msgpack / npz) | Smallest on disk, no base64. | Opaque in SQL. A second codec next to the frozen JSON one. Harder to debug. |
| A3. Normalised tables (posterior mean rows, facet rows) | Queryable. | Every strategy has a different shape. Couples the DB schema to ML internals and needs a migration per model change. |
| A4. No stored state: rebuild from events every request | A single source of truth. | O(events) per request. Bayes Laplace refits per replayed event would break the 120 ms p95 budget as sessions grow. |

### B. Concurrency control

| Option | Pros | Cons |
|---|---|---|
| **B1. Optimistic: `version int`, `UPDATE … WHERE version = :expected`** | No locks held across Python compute. The conflict is visible to the client (409 + current version). Maps to SQLAlchemy `version_id_col`. | A conflict needs a retry. |
| B2. Pessimistic `SELECT … FOR UPDATE` | Never conflicts. | Holds a row lock during strategy compute. A stuck request blocks the session. Hides races instead of surfacing them. |
| B3. Last-write-wins | Trivial. | Silently loses an interaction on a double-submit or a second tab. Breaks the "never double-count / never lose" requirement. |

### C. Idempotency

| Option | Pros | Cons |
|---|---|---|
| **C1. `UNIQUE (session_id, idempotency_key)` on `events` + `request_hash`** | The event row *is* the idempotency record. It is atomic with the state update in one transaction. Nothing extra to expire. | Keys live as long as the event (fine: one per interaction). |
| C2. Separate idempotency table / Redis with TTL | Generic; can cache full responses. | A second store (or a second table to keep consistent). Redis is not otherwise needed. |

### D. Strategy switch (Lab)

| Option | Pros | Cons |
|---|---|---|
| **D1. One state row per (session, strategy) + `last_event_id` watermark. On switch, catch up by replaying events with `seq > state.event_count` (`last_event_id` is informational), or replay all events into a fresh `init_state(catalog, session.seed)`.** | Switching never loses evidence. Switching back is cheap. Every strategy sees the same evidence, which makes the live comparison fair. | Replay cost is O(events) once per switch. That is acceptable for a session of ~20–60 interactions, and it is measured in Phase 2. |
| D2. A single state row, converted between strategies | Simple. | States are not convertible between strategies. Evidence would be lost. |

### E. Embeddings with different dimensions + HNSW

pgvector builds HNSW only over a fixed-dimension column. SigLIP-family and DINOv2 models, plus the held-out evaluation model, may differ in dimension. Even when they match, the indexes must not mix spaces.

| Option | Pros | Cons |
|---|---|---|
| **E1. One `embeddings` table with a dimensionless `vector` column + one partial expression HNSW index per (model, model_version): `USING hnsw ((vec::vector(d)) vector_cosine_ops) WHERE model = … AND model_version = …`** | Matches the frozen single-table schema with `unique(item_id, model, model_version)`. Adding a model version is data (a backfill + one function call), not a migration. Each index covers only its own rows. Old and new versions coexist, so a re-embed has no downtime. | Queries must repeat the exact cast and predicate. `knn_statement()` encapsulates this, and the planner use was verified with `EXPLAIN`. A `CHECK (vector_dims(vec) = dim)` guards the data. |
| E2. One table per model (`embeddings_siglip2`, `embeddings_dinov2`) with typed `vector(d)` | Simple typed indexes. | Contradicts the frozen schema. A new model needs a migration plus new ORM code. Cross-model queries need `UNION`s. |
| E3. Pad every vector to the max dimension | One typed index. | Wrong cosine for padded spaces unless re-normalised. Mixes spaces in one graph. Wastes memory. |

## Decision

1. **A1 + A4 combined: JSONB snapshot plus event log as the source of truth; replay is bit-for-bit.** `strategy_states.state` is the frozen JSON dict (JSONB). `events` is the authoritative, append-only history, numbered `seq = 1, 2, 3, ...` per session without gaps. The snapshot is a cache of `fold(update, events)` and can always be rebuilt exactly, RNG position included, from `init_state(catalog, session.seed)` plus `tastegraph_ml.replay.replay` over the full log, given the same catalog / projection version. Three rules make that true (protocol contract in `packages/ml/src/tastegraph_ml/protocol.py`):
   - **every** logged event goes through `Strategy.update` in `seq` order, including `undo` (decision 7) and `served`;
   - `select_next` / `recommend` may only change the in-state RNG;
   - whenever the API serves a selection or a page of recommendations, it appends a non-evidence **`served`** event (`call`, `mode`, `strategy`, `item_ids`, `k`, `diversity`) and persists `update(state, served)`, which sets the RNG to `RngState.for_served(seed, seq) = PCG64(SeedSequence([seed, SERVED_RNG_DOMAIN, seq]))`, a pure function of the session seed and the event position. The helpers `serve_selection` / `serve_recommendations` do this in one call. Because the re-key overwrites whatever the serving call drew, "select, then apply `served`" and "apply `served`" give the same state, which is what a replay computes. The row is appended on every serve, also when the pool is exhausted and `item_ids` is empty, so `Selection.served_seq` is never null and the persisted state never diverges from a replay.

   `served` doubles as the impression log (what was shown, by which strategy, for analytics and the Lab timeline). The Hypothesis property test `test_replay_of_full_log_is_bit_for_bit` in `packages/ml/tests/test_replay.py` drives random sessions (selections in every mode, recommendations, evidence, edits, facet edits, undo) through the serve helpers and asserts that the replayed state's `to_dict()` equals the live state's, and that the next selection is identical. `schema_version` sits both in the column and inside the dict. Loading a state with an unknown `schema_version` triggers a rebuild from events rather than a hand-written upgrader. Hand-written upgraders are added only if replay becomes too slow.
2. **B1 optimistic concurrency.** `strategy_states.version` starts at 1 and increments on every write (`version_id_col` in the ORM; Core writes use `WHERE version = :v`). Clients may send `expected_state_version`. A mismatch returns `409 urn:tastegraph:problem:version-conflict` with `current_state_version`. Without it, the server retries internal races up to 3 times before returning 409.
3. **C1 idempotency in the event log.** `events` has `UNIQUE (session_id, idempotency_key)` and `request_hash = sha256(canonical JSON of the body)`. Per request, in one transaction:
   1. look up the key;
   2. if found with the same hash, return the original result (`200`, `Idempotency-Replayed: true`);
   3. if found with a different hash, return `422 idempotency-key-reused`;
   4. if not found, load the state, apply `update`, insert the event (a unique violation from a concurrent duplicate means `409 idempotency-in-flight`, and the client retries to get the replay), then update the state with `WHERE version = :v`, and commit.

   The `Idempotency-Key` header is required on `POST …/events` and `PATCH …/profile`.
4. **D1 per-strategy state rows** with PK `(session_id, strategy)` and a `last_event_id` watermark (the state itself also knows its `event_count`, which equals the `seq` of the last applied event). `sessions.strategy` names the active one. `PUT /v1/sessions/{id}/strategy` catches up an existing state with the log tail (`tastegraph_ml.replay.catch_up`): the tail query is always `WHERE session_id = :s AND seq > state.event_count ORDER BY seq`, never by the global `events.id`. `strategy_states.last_event_id` is informational only (it records the `events.id` of the last applied row for debugging and analytics joins) and must not be used to select the tail or replays the full log into a fresh `init_state(catalog, session.seed)` (`replay`), and reports `replayed_events`. The tail includes the `served` rows written while another strategy was active, so the result is deterministic. Facet ids are strategy-specific and not stable across strategies (`multifacet`'s `f2` does not exist in `random`, `popularity` or `rocchio_mmr`). The protocol therefore makes a facet edit (`mute_facet`, `unmute_facet`, `boost_facet`) that names an unknown facet a **no-op** inside `update` (it never raises), so any log replays into any strategy. For live `PATCH …/profile` edits, the API checks the facet id against the active strategy's `profile()` and answers 422 `unknown-facet` *before* appending, so a stored log never contains an edit that was invalid when it was made.
5. **Pending selection makes `GET …/next` repeatable.** Serving a selection appends a `served` event and persists the re-keyed state (decision 1). The selection is also stored in `strategy_states.pending_selection` together with its `(mode, k)` and `served_seq`. A repeated `GET` with the same `(mode, k)` returns it unchanged, without calling the strategy and without another `served` row, so a refresh neither reshuffles cards nor inflates the impression log. Any accepted client event or edit clears it. Recommendations are memoised per `(n, diversity)` until the next client event or edit, with the same effect. `GET` is therefore *safe* from the client's point of view and idempotent in effect, although the server writes a log row and the RNG state the first time.
6. **E1 partial HNSW indexes per embedding space**, created by the SQL function `tastegraph_ensure_embedding_hnsw(model, model_version, dim, m=16, ef_construction=64)` (migration 0001). Python mirrors are in `db/vector.py` (`ensure_hnsw_index`, `hnsw_index_name`, `knn_statement`). The pipeline calls the function after it backfills a model version. Whether online kNN actually goes through this index or through in-process numpy brute force is ADR-0003's measured decision. This schema supports both.
7. **Edits and undo are events, applied with `update`.** Profile edits are stored in `events` with `mode IS NULL` and kinds `remove_item | mute_facet | unmute_facet | boost_facet | set_exploration | undo`. `undo {target_seq}` retracts an earlier evidence or edit event of the session (swipe deck "Undo last", the toast after "Remove", and un-remove). The state keeps its **observation list** (`InteractionLedger.history`: every evidence and edit event that is not undone, with its `seq`). `update(state, undo)` drops the target from that list and rebuilds every derived field from what remains; strategies with a posterior refit from the same list, which ADR-0004 does on every update anyway, so the result is exactly the state the session would have without the target. `served` and `undo` rows are not observations and cannot be undone (redo = send the original event again). The API validates an undo before appending it (the target is in the observation list; else 422 `invalid-undo`). Interactions are stored with `mode = kind ∈ {swipe, pair, grid, feed}`; `served` rows with `mode` = the served mode (`feed` for recommendations), a server-generated `idempotency_key` (`served:<request id>`) and `request_hash` over the request parameters. These rules are enforced by CHECK constraints (with explicit `mode IS NOT NULL` terms, because a CHECK that evaluates to NULL passes), and an `UPDATE` on `events` is rejected by a trigger (`trg_events_append_only`). `DELETE` stays allowed, for session deletion (FK cascade) and retention purges.
8. **Sessions are anonymous.** `sessions.id` is a server-generated UUID. The `resume_token` (≥ 32 random bytes, returned once) is sent as `Authorization: Bearer`. Only its SHA-256 is stored (`resume_token_hash`, 32 bytes, CHECKed). `seed` is stored so that replays are deterministic.

### Final schema (migration `0001_initial`)

| Table | Key columns | Notes |
|---|---|---|
| `items` | `id text PK` (ABO item id), `title`, `category`, `product_type`, `brand`, `color`, `material`, `style`, `attributes jsonb`, `license`, `is_active` | Written by the pipeline. |
| `item_images` | `id text PK`, `item_id FK`, `role main\|alternate`, `width`, `height`, `storage_key`, `variants jsonb`, `blur_data_url`, `phash bigint` | Unique partial index: one `main` per item. |
| `embeddings` | `id bigint identity PK`, `item_id FK`, `model`, `model_version`, `dim`, `vec vector`, `created_at` | `UNIQUE(item_id, model, model_version)`; `CHECK vector_dims(vec)=dim`; per-space partial HNSW (cosine). |
| `projections` | `id`, `model`, `model_version`, `kind umap2d\|pca\|kmedoids`, `version`, `params jsonb`, `artifact jsonb` (e.g. PCA basis, `{dtype,shape,b64}`), `n_items`, `is_active` | Unique partial index: one active projection per (model, version, kind). |
| `projection_points` | PK `(projection_id, item_id)`, `coords real[]`, `cluster`, `is_medoid` | UMAP xy, PCA coordinates, cluster labels and medoids, i.e. everything `CatalogView` needs. |
| `sessions` | `id uuid PK`, `resume_token_hash bytea UNIQUE`, `strategy`, `embedding_model`, `embedding_model_version`, `seed`, `created_at`, `updated_at`, `last_seen_at` | |
| `strategy_states` | PK `(session_id, strategy)`, `schema_version`, `version`, `state jsonb`, `last_event_id`, `pending_selection jsonb`, `updated_at` | `version ≥ 1`. |
| `events` | `id bigint identity PK`, `session_id FK`, `seq` (`UNIQUE(session_id, seq)`), `ts`, `client_ts`, `mode`, `kind` (evidence, edits, `undo`, `served`), `payload jsonb`, `strategy`, `state_version`, `latency_ms`, `idempotency_key` (`UNIQUE(session_id, idempotency_key)`), `request_hash` | Append-only trigger; mode/kind CHECK. |

**Additions beyond the frozen column list**, all additive, with reasons:

- `strategy_states.last_event_id`: informational watermark for decision 4 (debugging/analytics joins). The catch-up tail is selected by `seq > state.event_count`, not by this column.
- `strategy_states.pending_selection`: needed for decision 5.
- `events.seq`: a gap-free per-session order for replay, undo targets and UI. `id` is global and may have gaps.
- `events.request_hash`: needed for decision 3.
- `events.client_ts` and `events.state_version`: for analytics and debugging.
- `projection_points`: the frozen list says "projections (umap/pca per model version)". Per-item coordinates need a child table.
- `sessions.seed` and `sessions.embedding_model_version`: needed for deterministic replay.

The frozen "resume token" column is stored as its hash (`resume_token_hash`), never in plain text.

## Consequences

- **Positive**
  - A refresh or resume is a single-row read.
  - A double-tap is a no-op (one unique index).
  - A Lab switch is lossless and fair across strategies.
  - The event log doubles as the real-user analytics dataset (with impressions, via `served`) and as a regression fixture. Replaying a recorded session reproduces the stored state bit-for-bit, RNG position included (decision 1; property-tested in `packages/ml/tests/test_replay.py`).
  - New embedding versions need no migration.
- **Negative / risks**
  - The log grows by one `served` row per served selection or recommendation page (roughly one per interaction). This is the price of exact replay and doubles as impression data. Replay cost is O(events) per Lab switch; measured in Phase 2.
  - The observation list makes every state grow linearly with the number of evidence and edit events (size per event TBD (Phase 2)). An `undo` costs one rebuild from that list, O(events), measured in Phase 2.
  - Write amplification. The whole JSONB state is rewritten on every event. At d = 128 with a full float64 covariance that is ~177 KB per write (measured below). Mitigations, in order, if the Phase 2 numbers require them:
    1. do not persist the covariance at all. ADR-0004 refits from the full observation list on every update, so the **`bayes_bt` payload stores the observations (the ledger history), the posterior mean and, optionally, the upper-triangular Cholesky factor of the precision as a warm-start cache**. Phase 2 measures whether dropping the cache keeps `update` p95 within budget (`tastegraph_ml.serialization` already round-trips float64 arrays of any shape plus the RNG, which is all a Laplace posterior needs);
    2. store the cached factor as float32 or as the packed upper triangle;
    3. keep Bayes in PCA d ≤ 64;
    4. move large arrays to `bytea`.

    Any of these is a `schema_version` bump inside `packages/ml`, not a DB migration.
  - Replays are only deterministic for a fixed catalog / projection version. A session must therefore pin `embedding_model_version`. A catalog rebuild invalidates old sessions' replay guarantee. This is acceptable for a demo and documented in the RUNBOOK.
  - The state-mutating `GET …/next` must never be cached by intermediaries. The API sends `Cache-Control: no-store` on session endpoints.
  - kNN queries must go through `knn_statement()`. A hand-written query without the cast silently falls back to a sequential scan.
- **Follow-ups**
  - The API agent implements the transaction recipe in decision 3 and adds tests for: replay, key-reuse 422, version 409, double-submit race, and strategy-switch replay equality.
  - The ML agent confirms `to_dict()` / `from_dict()` and the `schema_version` contract.

## Measurements

All commands below were run on 2026-12-29, after the `served` / `undo` amendment of migration `0001_initial`, against a throwaway container, using the scripts committed in `scripts/bench/` (exact commands in `scripts/bench/README.md`; raw output in `scripts/bench/results/schema_checks.{json,log}` and `state_persistence.{json,log}`):

```bash
docker run -d --rm --name tg-fix-pg -e POSTGRES_USER=tastegraph -e POSTGRES_PASSWORD=tastegraph \
  -e POSTGRES_DB=tastegraph -p 55434:5432 pgvector/pgvector:pg16
docker exec tg-fix-pg psql -U tastegraph -d tastegraph -c "CREATE EXTENSION IF NOT EXISTS vector;"
export TASTEGRAPH_DATABASE_URL=postgresql+asyncpg://tastegraph:tastegraph@localhost:55434/tastegraph
uv run alembic -c services/api/alembic.ini upgrade head
uv run alembic -c services/api/alembic.ini downgrade base
uv run alembic -c services/api/alembic.ini upgrade head
uv run alembic -c services/api/alembic.ini check
uv run python -I scripts/bench/schema_checks.py --out scripts/bench/results/schema_checks.json > scripts/bench/results/schema_checks.log
uv run python -I scripts/bench/state_persistence_bench.py --out scripts/bench/results/state_persistence.json > scripts/bench/results/state_persistence.log
docker stop tg-fix-pg
```

Server: PostgreSQL 16.15 with extension `vector` 0.8.7 (`SHOW server_version`, `pg_extension`).

1. **Migration round-trip:** upgrade → downgrade base → upgrade succeeded. `alembic check` printed `No new upgrade operations detected.`, so the ORM models and the migration agree.
2. **Functional schema checks** (`schema_checks.py`): all 20 checks passed.
   - Inserted 300 items in two embedding spaces with dims 8 and 5. Created two partial HNSW indexes through `ensure_hnsw_index`. The call is idempotent and the Python index name matches the SQL one.
   - With `SET LOCAL enable_seqscan = off`, `EXPLAIN` of `knn_statement(8)` shows `Index Scan using ix_embeddings_hnsw_d025b7a2588b`, so the cast and predicate match the partial index. Index choice vs seq-scan at real catalog size is ADR-0003's measurement.
   - Rejected: a dim mismatch (CheckViolation), a duplicate (item, model, version) (UniqueViolation), an `UPDATE events` (RestrictViolation from the trigger), a reused idempotency key (UniqueViolation), a mode/kind mismatch, an unknown kind, an `undo` with a non-NULL mode, a `served` row without a mode and a `swipe` row with a NULL mode (CheckViolation). The last two were accepted by the first version of the CHECK, because a CHECK that evaluates to NULL passes; the `mode IS NOT NULL` terms fix that.
   - Accepted: `unmute_facet` and `undo` with `mode IS NULL`; `served` with `mode = 'pair'`.
   - A stale ORM write to `strategy_states` raised `StaleDataError`, and `version` was 2 after one successful write.
   - Deleting a session cascaded to its events.
3. **State size and write cost** (`state_persistence_bench.py`). A synthetic Bayes-like state in the frozen envelope: mean (d) and a d×d float64 matrix encoded with `tastegraph_ml.encode_array`, plus the seed and the RNG dict. 200 sequential optimistic `UPDATE … WHERE version = :v` transactions over asyncpg to the local container (Apple M3 Pro):

   | d | JSON text bytes | `pg_column_size(state)` | write txn p50 | write txn p95 |
   |---|---|---|---|---|
   | 64 | 44,822 | 44,904 | 2.64 ms | 9.32 ms |
   | 128 | 176,581 | 176,660 | 6.16 ms | 11.49 ms |

   `pg_column_size` is about the text size: base64 of random floats does not compress under TOAST. These are synthetic upper-bound shapes (a full covariance; decision-level mitigation 1 drops it), not real strategy states. The machine was not idle (other agents and downloads were running), so treat the latencies as noisy; earlier runs on the same day are superseded and not quoted. Phase 2 re-measures on a quiet machine and on the deployment target.
   - Real per-strategy state sizes, including the observation list: **TBD (measured in Phase 2)**.
   - End-to-end `POST …/events` latency: **TBD (measured in Phase 2/3)**, and it will be reported in `docs/perf.md`.
   - Strategy-switch replay and undo rebuild time per event count: **TBD (Phase 2)**.

## Amendment 2026-12-29 (Phase 1 review): key namespaces, edits, retries

Smallest changes made while fixing the Phase 1 review findings (docs/review/phase1-findings.md). No change to the DB schema, the event kinds, the Strategy protocol or `docs/api/openapi.yaml`.

- **Server key namespaces (findings C6, SEC-05).** Decision 7 said a `served` row's key is `served:<request id>`. The request id can be supplied by the client (`X-Request-ID`), so a client could pre-claim or collide with a server key. Served keys are now `served:<uuid4 hex>:<seq>`, generated by the server. Edit batches store their first edit under the client's `Idempotency-Key` and edit `i > 0` under `edit:<sha256(key)[:40]>:<i>`. Client `Idempotency-Key` values that start with `served:` or `edit:` are rejected with 422 (`loc: ["header", "Idempotency-Key"]`).
- **`PATCH …/profile` (finding C2).** Implemented as decision 7 describes: each edit is validated against the active strategy (unknown item → 422 `validation`, unknown facet → 422 `unknown-facet`, undo of a missing / already undone / `served` / `undo` target → 422 `invalid-undo`), then appended in order with `mode IS NULL` and one shared `request_hash`; the response carries all `event_ids` / `seqs`. A replay with the same key and body returns the stored result with `Idempotency-Replayed: true`. Any edit clears `pending_selection` (the next `GET …/next` serves afresh).
- **Retry budget (finding C3).** Decision 2's "up to 3 internal retries" stays for `POST …/events` and `PATCH …/profile`. The state-serving GETs (`…/next`, `…/recommendations`), which have no client `expected_state_version`, get 7 retries, and every retry waits a jittered backoff (`uniform(0, 5 ms · 2^attempt)`), so concurrent tabs of one session do not surface 409 on a read.
- **Snapshots that do not decode (finding C4).** A snapshot that fails to deserialize for any reason (`SerializationError`, a catalog fingerprint mismatch, an unknown item, a missing param after a strategy change such as `rocchio_mmr` state schema v2) is rebuilt from the log, as decision 1 already did for a `SCHEMA_VERSION` mismatch.
- **Unknown session ids (finding SEC-07).** A well-formed but unknown session id is 401 `unauthorized`, the same as a wrong token, and the token is compared against a dummy hash, so the response does not reveal whether a session exists. A malformed id is still 404.

## Amendment 2026-12-29 (Phase 2): API completion

Every path in `docs/api/openapi.yaml` is now served. The changes below are additive. There is no
migration `0002`, migration `0001` is unchanged, and the Strategy protocol and event kinds
are unchanged.

- **OpenAPI additions.**
  - `POST /v1/sessions/{id}/lab` (`compareStrategies`): body `LabCompareRequest`, response
    `LabComparison` / `StrategyComparison`.
  - `Explanation.score_parts`.
  - `CatalogMap.thumbnail_urls` and `CatalogMap.clusters`, with a new `ClusterSummary` schema.
  - A `304` response on `GET /v1/eval/report`.
  - Problem examples `session-event-limit` and `not-served`.
  - The TS client is regenerated from the file.
- **Served-selection validation.** A `pair` event must name one pair of a served pair
  selection, with left and right in served order at an even offset. A `grid` event's
  `shown_ids` must equal one served grid. Each may be answered once, and an undo frees it
  again. The check reads the `served` rows of the log, so pair 2 of a `k=2` selection stays
  valid after pair 1 cleared the pending selection. A failed check is 422 `not-served`, and
  nothing is appended.
- **Event cap (SEC-04).** `_append` refuses `seq > TASTEGRAPH_MAX_SESSION_EVENTS` (2,000) with
  422 `session-event-limit`. Replay and catch-up costs are therefore bounded per session.
  `tastegraph-api-purge` deletes sessions idle for more than N days (FK cascade).
- **`pending_selection.last_selection`.** The JSONB keeps the last served selection after the
  event that answered it, so the Lab can show it with its reasoning. It is a key inside the
  existing column.
- **Strategy switch.** `PUT …/strategy` locks in this order: first the old active state row
  (version bump), then `sessions` `FOR NO KEY UPDATE`, then re-read the strategy. This is the
  same order writers use (state row, then session touch). `FOR UPDATE` deadlocked against the
  FK `KEY SHARE` lock that event inserts hold on the session row; the concurrency test hit
  this. A writer's session touch now also checks `strategy = <its strategy>`. A writer that
  read the session before a committed switch therefore retries against the new active
  strategy, so it never commits into the old state (the test saw one such lost update).
  The target state is a catch-up of its stored state when that loads, otherwise a full replay.
  Both equal a fresh `replay()` bit for bit (`test_phase2.py`).
- **Lab comparison** is read-only. It uses the same replay as the switch and an LRU of states
  per (session, strategy, catalog version), caught up with the log tail.
  - Review fixes P2-COR-01 / -02: the cache is read once per request (a snapshot taken while
    choosing the log range), and the tail is bounded by the active state's `event_count`
    (`seq <= count`), so a concurrent eviction or `POST …/events` can neither cause a 503 nor
    rank strategies on different events.
  - Review fix SEC-P2-01: `diversity` is rounded to 0.01 (cache key and `recommend`, echoed in
    the response). `POST …/lab` and `PUT …/strategy` draw from an extra per-client bucket
    (`TASTEGRAPH_LAB_RATE_PER_S` 1 / `_BURST` 5, 429). Comparisons run on a dedicated pool of
    `TASTEGRAPH_LAB_WORKERS` (2) threads with 2x that many slots; beyond it they are shed with
    503 `unavailable` + `Retry-After: 1`. Additive OpenAPI change: `503` documented on
    `compareStrategies` and `setStrategy` (the switch could already return it on a failed
    replay).
- **Event cap with `next_mode` (review fix P2-COR-03).** `POST …/events?next_mode=` whose
  evidence lands exactly on the cap is accepted (201, `next: null`); the `served` row that
  would exceed the cap is not written.
- **Recommendations on a full session (review fix SEC-P2-02, integration gate).** `served` rows
  count toward the cap, so a full session used to get 422 on every recommendations page that
  missed the memo (and the memo is cleared by any switch or edit). `GET …/recommendations`
  now computes the page from the stored state and, when its `served` row would not fit,
  returns it without appending or saving (`state_version` unchanged; the stored RNG does not
  move, so a repeat returns the same items). Explanations then fall back to the reactions,
  since no memo is written. `GET …/next`, events and edits stay 422: anything they serve could
  not be answered. OpenAPI: description only. Test:
  `test_phase2_fixes.py::test_full_session_still_reads_recommendations`.
- **Replay cost with undos (review P2-COR-04).** The cap bounds the replay length; the
  `InteractionLedger` undo is now linear in the history (`packages/ml`), so the bound is
  O(n * h), not cubic.
- **`Explanation.score_parts` (review P2-COR-05).** No Phase 2 strategy reports
  `Scored.reasons` (the frozen `tastegraph_ml.Scored` has no such field), so the field is null
  for every shipped strategy. The API plumbing stays (tested with a double that reports parts);
  filling it is TBD (Phase 3).
- **C7.** The catalog loader picks projections by `is_active` only, never `created_at`. It
  fails to load if active projections of one model span several model versions. The pipeline
  keeps one active version per (model, kind), so no `0002` flag was needed.
- **Measured** (`services/api/README.md`, "Phase 2 latency"; synthetic 5,600 × 1,536-d, loaded
  machine).
  - A full replay switch of 140 to 161 rows: 15.38 ms p50 / 45.74 ms p95 wall.
  - A full replay of 1,981 rows: 115.59 ms p50 (3 samples).
  - `POST …/lab` over 4 strategies with a 7-row catch-up each: 48.89 / 69.01 ms.

## Amendment 2026-12-30 (Phase 5, api): version flips, inactive items, served checks

Review findings COR-01, COR-02, COR-03 (api part), SEC-P4-02, UX4-01 (serving part) and COR-07.
Code: `catalog_store.py`, `serving.py` (new), `service.py`, `insights.py`. Tests:
`services/api/tests/test_phase5_fixes.py`. No migration, event kind or Strategy-protocol change.

- **A version flip needs no restart (COR-01).**
  - Hot reload: once loaded, `CatalogStore` reads a signature at most every
    `TASTEGRAPH_CATALOG_REFRESH_S` seconds (default 30), in a background task that a request
    starts. The signature is the active projections of the configured models plus an md5 of the
    active item ids. If it changed, every space is reloaded and swapped in atomically. A space
    that fails keeps its old catalog. 0 turns the check off.
  - Migration: a session whose `embedding_model_version` is not loaded is served from its
    model's loaded version. Its state is rebuilt by replaying its log there, and the session row
    moves to the new version (`UPDATE sessions ... WHERE embedding_model_version = :old`). Pending
    selections and memoised pages of the old version are dropped. The log is never rewritten.
  - Tolerant replay (`replay_log`): an event on an item that the new version lacks, and an undo
    that targets such an event, are replaced in the replay by a no-op `ServedEvent(k=0)`. This
    is the public protocol only: a `ServedEvent` updates nothing but re-keys the RNG, so the seq
    positions stay aligned.
  - A stale replica: if the session's own version is still the active one in the database,
    the process is the stale one. It starts a reload and answers 503 with `Retry-After: 1`
    instead of moving the session back.
  - Tests: `test_cor01_session_survives_a_version_flip_without_restart`,
    `test_cor01_a_stale_replica_does_not_migrate_a_session_back`,
    `test_cor01_items_missing_from_the_new_version_are_dropped_from_the_replay`,
    `test_cor01_refresh_is_a_no_op_while_nothing_changed`.
- **Inactive items replay but are never served (COR-02).**
  - The loader no longer filters `items.is_active`. `LoadedCatalog.inactive` and `servable()`
    mask the inactive items.
  - Every served list is filtered: selections are refilled when the mask cuts them (a pair is
    dropped if either side is inactive), recommendation pages are refilled, and onboarding
    medoids and map points are masked. Memoised selections and pages that name an item
    deactivated since are recomputed.
  - `GET /v1/sessions/{id}`, `GET …/profile`, `GET …/explanation` and `GET …/lab` now decode
    the state like the write paths. A state that cannot be rebuilt answers 503 on every
    endpoint. A rebuilt snapshot is written back once ("repair", no `state_version` bump: it is
    the same logical state).
  - Tests: `test_cor02_deactivated_items_replay_but_are_never_served`,
    `test_cor02_hot_deactivation_drops_inactive_items_from_memoised_pages`,
    `test_cor02_get_session_reports_an_unrebuildable_state_like_the_other_endpoints`,
    `test_cor02_read_requests_repair_the_snapshot_once`.
- **The Lab's active entry is the served page (COR-03, api part).** `POST …/lab` returns the
  memoised recommendation page itself for the active strategy, and computes overlap against it,
  when the memo matches the request: same strategy, same `n`, same quantised diversity, and all
  items servable. Otherwise it computes the page with the same page builder as
  `GET …/recommendations`. `diversity` is quantised to 0.01 on both paths (the rounded value is
  echoed back), so float noise cannot split them.
  - The web client must still await the recommendations call before it calls compare (web
    owner), or a compare that comes first computes its own page.
  - Test: `test_cor03_lab_active_entry_is_the_served_page[7|8|9]`.
- **Served checks for swipe and feed (SEC-P4-02).** With `TASTEGRAPH_STRICT_SERVED_CHECK`
  (default true):
  - a `swipe` must answer a card of a served swipe selection that has no live swipe yet;
  - a `feed` event must name an item of a served recommendation page.

  Otherwise the API answers 422 `not-served`. An undone swipe can be answered again. Tests:
  `test_sec_p4_02_swipes_must_answer_a_served_card_once`,
  `test_sec_p4_02_feed_events_must_answer_a_recommended_item`.
- **Family cap on served pages (UX4-01, serving part; partly QA3-X02).**
  - `serving.recommend_page` keeps at most 2 items of one design family per 24 ranks. The
    family key is the lowercased brand plus the title, with a trailing " - variant" removed and
    punctuation folded.
  - Capped items are deferred and reconsidered first once a later window allows them. If the
    catalog runs out, the page is filled with deferred items rather than served short.
  - The first call asks the strategy for exactly `n`. Longer calls (at most 3) are made only
    when the cap or the mask cut the page.
  - Onboarding medoids skip families of more than 10 items.
  - The cap is serving-side only. The offline evaluation calls `Strategy.recommend` directly,
    so its metrics are measured before the cap: the served page can differ from the measured
    list (review NEW-02; ADR-0007 Phase 5 re-review note).
  - Tests: the `test_ux4_01_*` group.
- **Draft bounds checked (COR-07).** `test_openapi_equivalence.py` now compares
  `minLength` / `maxLength` / `minimum` / `maximum` / `maxItems` / `pattern` of every
  parameter and schema property. The drift it found is fixed in the draft:
  - `PostEventRequest.selection_id` maxLength 128;
  - `UndoEdit.target_seq` maximum 2^53 - 1;
  - the `item_id` path bounds.

## Amendment 2026-12-30 (Phase 5 re-review, api): coverage on served pages, auth before the lock

Additive serving behaviour; no change to the Strategy protocol, the event kinds, the
migrations or the OpenAPI document.

- **Category coverage on recommendation pages (UX4-04, N1).** `serving.recommend_page`
  (the `GET …/recommendations` page and every Lab entry) now shares the first ranks across the
  categories the user liked:
  - `liked_groups(state)`: per category, the number of positive reactions (liked, saved,
    pair won, grid picked; latest reaction per item, from the state's ledger) minus 0.5 per
    pass on an item of that category. Categories with a weight of at least 2 take part;
    coverage is active only when two or more do.
  - Every block of 12 ranks gives each such category `floor(12 × weight / total)` slots (at
    least 1, at most 6, the heaviest 12 categories), filled with that category's best-ranked
    items; the rest of the block is filled in rank order; no category holds more than 6 per
    block unless the block would otherwise run short. The family cap still holds, inactive
    items are still never served, and items keep the strategy's order inside a block, with its
    own score and reasoning.
  - With coverage active the strategy is asked once for `max(240, 10 n)` items (capped at the
    catalog). Without it (likes in at most one category), the page is built exactly as before:
    one call with the requested size.
  - Why passes count: after 7 passes on recommended chairs, a strategy's direction can flip to
    another category and empty the categories the onboarding likes were in (N1). The pass
    weight lowers the passed category's share; the other liked categories keep theirs.
  - Measured on the real bundle with `services/api/scripts/coverage_check.py` (hybrid space,
    two synthetic sessions, the same strategy state with coverage off and on). Lights + rugs
    (3 lamp likes, a won rug pair, "both" on a rug and a lamp, 2 lamp grid picks), first 12:
    hybrid 9 lighting / 0 rugs → 8 lighting / 3 rugs; B 9 lighting / 1 rug → 9 lighting /
    3 rugs. Wood likes in five categories, then passes on the first chairs served (4 appeared):
    B's first 12 went from 6 tables, 2 shelving, 2 media consoles, 2 cabinets, 0 beds to
    3 each of table, shelving, cabinet and bed. Page build with coverage took 8.2 to 21.2 ms
    (one sample each, on a shared machine).
  - The offline evaluation does not apply this rule (nor the family cap): its metrics are
    measured on `Strategy.recommend` (ADR-0007 Phase 5 re-review note, review NEW-02).
  - Tests: `services/api/tests/test_phase5_round2.py` (`test_ux4_04_*`, `test_n1_*`,
    `test_coverage_*`).
- **Authentication before the session lock (NEW-01).** Every session endpoint now checks the
  bearer token on its own short connection before it takes the per-session lock
  (`SessionService.hold`). Requests with a wrong or missing token answer 401 without queueing
  on the owner's lock, so they cannot use up its 16 waiter slots and cause a 429 for the token
  holder. `_ctx` still checks the token inside the transaction. Cost: one indexed primary-key
  read per request. Test: `test_new01_wrong_token_requests_cannot_exhaust_the_owners_lock`.
- **Display titles and family keys (N5, N6, API side).** `ItemSummary.title` (and the image
  alt text) drop a leading SKU number of 5 or more digits and unbalanced brackets
  (`catalog_store.display_title`); family keys and ranking still use the stored title. The
  serving family key also drops audience words ("kids", "children", "baby", …), so
  "12-inch Kids' Wall Clock" joins the "12-inch Wall Clock" family for the serving cap. The
  catalog-side parts (pipeline title cleaning, the dedupe family cap) are deferred to the next
  catalog revision because they change the bundle and so the evaluation.

## Amendment 2026-12-30 (Phase 5 verification, P5V-01): facet edits on top of coverage

Additive serving behaviour; no change to the Strategy protocol, the event kinds, the
migrations or the OpenAPI document.

- **Problem.** With coverage on, each liked category's slots were fixed by its like count. A
  facet that lines up with a category could not grow when the user boosted it (Profile
  "Boost ×2"). Muting a facet left its category's guaranteed slots in place, and coverage
  refilled them from items outside the facet.
- **Rule** (`serving.facet_boosts`, read from the strategy's own `profile()`; built only when
  the log holds a `mute_facet` or `boost_facet` event):
  - **Boost.** Coverage stays on. Each liked category's weight and per-block cap are
    multiplied by the mean boost of the facets behind its 12 best-ranked items (`facet_id`
    of the strategy's `Scored` items; boosts relative to the least-boosted facet; an item
    without a facet counts 1.0). The cap is at most a whole block. A boosted look can take more
    than 6 of 12, and the other liked categories keep at least one slot per block.
  - **Mute.** While any facet is muted, coverage is off. The page is the strategy's ranking
    with the family cap and the inactive mask only, and the strategy already leaves the muted
    facet out.
  - Unmuting, undoing the edits, or boosting every facet alike gives plain coverage again. An
    edit naming a facet the strategy does not know changes nothing here either.
- **Rejected: coverage off for any edit.** This was the first fix. Against the full-catalog
  stack, `profile-recs.spec.ts` "boosting a facet …" still failed 2 of 6 runs (`--repeat-each=3`,
  no retries): share 0.125 → 0.125. A probe against the same stack showed why. With three facets,
  coverage had given the smallest one 4 of 24; the boosted ranking alone gave it 3 (0.167 →
  0.125). Turning coverage off removes the slots coverage had added, so a boost could lower its
  facet's share. Offline it did not grow in 5 of 97 sessions (below).
- **Measured** on bundle `pv2-af83dde02a35`, hybrid space, 24-item pages; the facet with the
  smallest share is boosted ×2.
  - Sessions seeded like the e2e helper: 12 likes in each of two categories and 12 passes in a
    third, as feed verdicts on served pages, 6 category pairs × 16 seeds.
    With the rule, share grew in 97 of 97 sessions (hybrid 32, multifacet 65).
    Coverage off: 92 of 97 (4 same, 1 fell).
  - The verifier's set-up: 12 lamp likes, 12 rug likes, 12 table passes in catalog order,
    seeds 0 to 7; 4 of 8 gave two facets per strategy. Share grew in 4 of 4 with the rule
    (`multifacet` and `hybrid`) and in 1 of 4 with the pre-fix coverage. Muting the lamp-heavy
    facet left 0 lamps on the page with the rule. With the pre-fix coverage the 4 sessions
    showed 4 lamps in all under `multifacet` and 10 under `hybrid`.
  - A boosted page took a median of 24.3 ms (40 samples, shared machine).
- Tests: `services/api/tests/test_phase5_verify.py` (`test_p5v01_*`).

## Amendment 2026-12-31: example sessions and journey events (migration `0002_journey_events`)

Context: visitors who stop after stage 1 never see a result. Two product changes need storage:
an early-results screen after stage 1 whose choice ("refine" or "skip") is logged, and a landing
link that opens a finished example session.

- **Journey events live outside the strategy log.** The `events` log is replayed in full and
  must stay gap-free (`seq == event_count + 1`), and its kinds must equal
  `tastegraph_ml.EVENT_KINDS` (contract test). A UI choice is not evidence, so it goes in a new
  append-only table `journey_events` (`id` identity, `session_id` FK with cascade, `ts`,
  `client_ts`, `kind`, `payload` JSONB; `kind IN ('early_results_choice',
  'example_session_created')` and `payload->>'kind' = kind`; an append-only trigger). Nothing
  reads it to build state, so replay and strategy switches cannot change. The API role may
  `SELECT, INSERT` only (`tastegraph_api.db.grants`, `infra/db/init/002_roles.sh`).
  `POST /v1/sessions/{id}/journey` takes one choice per call, needs the session token and is
  capped at 50 rows per session (`422 journey-event-limit`).
- **Example sessions are fresh clones, never shared.** `POST /v1/sessions/example` creates a new
  session for each visitor from a committed fixture (`tastegraph_api/example_fixture.json`: the
  catalog bundle id, a seed, and 41 swipe/pair/grid reactions on active items). Each reaction is
  written after a server-made `served` row that holds exactly its items, so the session passes
  the served checks and its stored state equals a replay of its log, bit for bit (test). Keys:
  `served:<uuid4 hex>:<seq>` for served rows and the new reserved prefix `example:<fixture id>:<seq>` for
  the reactions, which clients cannot send. One visitor's edits cannot reach another's copy.
- **Missing items.** Reactions on items that are no longer active are skipped and counted in the
  journey row. If fewer than 80% remain, or none, the endpoint answers `503 example-unavailable`
  and writes nothing; the landing link then suggests starting your own session. Regenerate the
  fixture with `services/api/scripts/make_example_fixture.py --write` after a catalog rebuild
  (`--check` prints the looks it gives).
- **Rate limits.** The example endpoint draws from the session-creation bucket and a bucket of
  its own (`TASTEGRAPH_EXAMPLE_RATE_PER_S` 0.1/s, burst 5), since it does about 80 writes in one
  request. Every bucket is checked before any is charged, so a refused call costs nothing.
- **Catalog version.** The fixture records the catalog it was made on. A clone on another
  loaded version still works but logs a warning and counts
  `tastegraph_example_catalog_mismatch_total` (same ids may cluster differently there).
- **Journey cap.** `POST .../journey` checks the token, locks the session row
  (`FOR NO KEY UPDATE`) and then counts, so the 50-row cap is exact under concurrent posts and a
  session deleted meanwhile answers 401, not a failed FK insert.
- **Measured** on bundle `pv2-af83dde02a35` (local full-catalog stack): 0 reactions skipped,
  82 log rows; the default strategy `hybrid` gives 2 looks (sofas, linen upholstery; pendant
  lights, brushed brass).
- Tests: `services/api/tests/test_example_journey.py`.

## References

- pgvector README: HNSW, `vector_cosine_ops`, "Indexing … expression indexing with partial indexes" for multiple dimensions in one column, the 2,000-dimension HNSW limit for `vector`. https://github.com/pgvector/pgvector
- RFC 9457, Problem Details for HTTP APIs. https://www.rfc-editor.org/rfc/rfc9457
- IETF draft `draft-ietf-httpapi-idempotency-key-header` (status codes for key reuse / in-flight). https://datatracker.ietf.org/doc/draft-ietf-httpapi-idempotency-key-header/
- SQLAlchemy 2 ORM "Configuring a Version Counter" (`version_id_col`). https://docs.sqlalchemy.org/en/20/orm/versioning.html
- Martin Fowler, "Event Sourcing" (snapshot + log). https://martinfowler.com/eaaDev/EventSourcing.html
