# tastegraph-ml

Pure-Python preference-learning library for Tastegraph. Depends only on `numpy` and `scipy`.

- `tastegraph_ml.types` — interaction modes, events (swipe / pair / grid / feed, profile edits,
  `undo`, and the non-evidence `served`), `Selection`, `Scored`, `Facet`, `TasteProfile`.
- `tastegraph_ml.catalog` — `CatalogView`, the validated, read-only view of one embedding space
  that strategies operate on (strategies never touch the database).
- `tastegraph_ml.protocol` — the frozen `Strategy` protocol.
- `tastegraph_ml.serialization` — JSON-compatible encodings for arrays, RNG state, events and
  strategy state (`schema_version` on every state).
- `tastegraph_ml.registry` — strategy name -> factory (+ state class for loading persisted state).
- `tastegraph_ml.strategies.random_baseline` — `RandomStrategy`, the reference implementation.
- `tastegraph_ml.replay` — `serve_selection` / `serve_recommendations` (call the strategy, build
  the `served` event to log, return the state after it) and `replay` / `catch_up` (fold the
  session log through `update`). Replaying the full log, `served` included, reproduces the live
  state bit-for-bit, RNG position included (ADR-0005).

Protocol methods: `init_state`, `select_next` (in `pair` mode `k` counts pairs: `2k` items),
`update`, `recommend`, `profile`, `diagnostics` (the Lab-mode summary). Every `SelectedItem`
carries a `slot` (`coverage | uncertainty | exploit | explore`) and an optional `facet_id`.

Determinism: the PCG64 RNG state lives inside each strategy `State`, so `select_next` and
`recommend` are pure functions of `(state, arguments)` and return the advanced state (they may
change only the RNG). `update` accepts every event kind: `undo` refits from the observation list
(`InteractionLedger.history`), `served` re-keys the RNG to `RngState.for_served(seed, seq)`, and
facet edits naming an unknown facet are no-ops. `CatalogView.fingerprint` covers
`projection_version` and the PCA coordinates.

Benchmarks: `uv run python packages/ml/benchmarks/bench_laplace.py` (see ADR-0004).
