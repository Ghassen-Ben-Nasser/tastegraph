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
- `tastegraph_ml.strategies.popularity` — `PopularityStrategy` (`popularity`), the
  "popularity / centroid" baseline. It is a **proxy**: a cluster-density prior (cluster size /
  largest cluster size) that, after the first like, is blended with the cosine to the centroid of
  the likes (`0.8 * cos + 0.2 * prior`). Before the first like it serves a size-ordered round
  robin over clusters (each cluster's most typical item, largest cluster first), the analogue of
  "best seller per category" (review finding ML-1). See the ADR-0004 amendment.
- `tastegraph_ml.strategies.rocchio_mmr` — `RocchioMMRStrategy` (`rocchio_mmr`, model A): a
  Rocchio taste vector with MMR re-ranking (the module docstring has the full math and the
  references).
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

## Strategy A: `rocchio_mmr` in brief

- **Space.** The taste vector `q` lives in the served embedding space (`CatalogView.embeddings`,
  L2-normalized). It does not use the PCA space, because the ranking is cosine-based and exact
  `N x D` scoring is cheap (ADR-0003).
- **Taste vector.**
  `q = (alpha*kappa*q0 + beta*sum_{w>0} w_i x_i - gamma*sum_{w<0} |w_i| x_i + c*sum_pairs (x_win - x_lose)) / (kappa + sum |w_i| + c*P)`.
  - `q0` is the catalog centroid, used as a prior with pseudo-mass `kappa`.
  - This is Rocchio's `alpha*q0 + beta*mean(liked) - gamma*mean(disliked)`, with each group
    mean weighted by its share of the evidence.
  - Because of that shared normalizer, a new like strictly raises `cos(q, x)` and a new dislike
    strictly lowers it (unless `q` is already parallel to `x`). Property tests check both, and
    that a left/right outcome never narrows the winner's lead over the loser.
  - Defaults are **Proposed**: alpha 1.0, beta 1.0, gamma 0.25, kappa 1.0.
- **Evidence weights** (ADR-0004 table; "effective" = weight x beta for positives, x gamma for
  negatives, relative to a like = 1):
  - swipe and feed like / dislike: ±1 (effective 1 / −0.25); feed save: +1.5 (effective 1.5).
  - pair left / right: relative evidence `c*(x_win - x_lose)` with `c = pair_weight_total = 1.0`
    (the Bradley-Terry row weight), applied symmetrically outside beta / gamma. The winner is
    not a like: no `because_item_ids`, no representative, no "liked cluster" and no exit from
    coverage (review finding ML-2; state schema v2).
  - pair both / neither: ±0.5 each (effective 0.5 / −0.125).
  - grid picked: +1; unpicked: −0.25 (effective 1 / −0.0625). The unpicked weight is implicit
    and never overrides an explicit verdict.
  - skip: none.
  - The latest absolute verdict on an item wins.
  - Evidence is re-derived from the ledger history, so `remove_item` and `undo` are exact.
- **Selection.**
  - Stage-1 coverage until the evidence mass reaches 6 and at least one item is liked. Coverage
    shows the medoids of unvisited k-medoids clusters, farthest from everything shown, then
    falls back to greedy farthest-point traversal.
  - After coverage, each slot is explore with probability `0.1 + 0.4*exploration` (divided by the
    facet boost; always explore when the facet is muted), otherwise exploit.
  - Pairs show the top candidate against a diverse near-competitor, in random left/right order.
  - Grids have `round(9*share)` explore cells (at least one).
  - Seen or removed items are never shown again.
- **Recommendations.**
  - Ranked by cosine to `q`, then MMR with `lambda = 1 - diversity`. `diversity = 0` gives the
    pure relevance ranking.
  - A share of `0.3*exploration` of the slots are wildcards from clusters with no likes.
  - Each exploit item lists up to 3 nearest likes in `because_item_ids`.
- **Profile.**
  - One facet, `f0`.
  - Confidence is `E / (E + 8)`, where `E = sum |w_i|` is the evidence mass.
  - `supporting_interactions` counts the evidence events that still contribute.
- **Persistence.** Hyperparameters are frozen into the state at `init_state` and persisted in its
  payload.

## Benchmarks

- `uv run python packages/ml/benchmarks/bench_laplace.py` covers the Laplace update (see ADR-0004).
- `uv run python packages/ml/benchmarks/bench_strategies.py` covers `select_next` / `update` /
  `recommend` of `rocchio_mmr` and `popularity`.
  - **Setup:** `synthetic_catalog` (random unit vectors, 4 clusters) at N = 1k / 5k / 10k and
    D = 768 / 64, with a mid-session state of 30 answered swipe cards. Each call runs on a cold
    state copy; 200 repeats after 10 warm-up runs.
  - **Run:** 2026-12-29 on an Apple M3 Pro, Python 3.12.5, numpy 2.5.5. Selected rows below
    (ms, p50 / p95); the full table is in the script output.

| strategy | N | D | swipe k=1 | pair k=1 | grid k=9 | update | recommend n=24 |
|---|---|---|---|---|---|---|---|
| rocchio_mmr | 1,000 | 768 | 0.285 / 0.307 | 0.336 / 0.445 | 0.900 / 1.414 | 0.011 / 0.014 | 0.636 / 0.695 |
| rocchio_mmr | 10,000 | 768 | 1.857 / 2.071 | 2.710 / 3.687 | 5.271 / 7.321 | 0.011 / 0.012 | 1.714 / 2.195 |
| rocchio_mmr | 10,000 | 64 | 0.453 / 0.495 | 1.021 / 1.091 | 1.653 / 1.955 | 0.011 / 0.013 | 1.329 / 1.596 |
| popularity | 1,000 | 768 | 0.103 / 0.112 | 0.114 / 0.122 | 0.133 / 0.140 | 0.011 / 0.011 | 0.548 / 0.567 |
| popularity | 10,000 | 768 | 1.610 / 2.777 | 1.315 / 1.713 | 1.390 / 2.604 | 0.011 / 0.013 | 1.729 / 1.886 |
| popularity | 10,000 | 64 | 1.005 / 1.251 | 1.019 / 1.104 | 1.022 / 1.109 | 0.011 / 0.012 | 1.296 / 1.338 |

- **Reading the numbers:**
  - The slowest p95 in the run is 7.321 ms (`rocchio_mmr` grid, 10k x 768), against the 120 ms
    selection budget.
  - `update` only appends to the ledger. `rocchio_mmr` derives its taste vector lazily, so that
    cost is inside the `select_next` / `recommend` timings.
  - These timings are of the library alone. End-to-end API latency is **TBD (Phase 2)**.
