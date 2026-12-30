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
- `tastegraph_ml.strategies.bayes_bt` — `BayesBTStrategy` (`bayes_bt`, model B): a Laplace
  posterior over PCA coordinates with logistic (absolute) and Bradley-Terry (pairwise) rows, BALD
  pairs and Thompson exploit slots (ADR-0004).
- `tastegraph_ml.strategies.multi_facet` — `MultiFacetStrategy` (`multifacet`, model C): K facets,
  each with its own model-B posterior.
- `tastegraph_ml.strategies.hybrid` — `HybridStrategy` (`hybrid`): coverage and Rocchio early, B's
  pairs, and C's facets.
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

## Strategy B: `bayes_bt` in brief

The math and references are in the module docstrings of `bayes_bt.py` and `_posterior.py`. The
implementation choices are in ADR-0004 "Implementation (Phase 2)".

- **Model.** `θ = [w; b] ~ N(0, diag(σ_w², σ_b²))` with defaults `σ_w² = 4`, `σ_b² = 1`, over
  centered PCA coordinates rescaled to unit RMS norm.
  - Rows for absolute verdicts are `[z; 1]` (logistic) and rows for comparisons are
    `[z_win − z_lose; 0]` (Bradley-Terry).
  - The Laplace posterior is refit from the full observation list (Newton/IRLS, at most 5 steps,
    Armijo backtracking), so `remove_item`, `undo` and observation order are exact. Property tests
    check all three bit-for-bit.
- **Evidence weights** (ADR-0004 table):
  - like / dislike count 1.0 and save counts 1.5;
  - a left / right pair is one comparison at 1.0;
  - both / neither give two weak absolute rows at 0.5;
  - a grid pick is a like, and each unpicked cell is a comparison "picked ≻ unpicked" at 0.25. A
    grid with no pick gives weak negatives at 0.25 instead (`grid_pairwise=False` uses unary
    negatives always).
- **Selection.**
  - Stage-1 coverage (cluster medoids, farthest first) runs until the evidence mass reaches 6 and
    something is liked.
  - Then pairs are the max-EIG (BALD, 32-node Gauss-Hermite) pair of a shortlist mixing the top
    rows by mean and by variance.
  - Swipe, feed and grid exploit slots are Thompson draws, and explore slots are the most uncertain
    unvisited medoid.
  - `set_exploration` moves the explore share from 0.1 to 0.5 and the Thompson temperature from
    0.5 to 1.5.
- **Recommendations.** Ranked by posterior mean, plus `rec_ucb·sd` if set (default 0), with MMR on
  min-max-normalized utility. Up to 30 % of the slots are Thompson wildcards from clusters with no
  likes. `score` is the moderated like probability `σ(κ(s²)·m)`.
- **Profile.** One facet, `f0`. Confidence is `1 − uᵀΣ_w u/σ_w²` along the taste direction `u`.
  The label uses majority attributes (if `item_attributes` is given) plus the dominant categories.
  Muting `f0` makes every slot `explore`.

## Strategy C: `multifacet` in brief

- **Facets.**
  - Online DP-means (Kulis & Jordan 2012) over the likes in the served space. A like starts a new
    facet when its cosine to every centroid is below the catalog's q75 random-pair cosine, up to
    5 facets.
  - Facet id is `"f" + blake2b(founder item id)`, so ids stay stable while evidence is appended.
    Removing a founder dissolves its facet, and the next member re-founds it under a new id.
- **Per-facet posterior.** Each facet's own likes; dislikes shared by a softmax responsibility
  over `cos/0.1`; comparisons assigned to the facet nearest the winner.
  - Weight = `mass × confidence`, normalized. Allocation = `weight × boost`, or 0 if muted.
- **Selection.**
  - Swipe and feed exploit cards are a facet drawn by allocation and then a Thompson draw from it.
  - Explore cards look for a new facet (unvisited medoids).
  - Pairs are either within-facet EIG pairs, weighted by `alloc × (1 − confidence)`, or, with
    probability 0.3, a cross-facet pair (each facet's best item) that resolves the facet weights.
  - Grids split their exploit cells across facets by largest remainder. They add one uncertainty
    cell for the least confident facet and fill the rest with wildcards.
- **Recommendations.** Exploit slots are split by largest remainder and interleaved by smooth
  weighted round-robin. Each slot takes its facet's best remaining candidate by MMR across
  everything chosen so far. Wildcards are as in B. `because_item_ids` come from the item's own
  facet.
- **Edits.** Mute removes the facet from recommendations and exploit slots, unmute restores it, and
  boost scales its share. With every facet muted, all slots are `explore`.

## `hybrid` in brief

- Stage 1 is coverage, with C's coverage rule in every mode.
- Pair mode uses B's EIG pairs, with `facet_id` cleared because B's `f0` is not a hybrid facet.
- Swipe, grid and feed use C's facets.
- `recommend` uses Rocchio (`rocchio_mmr`) until C has a facet, then C's interleaved ranking.
- `profile` is C's profile, labelled `hybrid`.
- Facet edits reach C only. Each `reasoning` is prefixed with the stage and the sub-strategy, so
  Lab mode shows the routing.
- The sub-strategy params (`bayes`, `multifacet`, `rocchio`) are frozen into the state.

## Benchmarks

- `uv run python packages/ml/benchmarks/bench_laplace.py` covers the Laplace update alone (see
  ADR-0004).
- `packages/ml/benchmarks/bench_strategies.py` covers `select_next` in every mode,
  `update` (ledger append), `update+refit` (append and derive the model) and `recommend` for
  all six strategies.
  - **Setup:** `synthetic_catalog` (random unit vectors, 4 clusters) at N = 1k / 5k / 10k and
    D x d = 768 x 64, 768 x 128, 1536 x 64, 1536 x 128 (1,536 is the `hybrid` embedding). The
    state is mid-session: 24 interactions (12 swipes, 10 pairs, 2 grids), each selection served
    and answered by a hidden linear user. Each call runs on a cold state copy, so the posterior
    and facets refit inside it, with 50 repeats after 5 warm-up runs.
  - **Run:** 2026-12-29 on an Apple M3 Pro, Python 3.12.5, numpy 2.5.5, with
    `VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python packages/ml/benchmarks/bench_strategies.py --repeats 50`.
    The machine was busy (load average 15.9 -> 9.6), so the p95s include scheduler noise.
    Selected rows are below (ms, p50 / p95); the full grid is in the script output.

| strategy | N | D x d | swipe k=1 | pair k=1 | grid k=9 | feed k=4 | update+refit | recommend n=24 |
|---|---|---|---|---|---|---|---|---|
| random | 1,000 | 768 x 64 | 0.086 / 0.107 | 0.087 / 0.091 | 0.096 / 0.104 | 0.089 / 0.120 | 0.015 / 0.016 | 0.118 / 0.126 |
| random | 10,000 | 768 x 64 | 0.610 / 0.621 | 0.605 / 0.616 | 0.616 / 0.629 | 0.609 / 0.623 | 0.015 / 0.015 | 0.643 / 0.656 |
| random | 10,000 | 1536 x 128 | 0.618 / 0.642 | 0.605 / 0.619 | 0.611 / 0.628 | 0.619 / 0.662 | 0.015 / 0.016 | 0.664 / 0.734 |
| popularity | 1,000 | 768 x 64 | 0.134 / 0.141 | 0.150 / 0.155 | 0.175 / 0.182 | 0.149 / 0.156 | 0.015 / 0.016 | 0.739 / 0.803 |
| popularity | 10,000 | 768 x 64 | 2.614 / 3.060 | 2.607 / 3.326 | 2.649 / 3.643 | 2.333 / 2.983 | 0.015 / 0.018 | 3.446 / 4.407 |
| popularity | 10,000 | 1536 x 128 | 2.962 / 3.798 | 4.294 / 5.939 | 3.123 / 4.006 | 2.922 / 3.269 | 0.015 / 0.016 | 3.885 / 4.166 |
| rocchio_mmr | 1,000 | 768 x 64 | 0.244 / 0.270 | 0.290 / 0.352 | 1.386 / 1.552 | 0.749 / 0.961 | 0.091 / 0.097 | 0.820 / 1.062 |
| rocchio_mmr | 10,000 | 768 x 64 | 2.273 / 2.699 | 2.535 / 4.460 | 12.616 / 18.810 | 9.004 / 14.555 | 0.091 / 0.099 | 3.604 / 4.467 |
| rocchio_mmr | 10,000 | 1536 x 128 | 2.544 / 3.494 | 2.837 / 3.698 | 22.966 / 35.247 | 16.919 / 25.856 | 0.107 / 0.296 | 5.147 / 13.129 |
| bayes_bt | 1,000 | 768 x 64 | 0.586 / 0.796 | 2.071 / 2.443 | 1.699 / 2.006 | 1.018 / 1.304 | 0.474 / 0.746 | 1.743 / 2.733 |
| bayes_bt | 10,000 | 768 x 64 | 0.672 / 0.693 | 2.702 / 3.726 | 3.525 / 4.898 | 2.088 / 2.529 | 0.628 / 0.682 | 2.899 / 4.788 |
| bayes_bt | 10,000 | 1536 x 128 | 1.355 / 1.636 | 5.456 / 8.591 | 8.272 / 13.945 | 4.218 / 6.430 | 1.214 / 1.573 | 4.009 / 4.973 |
| multifacet | 1,000 | 768 x 64 | 4.462 / 10.705 | 7.647 / 30.125 | 7.248 / 13.921 | 7.293 / 10.636 | 4.778 / 12.446 | 6.653 / 8.728 |
| multifacet | 10,000 | 768 x 64 | 3.580 / 6.523 | 4.732 / 5.540 | 14.659 / 19.524 | 9.008 / 11.199 | 3.082 / 3.498 | 11.681 / 14.324 |
| multifacet | 10,000 | 1536 x 128 | 5.074 / 10.147 | 7.936 / 10.242 | 23.680 / 49.078 | 6.454 / 7.386 | 3.626 / 3.853 | 13.662 / 14.973 |
| hybrid | 1,000 | 768 x 64 | 3.456 / 4.298 | 2.256 / 2.511 | 5.861 / 8.137 | 4.721 / 4.953 | 2.809 / 3.367 | 5.771 / 6.198 |
| hybrid | 10,000 | 768 x 64 | 4.081 / 4.539 | 2.963 / 6.248 | 16.313 / 20.600 | 11.712 / 14.975 | 4.498 / 7.924 | 13.181 / 14.530 |
| hybrid | 10,000 | 1536 x 128 | 4.891 / 5.549 | 3.972 / 4.727 | 22.026 / 25.915 | 7.007 / 7.716 | 4.718 / 5.508 | 13.684 / 14.979 |

- **Reading the numbers:**
  - The worst p95 across the full grid is 77.4 ms for selection (`hybrid` grid, 10k x 768 x 128,
    p50 38.7) and 87.5 ms for recommendations (`hybrid`, 5k x 768 x 128, p50 26.4). Both are
    under the ADR-0006 budgets of 120 ms and 300 ms. The per-strategy worst cases are in ADR-0004
    "Phase 2 measurements".
  - `update` itself is about 0.02 ms for every strategy. The model cost sits in `update+refit` and
    is paid again inside `select_next` / `recommend`, because the timed state is cold.
  - These timings are of the library alone. End-to-end API latency is measured on the API side.
