# `report.json` schema (version 2)

`docs/eval/report.json` is written by `tastegraph-eval run` and served verbatim by
`GET /v1/eval/report` (OpenAPI `EvalReport`, which fixes only the provenance fields and allows
additional properties). It is the only JSON the writer emits (the byte-identical `results.json`
alias of earlier phases was removed in Phase 6). The schema is owned by `packages/eval`; any breaking change bumps
`schema_version`. Additive keys keep the version.

Conventions:

- An **estimate** is `{"mean", "ci_low", "ci_high", "n"}`: the mean over users with a 95%
  percentile-bootstrap CI. The unit of resampling is the simulated user (that user's replicates are
  averaged first). `n` is the number of users. Every field is `null` when there is no data.
- A **paired estimate** is an estimate of `mean(strategy - baseline)` over common users, plus
  `wilcoxon_p` (two-sided signed-rank, `null` with fewer than 2 pairs), `wins`, `losses` and
  `ties`. Pooled (`user_type: "all"`) comparisons and ablations also carry a **taste-group
  cluster CI**, `cluster_ci_low` / `cluster_ci_high` with `n_groups`: a two-stage bootstrap that
  resamples hidden-taste seeds (G1 constraint set, G2/G3 seed cluster, persona prompt) and then
  users within them (`stats.cluster_bootstrap_mean`), because users drawn from one seed are not
  independent.
- Metric names: `ndcg@K`, `precision@K` for each `K` in `config.rec_k` (default 10 and 24),
  `mean_utility@Kmax`, `ild@Kmax` (intra-list cosine distance in the held-out CLIP space),
  `pairwise_accuracy` (rank in the 500-item list, unranked items tie at 0.5: **not** a
  full-catalog AUC), `pairwise_accuracy_ranked_only` (pairs with both items ranked) and
  `pairwise_tie_fraction`. Since version 2 every strategy of a task is scored on the **same**
  held-out pairs (items unseen by all of them).
- Phase 5 additions (additive, version 2 kept): curves `<metric>|div=<d>` (the same list
  metrics at each `config.secondary_diversity` value; the unsuffixed metrics are at
  `config.measure_diversity`, the served 0.3), `catadj_precision@K` (within-category
  precision lift), `category_oracle:ndcg@K` / `category_oracle:precision@K` and
  `liked_category:ndcg@K` / `liked_category:precision@K` (category-only references; see
  docs/eval/README.md "Category references").
- Phase 5 config keys (under `config`, all optional for older reports): `measure_diversity`
  (diversity of every checkpoint list, the served 0.3), `secondary_diversity` (the `|div=<d>`
  curves), `headline_budget` (the budget `cells[].metrics`, gates, ablations and per-type
  comparisons are read at; 23 in Phase 5), `comparison_budgets` (budgets of the pooled
  comparison rows; empty = every budget), `category_reference` (bool), `like_rate_bands`
  (`{family: [low, high]}`), `users.evaluation_salt`. The web Evaluation page reads
  `config.measure_diversity` and `config.headline_budget`
  (`apps/web/src/lib/eval-report.ts`). Without `headline_budget` it uses the last budget.
  Without `measure_diversity` it labels the lists as scored at diversity 0, which is what
  reports before Phase 5 did.
- Families: `g1_attributes`, `g2_heldout`, `g3_inspace`. G3 is an **upper bound**
  (`upper_bound: true`) and must never appear in headline tables.
- User types: `unimodal`, `multimodal`, `text_persona`, `noisy_05`, `noisy_10`, `noisy_20`,
  `fatigued`, `drifting` and `position_biased`, plus the pooled pseudo-type `all`.

## Top level

| Key | Type | Meaning |
|---|---|---|
| `schema_version` | int | `2` (OpenAPI provenance field). 2 (2026-12-30): `git_dirty`, `code_hash`, `run_key`, `split_hashes`, `ablations`, cluster CIs, Holm p-values, facet segmentation, predictive calibration, shared held-out pairs |
| `generated_at` | ISO-8601 UTC | When the report was generated (OpenAPI provenance field) |
| `command` | string | The exact CLI invocation (OpenAPI provenance field) |
| `git_sha` | string \| null | `git rev-parse HEAD` at run time (OpenAPI provenance field) |
| `git_dirty` | bool \| null | `git status --porcelain` was non-empty: the evaluated code is `git_sha` **plus uncommitted changes**, identified by `code_hash` |
| `code_hash` | string | `tastegraph_eval.checkpoint.code_hash()`: SHA-256 over the `tastegraph_ml` and `tastegraph_eval` sources that were run |
| `run_key` | string | The checkpoint key: hash of config, bundle manifest and `code_hash` |
| `split_hashes` | object | SHA-256 of each user population split: `g1_feasible_sets:{evaluation,tuning}`, `g2_heldout_seed_clusters:*`, `g3_inspace_seed_clusters:*` (first run's space), `personas:*` |
| `harness_version` | string | `tastegraph_eval.__version__` |
| `label`, `config_name` | string | Human label and config file stem (`full`, `smoke`) |
| `preliminary` | bool | `true` for smoke or synthetic runs. The UI must label these numbers as preliminary |
| `config` | object | The full parsed config (see `packages/eval/configs/*.toml`) |
| `config_sha256` | string | SHA-256 of the canonical config JSON (pre-registration check) |
| `bundle` | object | `source` (`path` or `synthetic`), `path`, `manifest` (models, revisions, counts, `projection_version`, `created_by`), `n_items`, `synthetic` |
| `families` | object | Per family: `label`, `headline` (bool) |
| `strategies` | `{run: [name]}` | Strategies evaluated in each run, in canonical order |
| `registered_strategies` | [string] | What `tastegraph_ml.registry.available()` returned |
| `skipped` | object | `strategies: {run: [name]}` (named in the config but not registered); `user_types: [{run, family, user_type, reason}]` |
| `spaces` | object | `linear_cka_vs_heldout: {space: float}` (ADR-0007 threat 1) and `cka_sample` |
| `timings` | object | `plan_s`, `simulate_s`, `aggregate_s`, `total_s`, `workers`, `tasks`, `planned_tasks` (differs from `tasks` only for a `--limit` sample), `sessions`, `checkpoint` (JSONL path or null), `max_load`. With a checkpoint, `simulate_s` covers only this invocation (resumed tasks cost 0 s here) |
| `cells` | [Cell] | One per (run, strategy, family, user_type), including `user_type: "all"` |
| `comparisons` | [Comparison] | Paired differences against `random`, `popularity` and the `compare_against` strategies |
| `ablations` | [Ablation] | Cross-run paired differences: each run with a `reference` minus that run |
| `latency` | `{run: {strategy: {call: Latency}}}` | Per-call wall time. Calls are `init_state`, `select_next` (all modes), `select_next:<mode>`, `update`, `recommend` and `profile` |
| `users` | [UserDiag] | Simulated-user diagnostics per (run, family, user_type) |
| `gates` | [Gate] | Pre-registered quality gates and their outcomes |
| `like_rate_checks` | [LikeRateCheck] | Realized swipe like-rate per (run, family, user type) against `config.like_rate_bands` (ADR-0007 like-rate calibration); empty without bands |
| `errors`, `n_errors` | list, int | Sessions that raised (up to 50 listed). They are never silently dropped |
| `charts` | [string] | SVG file names written next to the report |

## Cell

| Key | Meaning |
|---|---|
| `run`, `space`, `reduced_dim`, `exploration` | Run settings. `reduced_dim: null` means as served (the bundle's PCA) |
| `strategy`, `family`, `user_type`, `upper_bound` | Identity of the cell |
| `n_users`, `n_sessions` | Users, and users × replicates |
| `metrics_budget` | The budget `metrics` are read at: `config.headline_budget`, else the last budget |
| `metrics` | `{metric: estimate}` at `metrics_budget` (the final budget for configs without `headline_budget`) |
| `curves` | `{metric: [{budget, mean, ci_low, ci_high, n}]}`, one point per checkpoint in `config.schedule.budgets`. Curve CIs use at most 1,000 resamples |
| `interactions_to_threshold` | `{"precision@10>=0.6": {reached_fraction, interactions_censored_mean, censored_at}, ...}`. These are measured on the budget grid; users who never reach the threshold count as `censored_at` in the censored mean |
| `facet_recovery` | `null`, or for users with at least 2 hidden modes: `n_users`, `recovered_fraction` (estimate), `matched_precision` (estimate), `strategy_facets_mean` |
| `facet_segmentation` | `{profile_facets_mean, oversegmentation_mean, oversegmentation_distribution}`: profile facets per session and facets minus hidden modes (MLR-04) |
| `calibration` | `null` when no facet carried a confidence; otherwise `{n, ece, bins: [{lo, hi, n, confidence, accuracy}]}`, pooled over sessions. **Heuristic**: a facet confidence is a posterior variance-reduction share, not a probability, so this ECE compares a score with an outcome |
| `predictive_calibration` | `null`, or for strategies whose recommendation score is `P(like)` (`bayes_bt`, `multifacet`, `hybrid`): `{n, expected_brier, mse_vs_true_probability, ece, bins}` comparing each recommended item's score with the simulated user's true `P(like)` (expected Brier against a Bernoulli outcome) |
| `coverage` | Fraction of the catalog that appears in any user's final top-`Kmax` |
| `counts` | Summed answer counts (`swipe_like`, `pair_both`, `grid_picked`, `feed_save`, ..., `interactions`) |

## Comparison

`run`, `strategy`, `baseline`, `family`, `user_type`, `metric`, `budget` and `upper_bound`,
plus the paired estimate fields (`mean`, `ci_low`, `ci_high`, `n`, `wilcoxon_p`, `wins`,
`losses`, `ties`) and the cluster CI fields (since Phase 5 on every row, per-type rows
included; review P4-ML-07). Per-type rows also carry `holm_p_types` (Holm-adjusted over the
user types of one run / strategy / baseline / family / metric) and `types_in_family`.

- **Budgets** (review P4-ML-01): per-type rows exist at the headline budget only; pooled
  (`all`) rows exist at every budget of `config.comparison_budgets` (empty = every budget).
  Headline-budget rows come first, so a reader that ignores `budget` finds the headline row.
- **Category references** (review P4-ML-02): `baseline` `category_oracle` or `liked_category`
  is the reference computed on the *same* sessions as the strategy (metrics `ndcg@24` and
  `precision@10`), not another strategy.

## Ablation

`run`, `reference`, `strategy`, `family`, `user_type`, `metric`, `budget` (the headline
budget), `replicates` (the common replicate indices), plus the paired estimate fields of
`run - reference` on the users and replicates both runs have.

## Latency

`{n, p50_ms, p95_ms, mean_ms}`. Latency is machine-dependent and is the only part of
the report that is not deterministic (together with `generated_at` and `timings`).

## UserDiag

`run`, `family`, `user_type`, `n_users`, `relevant_size: {min, median, max}`,
`relevant_top_category_share_median` (median share of a user's relevant set in its most common
category; P4-ML-02), `random_item_like_probability_mean` (the mean over users of the like probability `p` over the
whole catalog at `t = 0`), `realized_swipe_like_rate_mean` and `g1_resamples_total` (G1 only).

## LikeRateCheck

`run`, `family`, `user_type`, `low`, `high` (the band), `realized_swipe_like_rate_mean` and
`status` (`pass` inside the band, `fail` outside, `skipped` without a realized rate).

## Gate

The gate's config (`name`, `strategy`, `baseline`, `metric`, `run`, `family`, `user_type`,
`rule`, `threshold`, `budget`), plus:

- `status`: `pass`, `fail` or `skipped`. A gate is `skipped` when its strategy or cell was not
  evaluated. Skipped never means passed.
- `observed`: the paired estimate for `diff_ci_low_gt_0`, or the cell estimate for
  `mean_ge` / `mean_le`.
- `reason`: why a gate was skipped.
- `holm_p`: the Holm-adjusted Wilcoxon p over the whole gate family (`null` if skipped).

Rules:

- `diff_ci_low_gt_0`: passes when the lower CI bound of `strategy - baseline` is above 0, read
  from the comparison row at the gate's `budget` (default: the headline budget). `baseline`
  may be a category reference (`liked_category`, `category_oracle`).
- `mean_ge` / `mean_le`: compare the cell mean with `threshold`.
