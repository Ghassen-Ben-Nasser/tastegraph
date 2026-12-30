# Evaluation harness (`packages/eval`, `tastegraph_eval`)

The harness simulates designers whose taste is hidden but known to us, and runs every
registered strategy on them through the frozen `Strategy` protocol. It uses the API's own code
path: `serve_selection` → answer → `update`, and `recommend` / `profile` for measurement. It
then writes a report with bootstrap CIs and pre-registered quality gates. The design is in
[ADR-0007](../adr/ADR-0007-simulation-ground-truth.md), and the output format is in
[SCHEMA.md](SCHEMA.md).

## Commands

```bash
make eval          # = uv run tastegraph-eval run --config packages/eval/configs/full.toml --out docs/eval
make eval-smoke    # = uv run tastegraph-eval run --config packages/eval/configs/smoke.toml --out data/derived/eval_smoke (untracked)
make eval-smoke-docs  # regenerates the committed copy in docs/eval/smoke after an ml / eval change
uv run tastegraph-eval run --config <toml> --out <dir> [--workers N] [--bundle DIR] [--strict-gates]
    [--checkpoint-dir DIR] [--max-load L] [--limit N]
uv run tastegraph-eval write-synthetic-bundle --out <dir> [-n 300] [--seed 0]
# tuning study (tuning-split users only; where defaults are chosen):
uv run tastegraph-eval run --config packages/eval/configs/tuning.toml --out docs/eval/tuning \
    --checkpoint-dir data/derived/eval_runs
# checkpoint-level analysis (identical top-24 lists, facet counts, facet-recovery populations):
uv run tastegraph-eval analyze --checkpoint data/derived/eval_runs/<config>-<key> --out <json>
# Phase 5: apply the pre-registered tuning rules (ADR-0007 Phase 5 amendment, section 3):
uv run python -m tastegraph_eval.phase5_rules docs/eval/tuning/report.json \
    docs/eval/tuning/analysis.json > docs/eval/tuning/rules.json
# Phase 3 tuning stages (tuning split; ADR-0004 amendment 2026-12-30, Phase 3):
uv run tastegraph-eval run --config packages/eval/configs/tuning_p3_scoping.toml \
    --out docs/eval/tuning/p3_scoping --checkpoint-dir data/derived/eval_runs
uv run tastegraph-eval run --config packages/eval/configs/tuning_p3_stage2.toml \
    --out docs/eval/tuning/p3_stage2 --checkpoint-dir data/derived/eval_runs
# ADR-0007 threat 3: G1 with kNN-imputed missing attributes (evaluation users, no gates):
uv run tastegraph-eval run --config packages/eval/configs/imputation.toml \
    --out docs/eval/imputation --checkpoint-dir data/derived/eval_runs
```

- **Imputation sensitivity (`imputation.toml`, ADR-0007 threat 3).** `[users] g1_impute =
  "knn"` fills every missing material / colour / style with the majority value of its
  `g1_impute_k` (10) nearest held-out-CLIP neighbours that have one (colour `multi` counts as
  known). The G1 feasible sets and users are then rebuilt, so the run is reported **next to**
  the main G1 numbers (a different population, not a paired comparison).
- **Two configs, two user splits (ADR-0007).** `full.toml` runs *evaluation* users once per
  frozen configuration and holds the pre-registered gates. `tuning.toml` runs *tuning* users
  (disjoint constraint sets, seed clusters and personas) and holds every ablation; a default is
  changed only from a tuning result. A run with `reference = "<run>"` is reported as a paired
  difference against that run, and `[runs.params.<strategy>]` overrides hyperparameters.

- `make eval` needs the real eval bundle. The data pipeline writes it to
  `data/derived/eval_bundle/<projection_version>/` (the newest complete one is used).
- `make eval-smoke` uses an in-memory, structured synthetic bundle and needs no data. A smoke run
  is a harness check, and its report is marked `"preliminary": true`.
- Exit code: 1 if any session raised; with `--strict-gates`, also 1 if any gate failed. Without
  that flag a failed gate is still recorded in the report, but the command exits 0, so that
  `make eval` always produces an honest report.

Outputs: `report.json` (served by `GET /v1/eval/report`), `results.json` (an identical copy),
`RESULTS.md` (generated tables), `learning_curves.svg`, `ndcg_by_family.svg`, `latency.svg` and
`facet_recovery.svg`.

## Long runs: checkpoints, worker cap, load guard

A full run is 9,500 tasks (`full.toml`; 12,740 before the ablations moved to `tuning.toml`). An earlier attempt with 11 workers and no
checkpoint drove the shared dev machine to a load average of about 180; it rebooted and the work
was lost. The runner now protects both the machine and the work:

- **Checkpoint (`--checkpoint-dir`, on by default in `make eval`: `data/derived/eval_runs`).**
  Each finished task is appended (flush + fsync) as one JSON line to
  `<dir>/<config>-<run key[:12]>/tasks.jsonl`, keyed by a stable task id
  `run|family|user_type|index|replicate`. The run key is a SHA-256 of the simulation-relevant
  config (`schedule`, `responses`, `users`, `runs`, `rec_k`, `facet_*`, `heldout_pairs`), the
  bundle identity and the source of `tastegraph_ml` plus the eval modules on the session path.
  Re-running the same command skips finished tasks. Changing workers, the load cap, bootstrap or
  gate settings keeps the key; changing anything that alters a session row starts a new
  directory. A torn last line (crash mid-write) is dropped. Aggregation always reads the rows
  back from the file, so a resumed run reports exactly what an uninterrupted one would
  (`tests/test_checkpoint.py`).
- **Workers.** `workers = 0` now means `min(6, cpus - 1)`; `full.toml` pins 6.
- **Load guard (`max_load`, default 16; `--max-load`).** Task submission pauses while the
  1-minute load average is above the cap, and the log says so.
- **Throughput probe (`--limit N`).** Runs an evenly spaced sample of N planned tasks. The
  report is then marked preliminary and labelled `[sample]`.
- Run it detached, with the log next to the checkpoint so it survives a reboot:

  ```bash
  nohup make eval > data/derived/eval_runs/full-run.log 2>&1 < /dev/null &
  wc -l data/derived/eval_runs/full-*/tasks.jsonl   # progress; re-run the same command to resume
  ```

## Eval bundle (format v2, `tastegraph_eval.bundle`; v1 still loads)

```text
data/derived/eval_bundle/<projection_version>/
  bundle.npz       ids (N,) unicode, catalog order = CatalogView order
                   emb_siglip2 / emb_dinov2 / emb_hybrid (served spaces), emb_clip_heldout (ground truth only)
                   cluster (N,) int  (the served default space's clusters: hybrid)
                   optional: reduced_<space> (N, d) float32, medoid_indices (M,), umap_xy (N, 2),
                             persona_text_emb (P, 512) CLIP text embeddings of configs/personas.toml,
                             cluster_<space> (N,), medoid_indices_<space> (M,), umap_xy_<space> (N, 2)
                             per served space (v2, review MLR-01)
  attributes.json  [{category, super_category, material_bucket, color, style, brand, display_name}]
  manifest.json    {format_version: 2, projection_version, cluster_space, models: {space: {name, revision}},
                    counts: {items, ...}, created_by, personas?: [{prompt, split}]}
```

All embeddings are float32 and L2-normalized, and they are validated on load (`allow_pickle=False`).
`write_bundle(bundle, root)` writes the files atomically, manifest last. `load_bundle(dir)`,
`find_bundle(root)` and `synthetic_bundle(n, seed=...)` read or build a bundle.
`EvalBundle.catalog_view(space)` builds the `CatalogView` a strategy sees, and it refuses the
held-out space. When the bundle carries `reduced_<space>` and the space's own
`cluster_<space>` / `medoid_indices_<space>` / `umap_xy_<space>`, those are what the API serves
for that space, so a `space_dinov2` run sees DINOv2 coverage medoids and clusters, not the
hybrid ones (review MLR-01). A format-1 bundle has only the shared (hybrid) arrays; every space
then uses them, with a `UserWarning` that the space ablation is confounded. Missing arrays are
derived deterministically: PCA by SVD, one medoid per cluster, and the first two PCA
coordinates as the map.

The CLIP prompt bank for the G2 text-persona users is in `packages/eval/configs/personas.toml`
(40 prompts, 20 tuning and 20 evaluation, committed before any result). Load it with
`tastegraph_eval.personas.load_personas()`. If a bundle has no `persona_text_emb`, the harness
skips text-persona users and lists them under `skipped` in the report.

## Modules

| Module | Role |
|---|---|
| `bundle` | Bundle format: writer, reader, synthetic builder, `catalog_view` |
| `config` | TOML config dataclasses and validation (`configs/full.toml`, `configs/smoke.toml`) |
| `users` | G1, G2 and G3 hidden truths and user types; deterministic `UserFactory` |
| `responses` | Logistic response model for swipe, pair (incl. both/neither), grid and feed, using common random numbers |
| `session` | The product schedule through the protocol, with metrics at each budget checkpoint |
| `metrics` | NDCG, precision, mean utility, ILD, coverage, pairwise accuracy, Hungarian facet recovery, ECE, linear CKA |
| `stats` | Percentile bootstrap over users; paired bootstrap plus Wilcoxon |
| `runner` | Planning, multiprocessing (spawned workers, BLAS pinned to 1 thread), aggregation, gates |
| `report` | `report.json`, `RESULTS.md` and SVG charts (matplotlib, deterministic SVG) |

## Protocol (as implemented)

- **Schedule** (`[schedule]`): Stage 1 is `swipes` single-card swipes (`select_next(swipe, 1)`).
  Stage 2 is `pairs` comparisons (`select_next(pair, 1)`, with answers left / right / both /
  neither). Stage 3 is `grids` 3×3 grids (`select_next(grid, 9)`, then "pick any"). After that
  comes the feed (`select_next(feed, 1)`, with like / dislike / save). One interaction is one
  answered swipe, pair, grid or feed card. Since Phase 5 `full.toml` and `tuning.toml` use the
  product schedule (10 + 12 + 1 + 17 = 40; the API's `stage_targets` are
  `swipe=10,pair=12,grid=1`) with checkpoints at 5, 10, 15, 20, 23, 30 and 40. 23 is the end of
  Stage 3, where the product first shows recommendations. Phases 2-3 simulated 4 grids
  (10 + 12 + 4 + 14) with checkpoints at 5, 10, 20, 30 and 40.
- **Headline budget** (`headline_budget`, review P4-ML-01): cell `metrics`, gates, ablations
  and per-type comparisons are read there (23 in Phase 5; the last budget when unset). Pooled
  comparisons are reported at every budget of `comparison_budgets` (empty = all), so the
  report has the learning curve of every paired difference.
- **Every selection is served** with `tastegraph_ml.replay.serve_selection`, which applies the
  `served` event, exactly as the API does. Measurement calls use the ranking but discard the
  returned state: `recommend(state, 24, measure_diversity)` at each checkpoint, where
  `measure_diversity` defaults to `tastegraph_ml.defaults.DEFAULT_DIVERSITY` (0.3, the served
  value; review COR-04), one more list per `secondary_diversity` value (default 0, recorded
  as `<metric>|div=0`), and `recommend(state, 500, 0)` plus `profile` at the end (facet
  recovery and pairwise accuracy score the ranking, not the diversified page). Runs before
  Phase 5 measured every checkpoint at diversity 0.
- **Category references** (`category_reference`, review P4-ML-02), per checkpoint:
  `catadj_precision@K` (precision minus the relevant rate of the recommended items'
  categories), `category_oracle:<metric>` (expected NDCG / precision of the best
  category-only ranking given the hidden relevance) and `liked_category:<metric>` (unseen
  items ranked by how often this session's answers were positive about their category). They
  are compared with every strategy on the same sessions (`baseline` `category_oracle` /
  `liked_category` in `comparisons`).
- **Result runs need a clean tree** (review P4-ML-09): `tastegraph-eval run` refuses a
  non-preliminary config when `git status --porcelain` is non-empty, unless `--allow-dirty`
  is passed (the report then records `git_dirty: true`).
- **Exploration ablation**: a `set_exploration` event is sent at session start, the same way the UI slider sends it.
- **Replicates**: each user is run `replicates` times. The hidden taste stays the same; the
  response draws and the strategy seed change. Replicates are averaged per user before
  bootstrapping, and CIs are over users.
- **Parallelism**: one task is (run, family, type, user, replicate) × every strategy of the
  run, so paired comparisons share users and, through common random numbers, the same answers
  to the same items.

## Quality gates

Gates are pre-registered in the config (`[[gates]]`). They are evaluated after the run and
recorded as `pass`, `fail` or `skipped`. They are never tuned to pass: changing a gate after an
evaluation run is an ADR-0007 amendment. Gates read the config's headline budget (23 answers in
`full.toml`, the first recommendations page of the product schedule; 40 in `smoke.toml`).
`full.toml` has 12 gates, every one a paired difference whose 95% CI must exclude 0
(`diff_ci_low_gt_0`) on NDCG@24:

- `rocchio_mmr`, `bayes_bt`, `multifacet` and `hybrid` beat `random` on G2;
- `bayes_bt`, `multifacet` and `hybrid` beat `popularity` on G2;
- `hybrid` beats `random` and `popularity` on G1;
- `bayes_bt`, `hybrid` and `rocchio_mmr` beat the liked-category ranker on G2 (the three
  category-reference gates of review P4-ML-02).

`smoke.toml` has the first 7 of these (G2 vs `random` and `popularity`).

## Smoke run (preliminary; synthetic bundle; not results)

`make eval-smoke-docs` on 2026-12-30 (`docs/eval/smoke/`, code hash `fe5dff08a865`, run key
`76e5bb5d4d19`): 1,500 synthetic items, 88 tasks, 528 sessions over 6 registered strategies,
0 errors, `total=10.0s` with 4 workers (`timings` in the report). On the *synthetic* bundle the
4 strategy-vs-`random` gates pass, and `bayes_bt`, `multifacet` and `hybrid` vs `popularity`
fail at the smoke headline budget 40 (diffs 0.053, 0.015 and 0.011; every CI includes 0). One
untested hypothesis: the synthetic catalog's cluster structure favours the popularity proxy
(centroid of likes plus cluster density). On the real catalog all three pass. These numbers say
nothing about the real catalog.

## Full run (real bundle)

`make eval` (2026-12-30, seventh run, Phase 5; earlier runs are superseded): `report.json`,
`RESULTS.md` and the charts in this folder. Run key `bc91abbd2044`, code hash `fe5dff08a865`,
bundle `pv2-af83dde02a35` (3,465 items): 19,000 tasks, 76,000 sessions (runs `main` and
`own_exploration`), 0 errors, `total=2574.5s` on 6 workers. All 12 gates pass at the headline
budget 23. The tuning study is in [tuning/](tuning/) (run key `5ae05c0d1434`: 10,440 tasks,
27,000 sessions, 0 errors, `total=944.1s` on 6 workers); the pre-registered Phase 5 rules
applied to it are in [tuning/rules.json](tuning/rules.json).
`packages/eval/tests/test_phase5_results.py::test_eval_readme_quotes_the_committed_reports`
checks that these run keys, code hashes and counts match the committed reports.
What the numbers mean, the caveats and the served-default recommendation are in [ANALYSIS.md](ANALYSIS.md).
