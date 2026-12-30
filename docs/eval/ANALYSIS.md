# Evaluation analysis: which algorithm wins where, and why

This is the human-written commentary on the **fifth full evaluation run** (Phase 3,
2026-12-30, catalog `pv2-6bf62ff330e9`) and on the Phase 3 tuning-split studies behind it.

- **Sixth run (Phase 3 gate, the current `report.json`).** The gate fixed a short-list bug in
  hybrid v2's `recommend` (review RV3-03: muted or too-small facet regions left slots
  unfilled) and re-ran `make eval` (run key `63c9007cfdc3`, code hash `54507dbc9b94`, 57,000
  sessions, 0 errors, `total=1145.4s`, 9 of 9 gates pass). Every NDCG, precision, ILD,
  coverage, facet-recovery and facet-confidence ECE number is identical to the fifth run's, and
  `analysis.json` is identical apart from its provenance. Two things moved, both hybrid's and
  both computed on its long recommendation list, which the fix now fills: its held-out pairwise
  accuracy (see "Pairwise accuracy" below) and its predictive calibration (ECE / expected
  Brier, see "Calibration" below). The pre-registered decision used the fifth run and is
  unaffected: its inputs (the G2 NDCG@24 comparison row and the G2 multimodal facet recovery)
  are unchanged.

- **Sources.** The tables are generated in [RESULTS.md](RESULTS.md) and
  [tuning/RESULTS.md](tuning/RESULTS.md). The raw output is [report.json](report.json) and
  [tuning/report.json](tuning/report.json). Session-level counts come from `tastegraph-eval
  analyze`, written to [analysis.json](analysis.json) and
  [tuning/analysis.json](tuning/analysis.json).
- **Previous run.** The fourth run, with hybrid v1 on 4,664 items, is kept as
  [RESULTS_fourth_run.md](RESULTS_fourth_run.md) and
  [analysis_fourth_run.json](analysis_fourth_run.json). Older runs are summarised in
  [ADR-0007](../adr/ADR-0007-simulation-ground-truth.md) "Results".
- **Every number below** is copied from one of these files. The commands are under
  "Provenance".
- **Notation.** `diff [95% CI]` is a paired difference in NDCG@24 after 40 interactions,
  bootstrapped over users (10,000 resamples, seed 7), with replicates averaged per user first.
  The *cluster CI* resamples hidden-taste seeds and then users.

## TL;DR

1. **The served default is decided by a rule written before the run.** The ADR-0007 amendment
   of 2026-12-30 (Phase 3) was written before any Phase 3 run on evaluation users. It serves
   hybrid v2 only if (1) the lower bound of `hybrid − bayes_bt` on G2 NDCG@24 is above −0.01
   and (2) hybrid's G2 multi-modal facet recovery is at least B's.
   - The result: −0.015 [−0.023, −0.006], so (1) fails. Recovery is 0.510 vs 0.372, so (2)
     holds.
   - **The served default is `bayes_bt`** (it was `hybrid`). `hybrid` stays in the Lab.
2. **hybrid v2 closes most of the gap, but not enough.**
   - In v2, facets, profile and slots come from C, and ranking inside each facet's region
     blends B's posterior with the facet's own (`facet_blend` 0.5, chosen on tuning users), so
     ranking is half B, half C.
   - Its gap to B on G2 shrinks from −0.036 (v1, fourth run) to **−0.015**. The cluster CI is
     [−0.030, +0.002], so over taste groups the gap is not detectable.
   - After Holm over the 9 G2 user types, only `drifting` is significant: −0.037, Holm p
     0.006.
   - It keeps C's facet recovery: 0.510 vs C 0.507.
3. **All 9 pre-registered gates pass**, with unchanged definitions. The smallest margin is
   `hybrid` over `popularity` on G1: +0.082 [0.073, 0.091].
4. **Exploration default 0.5 → 0.3**, chosen on tuning users by a pre-registered rule.
   - At 0.3, G2 NDCG@24 rises for B by +0.094 [+0.056, +0.133] and for hybrid by +0.070
     [+0.030, +0.109], while keeping more than 90% of the list diversity.
   - 0.1 gained more but failed the diversity condition.
   - All strategies' levels rose in this run: B G2 0.371 → 0.435. That rise is a cross-run
     comparison with three changes at once (catalog, exploration, hybrid code), so it is
     descriptive only.
5. **C still under-segments (MLR-04 residual not fixed).** The penalised split / merge pass was
   tuned in two pre-registered stages and found no setting that raises multi-modal recovery
   within 0.01 NDCG. It ships off. 388 of 500 G2 `multimodal` sessions end with fewer facets
   than modes.
6. **Visible near-duplicates were removed** (strict dedupe cosine 0.98 → 0.96, chosen from
   contact sheets). The catalog went from 4,664 to 4,447 items
   ([pipeline report](../data/pipeline_report.md)).

## What was run

| | |
|---|---|
| Evaluation command | `make eval` = `uv run tastegraph-eval run --config packages/eval/configs/full.toml --out docs/eval --checkpoint-dir data/derived/eval_runs` (6 workers) |
| Tuning commands | `make eval-tuning` (`tuning.toml`), plus the Phase 3 stages `tuning_p3_scoping.toml` and `tuning_p3_stage2.toml` (tuning users only) |
| Sensitivity command | `uv run tastegraph-eval run --config packages/eval/configs/imputation.toml --out docs/eval/imputation --checkpoint-dir data/derived/eval_runs` (ADR-0007 threat 3) |
| Bundle | `pv2-6bf62ff330e9`, 4,447 items (studio_white 3,847, studio_tinted 600), bundle format 2, 40 personas; served spaces SigLIP 2 / DINOv2 / hybrid, held-out CLIP B/32 for G2 only |
| Strategies | all 6 registered: `random`, `popularity`, `rocchio_mmr` (A), `bayes_bt` (B), `multifacet` (C), `hybrid` (v2) |
| Evaluation users | run `main` only: 100 per type × 19 (family, type) cells = 1,900 designers, 5 replicates. G1 800 users (8 types), G2 900 (9 types incl. 100 text personas), G3 200 |
| Volume | evaluation: 9,500 tasks, 57,000 sessions, **0 errors**; tuning (`make eval-tuning`): 6,480 tasks, 18,000 sessions, 0 errors |
| Wall time | evaluation `total=1313.3s` (simulate 1,260.7 s); tuning `total=501.5s` |
| Code | git `ff63ba3` plus the uncommitted Phase 3 tree (`git_dirty: true`); evaluation code hash `87e7ec75822a`, run key `afca9453e4f4` (sixth run at the gate: `54507dbc9b94`, `63c9007cfdc3`), config sha256 prefix `9c4876b6a679`; tuning code hash `3e239ee795b9`, run key `51ee172b21c5` |
| Machine | Apple M3 Pro, BLAS pinned to 1 thread, shared with other work. 1-min load average 5.0–19.3 (the peaks are the guard's pause checks; it paused submission 8 times). A Playwright e2e job ran during the evaluation, so latency is not comparable across runs |

- **Config.** The `full.toml` content and gate block are unchanged. Its sha256 changed
  (`f0e5986d78ce` → `9c4876b6a679`) only because the parsed config gained the two new
  `[users]` fields at their defaults (`g1_impute = "none"`, `g1_impute_k = 10`).
- **Exploration between the two runs.** The tuning run used the then-default exploration of
  0.5. It is the run that decided 0.3. The evaluation run used 0.3.

## Gates (pre-registered in `full.toml`, never tuned)

| Gate | diff [95% CI] | cluster CI | Holm p | Status |
|---|---|---|---|---|
| rocchio_mmr > random, G2 | 0.221 [0.210, 0.232] | [0.178, 0.261] | <1e-4 | pass |
| bayes_bt > random, G2 | 0.406 [0.395, 0.419] | [0.368, 0.446] | <1e-4 | pass |
| bayes_bt > popularity, G2 | 0.355 [0.341, 0.370] | [0.286, 0.420] | <1e-4 | pass |
| multifacet > random, G2 | 0.390 [0.378, 0.404] | [0.346, 0.437] | <1e-4 | pass |
| multifacet > popularity, G2 | 0.339 [0.324, 0.355] | [0.259, 0.411] | <1e-4 | pass |
| hybrid > random, G2 | 0.392 [0.379, 0.405] | [0.350, 0.437] | <1e-4 | pass |
| hybrid > popularity, G2 | 0.341 [0.325, 0.356] | [0.262, 0.412] | <1e-4 | pass |
| hybrid > random, G1 | 0.130 [0.120, 0.140] | [0.098, 0.166] | <1e-4 | pass |
| hybrid > popularity, G1 | 0.082 [0.073, 0.091] | [0.054, 0.117] | <1e-4 | pass |

Every cluster CI excludes 0. There are 31 G2 seed clusters and 26 G1 constraint sets.

## The pre-registered served-default decision

The rule is the amendment of 2026-12-30 in ADR-0007. Its SHA-256 prefix is
`7c4320dce65a`: `sed -n '410,476p' docs/adr/ADR-0007-simulation-ground-truth.md | shasum -a
256` gives `7c4320dce65ad5ac…`. It was hashed at 04:28 CET, before the run (the fifth run's
checkpoint was created at 05:03:25 CET, `meta.json` `created_at` 04:03:25Z). The hash file was
kept outside the repo, so this timing cannot be checked from the repo alone (review P3-INT-05). It uses the `comparisons` row `hybrid` vs `bayes_bt`,
G2, all types, NDCG@24, budget 40, user bootstrap.

| Condition | Threshold | Observed | Result |
|---|---|---|---|
| (1) `hybrid − bayes_bt` CI lower bound | > −0.01 | −0.015 [**−0.023**, −0.006] (n 900; W/L 413/487) | **fails** |
| (2) G2 `multimodal` facet recovery, hybrid vs B | hybrid ≥ B | 0.510 vs 0.372 | holds |

**Outcome: `bayes_bt` is served.** It is set in the `services/api` settings default and in
`infra/docker-compose.yml`. The cluster CI [−0.030, +0.002] is reported, as the rule says, and
not used.

## Who wins where

NDCG@24 after 40 interactions, all user types pooled (RESULTS.md, run `main`):

| Strategy | G1 attributes (800) | G2 held-out CLIP (900) | G3 in-space, upper bound (200) |
|---|---|---|---|
| random | 0.055 [0.052, 0.059] | 0.028 [0.027, 0.029] | 0.028 [0.026, 0.030] |
| popularity (proxy) | 0.103 [0.095, 0.111] | 0.079 [0.072, 0.088] | 0.163 [0.135, 0.193] |
| rocchio_mmr (A) | 0.169 [0.156, 0.181] | 0.249 [0.238, 0.260] | 0.389 [0.359, 0.419] |
| **bayes_bt (B)** | **0.212 [0.198, 0.226]** | **0.435 [0.423, 0.447]** | **0.626 [0.603, 0.648]** |
| multifacet (C) | 0.187 [0.175, 0.198] | 0.419 [0.406, 0.432] | 0.601 [0.579, 0.622] |
| hybrid (v2) | 0.185 [0.174, 0.197] | 0.420 [0.408, 0.433] | 0.601 [0.579, 0.623] |

Head-to-head, paired (strategy minus other; the second line of each cell is the cluster CI):

| | G1 | G2 | G3 |
|---|---|---|---|
| bayes_bt − hybrid | +0.026 [0.020, 0.033]<br>[0.011, 0.047] | +0.015 [0.006, 0.023]<br>[−0.002, 0.030] | +0.024 [0.005, 0.044]<br>[−0.012, 0.066] |
| bayes_bt − multifacet | +0.025 [0.019, 0.032]<br>[0.009, 0.046] | +0.016 [0.007, 0.024]<br>[−0.001, 0.033] | +0.025 [0.006, 0.044]<br>[−0.010, 0.064] |
| hybrid − multifacet | −0.001 [−0.003, 0.001] | +0.001 [−0.002, 0.005] | +0.000 [−0.006, 0.006] |
| bayes_bt − rocchio_mmr | +0.043 [0.036, 0.050]<br>[0.029, 0.058] | +0.186 [0.175, 0.196]<br>[0.156, 0.220] | +0.237 [0.209, 0.265]<br>[0.185, 0.291] |

Read the results in this order:

- **The ordering B > hybrid ≈ C > A > popularity > random holds in all three families.**
  - B's lead over hybrid and C is detectable over users everywhere.
  - Over taste groups it holds only on G1. The G2 and G3 cluster CIs include 0.
- **B's lead by user type (G2, hybrid − B, Holm over the 9 types).**
  - Significant only for `drifting`: −0.037 [−0.060, −0.014], Holm p 0.006.
  - The other eight range from +0.003 (`unimodal`) to −0.024 (`fatigued`), all with Holm
    p ≥ 0.56.
  - In the fourth run, three types were significant (`position_biased`, `fatigued`,
    `noisy_20`).
- **Multi-modal users.** G2 `multimodal` NDCG@24: B 0.496 [0.471, 0.521], C 0.481 [0.454,
  0.509], hybrid 0.479 [0.452, 0.506]. hybrid − B = −0.017 [−0.043, 0.010], so no difference
  is detectable for the users facets are meant for.
- **Facet structure: hybrid and C recover more modes than B.** The measure is the fraction of
  hidden modes recovered (top-20 precision ≥ 0.5 per facet, Hungarian matching), from
  analysis.json and RESULTS.md:

  | | G1 multi-mode | G2 multimodal (100) | G2 all multi-mode (149) | G3 multi-mode |
  |---|---|---|---|---|
  | bayes_bt | 0.105 [0.077, 0.134] | 0.372 [0.354, 0.389] | 0.392 | 0.381 [0.364, 0.399] |
  | multifacet | 0.114 [0.085, 0.144] | 0.507 [0.477, 0.540] | 0.494 | 0.532 [0.498, 0.568] |
  | hybrid | 0.113 [0.084, 0.143] | 0.510 [0.478, 0.544] | 0.498 | 0.529 [0.495, 0.564] |
  | rocchio_mmr | 0.096 [0.067, 0.126] | 0.278 [0.256, 0.299] | 0.271 | 0.315 [0.296, 0.334] |

- **hybrid v2 is no longer "effectively C" in its lists, but it scores like C.**
  - Its final top 24 equals C's in 807 of 4,500 G2 sessions. In the fourth run, v1 matched
    C in 3,636 of 4,500.
  - It never equals B's top 24 (0 of 4,500).
  - Even so, NDCG is the same as C's (+0.001 [−0.002, 0.005]). Inside the same facet slots,
    re-ranking each facet's region by B's posterior moves the lists but not the score.
- **Facet counts: C under-segments.** Mean profile facets per session for C on G2
  (analysis.json):

  | G2 type (hidden modes) | sessions | mean facets | sessions at the cap of 5 |
  |---|---|---|---|
  | unimodal (1) | 500 | 1.28 | 0 |
  | noisy_20 (1) | 500 | 1.43 | 2 |
  | fatigued (1) | 500 | 1.38 | 2 |
  | multimodal (2 / 3) | 230 / 270 | 1.38 / 1.64 | 0 / 1 |

  - 388 of 500 G2 `multimodal` sessions end with fewer facets than hidden modes: 153 of 230
    two-mode and 235 of 270 three-mode sessions.
  - 192 of 245 two-prompt text-persona sessions do too.
  - The fourth run also had 388 of 500. The Evaluation page keeps the MLR-04 caveat.
- **Speed of learning.** G2 NDCG@24 at 5 / 10 / 20 / 30 / 40 interactions:

  | | 5 | 10 | 20 | 30 | 40 |
  |---|---|---|---|---|---|
  | popularity | 0.078 | 0.086 | 0.075 | 0.085 | 0.079 |
  | rocchio_mmr | 0.107 | 0.155 | 0.249 | 0.267 | 0.249 |
  | bayes_bt | 0.120 | 0.154 | 0.221 | 0.406 | 0.435 |
  | multifacet | 0.120 | 0.150 | 0.213 | 0.386 | 0.419 |
  | hybrid | 0.119 | 0.151 | 0.215 | 0.387 | 0.420 |

  - Rocchio leads at 20 interactions.
  - B, C and hybrid gain most between 20 and 30, the window with the simulated grids.
  - The schedule confounds stage with time.
- **Pairwise accuracy, G2.** All strategies are scored on the same held-out pairs; ties count
  0.5 in "rank-500".
  - Rank-500: B 0.656 [0.652, 0.660], hybrid 0.629 [0.626, 0.632], A 0.618, C 0.601,
    popularity 0.519, random 0.500.
  - On pairs where both items are ranked: B 0.626, C 0.606, A 0.596, hybrid 0.570.
  - Hybrid's numbers are the sixth run's. In the fifth run hybrid's long lists were cut short
    (RV3-03), so 0.725 of its held-out pairs were ties (now 0.617); it read 0.601 rank-500 and
    0.608 ranked-only there. The fix fills those slots with Thompson wildcards from B's
    posterior, which ranks more pairs but less sharply.
- **Interactions to "useful"** (share of G2 users whose P@10 reaches 0.6 within 40
  interactions): B 0.751 [0.735, 0.767], hybrid 0.720, C 0.720, A 0.533, popularity 0.184.
- **Calibration (predictive, G2).**
  - ECE: B 0.153, C 0.150, hybrid 0.172. Expected Brier: B 0.248, C 0.232, hybrid 0.243.
  - Hybrid's numbers are the sixth run's. Its predictive scores now cover the full 500-item
    list (2,250,000 points on G2, was 1,354,260), including the wildcards that fill the slots
    the fifth run left empty (RV3-03); there it read ECE 0.156, expected Brier 0.232.
  - Hybrid v2 scores are B's `P(like)`, so its calibration is B's evaluated on a different
    list.
  - None of them is calibrated as a probability of a like.
- **Latency** (`recommend` p50 / p95 ms, busy shared laptop, 6 workers): B 1.72 / 15.57, C
  4.57 / 44.69, hybrid v2 13.73 / 40.42.
  - Hybrid v2's p50 is the highest. Its facet-region step computes each candidate's nearest
    facet, which is a cost of v2.
  - ADR-0006 budgets are checked by `packages/ml/benchmarks`, not here.

## Imputation sensitivity (ADR-0007 threat 3)

Command: `imputation.toml`, run key `c5da2ccefb8a`, same code hash `87e7ec75822a`. It ran
4,000 tasks, 24,000 sessions, 0 errors, `total=556.5s`, with no gates. Output is in
[imputation/RESULTS.md](imputation/RESULTS.md).

**Method.** G1 treats a missing attribute as "not relevant". To test that, every missing
material / colour / style was filled with the majority value of the 10 nearest held-out-CLIP
neighbours that have one. Colour `multi` counts as known. G1's feasible sets and users were
then rebuilt.

**Caveat: a different population.** Imputation enlarges the relevant sets: the largest is 1,088
items, against 500 without imputation. A random item's mean like-probability for `unimodal`
users goes from 0.082 to 0.170. So the levels rise for every strategy, the random baseline
included. Read the **ordering and the gaps**, not the levels.

| G1 NDCG@24 (800 users) | as run (missing = not relevant) | kNN-imputed |
|---|---|---|
| random | 0.055 [0.052, 0.059] | 0.104 [0.098, 0.111] |
| popularity | 0.103 [0.095, 0.111] | 0.176 [0.166, 0.186] |
| rocchio_mmr | 0.169 [0.156, 0.181] | 0.242 [0.229, 0.256] |
| **bayes_bt** | **0.212 [0.198, 0.226]** | **0.338 [0.322, 0.354]** |
| multifacet | 0.187 [0.175, 0.198] | 0.322 [0.308, 0.337] |
| hybrid | 0.185 [0.174, 0.197] | 0.322 [0.307, 0.337] |

| Paired diff (G1) | as run | kNN-imputed |
|---|---|---|
| bayes_bt − hybrid | +0.026 [0.020, 0.033] | +0.016 [0.009, 0.023] |
| bayes_bt − multifacet | +0.025 [0.019, 0.032] | +0.015 [0.009, 0.022] |
| hybrid − multifacet | −0.001 [−0.003, 0.001] | −0.001 [−0.004, 0.003] |
| bayes_bt − rocchio_mmr | +0.043 [0.036, 0.050] | +0.095 [0.087, 0.104] |
| hybrid − popularity | +0.082 [0.073, 0.091] | +0.146 [0.134, 0.157] |
| hybrid − random | +0.130 [0.120, 0.140] | +0.218 [0.206, 0.229] |

**Reading.**

- The ordering B > C ≈ hybrid > A > popularity > random is unchanged.
- Every learner's lead over the baselines grows.
- B's lead over C and hybrid shrinks (+0.026 → +0.016) but stays detectable over users.
- So "missing ≠ disliked" does not explain B's G1 lead, and it does not change the G1 gate
  conclusions. The gates themselves were not re-applied to this run (ADR-0007 amendment).

## Phase 3 tuning (tuning users only)

All defaults were chosen on tuning users, by rules pre-stated in ADR-0004 / ADR-0007
amendments before the relevant run. The detailed tables are in ADR-0004, "Phase 3 scoping
result", "stage 2 result" and "Tuning-split ablations, fourth run".

- **Scoping run** (`tuning_p3_scoping.toml`, run key `d060eaae06da`, 6,480 sessions):
  - The rule: highest G2 NDCG@24 among hybrid candidates whose multi-modal recovery is at
    least B's (0.311).
  - Blend 0.5 with selections from C won: 0.348, recovery 0.489, +0.004 [−0.001, +0.009] vs
    `p3_base`.
  - The others: blend 0.25 0.346, `p3_base` 0.344, selections from B 0.340.
  - Rule outcome: `facet_blend` 0.5, selections from C.
  - Hybrid's code changed after this run (its rows do not reproduce at code hash
    `87e7ec75822a`; multifacet's do). The chosen defaults were re-checked on the final code in
    run `51ee172b21c5` (`hybrid_blend_0`, `hybrid_select_bayes`), and neither alternative beat
    them (review P3-INT-04).
  - The `run_key` / `code_hash` inside `p3_scoping/report.json` and `p3_stage2/report.json`
    were taken at the end of those runs, after edits made during them. The checkpoint keys
    quoted here (`d060eaae06da`, `374c92045c15`) are authoritative (review P3-INT-01).
- **C's penalised split / merge** (stage 2, run key `374c92045c15`, 600 G2 users per
  candidate).
  - The penalty trades accuracy against multi-modal recovery along a frontier:

    | penalty | NDCG diff vs off | multi-modal recovery |
    |---|---|---|
    | off (base) | — | 0.512 |
    | 1.25 | −0.027 [−0.038, −0.017] | 0.561 |
    | 1.5 | −0.010 to −0.012 | 0.520–0.536 |
    | 1.75 | +0.006 [−0.005, +0.016] | 0.485–0.500 |

  - Penalty 1.75 removes unimodal / noisy over-segmentation: `noisy_20` facets 1.43 → 1.07.
  - No setting meets both conditions, so the penalty ships off.
- **Exploration** (`make eval-tuning`, run key `51ee172b21c5`, G2, paired vs 0.5):

  | Value | `bayes_bt` diff | `hybrid` diff | ILD ratio (B / hybrid) | Rule |
  |---|---|---|---|---|
  | 0.1 | +0.133 [+0.096, +0.172] | +0.092 [+0.057, +0.127] | 0.847 / 0.855 | fails (c): less than 0.9 of the diversity |
  | 0.3 | +0.094 [+0.056, +0.133] | +0.070 [+0.030, +0.109] | 0.903 / 0.905 | **qualifies** |
  | 0.9 | −0.056 [−0.087, −0.025] | −0.043 [−0.080, −0.005] | n/a | not a candidate |

  NDCG penalises wildcard slots by construction, which is why the rule also required
  diversity (ILD@24) and facet recovery to hold.
- **Other ablations on the new catalog** (G2, vs `tune_base`), all measured at exploration 0.5
  (the default when the study ran), not at the served 0.3. A default chosen from them later
  needs a re-run at 0.3. `tuning.toml` now pins 0.5 for these runs (review P3-INT-02; ADR-0004
  "Tuning-split ablations, fourth run"):
  - `facet_prune_off` costs C −0.031 [−0.061, −0.001].
  - `space_dinov2` costs C −0.075 [−0.111, −0.040] and hybrid −0.071.
  - `space_siglip2` is +0.043 [+0.004, +0.083] for C, and not detectable for B or hybrid.
  - `pca_32` is +0.046 [+0.012, +0.082] for C and +0.042 [+0.004, +0.081] for hybrid.
  - None of these was in a pre-registered rule, so no default changed. The tuning report holds
    82 such B / C / hybrid comparisons (G1 + G2) with no multiplicity correction, a few nominal effects are expected by chance.

## Honest caveats

1. **Three changes since the fourth run.** The catalog (4,664 → 4,447 items), the exploration
   default (0.5 → 0.3) and the hybrid algorithm (v1 → v2) all changed. Cross-run comparisons
   (for example B 0.371 → 0.435) are descriptive. The decision uses only the within-run
   paired comparison.
2. **The decision rule is a margin, and the margin was missed narrowly.** The CI lower bound
   is −0.023 against a −0.01 threshold; the point estimate is −0.015. The cluster CI, which
   the rule does not use, includes 0. A different reasonable margin could have chosen hybrid.
   The rule was fixed in advance precisely so that this run could not choose the margin.
3. **C's earlier fix was motivated by evaluation users** (first run). Phase 3 tuning was blind
   to evaluation users, but the C / hybrid design history is not. In particular, hybrid v2's
   design ("ranking from B, facets from C") and the 0.01 margin were chosen after seeing the
   fourth run's evaluation-split result on the same users and seeds. The rule fixes the
   decision procedure, not the design's independence from those users (review P3-INT-06). A
   fresh evaluation-user salt, pre-registered before the Phase 6 final run, would remove this.
4. **C under-segments.** MLR-04's residual is not fixed. C's mode-recovery lead over B is real
   but partial.
5. **G3 is an upper bound.** G3 users are defined in the tested space itself.
6. **Simulated users are not people.** The response model is logistic (threat 5), which is
   B's model family. Fatigue and drift are stylised, and position bias is one constant.
7. **The popularity baseline is a proxy** (cluster-size prior; ABO has no sales data). It moves
   with every catalog change: G2 0.070 → 0.079.
8. **G2 depends on a second model** (CLIP B/32). G1 is the space-neutral check, and it shows
   the same ordering.
9. **The simulated schedule shows 4 grids; the product shows 1** (P2-COR-06).
10. **Not yet measured:** calibration of pairwise `P(a ≻ b)`, and a per-stage ablation.
11. **Latency numbers come from a busy shared laptop.** Use them for relative comparison only.
12. **Facet labels are not evaluated.** The simulation never uses them.

## What would change with real users

- **Answers are not logistic.** Position bias, satisficing and "I'll know it when I see it"
  all work against B's likelihood.
- **Facet editing may matter more than a small NDCG gap.** If mute / boost is the main way
  people use the product, C's and hybrid's mode recovery (0.51 vs 0.37) could outweigh a
  0.015 NDCG difference, which for multi-modal users is not detectable here.
- **Data to collect.** The metrics are those in ADR-0007 threat 6: time to first save, save
  rate, session length and profile edits. An A/B test of `bayes_bt` against `hybrid` would
  settle the default; the simulation cannot.

## Recommendation: what to serve

- **Default strategy: `bayes_bt`**, by the pre-registered rule. It is the most accurate in
  G1, G2 and G3. It also has the best pairwise accuracy and the cheapest `recommend`.
- **Profile and facet editing.** B's profile has a single facet. Users who want several
  editable looks get them from `hybrid` (C's facets with B's ranking), which the Lab offers.
- **Exploration default: 0.3** for every strategy (`tastegraph_ml.ledger.DEFAULT_EXPLORATION`).
- **Served space:** hybrid (SigLIP 2 + DINOv2), unchanged.
- **Next candidates, tuning split first:**
  - `pca_32` for C / hybrid.
  - A facet-count method that does not trade recovery for accuracy, since the DP-means
    penalty frontier did not work.
  - A real-user A/B test.

## Provenance

- **Evaluation numbers:** the fifth run's checkpoint is
  `data/derived/eval_runs/full-afca9453e4f4/tasks.jsonl`. The current `docs/eval/report.json` /
  `RESULTS.md` are the sixth run's (`make eval` at the Phase 3 gate, checkpoint
  `full-63c9007cfdc3`); they differ from the fifth only in hybrid's rows: the 8,355 rows that
  differ (of 57,000) change `pairwise_accuracy`, `pairwise_accuracy_ranked_only`,
  `pairwise_tie_fraction` and `predictive` only, so the cells that move are hybrid's held-out
  pairwise accuracy and predictive calibration.
- **Session-level counts:** `uv run tastegraph-eval analyze --checkpoint
  data/derived/eval_runs/full-63c9007cfdc3 --out docs/eval/analysis.json` (57,000 sessions;
  identical to the fifth run's apart from provenance).
- **git_sha (Phase 2 carry-over).** Both runs report `git_sha` `ff63ba3` with `git_dirty:
  true`: the Phase 3 tree was not committed when they ran (agents do not commit). The code hash
  pins the simulation code instead; re-checking it at the Phase 3 commit closes this.
  Determinism: an in-process re-run of 12 evenly spaced tasks of the sixth run's checkpoint
  gave 12 of 12 byte-identical rows (latency excluded), and `code_hash()` of the tree is
  `54507dbc9b94`, the sixth run's (Phase 3 gate, 2026-12-30; review P3-INT-09).
- **Tuning:**
  - `docs/eval/tuning/` from `make eval-tuning` (checkpoint `tuning-51ee172b21c5`); its
    `analysis.json` was written by `tastegraph-eval analyze` on that checkpoint.
  - The Phase 3 stages are in `docs/eval/tuning/p3_scoping/` (checkpoint
    `tuning-p3-scoping-d060eaae06da`) and `docs/eval/tuning/p3_stage2/` (checkpoint
    `tuning-p3-stage2-374c92045c15`), each with its own `analysis.json`.
- **Imputation:** `docs/eval/imputation/` (see the section above).
- **Decision-rule inputs:** the `comparisons` row (`main`, `hybrid` vs `bayes_bt`,
  `g2_heldout`, `all`, `ndcg@24`, budget 40) in `report.json`, and `facet_recovery[...].
  multimodal_type_only.mean` for `g2_heldout` in `analysis.json`.
- **Previous run:** the fourth run (run key `2f7020f4f619`, `pv2-9554f8297ba5`,
  `total=1614.8s`) is in `RESULTS_fourth_run.md` and `analysis_fourth_run.json`. Older runs
  are in ADR-0007 "Results" and `analysis_first_run.json` / `analysis_third_run.json`.
