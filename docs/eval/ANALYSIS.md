# Evaluation analysis: which algorithm wins where, and why

This is the human-written commentary on the **Phase 5 evaluation**. It covers the seventh full
run of `make eval` and the Phase 5 tuning study behind it, both on the revised catalog
`pv2-af83dde02a35` (3,465 items) and both governed by the ADR-0007 amendment "2026-12-30
(Phase 5)". Earlier runs are summarised under "History" only. Their numbers came from other
catalogs, schedules and measurement settings, so they are not comparable with the ones below.

- **Sources.** The generated tables are [RESULTS.md](RESULTS.md) and
  [tuning/RESULTS.md](tuning/RESULTS.md). The raw output is [report.json](report.json) and
  [tuning/report.json](tuning/report.json). Session-level counts come from
  `tastegraph-eval analyze`, in [analysis.json](analysis.json) and
  [tuning/analysis.json](tuning/analysis.json). The tuning-rule outcomes are
  [tuning/rules.json](tuning/rules.json) and [tuning/rules_first_pass.json](tuning/rules_first_pass.json).
- **Every number below** is copied from one of these files. The commands are under
  "Provenance".
- **Notation.**
  - `diff [95% CI]` is a paired difference in NDCG@24, bootstrapped over users (10,000
    resamples, seed 7). Replicates are averaged per user first.
  - The *cluster CI* resamples hidden-taste seeds, then users.
  - Unless a budget is named, numbers are read at the **pre-registered headline budget of 23
    interactions**. That is the end of Stage 3 (10 swipes + 12 pairs + 1 grid), when the product
    first shows recommendations.
  - Lists are scored at the **served diversity 0.3**. Earlier runs read 40 interactions at
    diversity 0.

## TL;DR

1. **The served default becomes `hybrid`**, by the rule written before the run.
   - **Condition (1)** needs hybrid's G2 NDCG@24 to be non-inferior to `bayes_bt`. The
     difference is −0.002 [**−0.009**, +0.005], and the lower bound is above −0.01, so it
     holds.
   - **Condition (2)** needs hybrid's facet recovery to be at least B's. On G2 `multimodal`
     users it is 0.387 against 0.325, so it holds.
   - The margin is thin: the bound clears −0.01 by 0.0012.
   - At the other budgets, which are reported but do not decide, hybrid trails B: −0.011 at 10,
     −0.008 at 20 and −0.017 at 40 (all CIs below 0).
2. **All 12 pre-registered gates pass.**
   - These are the 9 Phase 2 gates and 3 new ones. In the new gates, B, hybrid and A each beat a
     category-only ranker trained on the same answers (G2: +0.113, +0.111, +0.104).
   - The smallest margin is `hybrid` over `popularity` on G1: +0.046 [0.039, 0.052].
3. **The tuning study changed no default.**
   - Each of the 7 pre-registered rules was applied to 29 tuning runs.
   - One response default moved, by the like-rate rule: `g1_tau` 0.5 → 0.4, because G1
     unimodal users liked 0.0955 of their swipes, below the 0.10 floor.
   - Exploration stays 0.3, the space stays hybrid at w 0.5, and A's, B's, C's and hybrid's
     parameters stay as they were.
4. **Who wins where depends on the budget** (G2, pooled):
   - B leads at the end: at 40 it is +0.127 over A, +0.021 over C and +0.017 over hybrid.
   - A is level with B or ahead at 15 and 20, and is the best of the four at 20 (0.177 against
     B's 0.170).
   - At 23, B, hybrid and C are within 0.008 of each other, and all three beat A by 0.018 to
     0.026.
5. **Much of G2 is category, but not all of it.**
   - A category oracle, which knows each category's hidden relevance, scores 0.328 on G2. Every
     learned strategy is below it at 23 (B −0.096); only at 40 is B above it (+0.016).
   - A category ranker that learns from the user's answers scores 0.119, and every strategy
     beats it by 0.10 or more.
   - Within the categories they recommend, B, C and hybrid lift precision@10 by 0.154 to 0.158
     over the category base rate.
6. **C still under-segments (QA3-X06 not fixed).**
   - Of 500 G2 `multimodal` sessions, 453 end with fewer C facets than hidden modes, and 451
     for hybrid.
   - The one segmentation variant that raises recovery enough is turning C's prune off
     (+0.128 on tuning users). It fails the NDCG non-inferiority condition: −0.017
     [−0.044, +0.012].

## What was run

| | |
|---|---|
| Evaluation command | `uv run --frozen tastegraph-eval run --config packages/eval/configs/full.toml --out docs/eval --checkpoint-dir data/derived/eval_runs --allow-dirty` (= `make eval` plus `--allow-dirty`, 6 workers) |
| Tuning command | `uv run --frozen tastegraph-eval run --config packages/eval/configs/tuning.toml --out docs/eval/tuning --checkpoint-dir data/derived/eval_runs --allow-dirty` (= `make eval-tuning`), run twice (rule L) |
| Rule application | `uv run python -m tastegraph_eval.phase5_rules docs/eval/tuning/report.json docs/eval/tuning/analysis.json` |
| Bundle | `pv2-af83dde02a35`, 3,465 items, bundle format 2, 40 personas ([pipeline report](../data/pipeline_report.md)): the Phase 5 catalog revision (QA3-X01 off-brief items, QA3-X02 variants, UX4-01 family cap) |
| Strategies | all 6 registered: `random`, `popularity`, `rocchio_mmr` (A), `bayes_bt` (B), `multifacet` (C), `hybrid` (v2) |
| Evaluation users | fresh (`evaluation_salt = 5`, P3-INT-06). 100 per type × 19 (family, type) cells = 1,900 users, 5 replicates. G1: 800 users, 8 types, 24 constraint-set groups. G2: 900 users, 9 types, 44 taste groups (seed clusters + persona prompts; `dense_kmeans_k` 48). G3: 200 users |
| Runs | `main` (all 6 strategies, served settings) and the secondary `own_exploration` (C and hybrid at their tuned exploration 0.1; rule E) |
| Schedule | 10 swipes, 12 pairs, 1 grid (3×3), 17 feed cards = 40 interactions; checkpoints 5, 10, 15, 20, 23, 30, 40 |
| Volume | evaluation 19,000 tasks, 76,000 sessions, **0 errors**; tuning 10,440 tasks, 27,000 sessions, 0 errors (each pass) |
| Wall time | evaluation `total=2574.5s` (simulate 2,139.6 s, aggregate 434.8 s); tuning `total=839.8s` (first pass), `944.1s` (re-run) |
| Code | git `13d3c88` plus the uncommitted Phase 5 tree (`git_dirty: true`), code hash `fe5dff08a865` for all three runs (`code_changed_during_run: false`). Run keys: evaluation `bc91abbd2044` (config sha256 prefix `0477517084a3`), tuning `5ae05c0d1434` (`33e6d7aefc96`), first tuning pass `901d62f5fd00` |
| Machine | Apple M3 Pro, BLAS pinned to 1 thread, shared with other work. During the evaluation the 1-min load was 8.0–17.3 at the progress lines, and the guard paused submission once. Latency is not comparable across runs |

### Pre-registration and the deviations from its protocol

- **The rules predate every run.**
  - The amendment is `sed -n '477,713p' docs/adr/ADR-0007-simulation-ground-truth.md`. Its
    SHA-256 is `962759344904734b06debdf6ecf0011217b83c9083b132f24a05c466152e522a`, recomputed
    at 10:52 CET before the first Phase 5 run.
  - The ADR file's mtime was then 09:47:41 CET, before the bundle existed (09:51 CET).
  - The first tuning run started at 10:52:42 CET.
  - The re-run checkpoint was created at 10:07:47Z and the evaluation checkpoint at
    10:24:54Z (both from `meta.json` `created_at`).
  - Every later edit to the ADR is outside lines 477–713. A re-hash of those lines must
    still give the value above.
- **Deviation 1: no commits.** The protocol asks for commits before the tuning run and before
  the evaluation run. Phase 5 agents may not commit, so all three runs used `--allow-dirty`.
  The evaluated code is identified by the code hash `fe5dff08a865…`. That hash covers
  `tastegraph_ml` and the simulation modules of `tastegraph_eval`. It was unchanged across all
  three runs and during each of them.
  Git cannot show that the pre-registration was written before the runs (review P4-ML-09):
  the eventual commit will hold the amendment, the configs, the results and the decision
  together. What can be checked instead: the hash of lines 477–713 above, the code hash
  recorded with `code_changed_during_run: false`, the canonical config SHA-256 values in the
  reports, and that the results re-simulate and re-aggregate byte-identically. The
  orchestrator should still commit in two steps (amendment, configs and harness first, then
  the results); Phase 6 must commit its pre-registration before running.
- **Deviation 1b: the rule-application code is not pinned (review N-02).**
  `packages/eval/src/tastegraph_eval/phase5_rules.py` and `docs/eval/tuning/rules.json` were
  last written after the evaluation run finished; only `rules_first_pass.json` (written before
  it) and the `own_exploration` run inside the evaluation config's SHA-256 show that the tuning
  decisions came first. The current module reproduces those decisions (C and hybrid at
  exploration 0.1, B not qualifying), but it is not covered by the code hash. Phase 6 should
  include it in the pre-registration commit or record its hash in `rules.json`.
- **Deviation 2: none in the rules.** Rule L fired, and its remedy was applied exactly as
  written: one `g1_tau` step toward the band in both configs, then one re-run of the whole
  study. The other rules read the re-run. The only config edits after the pre-registration
  are that `g1_tau` step and the `own_exploration` run, which rule E prescribes. Both are
  commented in the configs.

## Tuning (tuning users only)

All rules read G2 NDCG@24 at budget 23, paired against `tune_base` (90 users). The full table
is in ADR-0004, "Tuning-split ablations, fifth run".

| Rule | Outcome |
|---|---|
| L: like-rate bands [0.10, 0.60] | First pass: G1 unimodal 0.0955 **fails**, so `g1_tau` 0.5 → 0.4. Re-run: 0.115 / 0.256 / 0.235 / 0.223 (G1 uni, G1 multi, G2 uni, G2 multi), all pass |
| E: exploration | Shared default **stays 0.3**. B at 0.1: +0.036 [−0.002, +0.076] does not qualify. C and hybrid qualify at 0.1 (+0.035 [+0.0004, +0.069], +0.037 [+0.003, +0.070]), so they get the secondary `own_exploration` run. A: no value qualifies (0.3) |
| A: A's own parameters | nothing adopted (best: `prior_mass` 0.5, +0.021 [−0.010, +0.055]) |
| P: prior variance | nothing adopted. `prior_var_w` 1 more than halves G2 predictive ECE (B 0.080 → 0.027), but its NDCG lower bound is −0.040 (B) |
| S / W: space | hybrid at w 0.5 stays. SigLIP 2 alone is not shown non-inferior (B G2 lower bound −0.038), although all four of its point estimates favour it: B G2 +0.012 [−0.038, +0.061], B G1 +0.004 [−0.022, +0.031], hybrid G2 +0.023 [−0.020, +0.066], hybrid G1 +0.024 [−0.003, +0.051]. The rule puts the burden of proof on the cheaper 768-d space, so the costlier 1,536-d space stays by default (review N-04). w 0.75 does not improve. DINOv2 alone is worse for every strategy (−0.056 to −0.076) |
| C: C's segmentation | nothing adopted. Prune off: recovery +0.128, NDCG −0.017 [−0.044, +0.012]. `birth_q0.85`: +0.044, below the +0.05 bar |
| H, R | nothing adopted |

The tuning study has 30 users per type. Its CIs are 3 to 5 points wide, so it can only adopt
large effects. "Not adopted" mostly means "not shown". It does not mean "shown harmful".

**Power (review N-04).** With n = 90 users per comparison, the SigLIP 2 rows above have 95% CI
half-widths of 0.026 to 0.049, against a non-inferiority margin of −0.01. Rules P, S / W, C, H
and A's G1 condition therefore had close to no power: "nothing adopted" was close to certain
before the run. At the observed spread, a ±0.01 half-width needs about 620 to 2,180 users per
comparison (n × (half-width / 0.01)², from `docs/eval/tuning/rules.json` `rule_SW.siglip2`).
Phase 6 should pre-register a power target (that many tuning users, or a margin set from the
detectable effect) before running.

## Gates (pre-registered in `full.toml`, never tuned)

| Gate | diff [95% CI] | cluster CI | Holm p | Status |
|---|---|---|---|---|
| rocchio_mmr > random, G2 | +0.178 [0.169, 0.188] | [0.156, 0.202] | <1e-4 | pass |
| bayes_bt > random, G2 | +0.204 [0.195, 0.213] | [0.184, 0.225] | <1e-4 | pass |
| bayes_bt > popularity, G2 | +0.096 [0.082, 0.110] | [0.038, 0.147] | <1e-4 | pass |
| multifacet > random, G2 | +0.196 [0.187, 0.205] | [0.177, 0.215] | <1e-4 | pass |
| multifacet > popularity, G2 | +0.088 [0.075, 0.102] | [0.030, 0.139] | <1e-4 | pass |
| hybrid > random, G2 | +0.203 [0.193, 0.211] | [0.184, 0.221] | <1e-4 | pass |
| hybrid > popularity, G2 | +0.095 [0.081, 0.108] | [0.035, 0.145] | <1e-4 | pass |
| hybrid > random, G1 | +0.063 [0.058, 0.069] | [0.049, 0.079] | <1e-4 | pass |
| hybrid > popularity, G1 | +0.046 [0.039, 0.052] | [0.027, 0.063] | <1e-4 | pass |
| bayes_bt > liked-category, G2 | +0.113 [0.105, 0.121] | [0.091, 0.135] | <1e-4 | pass |
| hybrid > liked-category, G2 | +0.111 [0.103, 0.119] | [0.087, 0.135] | <1e-4 | pass |
| rocchio_mmr > liked-category, G2 | +0.104 [0.098, 0.112] | [0.087, 0.123] | <1e-4 | pass |

Every cluster CI excludes 0. The margins over `popularity` are smaller than in earlier runs,
for two reasons. Gates are now read at 23 interactions instead of 40. And `popularity` is a
strong G2 baseline on this catalog: 0.135, against the liked-category ranker's 0.119.

## The pre-registered served-default decision

The rule is section 4 of the ADR-0007 Phase 5 amendment. It reads the `comparisons` row
`hybrid` vs `bayes_bt`, G2, all types, NDCG@24, **budget 23**, with the user bootstrap.

| Condition | Threshold | Observed | Result |
|---|---|---|---|
| (1) `hybrid − bayes_bt` CI lower bound | > −0.01 | −0.0017 [**−0.0088**, +0.0054] (n 900; W/L 430/468) | **holds** |
| (2) G2 `multimodal` facet recovery, hybrid vs B (`analysis.json`, session end) | hybrid ≥ B | 0.387 [0.361, 0.414] vs 0.325 [0.304, 0.347] | **holds** |

**Outcome: `hybrid` is the served default.**

- It is set in the `services/api` settings default and in the `infra/docker-compose.yml`
  fallback.
- `bayes_bt` stays available in the Lab.
- The exploration default stays 0.3 (rule E).

Reported next to the rule, not entering it:

- **The cluster CI** at 23 is [−0.014, +0.010] over 44 taste groups.
- **The same comparison at other budgets:**

  | Budget | 10 | 20 | 23 | 40 |
  |---|---|---|---|---|
  | `hybrid − bayes_bt` | −0.011 [−0.017, −0.005] | −0.008 [−0.013, −0.002] | −0.002 [−0.009, +0.005] | −0.017 [−0.026, −0.008] |

  At 10, 20 and 40 hybrid's CI excludes 0 on the negative side. Only 23 decides. The reason is
  that 23 is the only budget every user who reaches recommendations has answered, and that
  reason was written down before the run. With feedback continued to 40, B pulls ahead again,
  and by 40 the difference would fail condition (1).
- **The liked-category gate:** the chosen default passes it (+0.111 [0.103, 0.119]).
- **By user type at 23,** after Holm over the 9 G2 types, no type is significant. The largest
  gap is `text_persona`, −0.025 [−0.044, −0.006], Holm p 0.124.

## Who wins where

### By family (budget 23, all user types pooled; RESULTS.md, run `main`)

| Strategy | G1 attributes (800) | G2 held-out CLIP (900) | G3 in-space, upper bound (200) |
|---|---|---|---|
| `bayes_bt` (B) | 0.118 [0.111, 0.126] | **0.232** [0.223, 0.241] | **0.402** [0.381, 0.423] |
| `hybrid` | 0.118 [0.111, 0.125] | 0.230 [0.221, 0.239] | 0.390 [0.369, 0.411] |
| `multifacet` (C) | 0.118 [0.111, 0.125] | 0.224 [0.215, 0.233] | 0.387 [0.365, 0.409] |
| `rocchio_mmr` (A) | 0.111 [0.104, 0.119] | 0.206 [0.197, 0.216] | 0.387 [0.363, 0.412] |
| `popularity` | 0.072 [0.067, 0.077] | 0.135 [0.124, 0.147] | 0.143 [0.113, 0.175] |
| `random` | 0.054 [0.051, 0.058] | 0.028 [0.027, 0.028] | 0.029 [0.027, 0.031] |

- **G2 at 23:**
  - B − C = +0.008 [+0.001, +0.015].
  - hybrid − C = +0.006 [+0.003, +0.010].
  - B − A = +0.026 [+0.016, +0.035].
  - hybrid − A = +0.024 [+0.014, +0.033].
- **G1** (attribute tastes, which the image embeddings see only partly): B, C and hybrid are
  tied (B − C +0.001, hybrid − B −0.001). All three are ahead of A by about 0.007.
- **G3** is an upper bound and is not a headline. Its users are defined in the space the
  strategies learn in.

### By budget: the learning curve (G2, pooled)

G2 NDCG@24 at each checkpoint (`cells[].curves`):

| Strategy | 5 | 10 | 15 | 20 | 23 | 30 | 40 |
|---|---|---|---|---|---|---|---|
| `bayes_bt` | 0.062 | 0.109 | 0.143 | 0.170 | 0.232 | 0.281 | 0.343 |
| `hybrid` | 0.064 | 0.098 | 0.137 | 0.163 | 0.230 | 0.271 | 0.326 |
| `multifacet` | 0.062 | 0.104 | 0.143 | 0.166 | 0.224 | 0.266 | 0.322 |
| `rocchio_mmr` | 0.065 | 0.093 | 0.144 | 0.177 | 0.206 | 0.213 | 0.216 |
| `popularity` | 0.125 | 0.140 | 0.138 | 0.133 | 0.135 | 0.132 | 0.126 |

- **Up to 10 interactions, popularity is the best ranker.** B − popularity is −0.063 at 5 and
  −0.030 at 10. With only swipes answered, no learner has enough evidence yet.
- **A is level with B or ahead from 15 to 20.** It is the best learner at 20: B − A −0.007
  [−0.015, +0.001], hybrid − A −0.015 [−0.022, −0.007], C − A −0.011 [−0.019, −0.003]. A's
  mean-of-likes direction is useful as soon as a few likes exist.
- **On G1, A leads clearly at 10–20.** B − A is −0.006 [−0.010, −0.003] at 10 and −0.009
  [−0.013, −0.005] at 15. B overtakes at 23 (+0.007).
- **The grid step (20 → 23) is where B, C and hybrid jump.** B goes 0.170 → 0.232. A gains less
  there (0.177 → 0.206). The run does not show why.
- **After 23, A plateaus** (0.213 at 30, 0.216 at 40) while B keeps learning, so B − A grows
  to +0.127 at 40. A likely explanation, not measured here: B's Bradley–Terry posterior keeps sharpening with
  each feed answer, while A's weighted mean of likes moves less and less.
- **C and hybrid track B within 0.02 at every budget.** They fall behind it slowly after 23
  (C −0.021 and hybrid −0.017 at 40).

### By user type (G2, budget 23)

- **B − A, Holm over 9 types:** significant for `drifting` (+0.041 [+0.022, +0.060], Holm p
  0.0009) and `text_persona` (+0.046 [+0.017, +0.075], Holm p 0.015). No other type is
  significant after Holm, including `fatigued`, where A is nominally ahead (−0.011).
- **hybrid − B:** no type is significant after Holm. `text_persona` is the largest gap
  (−0.025).
- **Multimodal users:** C 0.242, hybrid 0.242, B 0.237, A 0.229, popularity 0.209. The
  facet-aware strategies are ahead here, though only by small margins.

## How much is category (ADR-0007 threat 9, P4-ML-02)

- **The hidden tastes are concentrated in one category.** The median G2 user has 72% of their
  173 relevant items in one category for `unimodal` users, 55% for `multimodal` users and 60%
  for `text_persona` users (`users[].relevant_top_category_share_median`). A furniture taste
  drawn from visual clusters is largely "likes this kind of object".
- **Category-only rankers bracket the learned strategies.** G2 NDCG@24 at 23:

  | Reference | G2 | G1 |
  |---|---|---|
  | category oracle (knows each category's hidden relevance) | 0.328 | 0.209–0.211 |
  | best learned strategy (B) | 0.232 | 0.118 |
  | liked-category ranker (learns category from the user's own answers) | 0.119 (in B's sessions) | 0.085 |
  | popularity | 0.135 | 0.072 |

  - The oracle is not achievable: it uses the hidden relevance. It shows that a perfect
    category guess is worth more than everything the learners have learned by 23. B is
    −0.096 [−0.109, −0.083] below it.
  - B reaches the oracle on G2 only at 40 (+0.016 [+0.002, +0.030]). On G1 every learner is
    still 0.067 to 0.094 below it at 40.
  - The achievable category ranker is beaten by every learner at every budget. On G2 at 23
    the margin is +0.104 to +0.113, so the learners are not merely learning category.
- **Within-category lift.** `catadj_precision@10` is a list's precision minus the relevant rate
  of the recommended items' categories. On G2 at 23 it is B 0.155, C 0.154, hybrid 0.158,
  A 0.145 and popularity 0.101. On G1 it is 0.024–0.026 for every learner.
  - So on G2 about 0.15 of each list's 0.35 precision@10 is a lift above what the list's
    category mix alone would give.
  - On G1 nearly all precision is category mix: precision@10 0.084, lift 0.024.
- **The reading.** On G2, between a third and a half of a learned strategy's precision is
  within-category taste. The rest is choosing the right categories. On G1 (material, colour
  and style constraints), the image embeddings add little beyond category. That fits the
  linear-probe results (RESULTS.md, "Attribute visibility"): balanced accuracy in the hybrid
  space is 0.702 for material, 0.630 for colour and 0.546 for style, against chance of 0.125,
  0.1 and 0.2.

## Facets and segmentation (QA3-X06)

- **Facet recovery, G2 `multimodal` users, session end** (`analysis.json`): `hybrid` 0.387,
  `multifacet` 0.386, `bayes_bt` 0.325, `rocchio_mmr` 0.249. Over all G2 users with ≥ 2 modes,
  the values are 0.399 / 0.400 / 0.346 / 0.259 (`cells[].facet_recovery`).
- **C under-segments.**
  - 2-mode users: 192 of 235 sessions end with 0 or 1 C facets.
  - 3-mode users: 261 of 265 end with at most 2.
  - In total 453 of 500 have fewer facets than modes (hybrid 451). The mean profile has 1.2
    facets for 2 modes and 1.3 for 3.
  - The pre-registered remedy (rule C) adopted nothing, so QA3-X06 stays a reported
    limitation. The prune is what merges facets: turning it off raised tuning recovery from
    0.406 to 0.533, at a cost the CI could not rule out (−0.017 [−0.044, +0.012]).
- **B's single taste (UX4-04).** B always shows one facet, and its profile now says so when
  the likes span several catalog clusters. Its recovery (0.325) comes from its one list
  covering several modes.
- **Lists.** hybrid returns C's exact top 24 in 833 of 4,500 G2 sessions and never B's
  (`analysis.json` `identical_top_k`).

## Calibration, pairwise accuracy and thresholds

- **Calibration (predictive, G2).**
  - ECE: B 0.099, C 0.099, hybrid 0.116. Expected Brier: B 0.239, C 0.227, hybrid 0.228.
  - G1 ECE is about 0.24–0.25 for all three, and G3 is 0.034–0.057.
  - Rule P found that `prior_var_w` 1 would roughly halve the G2 ECE on tuning users, but
    non-inferiority on NDCG was not shown. B stays somewhat over-confident, a reported
    limitation of the Laplace posterior (ADR-0004).
- **Held-out pairwise accuracy (G2, rank-500, ties 0.5):** B 0.659, A 0.628, hybrid 0.628,
  C 0.606.
- **Interactions to P@10 ≥ 0.4 (G2):** reached by B 0.791 of users (censored mean 24.0
  interactions), hybrid 0.768 (24.7), C 0.763 (24.3), A 0.564 (27.1). P@10 ≥ 0.6 was reached by
  0.632 / 0.602 / 0.604 / 0.425.

## Secondary results

- **C and hybrid at their own exploration 0.1** (run `own_exploration`, rule E):
  - G2 NDCG@24 is 0.246 [0.236, 0.256] for C (main 0.224) and 0.252 [0.242, 0.261] for hybrid
    (main 0.230). ILD@24 falls from 0.384 to 0.363 and from 0.386 to 0.366.
  - This is a different run with different RNG keying, so it is descriptive, not a paired
    comparison. Lower exploration is worth about +0.02 on G2 at 23 for these two.
  - The shared default stays 0.3, because the rule needs a value that qualifies for both B and
    hybrid on tuning users. B at 0.1 missed by a lower bound of −0.002.
- **Served diversity vs diversity 0 (G2, at 23):** NDCG@24 at diversity 0 is B 0.235, hybrid
  0.233, C 0.227, A 0.220, against 0.232 / 0.230 / 0.224 / 0.206 served. The MMR re-rank
  costs B 0.003 and A 0.014, and adds ILD (B 0.379 against 0.370 at diversity 0).
- **Latency** (`recommend` p95, loaded shared machine): hybrid 50.4 ms, C 29.1 ms, A 17.8 ms,
  B 14.3 ms. `select_next` p95 ≤ 6.3 ms for every learner.

## Honest caveats

1. **The decision is close to the margin.** The lower bound −0.0088 clears −0.01 by 0.0012.
   At every other reported budget, hybrid is significantly behind B. A different headline
   budget, or a run with different users, could flip the decision. The rule says 23, and the
   reason for 23 was fixed before the run.
2. **No commit backs these numbers yet.** All runs used `--allow-dirty` (see "Deviations").
   The code hash identifies the code, but nobody has reproduced the rows from a commit yet.
3. **The users are simulated.** The tastes are k-means clusters and CLIP text prompts in a
   held-out embedding space (G2), or attribute constraints (G1). The answers follow a logistic
   response model whose parameters are *(Proposed)*, apart from `g1_tau`, which rule L moved.
   Real designers differ in ways this cannot capture.
4. **Few independent tastes.** G2's 900 users come from 44 taste groups. The cluster CIs are
   1.7 to 4.0 times wider than the user CIs (1.7× for hybrid − B at 23, 4.0× for the
   B − popularity gate). Multimodal users count in their first mode's
   group only (P4-ML-07), so their cluster CIs are somewhat anti-conservative.
5. **The category confound (threat 9).** See "How much is category". G2 relevance is 55–72%
   one category, which flatters every strategy that finds the right category.
6. **The tuning study is underpowered** (30 users per type). "Nothing adopted" mostly means
   "not shown".
7. **The headline excludes the feed.** Budget 23 measures the first recommendations page. How
   much a real user keeps answering after that is unknown, and B's lead grows with every feed
   answer.
8. **Comparisons across runs are descriptive.** The catalog, the schedule, the budget, the
   diversity, the users (fresh salt) and `g1_tau` all changed since Phase 3.
9. **The served pages differ from the evaluated top-n.** Two serving rules are applied after
   `Strategy.recommend`, and the harness models neither: the family cap (UX4-01 serving part,
   at most 2 per family per 24 ranks) and category coverage (Phase 5 re-review UX4-04 / N1:
   when likes span two or more categories, every 12 ranks are shared across them, at most 6
   of one category). How often they fire and how much they change NDCG@24 and ILD@24 is not
   measured (TBD; review NEW-02). The Evaluation page says so.
10. **The simulation caps grid picks at 4** (`full.toml` `responses.max_grid_picks = 4`),
    while the product lets a person pick all 9 tiles (UX4-08). The headline budget 23 falls
    right after the grid step, where B, C and hybrid gain the most, so the cap may understate
    what a real grid answer gives (review N-05). Phase 6 should pre-register either
    `max_grid_picks = 9` or a sensitivity run.
11. **The imputation sensitivity run (threat 3) was not repeated** on this catalog. Its last
    result (`docs/eval/imputation/`) is from the Phase 3 catalog and settings.

## What the client's real data would change

- **Real relevance.** Saves, quotes and orders would replace the simulated `P(like)`. The
  category confound would then be measured directly: how often does a designer's project
  stay in one category?
- **Real feed length.** Logged sessions would show how many answers real users give after the
  first page. That decides whether the headline should be 23 or later, which is where B leads.
- **A real catalog size and category mix.** With far more items per category, within-category
  taste matters more, and the category references would show it.
- **Variants and families.** With the client's SKU and family identifiers, the dedupe and the
  family cap would not have to be guessed from titles and embeddings (QA3-X02).
- **Calibration.** Real outcomes would let B's and hybrid's `P(like)` be recalibrated, for
  example by temperature scaling. Today that can only be checked against the simulated truth.
- **An online test.** An A/B test of `hybrid` against `bayes_bt` on the first page would
  settle the 0.0012 margin that this simulation cannot.

## History (earlier runs; not comparable)

| Run | Catalog | Read at | Headline G2 NDCG@24 (B / hybrid / C / A) | Served default |
|---|---|---|---|---|
| 1st (Phase 2) | `pv2-a9aca7b182b7`, 4,872 | 40, div 0, 4 grids | 0.380 / 0.311 / 0.302 / 0.234 | — |
| 2nd–4th (Phase 2) | 4,872 → 4,664 | 40, div 0 | B first each time | `hybrid` (Phase 2) |
| 5th / 6th (Phase 3) | `pv2-6bf62ff330e9`, 4,447 | 40, div 0 | 0.435 / 0.420 / 0.419 / 0.249 | `bayes_bt` (rule: −0.023 lower bound) |
| **7th (Phase 5, this)** | `pv2-af83dde02a35`, 3,465 | **23, div 0.3, 1 grid** | **0.232 / 0.230 / 0.224 / 0.206** | **`hybrid`** (rule: −0.0088 lower bound) |

ADR-0007 "Results" has every earlier run. The fourth run's tables are in
[RESULTS_fourth_run.md](RESULTS_fourth_run.md) and its analysis is in
[analysis_fourth_run.json](analysis_fourth_run.json). The Phase 3 report is in git at
`13d3c88:docs/eval/report.json`.

## Provenance

```bash
# tuning (twice: first pass, then the rule-L re-run with g1_tau 0.4)
uv run --frozen tastegraph-eval run --config packages/eval/configs/tuning.toml \
    --out docs/eval/tuning --checkpoint-dir data/derived/eval_runs --allow-dirty
uv run --frozen tastegraph-eval analyze --checkpoint data/derived/eval_runs/tuning-5ae05c0d1434 \
    --out docs/eval/tuning/analysis.json
uv run python -m tastegraph_eval.phase5_rules docs/eval/tuning/report.json \
    docs/eval/tuning/analysis.json > docs/eval/tuning/rules.json
# evaluation
uv run --frozen tastegraph-eval run --config packages/eval/configs/full.toml \
    --out docs/eval --checkpoint-dir data/derived/eval_runs --allow-dirty
uv run --frozen tastegraph-eval analyze --checkpoint data/derived/eval_runs/full-bc91abbd2044 \
    --out docs/eval/analysis.json
```

- **Checkpoints kept:** `data/derived/eval_runs/full-bc91abbd2044` and `tuning-5ae05c0d1434`.
  The first tuning pass (`tuning-901d62f5fd00`) was deleted after its rule output was saved to
  `tuning/rules_first_pass.json`, and after its 5,220 G2 tasks were checked to equal the
  re-run's (latency aside).
- **Rows quoted in the table above** that are not in RESULTS.md (the per-budget head-to-head
  rows and the category references at every budget) are in `report.json` `comparisons`, where
  `budget` ≠ 23.
