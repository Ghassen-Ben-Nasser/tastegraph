# Evaluation: which preference-learning strategy should Tastegraph serve?

This is the final evaluation document. It says what was compared, how, what won, and what the
simulation cannot tell us. Every number here comes from a committed report. The `jq` or
`python3` command that reads it is printed next to the table, and runs from the repository root.

**Short answer.** We served `hybrid`. The rule that chose it was written before the run, and
hybrid passed it by a margin of 0.0012. The Bayesian Bradley–Terry model (`bayes_bt`, B) ranks
at least as well and is ahead at most budgets; `hybrid` wins on finding several distinct tastes.
All six strategies learn: the four learners beat random, popularity and a category-only ranker
with 95% CIs that exclude zero. The users are simulated, so the ranking of strategies is
evidence. The absolute numbers are not predictions for real designers.

| | |
|---|---|
| Report | [`eval/report.json`](eval/report.json) (generated tables: [`eval/RESULTS.md`](eval/RESULTS.md)) |
| Tuning report | [`eval/tuning/report.json`](eval/tuning/report.json), rule outcomes in [`eval/tuning/rules.json`](eval/tuning/rules.json) |
| Session-level analysis | [`eval/analysis.json`](eval/analysis.json) |
| Longer commentary | [`eval/ANALYSIS.md`](eval/ANALYSIS.md) |
| Protocol (pre-registration) | [ADR-0007](adr/ADR-0007-simulation-ground-truth.md), Phase 5 amendment (lines 477–713) |
| Strategy math | [ADR-0004](adr/ADR-0004-posterior-method.md) and the module docstrings in `packages/ml/src/tastegraph_ml/strategies/` |
| Embeddings | [ADR-0002](adr/ADR-0002-embedding-models.md) |
| Live demo / video | TBD (after deployment) |

## Contents

1. [The question](#1-the-question)
2. [Reproduce it](#2-reproduce-it)
3. [What was compared](#3-what-was-compared)
4. [Simulated users](#4-simulated-users)
5. [Protocol and statistics](#5-protocol-and-statistics)
6. [Results](#6-results)
7. [Chosen and rejected, and why](#7-chosen-and-rejected-and-why)
8. [History of earlier runs](#8-history-of-earlier-runs)
9. [Limits of the simulation](#9-limits-of-the-simulation)
10. [What real designer data would change](#10-what-real-designer-data-would-change)
11. [References](#11-references)

## 1. The question

A design-discovery platform wants to learn a designer's furniture taste from a short session:
10 swipes, 12 "which of these two" pairs and one 3×3 "pick any you love" grid. After that it
shows 24 recommendations, and the designer can keep reacting to a feed. We ask two things:

- **Which strategy ranks the hidden taste best by the first recommendations page,** after
  exactly 10 + 12 + 1 = 23 answers?
- **Does it also find tastes with more than one mode** (for example "mid-century walnut" and
  "brutalist concrete") without splitting a single taste into fake facets?

The metric is NDCG@24 against each simulated user's hidden relevant set, read on the list the
product serves: 24 items at diversity 0.3.

## 2. Reproduce it

```bash
make seed           # catalog + eval bundle (data/derived/eval_bundle)
make eval-tuning    # tuning users only -> docs/eval/tuning/ (defaults are chosen here)
make eval           # evaluation users  -> docs/eval/report.json, RESULTS.md, charts
```

`make eval` is deterministic: a re-run of the same code, config and bundle gives the same session
rows byte for byte. Latency and timings are the exception, because they depend on the machine.
The committed runs used the commands recorded in the reports, plus `--allow-dirty`, because the
agents were not allowed to commit during that phase (see [section 9](#9-limits-of-the-simulation)):

```bash
jq -r '.command' docs/eval/report.json
# tastegraph-eval run --config packages/eval/configs/full.toml --out docs/eval --checkpoint-dir data/derived/eval_runs --allow-dirty
jq -r '[.code_hash[:12], .run_key[:12], .git_sha[:7], .git_dirty, .code_changed_during_run] | @tsv' docs/eval/report.json
# fe5dff08a865  bc91abbd2044  13d3c88  true  false
```

The code hash covers `tastegraph_ml` and the simulation modules of `tastegraph_eval`. To check
that your tree is the evaluated code:

```bash
uv run python -c "from tastegraph_eval.checkpoint import code_hash; print(code_hash()[:12])"   # fe5dff08a865
```

**Re-aggregation check (2026-12-30, tree at `156e31f` plus uncommitted docs and infra changes,
code hash unchanged).** Re-running the same command into a scratch directory resumed all 19,000
tasks from the checkpoint (`19000 done, 0 to run`) and re-aggregated them in 305 s:

```bash
uv run tastegraph-eval run --config packages/eval/configs/full.toml --out <scratch> \
  --checkpoint-dir data/derived/eval_runs --allow-dirty --workers 2
```

Every top-level key of the new `report.json` was equal to the committed one, including `cells`
(176), `comparisons` (5,280), `gates` and `latency`, except `command`, `generated_at`,
`git_sha` and `timings`. The four SVG charts were byte-identical, and `RESULTS.md` differed only in
its three provenance lines. This shows the aggregation is deterministic from the stored
sessions. It does not re-simulate the sessions; the clean-commit re-run below does.

**Clean-commit re-simulation (2026-12-30, Phase 7).** A fresh `git clone` of commit `cf35913`
(clean tree, `git status` empty, code hash `fe5dff08a865`) ran plain `make eval`, without
`--allow-dirty`, with an empty checkpoint directory inside the clone
(`0 done, 19000 to run`). The only thing taken from the original checkout was the eval bundle,
linked in at the same relative path rather than copied:

```bash
git clone --no-local <repo> p7-eval && cd p7-eval && git checkout cf35913
mkdir -p data/derived/eval_bundle
ln -s <repo>/data/derived/eval_bundle/pv2-af83dde02a35 data/derived/eval_bundle/
uv sync --frozen
nohup make eval > make-eval.log 2>&1 &   # 6 workers, load guard 16 (config defaults)
```

All 19,000 tasks were simulated again, with 0 errors, and all 12 gates passed. The run took
1,992 s (simulation 1,711 s) on the shared machine, where the load guard paused submission
9 times (`grep -c 'pausing task submission' make-eval.log`). The new report names
`git_sha` `cf35913`, `git_dirty` false and run key `bc91abbd2044`, the same key as the committed
run. Compared with the committed `docs/eval`:

- **`report.json`**: every top-level key is equal, including `cells` (176), `comparisons`
  (5,280), `gates`, `like_rate_checks`, `users`, `split_hashes`, `bundle` and `config`. The
  exceptions are the volatile `command` (no `--allow-dirty`), `generated_at`, `git_sha`,
  `git_dirty`, `timings` (the counts of tasks, sessions and workers are equal; the seconds are
  not) and `latency`. Its per-call counts `n` are equal, but its milliseconds are not:
  ```bash
  M='del(.generated_at,.timings,.git_sha,.git_dirty,.command,.latency)'
  cmp <(jq -S "$M" docs/eval/report.json) <(jq -S "$M" <rerun>/docs/eval/report.json)   # no output: equal
  ```
- **Session rows**: all 19,000 checkpoint tasks (`tasks.jsonl`, keyed by `task_id`) are
  identical to the committed run's checkpoint once each row's `latency_ms` is dropped.
- **Charts**: `learning_curves.svg`, `ndcg_by_family.svg` and `facet_recovery.svg` are
  byte-identical. `latency.svg` differs, because it plots the machine-dependent latency.
- **`RESULTS.md`**: 9 lines differ, as `diff` shows. Three are provenance: the Command line,
  the Git line with its timestamp, and the seconds on the Sessions line. The other six are the
  rows of the "Latency per call" table. Every other line is identical.

No numeric result differs, so the committed `docs/eval` was kept as it is. Limitation 10 is
updated to match.

A note on the comparison script used for that run (review DC-8): it was a scratch script, and
its last line read `RESULT: NUMERIC/CONTENT DIFFERENCE`. That verdict came only from two things
it should have masked: the seconds on the `RESULTS.md` Sessions line and `latency.svg`. The
only unmasked diff hunk was the Sessions line (`simulate 2139.6 s, total 2574.5 s` against
`simulate 1710.5 s, total 1992.3 s`). The checker is now committed, with the masks listed
above, as `scripts/eval/compare_runs.py` (tests in `scripts/eval/tests`, part of
`make test-ci-scripts`). It ends with `RESULT: MATCH` or `RESULT: DIFFERENCE`:

```bash
uv run python scripts/eval/compare_runs.py docs/eval <rerun>/docs/eval \
  --checkpoints data/derived/eval_runs/full-bc91abbd2044 <rerun>/data/derived/eval_runs/full-bc91abbd2044
```

Its tests feed it a copy of the committed `docs/eval` with only volatile values changed (MATCH)
and copies with one real value changed (DIFFERENCE). Comparing the committed run with itself,
checkpoint included, prints `RESULT: MATCH` (19,000 tasks). The Phase 7 re-run's files were
deleted with its clone to free disk space, so the committed checker has **not** been run on
that re-run: TBD at the next clean re-run.

The rule outcomes are reproducible the same way. Re-applying the rules to the committed tuning
report gives a byte-identical `rules.json`:

```bash
uv run python -m tastegraph_eval.phase5_rules docs/eval/tuning/report.json \
  docs/eval/tuning/analysis.json | cmp - docs/eval/tuning/rules.json && echo identical
shasum -a 256 packages/eval/src/tastegraph_eval/phase5_rules.py
# 19f67d9f30ee95854ab8a52bab555d099494c9ebdc07a5ec8df573fc3eb370e8 (not covered by code_hash)
```

Run size (`jq -c '.timings | {tasks, sessions, total_s}, .n_errors' docs/eval/report.json`):
19,000 tasks, 76,000 sessions, 0 errors, 2,574 s on 6 workers. The tuning run had 10,440 tasks,
27,000 sessions and 0 errors (same command on `docs/eval/tuning/report.json`).

## 3. What was compared

### 3.1 Strategies

All strategies implement the same `Strategy` protocol (`init_state`, `select_next`, `update`,
`recommend`, `profile`). Their state is serializable, and every selection carries a reason that
the Lab page shows.

| Name in the report | What it is | Role |
|---|---|---|
| `random` | uniform over unseen items | floor |
| `popularity` | cluster-size prior, then the centroid of likes | baseline: the catalog has no sales signal, so "popularity" is a density proxy |
| liked-category ranker | ranks unseen items by how often this user answered positively about their category | reference: a category-only learner trained on the same answers |
| category oracle | the best ranking that uses only category and the *hidden* relevance | reference: an unattainable ceiling for any category-only ranker |
| `rocchio_mmr` (A) | Rocchio taste vector + MMR re-ranking | simple learner |
| `bayes_bt` (B) | Bayesian logistic / Bradley–Terry, Laplace posterior, BALD pairs, Thompson exploration | probabilistic learner |
| `multifacet` (C) | DP-means facets over likes, one B-style posterior per facet | multi-taste learner |
| `hybrid` | coverage → B's pairs → C's facets; inside each facet, a 50/50 blend of B's posterior and the facet's own ranks the items | the candidate the brief expected to win |

The two references are not strategies. They are scored inside every strategy's sessions (the
`liked_category:*` and `category_oracle:*` metrics), so they measure how much of a score could
come from category alone.

**Popularity (baseline).** The prior is `prior(i) = |cluster(i)| / max_k |cluster k|`. Before
the first like, items are served round-robin over clusters, largest first. After a like,
`score(i) = 0.8 · cos(x_i, ĉ₊) + 0.2 · prior(i)`, where `ĉ₊` is the normalized centroid of the
liked items. Dislikes and pair outcomes are ignored.

**A: Rocchio + MMR** (Rocchio 1971; Carbonell & Goldstein 1998). The taste vector lives in the
served embedding space:

```text
q = α'·q₀ + β'·mean(liked) − γ'·mean(disliked) (+ pair terms along x_winner − x_loser)
α' = ακ/Z,  β' = βW₊/Z,  γ' = γW₋/Z,  Z = κ + W₊ + W₋      (α = 1, β = 1, γ = 0.25, κ = 1)
```

`q₀` is the catalog centroid, which fades as evidence arrives. Items are scored by `cos(x, q)`
and re-ranked by MMR, `λ·rel − (1−λ)·max_sim_to_selected`, with `λ = 1 − diversity`. The
expected weakness is that one average vector cannot represent two separate tastes.

**B: Bayesian Bradley–Terry** (Bradley & Terry 1952; MacKay 1992; Houlsby et al. 2011;
Thompson 1933). It works on 64-d PCA features `z`. Every answer becomes a weighted logistic row:

```text
swipe/feed/grid pick:  P(like | z) = σ(wᵀz + b)                  (unary row)
pair left vs right:    P(left ≻ right) = σ(wᵀ(z_left − z_right))  (Bradley–Terry row)
prior:                 θ = [w; b] ~ N(0, Λ₀⁻¹)
posterior:             Laplace, N(θ̂, H⁻¹), θ̂ from ≤ 5 Newton/IRLS steps
predictive:            P(like) ≈ σ(κ(s²)·m),  m = ŵᵀz,  s² = zᵀH⁻¹z,  κ(s²) = (1 + πs²/8)^(-1/2)
next pair:             argmax BALD  I = h(E σ(f)) − E h(σ(f)),  f ~ N(m, s²)  (Gauss–Hermite, 32 nodes)
exploration:           Thompson draws θ̃ = θ̂ + τ·L⁻ᵀε fill the swipe, grid and feed slots
recommendations:       posterior-mean ranking, then MMR; a share of slots are wildcards from unliked clusters
```

"Both" and "neither" become two unary rows at weight 0.5. A skip adds no row. In a grid, each
picked item gets implicit pair rows over the unpicked ones (weight 0.25 per unpicked cell in
total). The posterior is refitted from the full answer list on every update, so undo and "remove
item" are exact. The weight table is in ADR-0004, "How each interaction enters the likelihood".

**C: multi-facet** (Kulis & Jordan 2012). Likes are clustered online by DP-means: an item opens
a new cluster when its cosine to every centroid is below `τ_birth`, the 75th-percentile cosine of
random catalog pairs. Clusters whose centroids reach the 95th-percentile random-pair cosine are
merged. A cluster becomes a facet once it holds at least 2 likes (`min_facet_mass = 2`), and
there are at most 5 facets. A further prune (at least half of the answers near a cluster are
likes) was tested on tuning users and not adopted, so it is off. Each facet has its own B-style
posterior. Recommendations
interleave facets by smooth weighted round-robin over `weight × boost` (0 when muted), with MMR
across facets.

**hybrid (v2).** Stage 1 is coverage plus Rocchio until the first like. Stage 2 uses B's BALD
pairs. Stage 3 uses C's facets for the grid, the feed, the editable profile and the slot counts.
Inside each facet's region the relevance is `(1 − β)·minmax(u_B) + β·minmax(u_k)`, where `u_B`
is B's global posterior-mean utility, `u_k` the facet's own, and `β = facet_blend = 0.5`. Rule H
tested `β = 0` (pure B ranking) on tuning users and did not adopt it
(`jq -c '.rule_H' docs/eval/tuning/rules.json`).

### 3.2 Embedding spaces

| Space | Model | Dim | Note |
|---|---|---|---|
| `siglip2` | `google/siglip2-base-patch16-256`, MAP-pooled image features | 768 | image–text contrastive ("semantic, style") |
| `dinov2` | `facebook/dinov2-base`, CLS token | 768 | self-supervised vision only ("shape, structure") |
| `hybrid` (served) | `[√w·s ; √(1−w)·d]`, w = 0.5, re-normalized | 1,536 | concatenation of both |
| held-out | `laion/CLIP-ViT-B-32-laion2B-s34B-b79K` | 512 | used only to define G2 users; no strategy ever sees it |

All strategies run in the served `hybrid` space in the evaluation run. The space comparison is
in the tuning study ([section 6.7](#67-embedding-spaces-which-one-learns-faster)).

## 4. Simulated users

No real designers were available, so the evaluation uses simulated users with a hidden utility
`u(i)` over the catalog. Each user answers with probability `P(like) = σ((u_i − τ)/T)`: they are
probabilistic, not deterministic. The design is in ADR-0007 ("Ground-truth families").

| Family | Hidden taste is defined by | Users (eval) | Role |
|---|---|---|---|
| **G1 attributes** | 1–2 material / colour / style constraints from catalog metadata | 800 (8 types × 100) | headline, cross-space |
| **G2 held-out CLIP** | a direction in CLIP B/32 space: 3 seed items of a k-means cluster, or the CLIP text embedding of a persona prompt such as "a chunky boucle sofa in cream" | 900 (9 types × 100) | **headline** |
| G3 in-space | the G2 generators, but in the strategy's own space | 200 (2 types × 100) | upper bound only, never a headline |

User types (G2 has all nine): `unimodal`, `multimodal` (2–3 separated modes, liked if *any* mode
matches), `text_persona`, `noisy_05/10/20` (answers flipped with that probability), `fatigued`
(noise grows with session length), `drifting` (taste moves toward a new mode after 15–25 answers)
and `position_biased` (the left item of a pair gets a bonus, which B's likelihood does not model).
Each user runs 5 replicates.

**Why G2 is the headline.**

- G3 users live in the same space the strategies learn in, so it measures how well a model fits
  its own geometry. That flatters every learner.
- G1 tastes come from metadata, and the image embeddings see that only partly. A linear probe on
  the hybrid space reaches a balanced accuracy of 0.702 for material, 0.630 for colour and 0.546
  for style, against chance of 0.125, 0.1 and 0.2. Style is close to invisible.
- G2 tastes are visual, but defined by a model that no strategy uses. That is the closest
  stand-in for "a real person whose taste we cannot see directly". Its known bias is below.

```bash
jq -r '.spaces.linear_probe | to_entries[] | [.key, .value.hybrid.balanced_accuracy, .value.hybrid.chance_balanced_accuracy] | @tsv' docs/eval/report.json
```

**Known bias of G2.** CLIP and SigLIP 2 are both image–text contrastive models, so their
similarity structures are related. The linear CKA of each space against the held-out CLIP space
is 0.867 for SigLIP 2, 0.832 for hybrid and 0.741 for DINOv2 (2,000 items):

```bash
jq -c '.spaces.linear_cka_vs_heldout, .spaces.cka_sample' docs/eval/report.json
```

## 5. Protocol and statistics

```mermaid
flowchart LR
    P["Pre-registration<br/>ADR-0007 amendment<br/>(rules, gates, budget 23)"] --> T["Tuning users<br/>30 per type, 2 replicates<br/>make eval-tuning"]
    T --> R["8 rules applied mechanically<br/>(tuning/rules.json)"]
    R --> F["Frozen config<br/>full.toml"]
    F --> E["Evaluation users<br/>100 per type, 5 replicates<br/>make eval"]
    E --> G["12 gates"]
    E --> D["Served-default rule<br/>hybrid vs bayes_bt"]
```

- **Pre-registration.** Before any Phase 5 run, the ADR-0007 amendment fixed the measurement
  settings, the tuning grid, eight rules for the defaults (L, E, A, P, S/W, C, H, R; `jq -c 'keys'
  docs/eval/tuning/rules.json`), the 12 gates and the served-default rule. Its lines 477–713 have a fixed SHA-256, so later edits to them are detectable:

  ```bash
  sed -n '477,713p' docs/adr/ADR-0007-simulation-ground-truth.md | shasum -a 256
  # 962759344904734b06debdf6ecf0011217b83c9083b132f24a05c466152e522a
  ```

- **Tuning and evaluation never share users.** The user seeds come from two independent
  `SeedSequence` streams. G1 constraint sets are split 50/50 by hash. The G2 persona prompts
  are split 20/20, and the k-means seed clusters by even and odd id. The evaluation users also
  carry a fresh salt (`evaluation_salt = 5`), so they were never seen in an earlier phase. The
  report records a hash of each split (`jq '.split_hashes' docs/eval/report.json`).
- **What was tuned, on tuning users only:** exploration rate, A's own parameters, prior variance,
  embedding space and hybrid weight, C's segmentation, hybrid's own switches, PCA dimension, and
  one response-model default (`g1_tau`).
- **Headline budget 23.** The product opens its recommendations page after exactly 23 answers.
  Feed answers after that are optional, and how many a real user gives is unknown. Budgets 5,
  10, 15, 20, 30 and 40 are reported too, but only 23 enters a decision.
- **CIs.** Each estimate is a mean over users, with a 95% percentile bootstrap over users
  (10,000 resamples, seed 7). Replicates are averaged per user first.
- **Paired differences.** Every strategy faces the same users with common random numbers (the
  same user gives the same answer about the same item), so strategy differences are bootstrapped
  as paired per-user differences. A Wilcoxon signed-rank p comes with each.
- **Cluster CI.** G2's 900 users come from only 44 taste groups (seed clusters and persona
  prompts). The cluster CI resamples groups, then users within groups, to cover "a different set
  of tastes". It is reported next to each comparison. Across the pooled G2/G1/G3 comparisons at
  23 it is 1.3 to 4.5 times wider than the user CI (1.7 times for the served-default row):

  ```bash
  jq -r '[.comparisons[] | select(.run=="main" and .user_type=="all" and .budget==23 and .metric=="ndcg@24" and .cluster_ci_low != null)
    | (.cluster_ci_high - .cluster_ci_low) / (.ci_high - .ci_low)] | min, max' docs/eval/report.json
  ```
- **Holm.** The 12 gates are one family, and their Wilcoxon p-values are Holm-adjusted. Per-type
  comparisons are Holm-adjusted over the types of a family.

## 6. Results

All results are for evaluation users, run `main`, budget 23, diversity 0.3, unless a row says
otherwise.

### 6.1 Headline table (G2 held-out CLIP users)

| Strategy | NDCG@24 [95% CI] | P@10 at 23 | P@10 at 20 | ILD@24 | reached P@10 ≥ 0.6 (by 40) | mean interactions to P@10 ≥ 0.6 (censored at 40) | `recommend` p95 (ms) |
|---|---|---|---|---|---|---|---|
| `bayes_bt` (B) | **0.232** [0.223, 0.241] | 0.351 | 0.261 | 0.379 | 0.632 | 28.8 | 14.2 |
| `hybrid` (served) | 0.230 [0.221, 0.239] | 0.346 | 0.253 | 0.386 | 0.602 | 29.6 | 50.4 |
| `multifacet` (C) | 0.224 [0.215, 0.233] | 0.338 | 0.257 | 0.384 | 0.604 | 29.1 | 29.1 |
| `rocchio_mmr` (A) | 0.206 [0.197, 0.216] | 0.319 | **0.278** | 0.380 | 0.425 | 31.2 | 17.8 |
| `popularity` | 0.135 [0.124, 0.147] | 0.219 | 0.222 | 0.302 | 0.256 | 32.0 | 12.5 |
| `random` | 0.028 [0.027, 0.028] | 0.049 | 0.049 | 0.578 | 0.000 | 40.0 | 1.2 |

- n = 900 users per strategy. ILD@24 is the mean pairwise cosine distance in the top 24.
  Random's high ILD is what an unlearned list looks like.
- "Interactions to threshold" counts a user who never reaches P@10 ≥ 0.6 as 40.
- The latency is the in-process harness call on a shared, loaded laptop (see
  [6.9](#69-latency)), not an API measurement.

```bash
jq -r '.cells[] | select(.run=="main" and .family=="g2_heldout" and .user_type=="all")
  | [.strategy, .metrics["ndcg@24"].mean, .metrics["ndcg@24"].ci_low, .metrics["ndcg@24"].ci_high,
     .metrics["precision@10"].mean, (.curves["precision@10"][] | select(.budget==20) | .mean),
     .metrics["ild@24"].mean,
     .interactions_to_threshold["precision@10>=0.6"].reached_fraction.mean,
     .interactions_to_threshold["precision@10>=0.6"].interactions_censored_mean.mean] | @tsv' docs/eval/report.json
jq -r '.latency.main | to_entries[] | [.key, .value.recommend.p95_ms] | @tsv' docs/eval/report.json
```

### 6.2 Gates (pre-registered, never tuned)

All 12 gates pass. Each is a paired NDCG@24 difference whose 95% CI must exclude 0; the cluster
CI excludes 0 for every gate as well.

| Gate | diff [95% CI] | cluster CI | Holm p |
|---|---|---|---|
| `rocchio_mmr` > `random`, G2 | +0.178 [0.169, 0.188] | [0.156, 0.202] | < 1e-4 |
| `bayes_bt` > `random`, G2 | +0.204 [0.195, 0.213] | [0.184, 0.225] | < 1e-4 |
| `bayes_bt` > `popularity`, G2 | +0.096 [0.082, 0.110] | [0.038, 0.147] | < 1e-4 |
| `multifacet` > `random`, G2 | +0.196 [0.187, 0.205] | [0.177, 0.215] | < 1e-4 |
| `multifacet` > `popularity`, G2 | +0.088 [0.075, 0.102] | [0.030, 0.139] | < 1e-4 |
| `hybrid` > `random`, G2 | +0.203 [0.193, 0.211] | [0.184, 0.221] | < 1e-4 |
| `hybrid` > `popularity`, G2 | +0.095 [0.081, 0.108] | [0.035, 0.145] | < 1e-4 |
| `hybrid` > `random`, G1 | +0.063 [0.058, 0.069] | [0.049, 0.079] | < 1e-4 |
| `hybrid` > `popularity`, G1 | +0.046 [0.039, 0.052] | [0.027, 0.063] | < 1e-4 |
| `bayes_bt` > liked-category, G2 | +0.113 [0.105, 0.121] | [0.091, 0.135] | < 1e-4 |
| `hybrid` > liked-category, G2 | +0.111 [0.103, 0.119] | [0.087, 0.135] | < 1e-4 |
| `rocchio_mmr` > liked-category, G2 | +0.104 [0.098, 0.112] | [0.087, 0.123] | < 1e-4 |

```bash
jq -r '.gates[] | [.name, .status, .observed.mean, .observed.ci_low, .observed.ci_high,
  .observed.cluster_ci_low, .observed.cluster_ci_high, .holm_p] | @tsv' docs/eval/report.json
```

### 6.3 Learning curves: who leads at which budget

![NDCG@24 by number of interactions, per family](eval/learning_curves.svg)

G2 NDCG@24 at each checkpoint. Answers 1–10 are swipes, 11–22 pairs, 23 the grid and 24–40 the
feed:

| Strategy | 5 | 10 | 15 | 20 | **23** | 30 | 40 |
|---|---|---|---|---|---|---|---|
| `bayes_bt` | 0.062 | 0.109 | 0.143 | 0.170 | **0.232** | 0.281 | 0.343 |
| `hybrid` | 0.064 | 0.098 | 0.137 | 0.163 | **0.230** | 0.271 | 0.326 |
| `multifacet` | 0.062 | 0.104 | 0.143 | 0.166 | **0.224** | 0.266 | 0.322 |
| `rocchio_mmr` | 0.065 | 0.093 | 0.144 | 0.177 | **0.206** | 0.213 | 0.216 |
| `popularity` | 0.125 | 0.140 | 0.138 | 0.133 | **0.135** | 0.132 | 0.126 |
| `random` | 0.029 | 0.028 | 0.029 | 0.028 | **0.028** | 0.028 | 0.029 |

```bash
jq -r '.cells[] | select(.run=="main" and .family=="g2_heldout" and .user_type=="all")
  | [.strategy, (.curves["ndcg@24"][] | .mean)] | @tsv' docs/eval/report.json
```

What the curves show:

- **Up to 10 answers, popularity is the best ranker.** With only a few swipes answered, no
  learner has enough evidence yet.
- **A is level with B, or ahead, at 15–20.** At 20 it is the best learner (0.177). The paired
  B − A difference at 20 is −0.007 [−0.015, +0.001]. One mean-of-likes vector is useful as soon
  as a few likes exist.
- **The grid step (20 → 23) is where B, C and hybrid jump** (B 0.170 → 0.232). A gains less
  there (0.177 → 0.206). The run does not show why.
- **After 23, A flattens out** (0.213 at 30, 0.216 at 40), while the posterior models keep
  learning. B − A grows to +0.127 [0.117, 0.138] at 40.
- **C and hybrid track B** within 0.021 at every budget (the largest gap is C at 40, 0.322 against
  0.343), and fall slowly behind it after 23.

```bash
jq -r '.comparisons[] | select(.run=="main" and .family=="g2_heldout" and .user_type=="all"
  and .metric=="ndcg@24" and .strategy=="bayes_bt" and .baseline=="rocchio_mmr")
  | [.budget, .mean, .ci_low, .ci_high] | @tsv' docs/eval/report.json
```

### 6.4 By family

![NDCG@24 at 23 interactions by family, with 95% CIs](eval/ndcg_by_family.svg)

| Strategy | G1 attributes (800) | G2 held-out CLIP (900) | G3 in-space, upper bound (200) |
|---|---|---|---|
| `bayes_bt` | 0.118 [0.111, 0.126] | **0.232** [0.223, 0.241] | **0.402** [0.381, 0.423] |
| `hybrid` | 0.118 [0.111, 0.125] | 0.230 [0.221, 0.239] | 0.390 [0.369, 0.411] |
| `multifacet` | 0.118 [0.111, 0.125] | 0.224 [0.215, 0.233] | 0.387 [0.365, 0.409] |
| `rocchio_mmr` | 0.111 [0.104, 0.119] | 0.206 [0.197, 0.216] | 0.387 [0.363, 0.412] |
| `popularity` | 0.072 [0.067, 0.077] | 0.135 [0.124, 0.147] | 0.143 [0.113, 0.175] |
| `random` | 0.054 [0.051, 0.058] | 0.028 [0.027, 0.028] | 0.029 [0.027, 0.031] |

On G1, B, C and hybrid are tied, and all three are about 0.007 ahead of A. G1 scores are low for
every strategy because the photos show material and colour only partly, and style hardly at all
([section 4](#4-simulated-users)).

```bash
jq -r '.cells[] | select(.run=="main" and .user_type=="all")
  | [.family, .strategy, .metrics["ndcg@24"].mean, .metrics["ndcg@24"].ci_low, .metrics["ndcg@24"].ci_high] | @tsv' docs/eval/report.json
```

### 6.5 By user type (G2)

After Holm over the 9 G2 types:

- **B − A is significant for `drifting`** (+0.041 [+0.022, +0.060], Holm p 0.0009) **and
  `text_persona`** (+0.046 [+0.017, +0.075], Holm p 0.015). B refits from all answers and keeps a
  measure of its own uncertainty, so a taste shift or a weak text-defined taste costs it less.
- **hybrid − B is not significant for any type.** The largest gap is `text_persona`, −0.025
  [−0.044, −0.006], Holm p 0.124.
- **`position_biased`**, the type B's likelihood mis-models: B − A is +0.025 [−0.007, +0.057],
  and hybrid − B is −0.001.
- **`multimodal` users** are where facets should pay off: C 0.242, hybrid 0.242, B 0.237,
  A 0.229, popularity 0.209. The facet strategies are ahead by small margins.

```bash
jq -r '.comparisons[] | select(.run=="main" and .family=="g2_heldout" and .metric=="ndcg@24" and .budget==23
  and .user_type!="all" and ((.strategy=="bayes_bt" and .baseline=="rocchio_mmr") or (.strategy=="hybrid" and .baseline=="bayes_bt")))
  | [.strategy, .baseline, .user_type, .mean, .ci_low, .ci_high, .holm_p_types] | @tsv' docs/eval/report.json
```

### 6.6 How much of the score is just "the right category"?

A taste drawn from visual clusters is largely "likes this kind of object". The median G2 user
has 55% (`multimodal`) to 76% (`noisy_10`) of their 173 relevant items in one category
(`jq -r '.users[] | select(.run=="main" and .family=="g2_heldout") | [.user_type, .relevant_top_category_share_median] | @tsv' docs/eval/report.json`).
So the evaluation also scores two category-only rankers on the same sessions:

| G2, budget 23 | NDCG@24 |
|---|---|
| category oracle (knows the hidden relevance of each category; not attainable; in B's sessions) | 0.328 |
| `bayes_bt` (best learner) | 0.232 |
| `popularity` | 0.135 |
| liked-category ranker (learns category from the user's own answers; in B's sessions) | 0.119 |

- Every learner beats the attainable category ranker by 0.10 or more (the liked-category gates
  above).
- No learner reaches the oracle at 23 (B is 0.096 below it). B passes it only at 40.
- Within the categories they recommend, B, C and hybrid lift precision@10 by 0.154 to 0.158
  above the categories' base rate (`catadj_precision@10`). So on G2 about 0.15 of a list's 0.35
  precision is taste within a category; the rest is choosing the right categories.

```bash
jq -r '.cells[] | select(.run=="main" and .family=="g2_heldout" and .user_type=="all")
  | [.strategy, .metrics["category_oracle:ndcg@24"].mean, .metrics["liked_category:ndcg@24"].mean,
     .metrics["catadj_precision@10"].mean] | @tsv' docs/eval/report.json
```

### 6.7 Embedding spaces: which one learns faster

This comparison is from the **tuning study**: 30 users per type, 3 types (`unimodal`,
`multimodal`, `noisy_20`), 90 users per family, 2 replicates. Its numbers are not comparable with
the evaluation users' numbers above. G2 NDCG@24 by budget:

| Space | Strategy | 5 | 10 | 15 | 20 | **23** | 30 | 40 |
|---|---|---|---|---|---|---|---|---|
| SigLIP 2 (768) | `bayes_bt` | 0.126 | 0.198 | 0.230 | 0.259 | **0.307** | 0.391 | 0.413 |
| hybrid w 0.5 (1,536) | `bayes_bt` | 0.129 | 0.184 | 0.206 | 0.236 | **0.295** | 0.341 | 0.385 |
| DINOv2 (768) | `bayes_bt` | 0.098 | 0.146 | 0.170 | 0.182 | **0.222** | 0.257 | 0.311 |
| SigLIP 2 | `hybrid` | 0.124 | 0.160 | 0.215 | 0.243 | **0.294** | 0.342 | 0.390 |
| hybrid w 0.5 | `hybrid` | 0.125 | 0.162 | 0.183 | 0.215 | **0.270** | 0.314 | 0.381 |
| DINOv2 | `hybrid` | 0.093 | 0.123 | 0.137 | 0.144 | **0.214** | 0.236 | 0.265 |

```bash
jq -r '.cells[] | select(.family=="g2_heldout" and .user_type=="all" and (.strategy=="bayes_bt" or .strategy=="hybrid")
  and (.run=="space_siglip2" or .run=="space_hybrid_w0.5" or .run=="space_dinov2"))
  | [.run, .strategy, (.curves["ndcg@24"][] | .mean)] | @tsv' docs/eval/tuning/report.json
```

**SigLIP 2 converges fastest for these simulated users, and DINOv2 slowest.** Paired against
the hybrid space at 23 (from `tuning/rules.json`):

| Space − hybrid w 0.5, budget 23 | `bayes_bt` G2 | `bayes_bt` G1 | `hybrid` G2 | `hybrid` G1 |
|---|---|---|---|---|
| SigLIP 2 | +0.012 [−0.038, +0.061] | +0.004 [−0.022, +0.031] | +0.023 [−0.020, +0.066] | +0.024 [−0.003, +0.051] |
| DINOv2 | −0.074 [−0.119, −0.028] | −0.014 [−0.040, +0.012] | −0.056 [−0.100, −0.014] | −0.025 [−0.049, −0.001] |

```bash
jq -c '.rule_SW.siglip2, .rule_SW.dinov2_reported, .rule_SW.siglip2_adopted' docs/eval/tuning/rules.json
```

Why, from the report:

- **Kinship with the held-out model.** G2 tastes are defined in CLIP space. SigLIP 2 is the
  space most similar to it (CKA 0.867, hybrid 0.832, DINOv2 0.741). A SigLIP 2 lead on G2 is
  therefore partly kinship, not better taste learning. ADR-0007 threat 1 predicted this.
- **It also holds on G1, which has no kinship bias, though less clearly.** All four SigLIP 2
  point estimates are positive, but every CI includes 0.
- **DINOv2 sees colour poorly.** Its linear-probe balanced accuracy for colour is 0.447, against
  0.656 for SigLIP 2 and 0.630 for hybrid (material 0.645 / 0.695 / 0.702; style
  0.492 / 0.549 / 0.546).

  ```bash
  jq -r '.spaces.linear_probe | to_entries[] | .key as $a | .value | to_entries[] | [$a, .key, .value.balanced_accuracy] | @tsv' docs/eval/report.json
  ```

**Why the served space is still hybrid.** The pre-registered rule S/W put the burden of proof on
the cheaper space: SigLIP 2 would replace hybrid only if it were *non-inferior* (CI lower bound
above −0.01) on G2 and G1 for both B and hybrid. With 90 tuning users the CIs are ±0.03 to ±0.05
wide, so it could not show that; the lowest bound is −0.038. Switching is cheap to test again with
more tuning users (see [section 9](#9-limits-of-the-simulation)). No hybrid weight w qualified
either.

### 6.8 Facet recovery

![Fraction of hidden modes recovered, per family](eval/facet_recovery.svg)

For each multi-mode user, the top 20 items of each strategy facet are matched to hidden modes
(Hungarian matching on precision). A mode counts as recovered when its matched facet has
precision ≥ 0.5. A strategy with no facets can recover at most one mode.

| G2 `multimodal` users, session end | recovered fraction [95% CI] |
|---|---|
| `hybrid` | **0.387** [0.361, 0.414] |
| `multifacet` (C) | 0.386 [0.359, 0.413] |
| `bayes_bt` (B) | 0.325 [0.304, 0.347] |
| `rocchio_mmr` (A) | 0.249 [0.226, 0.271] |
| `popularity` | 0.170 [0.136, 0.204] |
| `random` | 0.000 |

```bash
jq -r '.facet_recovery[] | select(.run=="main" and .family=="g2_heldout")
  | [.strategy, .multimodal_type_only.mean, .multimodal_type_only.ci_low, .multimodal_type_only.ci_high] | @tsv' docs/eval/analysis.json
```

**C under-segments (known limitation, QA3-X06).** Of 500 G2 `multimodal` sessions, 453 end with
fewer C facets than hidden modes (hybrid: 451). For 2-mode users, 192 of 235 sessions end with
0 or 1 facet; for 3-mode users, 261 of 265 end with at most 2. The mean profile has 1.2 facets
for 2 modes and 1.3 for 3. The cause is the merge and minimum-mass rules that stop C from
splitting noise into fake facets. Turning both off raised recovery on tuning users from 0.406 to 0.533, but its NDCG cost
could not be ruled out (−0.017 [−0.044, +0.012]), so the pre-registered rule C adopted nothing.
In the product, the served-page category coverage softens this: when likes span several
categories, the page shares its slots across them.

```bash
jq -r '.facets[] | select(.run=="main" and .family=="g2_heldout" and .user_type=="multimodal"
  and (.strategy=="multifacet" or .strategy=="hybrid")) | [.strategy, .n_modes, .sessions, .profile_facets_mean, (.distribution|tostring)] | @tsv' docs/eval/analysis.json
jq -c '.rule_C.candidates.facet_prune_off' docs/eval/tuning/rules.json
```

### 6.9 Latency

![p50 and p95 per strategy call](eval/latency.svg)

In-process calls from the evaluation run (76,000 sessions; shared M3 Pro, BLAS pinned to one
thread, 1-min load 8.0–17.3 during the run per [ANALYSIS.md](eval/ANALYSIS.md)). These numbers depend on the machine and are not deterministic.

| Strategy | `select_next` p95 (ms) | `recommend` p50 (ms) | `recommend` p95 (ms) |
|---|---|---|---|
| `random` | 0.5 | 0.3 | 1.2 |
| `popularity` | 1.7 | 2.2 | 12.5 |
| `bayes_bt` | 3.6 | 2.5 | 14.2 |
| `hybrid` | 3.8 | 13.2 | 50.4 |
| `multifacet` | 4.1 | 4.3 | 29.1 |
| `rocchio_mmr` | 6.3 | 2.9 | 17.8 |

```bash
jq -r '.latency.main | to_entries[] | [.key, .value.select_next.p95_ms, .value.recommend.p50_ms, .value.recommend.p95_ms] | @tsv' docs/eval/report.json
```

Through the real API (50 concurrent sessions, 5 minutes, k6), [perf.md](perf.md#phase-7-re-run-on-the-current-build-2026-12-30)
re-ran the load test on the current build and catalog in Phase 7. For `hybrid` (the served
default): next-item p95 16.0–39.0 ms against the 120 ms budget, recommendations p95 131.3 ms
(p99 435.7 ms) against 300 ms, 0 errors in 14,530 requests; two repeats of that run gave
recommendations p95s of 420.4 and 172.1 ms on the same shared laptop. The other strategies, one
run each with 0 errors, had recommendations p95s of 109.2 ms (`bayes_bt`), 351.7 ms
(`multifacet`, over budget), 61.9 ms (`rocchio_mmr`), 49.8 ms (`popularity`) and 17.3 ms
(`random`), and next-item p95s of at most 66.1 ms (the `hybrid` repeat P7-3 reached 81.8 ms). The earlier Phase 3 run, on the 4,447-item catalog, measured
recommendations p95 18.1 ms (`bayes_bt`) and 34.4 ms (`hybrid`); both strategies' recommendations
are slower on the current build.

### 6.10 Calibration and pairwise accuracy (G2)

| | `bayes_bt` | `hybrid` | `multifacet` |
|---|---|---|---|
| predictive ECE (lower is better) | 0.099 | 0.116 | 0.099 |
| held-out pairwise accuracy | **0.659** | 0.628 | 0.606 |

A's held-out pairwise accuracy is 0.628. B's `P(like)` is somewhat over-confident. On tuning
users, a smaller prior variance (`prior_var_w` = 1) cut B's ECE from 0.080 to 0.027, but its NDCG
lower bound was −0.040, so rule P did not adopt it.

```bash
jq -r '.cells[] | select(.run=="main" and .family=="g2_heldout" and .user_type=="all")
  | [.strategy, .predictive_calibration.ece, .metrics.pairwise_accuracy.mean] | @tsv' docs/eval/report.json
```

## 7. Chosen and rejected, and why

### The served default: `hybrid`, by the pre-registered rule

The rule (ADR-0007 Phase 5 amendment, section 4) says `hybrid` is served **if and only if both**
hold on the evaluation users; otherwise `bayes_bt` is served:

| Condition | Threshold | Observed | Result |
|---|---|---|---|
| (1) hybrid − B, G2 NDCG@24 at 23, paired 95% CI lower bound | > −0.01 | −0.0017 [**−0.0088**, +0.0054], n 900, wins/losses 430/468 | holds, by 0.0012 |
| (2) G2 `multimodal` facet recovery | hybrid ≥ B | 0.387 vs 0.325 | holds |

```bash
jq -r '.comparisons[] | select(.run=="main" and .strategy=="hybrid" and .baseline=="bayes_bt" and .family=="g2_heldout"
  and .user_type=="all" and .metric=="ndcg@24") | [.budget, .mean, .ci_low, .ci_high, .wins, .losses, .cluster_ci_low, .cluster_ci_high] | @tsv' docs/eval/report.json
```

The same comparison at the other budgets is reported, but does not enter the rule:

| Budget | hybrid − B | 95% CI | cluster CI |
|---|---|---|---|
| 5 | +0.0023 | [+0.0004, +0.0042] | [−0.006, +0.010] |
| 10 | −0.0109 | [−0.0166, −0.0053] | [−0.026, +0.001] |
| 15 | −0.0057 | [−0.0111, −0.0002] | [−0.014, +0.003] |
| 20 | −0.0075 | [−0.0134, −0.0017] | [−0.017, +0.002] |
| **23 (decides)** | **−0.0017** | **[−0.0088, +0.0054]** | [−0.014, +0.010] |
| 30 | −0.0095 | [−0.0177, −0.0013] | [−0.024, +0.005] |
| 40 | −0.0172 | [−0.0258, −0.0083] | [−0.032, −0.002] |

Read this plainly:

- **hybrid was chosen by a 0.0012 margin.** A different set of users could flip it. The cluster
  CI at 23 is [−0.014, +0.010], whose lower bound would not pass.
- **B leads at every other budget from 10 on**, and its CI excludes 0 there. B also has the best
  held-out pairwise accuracy (0.659), better calibration (ECE 0.099 against 0.116) and a
  recommend p95 about 3.5 times lower (14.2 ms against 50.4 ms).
- **hybrid's advantage is the multi-taste profile:** it recovers 0.387 of hidden modes against
  B's 0.325, and it gives the designer editable facets. Inside C's facet regions it ranks by a
  50/50 blend of B's posterior and the facet's own, which is why it stays close to B.
- **The rule chose budget 23 before the run,** because it is the one point every user who reaches
  recommendations has passed. We kept the rule rather than re-arguing it after seeing the result.

`bayes_bt` stays one click away in the Lab page. An A/B test of the two on the first
recommendations page would settle what this simulation cannot.

### Other choices

| Choice | Decision | Evidence |
|---|---|---|
| A (Rocchio) as default | rejected | −0.026 [−0.035, −0.016] vs B at 23; flattens out after 23 (B − A +0.127 at 40); facet recovery 0.249 |
| C alone as default | rejected | −0.008 [−0.015, −0.001] vs B and −0.006 [−0.010, −0.003] vs hybrid at 23; same facets as hybrid |
| Exploration | stays 0.3 | rule E: B at 0.1 gave +0.036 [−0.002, +0.076], lower bound below 0, so no shared change. C and hybrid qualified at 0.1, reported in a secondary run |
| Embedding space | stays hybrid w 0.5 | rule S/W: SigLIP 2 not shown non-inferior ([6.7](#67-embedding-spaces-which-one-learns-faster)); DINOv2 worse; w 0.25 / 0.75 did not qualify |
| C's prune off | rejected | recovery +0.128, NDCG −0.017 [−0.044, +0.012] |
| Prior variance 1 | rejected | cuts ECE to about a third (0.080 → 0.027), NDCG lower bound −0.040 |
| `g1_tau` | 0.5 → 0.4 | rule L: G1 unimodal users liked 0.0955 of swipes, below the 0.10 floor; after the change 0.115 |

```bash
jq -r '.comparisons[] | select(.run=="main" and .family=="g2_heldout" and .user_type=="all" and .metric=="ndcg@24" and .budget==23
  and ((.strategy=="bayes_bt" and .baseline=="rocchio_mmr") or (.strategy=="bayes_bt" and .baseline=="multifacet") or (.strategy=="hybrid" and .baseline=="multifacet")))
  | [.strategy, .baseline, .mean, .ci_low, .ci_high] | @tsv' docs/eval/report.json
jq -c '.rule_E.shared_default, .rule_E.per_strategy.bayes_bt.candidates["0.1"].delta_g2, .rule_P.bayes_bt.candidates.prior_var_1' docs/eval/tuning/rules.json
jq -c '.rule_L' docs/eval/tuning/rules_first_pass.json
jq -r '.like_rate_checks[] | select(.run=="tune_base") | [.family, .user_type, .realized_swipe_like_rate_mean] | @tsv' docs/eval/tuning/report.json
```

**Secondary run, not paired with the main run:** with their own tuned exploration of 0.1, C
scores 0.246 [0.236, 0.256] and hybrid 0.252 [0.242, 0.261] on G2, against 0.224 and 0.230 at
the shared 0.3 (`jq -r '.cells[] | select(.run=="own_exploration" and .family=="g2_heldout" and .user_type=="all") | [.strategy, .metrics["ndcg@24"].mean] | @tsv' docs/eval/report.json`).
It uses different random draws, so it is descriptive only.

## 8. History of earlier runs

The served default changed twice, each time by a rule. The numbers are **not comparable across
rows**: the catalog, the schedule, the reading budget, the served diversity and the users all
changed.

| Run (commit of the report) | Catalog | Read at | G2 NDCG@24, B / hybrid / C / A | hybrid − B lower bound | Served default |
|---|---|---|---|---|---|
| Phase 2 (`ff63ba3`) | `pv2-9554f8297ba5`, 4,664 items | 40 answers, diversity 0, 4 grids | 0.371 / 0.335 / 0.337 / 0.266 | −0.045 | `hybrid` (set before any rule existed) |
| Phase 3 (`e07faf6`) | `pv2-6bf62ff330e9`, 4,447 | 40, diversity 0, 4 grids | 0.435 / 0.420 / 0.419 / 0.249 | −0.023 | `bayes_bt` (rule: bound below −0.01) |
| **Phase 5 (current)** | `pv2-af83dde02a35`, 3,465 | **23, diversity 0.3, 1 grid** | **0.232 / 0.230 / 0.224 / 0.206** | **−0.0088** | **`hybrid`** (rule: both conditions hold) |

```bash
for c in ff63ba3 e07faf6; do git show $c:docs/eval/report.json | jq -r '.bundle.manifest.projection_version,
  (.cells[] | select(.run=="main" and .family=="g2_heldout" and .user_type=="all") | [.strategy, .metrics["ndcg@24"].mean] | @tsv),
  (.comparisons[] | select(.run=="main" and .strategy=="hybrid" and .baseline=="bayes_bt" and .family=="g2_heldout" and .user_type=="all" and .metric=="ndcg@24") | .ci_low)'; done
```

The scores fell from Phase 3 to Phase 5 mainly because of how they are measured: they are read
earlier (23 instead of 40 answers, with one grid instead of four), on the served diverse list,
and on a cleaner catalog with variants grouped. B finished first in every run. ADR-0007 "Results" has all seven full runs.

## 9. Limits of the simulation

1. **The users are simulated.** Tastes are k-means clusters and CLIP text prompts (G2) or
   metadata constraints (G1). Answers follow a logistic model whose parameters are *(Proposed)*,
   except `g1_tau`. Real designers anchor, change their mind while browsing, react to photo
   quality and get bored. Simulation can rank algorithms; it cannot predict engagement.
2. **The response model is B's own likelihood family.** Both are logistic, which favours B.
   The `position_biased`, `fatigued` and both/neither mechanics misspecify it only partly.
3. **G2 favours SigLIP 2** through model kinship (CKA 0.867). This matters for the space
   comparison, less for the strategy comparison (all strategies use the same space).
4. **Few independent tastes.** 900 G2 users come from 44 taste groups. The cluster CIs are
   1.3 to 4.5 times wider than the user CIs. Multimodal users count in their first mode's group
   only, so their cluster CIs are somewhat too narrow.
5. **Category does much of the work.** 55–76% of a median G2 user's relevant items sit in one
   category. This flatters every strategy that finds the right category ([6.6](#66-how-much-of-the-score-is-just-the-right-category)).
6. **The tuning study is underpowered.** With 90 users per comparison the CI half-widths are
   0.026 to 0.049, against a −0.01 non-inferiority margin. "Not adopted" mostly means "not shown",
   not "shown harmful". About 620 to 2,180 users per comparison would be needed for a ±0.01
   half-width at the observed spread (n × (half-width / 0.01)²).
7. **The decision is close to its margin** (0.0012), and the headline budget leaves out the feed,
   where B pulls ahead.
8. **The served page is not exactly the evaluated list.** Two serving rules run after
   `recommend`: at most 2 items per design family in each 24, and category coverage when likes
   span several categories. Their effect on NDCG@24 and ILD@24 is not measured: TBD.
9. **The simulation caps grid picks at 4,** while the product lets a person pick all 9. The
   headline budget falls right after the grid, so the cap may understate the grid's value.
10. **Only the main run has been reproduced from a commit.** All three Phase 5 runs used `--allow-dirty`; the code is
    identified by its hash (`fe5dff08a865`, unchanged during each run), not by a commit. The rule
    application script (`tastegraph_eval.phase5_rules`) is not covered by that hash; its sha256
    is recorded in [section 2](#2-reproduce-it), and re-applying it reproduces `rules.json` byte
    for byte. Re-aggregating the main run from its checkpoint reproduces every result table
    ([section 2](#2-reproduce-it)). Since Phase 7, the main run is also backed by a commit: a
    clean clone of `cf35913` re-simulated all 19,000 tasks with plain `make eval`, and every
    result matched, apart from latency and timings ([section 2](#2-reproduce-it)). The tuning
    and ablation runs have not been re-simulated from a commit.
11. **The metadata-imputation sensitivity run** (`docs/eval/imputation/`) is from the Phase 3
    catalog and was not repeated on the current one.

## 10. What real designer data would change

- **Real relevance.** Saves, quote requests and orders would replace the simulated `P(like)`, and
  would show directly how often a project stays in one category.
- **Real session length.** Logged sessions would show how many feed answers people give after the
  first page. If many keep going, the headline should be read later, where B leads.
- **A larger catalog per category.** With many more items per category, taste within a category
  matters more, and the category references would show by how much.
- **SKU and family identifiers.** Variant grouping and the family cap would no longer need to be
  inferred from titles and embeddings.
- **Calibration.** Real outcomes would allow B's and hybrid's `P(like)` to be recalibrated (for
  example by temperature scaling).
- **An online A/B test of `hybrid` against `bayes_bt`** on the first recommendations page. The
  proposed metrics: time to first save, save rate per session, session length (feed answers after
  the first page), share of sessions with a profile edit (mute, boost, remove), and return visits.
  Guardrails: p95 recommendation latency and the share of sessions that reach recommendations.

## 11. References

- Bradley, R. A. & Terry, M. E. (1952). Rank analysis of incomplete block designs: I. The method
  of paired comparisons. *Biometrika* 39(3/4), 324–345.
- Carbonell, J. & Goldstein, J. (1998). The use of MMR, diversity-based reranking for reordering
  documents and producing summaries. *Proc. SIGIR 1998*, 335–336.
- Efron, B. & Tibshirani, R. J. (1993). *An Introduction to the Bootstrap.* Chapman & Hall.
- Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal
  of Statistics* 6(2), 65–70.
- Houlsby, N., Huszár, F., Ghahramani, Z. & Lengyel, M. (2011). Bayesian active learning for
  classification and preference learning. arXiv:1112.5745.
- Kornblith, S., Norouzi, M., Lee, H. & Hinton, G. (2019). Similarity of neural network
  representations revisited. *Proc. ICML 2019*.
- Kulis, B. & Jordan, M. I. (2012). Revisiting k-means: new algorithms via Bayesian
  nonparametrics. *Proc. ICML 2012*.
- MacKay, D. J. C. (1992). The evidence framework applied to classification networks. *Neural
  Computation* 4(5), 720–736.
- Oquab, M. et al. (2023). DINOv2: Learning robust visual features without supervision.
  arXiv:2304.07193.
- Rocchio, J. J. (1971). Relevance feedback in information retrieval. In G. Salton (ed.), *The
  SMART Retrieval System*, 313–323. Prentice-Hall.
- Russo, D., Van Roy, B., Kazerouni, A., Osband, I. & Wen, Z. (2018). A tutorial on Thompson
  sampling. *Foundations and Trends in Machine Learning* 11(1), 1–96.
- Thompson, W. R. (1933). On the likelihood that one unknown probability exceeds another in view
  of the evidence of two samples. *Biometrika* 25(3/4), 285–294.
- Tschannen, M. et al. (2025). SigLIP 2: Multilingual vision-language encoders with improved
  semantic understanding, localization, and dense features. arXiv:2502.14786.
