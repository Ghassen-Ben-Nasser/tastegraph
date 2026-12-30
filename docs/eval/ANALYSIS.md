# Evaluation analysis: which algorithm wins where, and why

Human-written commentary on the fourth full evaluation run (`make eval` config, 2026-12-30, on
the studio-photo catalog `pv2-9554f8297ba5`) and the tuning-split study on the same catalog. The
tables are generated in [RESULTS.md](RESULTS.md) and [tuning/RESULTS.md](tuning/RESULTS.md);
the raw output is [report.json](report.json) and [tuning/report.json](tuning/report.json).
Session-level counts (identical top-24 lists, facet counts, facet-recovery populations) come
from the committed `tastegraph-eval analyze` command, written to [analysis.json](analysis.json)
and [tuning/analysis.json](tuning/analysis.json). Every number below is copied from one of
these files; the commands are under "Provenance". Numbers for earlier runs are quoted from
[ADR-0007](../adr/ADR-0007-simulation-ground-truth.md) "Results", from
[analysis_first_run.json](analysis_first_run.json) and from
[analysis_third_run.json](analysis_third_run.json). The protocol is ADR-0007. Notation:
`diff [95% CI]` is a paired difference in NDCG@24 after 40 interactions, bootstrapped over
users (10,000 resamples), with replicates averaged per user first. A second interval, the
*cluster CI*, resamples hidden-taste seeds and then users (ADR-0007 amendment 2026-12-30).

## TL;DR

1. **All 9 pre-registered gates pass**, with unchanged gate definitions. The smallest margin is
   `hybrid` over `popularity` on G1: +0.073 [0.065, 0.081], cluster CI [0.047, 0.102].
2. **`bayes_bt` (B) still ranks best, by less than in the third run.** G2 (headline) NDCG@24: B
   0.371, C 0.337, hybrid 0.335. `hybrid − bayes_bt` = **−0.036 [−0.045, −0.027]** (cluster CI
   [−0.085, −0.001]). The third run had −0.050, the second −0.021 and the first −0.069. After
   Holm correction over the 9 G2 user types, B's lead is significant for 3 of them
   (`position_biased`, `fatigued`, `noisy_20`); for the other 6 it is not (Holm p 0.58–0.81).
3. **Only the catalog changed since the third run.** The code hash is the same
   (`05a465eefd34`) and so is the config. The second fixer pass (UX2-07) removed 164 room-scene
   photos and bed pillows / device stands, and serves 717 items from a studio alternate photo
   (4,819 → 4,664 items; new embeddings for the swapped photos, new clusters, medoids and
   maps). On G2, B fell 0.391 → 0.371, C 0.341 → 0.337 and the popularity proxy 0.091 → 0.070.
   The run cannot say which part of the catalog change caused this.
4. **C and the hybrid recover more hidden modes than B.** For the 100 `multimodal` G2 users: C
   0.486 [0.453, 0.520], hybrid 0.495, B 0.354. On G2, C builds 1.26–1.60 profile facets per
   session (by user type and number of hidden modes), and it **under-segments**: 388 of 500 G2
   `multimodal` sessions end with fewer facets than hidden modes.
5. **The hybrid is still effectively C.** `hybrid − multifacet` = −0.002 [−0.005, 0.001] on G2,
   and the two final top-24 lists are identical in 3,636 of 4,500 G2 sessions.
6. **Recommendation:** keep **`bayes_bt` as the default ranking**, now by about 11% of NDCG@24
   on G2, and keep C's facets for the profile. The tuning study's largest effect is again
   exploration (0.1 vs 0.5: +0.095 to +0.120 on G2). It was measured on tuning users, so the
   API / UI owners can act on it.

## What was run

| | |
|---|---|
| Evaluation command | `make eval` = `uv run tastegraph-eval run --config packages/eval/configs/full.toml --out docs/eval --checkpoint-dir data/derived/eval_runs` (6 workers by default) |
| Tuning command | `make eval-tuning` = `uv run tastegraph-eval run --config packages/eval/configs/tuning.toml --out docs/eval/tuning --checkpoint-dir data/derived/eval_runs` (6 workers) |
| Bundle | `pv2-9554f8297ba5`, 4,664 items (studio_white 4,030, studio_tinted 634, lifestyle 0), bundle format 2 (per-space clusters, medoids and maps, 48 clusters per space); served spaces SigLIP 2 / DINOv2 / hybrid, held-out CLIP B/32 for G2 only |
| Strategies | all 6 registered: `random`, `popularity`, `rocchio_mmr` (A), `bayes_bt` (B), `multifacet` (C), `hybrid` |
| Evaluation users | run `main` only: 100 per type × 19 (family, type) cells = 1,900 designers, 5 replicates. G1 800 users (8 types), G2 900 (9 types incl. 100 text personas), G3 200 |
| Tuning users | 30 per type, 2 replicates, G1 + G2 × unimodal / multimodal / noisy_20 (90 users per family), 14 runs |
| Volume | evaluation: 9,500 tasks, 57,000 sessions, **0 errors**; tuning: 5,040 tasks, 15,120 sessions, 0 errors |
| Wall time | evaluation `total=1614.8s` (simulate 1,565.3 s, aggregate 49.5 s; `make eval` 26 m 59 s wall); tuning `total=352.1s` (5 m 56 s wall) |
| Code | git `5472378` plus the uncommitted Phase 2 tree (`git_dirty: true`); code hash `05a465eefd34` for both runs; evaluation run key `2f7020f4f619`, config sha256 prefix `f0e5986d78ce`; tuning run key `ab03446ee5d8`, config sha256 prefix `25a4c112638e` |
| Machine | Apple M3 Pro, BLAS pinned to 1 thread; shared with other work (1-min load average 9.9–15.7 in the evaluation progress lines, 5.8–12.3 in the tuning run; the evaluation run paused submission 4 times at load > 16) |

The gate block and the evaluation config are unchanged from the second and third runs (same
config sha256). The schedule simulates 4 grids where the product shows 1 (ADR-0007 amendment
2026-12-30). The first run's power check (100 users per type, minimum detectable G2 difference
about 0.023–0.034) still applies to `main`.

## Gates (pre-registered in `full.toml`, never tuned)

| Gate | diff [95% CI] | cluster CI | Holm p | Status |
|---|---|---|---|---|
| rocchio_mmr > random, G2 | 0.238 [0.225, 0.251] | [0.191, 0.297] | <1e-4 | pass |
| bayes_bt > random, G2 | 0.342 [0.331, 0.353] | [0.312, 0.373] | <1e-4 | pass |
| bayes_bt > popularity, G2 | 0.300 [0.287, 0.313] | [0.246, 0.347] | <1e-4 | pass |
| multifacet > random, G2 | 0.308 [0.297, 0.319] | [0.269, 0.351] | <1e-4 | pass |
| multifacet > popularity, G2 | 0.266 [0.253, 0.279] | [0.215, 0.316] | <1e-4 | pass |
| hybrid > random, G2 | 0.306 [0.295, 0.317] | [0.267, 0.348] | <1e-4 | pass |
| hybrid > popularity, G2 | 0.264 [0.251, 0.277] | [0.213, 0.314] | <1e-4 | pass |
| hybrid > random, G1 | 0.109 [0.101, 0.118] | [0.082, 0.140] | <1e-4 | pass |
| hybrid > popularity, G1 | 0.073 [0.065, 0.081] | [0.047, 0.102] | <1e-4 | pass |

Every cluster CI (31 G2 seed clusters, 27 G1 constraint sets) excludes 0. The synthetic smoke
bundle still fails the three G2 "vs popularity" gates
([README](README.md#smoke-run-preliminary-synthetic-bundle-not-results)); a clean-clone
`make eval-smoke` reproduced the committed smoke tables (only latency, timing and provenance
lines differ).

## Who wins where

NDCG@24 after 40 interactions, all user types pooled (RESULTS.md, run `main`):

| Strategy | G1 attributes (800) | G2 held-out CLIP (900) | G3 in-space, upper bound (200) |
|---|---|---|---|
| random | 0.055 [0.052, 0.058] | 0.029 [0.028, 0.029] | 0.027 [0.026, 0.029] |
| popularity (proxy) | 0.091 [0.085, 0.097] | 0.070 [0.065, 0.077] | 0.096 [0.076, 0.117] |
| rocchio_mmr (A) | 0.151 [0.140, 0.163] | 0.266 [0.254, 0.279] | 0.363 [0.340, 0.386] |
| **bayes_bt (B)** | **0.187 [0.175, 0.200]** | **0.371 [0.359, 0.382]** | **0.528 [0.508, 0.549]** |
| multifacet (C) | 0.164 [0.154, 0.175] | 0.337 [0.325, 0.348] | 0.520 [0.499, 0.540] |
| hybrid | 0.164 [0.154, 0.175] | 0.335 [0.323, 0.346] | 0.517 [0.496, 0.537] |

Head-to-head, paired (strategy minus other; cluster CI in the second line of each cell):

| | G1 | G2 | G3 |
|---|---|---|---|
| hybrid − bayes_bt | −0.023 [−0.029, −0.018]<br>[−0.046, −0.009] | −0.036 [−0.045, −0.027]<br>[−0.085, −0.001] | −0.012 [−0.026, 0.002]<br>[−0.035, 0.011] |
| bayes_bt − multifacet | +0.023 [0.017, 0.029]<br>[0.008, 0.046] | +0.034 [0.025, 0.043]<br>[−0.001, 0.082] | +0.009 [−0.005, 0.023]<br>[−0.014, 0.033] |
| hybrid − multifacet | −0.000 [−0.002, 0.001] | −0.002 [−0.005, 0.001] | −0.003 [−0.006, 0.000] |
| hybrid − rocchio_mmr | +0.013 [0.004, 0.021]<br>[−0.018, 0.039] | +0.068 [0.054, 0.082]<br>[−0.019, 0.136] | +0.153 [0.127, 0.180]<br>[0.102, 0.206] |
| multifacet − rocchio_mmr | +0.013 [0.005, 0.022]<br>[−0.017, 0.039] | +0.070 [0.056, 0.085]<br>[−0.017, 0.138] | +0.156 [0.131, 0.183]<br>[0.105, 0.210] |

Read the results in this order:

- **The ordering B > C ≈ hybrid > A > popularity > random holds in all three families.** On G3
  (the upper bound, 12 seed clusters) B's lead over C and the hybrid is not detectable. B's G2
  lead over C is detectable over users but its cluster CI touches 0 ([−0.001, 0.082]); over
  the hybrid the cluster CI just excludes 0 ([−0.085, −0.001]). The lead of C and the hybrid
  over Rocchio on G1 and G2 is detectable over users but not over taste groups.
- **B's lead by user type.** G2 `hybrid − bayes_bt` per type ranges from −0.074
  (`position_biased`, Holm p 0.0001) to −0.009 (`text_persona`, Holm p 0.81). It is significant
  after Holm for `position_biased`, `fatigued` (−0.056, 0.0018) and `noisy_20` (−0.049,
  0.0050), and not for the other six types (Holm p 0.58–0.81). On G1 it is significant for
  `multimodal` (−0.049, 0.0022), `noisy_05` (−0.036, 0.014), `unimodal` (−0.025, 0.016) and
  `position_biased` (−0.020, 0.044), and not for the other four (Holm p 0.052–0.73).
- **Multi-modal users are where C should win on accuracy; it does not, and it no longer
  clearly loses.** G2 `multimodal` NDCG@24: B 0.417 [0.393, 0.440], C 0.399 [0.372, 0.426],
  hybrid 0.400 [0.373, 0.427]; B − C = +0.018 [−0.005, 0.042], Holm p 0.80 (third run:
  +0.055, Holm p 0.0001).
- **Facet structure: C and the hybrid recover more modes than B.** Fraction of hidden modes
  recovered (top-20 precision ≥ 0.5 per facet, Hungarian matching). Two populations (MLR-14):
  the `multimodal` type alone, and all users with ≥ 2 hidden modes, which on G2 adds the 49
  two-prompt text personas (analysis.json):

  | | G1 multimodal (100) | G2 multimodal (100) | G2 all multi-mode (149) | G3 multimodal (100) |
  |---|---|---|---|---|
  | bayes_bt | 0.080 [0.057, 0.105] | 0.354 [0.336, 0.373] | 0.369 [0.353, 0.385] | 0.377 [0.359, 0.395] |
  | multifacet | 0.097 [0.068, 0.129] | 0.486 [0.453, 0.520] | 0.482 [0.455, 0.509] | 0.479 [0.455, 0.504] |
  | hybrid | 0.096 [0.067, 0.127] | 0.495 [0.461, 0.531] | 0.487 [0.460, 0.516] | 0.481 [0.457, 0.505] |
  | rocchio_mmr | 0.062 [0.040, 0.087] | 0.302 [0.279, 0.323] | 0.284 [0.264, 0.303] | 0.330 [0.313, 0.348] |

  In the third run the G2 `multimodal` values were C 0.553, hybrid 0.560, B 0.368; in the
  second run C 0.453, hybrid 0.448, B 0.359 (ADR-0007).
- **Facet counts: C under-segments.** Mean profile facets per session for C on G2
  (analysis.json):

  | G2 type (hidden modes) | sessions | mean facets | sessions at the cap of 5 |
  |---|---|---|---|
  | unimodal (1) | 500 | 1.29 | 0 |
  | noisy_20 (1) | 500 | 1.48 | 1 |
  | fatigued (1) | 500 | 1.38 | 2 |
  | multimodal (2 / 3) | 230 / 270 | 1.42 / 1.60 | 1 / 1 |

  C's number of facets only loosely follows the number of hidden modes: 388 of 500 G2
  `multimodal` sessions end with fewer facets than hidden modes (148 of 230 two-mode and 240
  of 270 three-mode sessions; third run: 323 of 500), and 173 of 245 two-prompt text-persona
  sessions do. The Evaluation page states this caveat whenever C is in the report (MLR-04);
  a facet-count fix is Phase 3 work.
- **Speed of learning.** G2 NDCG@24 at 5 / 10 / 20 / 30 / 40 interactions:

  | | 5 | 10 | 20 | 30 | 40 |
  |---|---|---|---|---|---|
  | popularity | 0.086 | 0.097 | 0.086 | 0.078 | 0.070 |
  | rocchio_mmr | 0.136 | 0.158 | 0.236 | 0.277 | 0.266 |
  | bayes_bt | 0.129 | 0.134 | 0.179 | 0.337 | 0.371 |
  | multifacet | 0.129 | 0.138 | 0.178 | 0.305 | 0.337 |
  | hybrid | 0.136 | 0.134 | 0.173 | 0.307 | 0.335 |

  On this catalog the learners are above the popularity proxy from 5 interactions. Rocchio
  leads at 10 and 20; B, C and the hybrid gain most between 20 and 30, the window with the
  simulated grids. Rocchio falls after 30. The schedule confounds stage with time, so this run
  cannot isolate the grids' effect.
- **Pairwise accuracy** (all strategies scored on the same held-out pairs; ties count 0.5 in
  "rank-500", which is not a full-catalog AUC), G2: B 0.644 [0.641, 0.648], A 0.616, C 0.599,
  hybrid 0.599, popularity 0.534, random 0.500. 61–79% of pairs are ties because an item is
  outside the 500-item list. On pairs where both items are ranked: B 0.605, A 0.586, C 0.566,
  hybrid 0.566.
- **Interactions to "useful"** (share of G2 users whose P@10 reaches 0.6 within 40
  interactions): B 0.684 [0.666, 0.703], hybrid 0.668, C 0.661, A 0.547, popularity 0.206,
  random 0.000.
- **Calibration.** *Predictive* (recommendation score `P(like)` vs the simulated user's true
  `P(like)`, G2): ECE B 0.152, C 0.150, hybrid 0.151; expected Brier B 0.246, C and hybrid
  0.234. On G1 the ECE is 0.308–0.321 for all three. None is well calibrated as a probability
  of a like. The facet-confidence ECE (G2: C 0.140, hybrid 0.144, B 0.154) compares a variance
  reduction share with a hit outcome. It is a heuristic and supports no claim about B vs C.
  The UI shows confidence as words, not as a percentage.

## Why B wins on accuracy

- **One likelihood for everything.** B folds swipes, strict pairs, both / neither and grid
  picks into a single Bradley–Terry / logistic posterior and recommends by its mean.
- **The simulator speaks B's language (threat 5).** Simulated answers are logistic in a latent
  utility, which is B's model family. Part of B's lead is surely that match. B's largest lead
  is on `position_biased` G2 users (+0.074), a misspecified type, so the match is not the
  whole story.
- **C pays for structure.** C splits the 24 slots across facets. The cost (B − C on G2) was
  0.078 in the first run, 0.019 in the second, 0.050 in the third and 0.034 in this run. The
  runs cannot say why it moves with the catalog.
- **The hybrid inherits C's ranking.** The hybrid recommends with C and uses B only to pick
  Stage-2 pairs. Better pair choices barely reach the final list.

## Tuning-split ablations (tuning users only)

Paired against `tune_base` (served defaults), same tuning users and replicates
([tuning/RESULTS.md](tuning/RESULTS.md), "Ablations"). At 90 users per family the 95% CI
half-widths of the B / C / hybrid comparisons are 0.007–0.048. The table holds 68 such
comparisons with no multiplicity correction, so a few nominal "detectable" effects are expected
by chance; the cluster CI (12 G2 seed clusters) is the stricter reading. The space runs use
each space's own clusters, medoids and map (bundle format 2, MLR-01).

- **C merge / prune.** The defaults (merge quantile 0.95, ≥ 2 likes, no like-share prune) were
  chosen on the first tuning run on the old catalog (ADR-0004). On this catalog:
  - Turning it off (`facet_prune_off`) costs C **−0.051 [−0.081, −0.021]** on G2 (cluster CI
    [−0.096, −0.011]) and −0.023 [−0.042, −0.005] on G1. It raises `noisy_20` profile facets
    from 1.37 to 4.37 (G2) and multi-mode recovery from 0.414 to 0.483 (G2, C, 30 users).
  - Tighter merging is no longer detectably better for C: `merge_q0.75` +0.016 [−0.007, 0.039]
    (C, G2; the hybrid +0.024 [0.002, 0.046], cluster CI [−0.008, 0.062]) and
    `like_share_0.5` +0.009 [−0.021, 0.039]. Both drop C's G2 recovery to about B's level
    (0.319 and 0.342 vs B 0.322).
  - `merge_q0.99` costs −0.026 [−0.041, −0.012]; `birth_q0.85` −0.022 [−0.043, −0.001].
  - The defaults stay: they remain a compromise between accuracy and facet recovery, and any
    change needs its own ADR-0004 amendment and a new evaluation run.
- **Exploration** is the largest effect, as in every run so far. At 0.1 instead of 0.5: B
  +0.095 [0.049, 0.142], C +0.103 [0.061, 0.146], hybrid +0.120 [0.078, 0.161] on G2, and
  each cluster CI excludes 0. At 0.9: −0.049 to −0.057. NDCG penalizes wildcard slots by
  construction, so a lower default also needs a diversity / discovery check. The default
  belongs to the API / UI.
- **Grid evidence.** ADR-0004's unary negatives (`grid_unary`) are not detectably different
  from the normalized pairwise rows on this catalog: C −0.005 [−0.027, 0.016], hybrid +0.001
  [−0.020, 0.021], B +0.014 [−0.012, 0.041] on G2 (the third run had +0.028 for C). It is no
  longer a candidate on this evidence.
- **Space (per-space geometry).** DINOv2 is worse for C (−0.130 [−0.169, −0.090], G2) and the
  hybrid (−0.118 [−0.157, −0.078]), and not detectably for B (−0.009 [−0.049, 0.034]).
  SigLIP 2 alone is indistinguishable from the hybrid space on G2 (B +0.007 [−0.042, 0.053],
  C +0.003 [−0.041, 0.047], hybrid +0.017 [−0.025, 0.058]); on G1 it is +0.043 to +0.046 over
  users, and only the hybrid's cluster CI ([0.000, 0.088]) does not include 0. The served
  hybrid space stays; it is defensible, not proven better. Linear CKA against the held-out
  CLIP space: SigLIP 2 0.864, hybrid 0.833, DINOv2 0.748.
- **PCA dimension and evidence weights.** None is detectable for C or the hybrid on G2.
  PCA 32 is +0.046 [0.000, 0.091] for B (cluster CI [−0.017, 0.112]); PCA 128 −0.001 for B and
  −0.035 [−0.073, 0.004] for C. Weights × 2: B +0.019 [−0.011, 0.050], C +0.011 [−0.025,
  0.049]. None is strong enough to change a default without a confirming run.

## Honest caveats

1. **C's fix was motivated by evaluation users.** The over-segmentation was found in the first
   evaluation run. The merge / prune values were chosen on tuning users, but the decision to
   add a merge / prune at all was not blind. Treat C and hybrid numbers as "after one round of
   review fixes", not as a pristine held-out test.
2. **The catalog changed between runs.** The third and fourth runs differ only in catalog
   (4,819 → 4,664 items, 717 items with a different photo, new clusters); the code hash is the
   same. The second and third runs differed in catalog and code. Comparisons across runs are
   descriptive.
3. **C under-segments.** Its facet count only loosely follows the number of hidden modes (388
   of 500 G2 `multimodal` sessions end with fewer facets than modes). C's mode-recovery lead is
   real but partial; the Evaluation page carries the same caveat. Phase 3.
4. **G3 is an upper bound.** G3 users are defined in the tested space itself. They are never
   the headline.
5. **Simulated users are not people.** The response model is logistic (threat 5), fatigue and
   drift are stylized, and position bias is one constant. The simulation can rank algorithms
   under stated assumptions. It cannot predict real save rates.
6. **The popularity baseline is a proxy** ("cluster-size density prior + centroid of likes";
   ABO has no sales data). It moved with every catalog change (G2 0.145 → 0.091 → 0.070), which
   shows how much it depends on the cluster structure.
7. **G2 depends on a second model** (CLIP B/32). CLIP and SigLIP 2 are related (CKA 0.864), so
   SigLIP-flavoured spaces get a small home advantage. G1 is the space-neutral check, with the
   same ordering.
8. **Users are clustered by taste seed.** The cluster CIs account for it. On G3 (12 clusters)
   they make B's lead over C and the hybrid inconclusive, and on G2 B's lead over C has a
   cluster CI that touches 0.
9. **The simulated schedule shows 4 grids; the product shows 1** (P2-COR-06). The 20 → 30 gain
   above includes 3 grids a real user would not see.
10. **Not yet measured:** the imputation sensitivity run (threat 3), calibration of pairwise
    `P(a ≻ b)`, and a per-stage ablation.
11. **Latency numbers are from a busy shared laptop** with 6 workers: `recommend` p50 / p95
    B 1.88 / 16.58 ms, C 4.08 / 38.62 ms, hybrid 4.07 / 39.05 ms. The bucket includes the
    500-item end-of-session call. Use these for relative comparison only. ADR-0006 budgets are
    checked by `packages/ml/benchmarks`.
12. **Most hyperparameters are still untuned *(Proposed)* defaults** (ADR-0004). The tuning
    studies changed only C's merge / prune.
13. **Facet labels are not evaluated.** The SigLIP 2 text-tower labels (UX2-03) name facets in
    the product; the simulation does not use them and never ranks with them.

## What would change with real users

- Answers are not logistic. Position bias, satisficing and "I'll know it when I see it" work
  against B's likelihood, although B leads most on the simulated position-biased users.
- Designers usually have several aesthetics. If editing facets ("mute this look", "more of
  this one") is the main way people use the product, C's mode recovery (0.486 vs 0.354 for G2
  multimodal users) may matter more than a 0.03 NDCG difference, which for those users is not
  even detectable (+0.018 [−0.005, 0.042]).
- The metrics to collect are the ones in ADR-0007 threat 6: time to first save, save rate,
  session length and profile edits. An A/B of B against the hybrid on those would settle the
  default; the simulation cannot.

## Recommendation: what to serve

- **Default ranking: `bayes_bt`.** It is the most accurate in G1 and G2 (G2 +0.036 over the
  hybrid, cluster CI [0.001, 0.085]), has the best pairwise accuracy and the cheapest
  `recommend` among the posterior strategies (p50 1.88 ms vs 4.07 ms). Calibration is not part
  of this argument: no strategy's `P(like)` is calibrated, and the facet-confidence ECE is a
  heuristic.
- **Profile and facet editing: C's facets** (`multifacet` / `hybrid`). They recover about 13
  points more of the hidden modes for G2 multimodal users, with the under-segmentation caveat
  above.
- **Phase 3 candidates, tuning split first:** a hybrid that ranks with B's posterior mean and
  uses C only for facets; a facet-count fix for C's under-segmentation, judged on accuracy and
  recovery together; a lower exploration default with a discovery criterion. Each needs a
  dated ADR-0004 amendment and a new `make eval` run (27 minutes on this machine).
- The served **space** stays hybrid.

## Provenance

- Evaluation numbers: `docs/eval/report.json` / `RESULTS.md` from `make eval` (checkpoint
  `data/derived/eval_runs/full-2f7020f4f619/tasks.jsonl`).
- Tuning numbers: `docs/eval/tuning/report.json` / `RESULTS.md` from `make eval-tuning`
  (checkpoint `data/derived/eval_runs/tuning-ab03446ee5d8/tasks.jsonl`).
- Session-level counts: `uv run --frozen tastegraph-eval analyze --checkpoint
  data/derived/eval_runs/full-2f7020f4f619 --out docs/eval/analysis.json` and
  `uv run --frozen tastegraph-eval analyze --checkpoint
  data/derived/eval_runs/tuning-ab03446ee5d8 --out docs/eval/tuning/analysis.json`
  (bootstrap over users, 10,000 resamples, seed 7). Identical final top 24, hybrid vs
  multifacet: G1 3,150 / 4,000, G2 3,636 / 4,500, G3 911 / 1,000 sessions; bayes_bt vs hybrid:
  0 in every family. The first run's counts are in `analysis_first_run.json` (checkpoint
  `full-637b1a79270e`), the third run's in `analysis_third_run.json` (checkpoint
  `full-ed63b8e90128`).
- The 95% CI half-width range of the tuning comparisons was computed from
  `docs/eval/tuning/report.json` (`ablations`, metric `ndcg@24`, all user types, G1 + G2,
  strategies B / C / hybrid).
- Earlier runs: the first (2026-12-29, config sha256 prefix `ea419d864fca`, checkpoint
  `full-637b1a79270e`, `total=2334.8s`) and the second (2026-12-30, code hash `804c0abe156f`,
  run key `d793bc4f2ef1`, `total=1286.3s`), both on `pv2-a9aca7b182b7`; the third (2026-12-30,
  code hash `05a465eefd34`, run key `ed63b8e90128`, `total=1688.1s`) on `pv2-23bd83d6c991`.
  Their reports were replaced; their headline numbers are kept in ADR-0007 "Results".
