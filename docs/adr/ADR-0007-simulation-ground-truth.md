# ADR-0007: Hidden-taste ground truth for simulated designers

- **Status:** Accepted for the design: ground-truth families, user types, response model,
  tuning/evaluation split and reporting rules. Numeric defaults marked *(Proposed)* are fixed on
  **tuning users** only in Phase 2. Changing any of them after evaluation users have been run
  requires a dated amendment to this ADR.
- **Date:** 2026-12-29
- **Revision (Phase 0 review, 2026-12-29, before any results exist):** G1 now uses raw utilities
  with a fixed threshold, a full-match relevant set and graded NDCG, instead of a percentile
  threshold and a top-5% set. Facet recovery uses per-facet precision@20 instead of Jaccard. Both
  earlier definitions were near-degenerate (see "Response model" and "Hidden relevance").

## Context

There are no real designers to test with, so the harness (`packages/eval`) uses simulated users
whose hidden taste is known (brief §2.4). The main risk is **circularity**: if hidden tastes are
directions in SigLIP 2 space, any strategy running in SigLIP 2 space is graded on its own geometry.
That inflates its scores and makes the SigLIP-vs-DINOv2-vs-hybrid comparison (ADR-0002)
meaningless. The frozen orchestrator decision is therefore:

- ground truth comes from **ABO metadata attributes** plus a **held-out third embedding model**;
- users defined in a strategy's own space are reported separately, as an **upper bound** only.

Facts from the Phase 0 survey ([abo_survey.md](../data/abo_survey.md), 8,546-item pool) that
shape the design:

- Attribute coverage (English): material 59.5% (68.4% in any language), standardized colour
  53.1%, curated aesthetic style **25.5%**, brand 96.1%. Only 77 brands exist, and the top 10
  cover 93.9%.
- 41.8% of items have ≥2 of {material bucket, colour, style}, and 75.6% have ≥1.
- Attribute values or combinations with ≥30 items: 9 materials, 13 colours, 7 styles, 12 brands,
  **42 visual pairs** and only **4 visual triples**.
- `material == "stone"` on Stone & Beam listings is a brand leak (459 pool items). It is treated
  as missing.

ADR-0004 fixes how the product *interprets* answers:

- "both" means both items are above the user's acceptance threshold, and "neither" means both
  are below it;
- skip is not evidence;
- dwell time is logged but not used in v1.

The simulated response model below generates answers with those same semantics, so that the
simulation does not reward a different reading of the UI.

## Options considered

1. **In-space users only** (hidden direction in the tested embedding). Rejected as headline: it
   is circular, as explained above. Kept as the upper-bound family G3.
2. **Metadata-attribute users only.** Interpretable and model-independent, but sparse (style
   25.5%), and some attributes are not visible in a photo. Kept as the primary family G1.
3. **Held-out-model users only** (CLIP B/32). Dense and visual, and supports text personas. But
   CLIP and SigLIP 2 are both image–text contrastive models trained on web data, so this family
   likely favours SigLIP 2 over DINOv2. Kept as family G2 and reported separately.
4. **Human-labelled taste sets** (for example a designer curating 10 sets). Best validity, but
   not available. Listed under "what I'd test with real designers".

Decision: **use all three families and report each separately.** No blended score hides which
family drives a result.

## Decision

### Ground-truth families

Every user has a hidden utility `u(i)` over the catalog. For the dense families (G2, G3) the
utilities are **standardized to z-scores over the catalog**, so that the response parameters mean
the same thing in both. G1 utilities are sparse (most items match nothing), so G1 uses raw
utilities with its own thresholds; z-scoring them would turn the few matches into a threshold
over noise (see "Response model").

**G1: attribute users (primary, cross-space).**

- An item's attribute tokens: the material bucket (9), standardized colour (grey/gray merged,
  "multi" dropped), curated style (10 buckets), brand line, and super-category. All come from the
  normalization in ADR-0001 and the survey.
- A *mode* is 1–2 visual constraints sampled from the measured feasible set: single values or
  pairs with ≥30 items. Triples are not used, because only 4 are feasible. Optionally a mode adds
  one soft brand-line or super-category preference.
- `u_mode(i) = Σ_a w_a · 1[token_a(i) matches]`, with weights `w ~ Dirichlet(1)` over the
  mode's tokens (so `u_mode ∈ [0, 1]`, and 1 means every token matches). On top of that comes an
  optional disliked token with weight −0.5 *(Proposed)*. `u(i) = max_m u_mode(i)` minus the
  disliked-token penalty. There is **no per-item noise term** in G1: an unobservable per-item term
  would decide most responses for non-matching items, and no strategy could learn it.
- **Missing attributes count as no match (0), not as a dislike.** This is the primary analysis.
  As a sensitivity analysis, missing material/colour/style values are imputed by zero-shot
  CLIP B/32 prompts with a confidence margin, and results are reported both ways.
- Super-category is never the *only* constraint. "Likes rugs" can be learned from a category
  label alone, which is not aesthetic learning.

**G2: held-out-model users (dense, visual).** These use `laion/CLIP-ViT-B-32-laion2B-s34B-b79K`
(ADR-0002), 512-d, L2-normalized. No strategy ever runs in this space.

- *Visual unimodal:* the taste direction `t` is the normalized mean of 3 seed items drawn from
  one random CLIP-space k-means cluster, plus Gaussian jitter. Then `u(i) = cos(e_i, t)`.
- *Text persona:* `t` is the CLIP **text** embedding of a persona prompt. The bank has 40
  prompts, written once before any results exist, for example "a mid-century modern walnut
  lounge chair" or "a chunky boucle sofa in cream". The prompts are split 20/20 between tuning
  and evaluation, and are committed in `packages/eval`. Raw text–image cosines are small, so the
  per-user z-scoring above is what makes them usable.

**G3: in-space users (upper bound only).** These use the same generators as G2, but inside the
tested strategy's own space (SigLIP 2, DINOv2 or hybrid). Results are labelled
"upper bound (in-space)" and never appear in headline tables or in PROPOSAL_NOTES.

### User types (brief §2.4)

These are base taste shapes × behaviour modifiers. Every combination below is generated in G1
and G2, and also in G3 where applicable.

| Type | Definition |
|---|---|
| Unimodal | 1 mode. |
| Multi-modal | 2–3 modes; `u(i) = max_m u_m(i)` (an OR-taste, so the average of the modes is *not* liked). Modes must be separated: in G1 they share no constraint token; in G2 the cosine between mode directions is < 0.5 *(Proposed)*. |
| Text persona | G2 text-tower directions (above), unimodal or a 2-persona mixture. |
| Noisy | After the response is drawn, it is flipped with probability ε ∈ {0.05, 0.10, 0.20}. |
| Fatigued | `ε_t = ε₀ + (ε_max − ε₀)(1 − e^(−t/κ))`, with ε₀ = 0.05, ε_max = 0.30 and κ = 20 interactions *(Proposed)*; the temperature `T` rises in the same way. |
| Drifting | At `t_d ~ U{15..25}` the utility becomes `(1−λ) u_A + λ u_B`, with λ = 0.7 *(Proposed)*, toward a fresh mode B. Metrics after `t_d` are scored against the new utility. |
| Position-biased (robustness) | In pair mode, the left item gets a bias of `+0.2/T` added to its logit *(Proposed)*. This deliberately misspecifies the response relative to model B's likelihood. |

### Response model (probabilistic, logistic on true utility)

Let `p_i = σ((u_i − τ) / T)`. τ (the acceptance threshold) and `T` (the temperature) depend on
the family:

| Family | Utility scale | τ | T | Like-probability of a random item |
|---|---|---|---|---|
| G1 (attributes) | raw `u ∈ [−0.5, 1]` | **0.5** *(Proposed)*: at least half of a mode's weight must match | **0.1** *(Proposed)* | A non-matching item gets `σ(−5) ≈ 0.007` (arithmetic from the formula), and a full mode match gets `σ(5) ≈ 0.993`. The expected rate for a random item is therefore about the fraction of the catalog that matches a mode at least half-way. That fraction is measured per user and reported (**TBD, Phase 2**). |
| G2 / G3 (dense) | per-user z-score | per-user 85th percentile *(Proposed)* | 0.5 z-units *(Proposed)* | 15% of items lie above τ by construction. The realised rate under `T` is measured and reported per family (**TBD, Phase 2**). |

The percentile threshold is used only for the dense families. In G1 a percentile τ would mark
~15% of items as liked when only ~0.5% (30 of 6,440; 0.7% of the 4,447-item bundle) need to match a mode, so most "likes" would
be noise.

- **Swipe:** like with probability `p_i`, otherwise dislike. *Skip* happens with probability
  `s · (1 − |2p_i − 1|)`, where s = 0.15 *(Proposed)*, so users skip mostly items they are unsure
  about.
- **Pair (l, r):** draw `L_l ~ Bern(p_l)` and `L_r ~ Bern(p_r)`.
  - If exactly one is liked, choose it.
  - If both are liked: answer "both" with probability β_both = 0.5 *(Proposed)*, otherwise make a
    Bradley–Terry choice with probability `σ((u_l − u_r)/T)`.
  - If neither is liked: answer "neither" with probability β_neither = 0.7 *(Proposed)*, otherwise
    make the BT choice.
  - These semantics match ADR-0004's reading of both/neither.
- **Grid (3×3):** each item is picked independently with probability `p_i`. If more than 4 are
  picked *(Proposed)*, keep the 4 with the highest sampled utility. A zero-pick grid is valid.
- **Feed:** like or dislike as for a swipe; *save* with probability `p_i²`.
- **Dwell:** not simulated. The product does not use it (ADR-0004), and inventing a dwell model
  would only add unverifiable assumptions.
- **Common random numbers:** base Bernoulli draws are keyed by `(user_seed, item_id)` and
  `(user_seed, sorted pair)`. Noise flips are keyed by `(user_seed, t)`. Different strategies
  showing the same item to the same user therefore get the same answer, which reduces the
  variance of paired comparisons.

### Hidden relevance for metrics

- **Relevant set, G1:** the items that satisfy **every constraint of some mode**
  (`u_mode(i) = 1`), with no disliked token. A G1 user is accepted only if this set has at least
  30 items; otherwise it is resampled, and resampling counts are reported. The relevant-set size
  `|R|` varies per user and is reported as a distribution (**TBD, Phase 2**).
- **Relevant set, G2 / G3:** the top **5%** of the catalog by `u` *(Proposed)*, which is ~322
  items at 6,440 (222 at the 4,447-item Phase 3 bundle; P4-ML-10).
- **NDCG@10 gains, G1:** graded by matched weight: 3 for a full mode match (`u = 1`), 1 for a
  partial match (`0.5 ≤ u < 1`), 0 otherwise.
- **NDCG@10 gains, G2 / G3:** 3 / 2 / 1 for the top 1% / 2.5% / 5%.
- **Facet recovery (multi-modal users):** measured by *precision*, not by Jaccard. Jaccard
  between a few representative thumbnails and hundreds of mode items is capped near zero: with 8
  representatives and ~160 mode items, the maximum is 8/160 = 0.05. Instead:
  - For each strategy facet `f`, `top_n(f)` is the first `n = 20` items of
    `recommend(state, 500, diversity=0)` whose `facet_id == f`, padded as misses if fewer exist.
    `n` is the same for every facet and strategy.
  - A strategy without facets (random, popularity, rocchio_mmr, bayes_bt) is one facet: its
    top 20. It can therefore recover at most one mode, which is the honest comparison.
  - `prec(f, m) = |top_n(f) ∩ R_m| / n`, where `R_m` is mode `m`'s relevant set (G1: full
    matches of `m`; G2: top 5% by `u_m`).
  - Facets are matched to modes with Hungarian matching on `prec`. A mode counts as recovered at
    `prec ≥ θ = 0.5` *(Proposed, fixed before any evaluation run)*.
  - The report gives the recovered fraction of modes and the mean matched precision.
- **Interactions-to-threshold:** reported at P@10 ≥ 0.6 (brief) and also at 0.4, because the
  ranking of strategies can depend on the threshold.

### Tuning vs evaluation split (no leakage)

- **User seeds:** `numpy.random.SeedSequence(20261229).spawn(2)` gives two independent streams,
  `[0]` = tuning and `[1]` = evaluation. A user's seed fixes its family, type, modes, persona and
  response draws.
- **G1 feasible constraint sets:** split 50/50 by a stable hash of the canonical token string, so
  evaluation users have taste modes never seen in tuning.
- **G2:** the persona prompts are split 20/20. Visual seed clusters are split by k-means cluster
  id (even ids for tuning, odd for evaluation).
- **What is tuned, on tuning users only:** PCA dimension, priors, exploration rate, hybrid `w`,
  DINOv2 pooling (ADR-0002/0004), and the *(Proposed)* response defaults above, so that baseline
  like-rates stay reasonable.
- **Evaluation users** run once per frozen config: ≥50 users per type × ≥5 seeds, budgets of
  5/10/20/30/40 interactions, and 95% CIs from a percentile bootstrap over users (10,000
  resamples, fixed seed). Differences between strategies are reported as **paired** bootstrap
  CIs, because every strategy faces the same users.
- `report.json` records the split hashes and the config hash, so a reader can verify that the
  evaluation config was frozen before evaluation users were run (split hashes implemented
  2026-12-30, see the amendment below).

## Consequences

- The SigLIP-vs-DINOv2 comparison is fair under G1 and only mildly biased under G2.
- Results always come in three blocks (G1, G2, G3). A strategy that wins only in G3 is reported
  as "wins only on its own geometry".
- Each simulated user is a JSON-serializable spec (family, type, modes, seed). Single users can
  therefore be replayed in the Lab page.
- Cost: G2 needs CLIP B/32 embeddings of the whole catalog (offline, 512-d) and 40 text
  embeddings. The image-embedding time is TBD (ADR-0002, Phase 1).

## Threats to validity (repeated in EVALUATION.md)

1. **G2 favours SigLIP 2.** CLIP and SigLIP 2 are both web-scale image–text contrastive models,
   so their similarity structures are correlated. A SigLIP 2 advantage that shows up in G2 but
   not in G1 should be read as model kinship, not better taste learning. Phase 2 reports the
   linear CKA between each tested space and CLIP space to quantify this.
2. **G1 attributes may be invisible or noisy.**
   - Some attributes cannot be reliably seen in a 256 px photo (polyester vs cotton), and the
     metadata contains errors (the stone leak, style strings that are sub-types).
   - Phase 2 reports a linear-probe accuracy per attribute from each embedding. Attributes near
     chance in *all* spaces are dropped from G1, and the threshold is reported.
   - G1 scores have a ceiling below 1 that is not a strategy failure.
3. **Missing ≠ disliked.** Treating a missing attribute as no match makes items with complete
   metadata over-represented in relevant sets. Completeness may correlate with brand or photo
   style. The imputation sensitivity run bounds this effect.
4. **Brand confound.** Private-label lines share photo style (backgrounds, lighting), so a
   brand-heavy taste can be learned from photography rather than design. Brand is therefore only
   a soft secondary token, never a mode's only constraint.
5. **Response-model match with model B.** The simulated response is logistic, which is the same
   family as model B's likelihood. That favours B. The position-biased and fatigued variants,
   and the "both"/"neither" mechanics that are not BT ties, partly misspecify it. Results on
   those types are the honest check.
6. **Humans are not logistic.** Real designers anchor, learn their own taste while browsing,
   react to photo quality, and get bored non-stationarily. Simulation ranks algorithms; it does
   not predict real engagement. Real-user A/B metrics (time-to-first-save, save rate, session
   length, profile edits) are proposed in EVALUATION.md.
7. **Threshold sensitivity.** Interactions-to-threshold depends on τ, the relevance definitions
   (G1 full-match set; G2/G3 5% cut), the facet-recovery θ and the P@10 target. Two targets are reported, and the defaults are frozen before evaluation.
8. **Harness overfitting.** This ADR is written before any strategy B/C results exist, and acts
   as a pre-registration. Any later change gets a dated amendment, and the old results are kept.

## Measurements

Real outcomes available on Day 1 come from the metadata survey:

```bash
python3 -I scripts/survey/abo_survey.py data/raw/abo/listings/metadata \
    --out docs/data/abo_survey_output.json
python3 -I scripts/survey/stone_material_leak.py data/raw/abo/listings/metadata
```

| Feasibility check (8,546-item pool) | Result |
|---|---:|
| Items with ≥1 visual attribute | 6,463 (75.6%) |
| Items with ≥2 of material/colour/style | 3,572 (41.8%) |
| Curated style coverage | 25.5% |
| Feasible single values (≥30 items): material / colour / style / brand | 9 / 13 / 7 / 12 |
| Feasible visual pairs / triples (≥30 items) | 42 / 4 |
| Largest feasible pair | colour=brown & material=wood (344) |
| Stone & Beam material leak (dropped as missing) | 459 pool items; across ABO, 750 of the 757 listings with `material == "stone"` |

The following were **TBD (Phase 2)** and are now measured in "Results" below, except
like-rate calibration on tuning users (**not run in Phase 3; rule L of the Phase 5 amendment**):

- the per-family realized like-rate of a random item, and the G1 relevant-set size distribution;
- like-rate calibration on tuning users;
- the number of G1 users that had to be resampled;
- the per-attribute linear-probe accuracies;
- the CKA between the tested spaces and CLIP space;
- every strategy metric.

## Implementation (Phase 2, `packages/eval`)

Dated 2026-12-29. This is how the decision above is implemented, written down before any
evaluation-user run on the real bundle. Code: `tastegraph_eval` (`users`, `responses`,
`session`, `metrics`, `stats`, `runner`). Config: `packages/eval/configs/full.toml`. Report
format: [docs/eval/SCHEMA.md](../eval/SCHEMA.md). Where the ADR left a choice open, the choice
made is listed here. None of these choices changes a *(Proposed)* default above.

- **Ground-truth inputs come from the eval bundle** (`tastegraph_eval.bundle`, format v1):
  three served spaces, the held-out CLIP B/32 image embeddings, k-medoids clusters,
  normalized attributes and, optionally, CLIP text embeddings of the 40 committed persona
  prompts (`configs/personas.toml`). `EvalBundle.catalog_view` refuses to build a strategy view
  over the held-out space.
- **Session protocol = the product schedule.**
  - The schedule is 10 swipes, 12 pairs, 4 grids of 3×3 and 14 feed cards, i.e. 40
    interactions, with checkpoints at 5/10/20/30/40.
  - Every selection is served with `serve_selection`, the API path that applies the `served`
    event. Answers go through `update`.
  - Measurement uses `recommend(state, n, diversity=0)` and `profile`, and the returned state
    is discarded. No strategy internals are read.
- **Interactions** count answered swipes, pairs, grids and feed cards, one each. Skips count
  as interactions, because the user spent the turn.
- **NDCG ideal set.** Every strategy excludes already-seen items from `recommend` by product
  design, so the ideal DCG at a checkpoint is computed over items *not yet seen in that
  session*. Without this, a strategy that shows the user the right items is penalized for having
  shown them; with a 300-item synthetic catalog, NDCG fell with more interactions for that
  reason alone. Precision@K is the plain fraction of relevant items in the top K.
- **G1 details.**
  - Tokens are material bucket, colour (`gray` → `grey`; `multi` dropped) and curated style.
    The Stone & Beam `material == "stone"` leak is treated as missing.
  - Feasible sets are single tokens and cross-field pairs with ≥ `g1_min_support` (30) items,
    split by the parity of a BLAKE2b hash of the canonical string.
  - A disliked token (weight −0.5) is drawn with probability 0.3, from feasible single tokens
    that no mode uses.
  - The optional soft brand / super-category token is **not used**, so a mode is purely visual.
  - A drifting user's relevant set after `t_d` is the new mode's full matches. The
    utility after `t_d` is the λ-mix.
- **G2 / G3 details.**
  - Seed clusters come from k-means (k = 24, fixed seed) in the family's own space: CLIP for
    G2 and the tested space for G3. Even cluster ids are tuning clusters, odd ids are
    evaluation clusters.
  - A mode is `unit(unit(mean of 3 seed items) + 0.3 · random unit vector)`.
  - Multi-modal modes must have pairwise cosine < 0.5, retried up to 200 times.
  - Text-persona users use 1 prompt, or a 2-prompt mixture with probability 0.5.
- **Behaviour details.**
  - Fatigue raises `T` linearly in `(1 − e^(−t/κ))`, up to 2× at saturation.
  - Grid noise flips each cell independently, keyed by `(t, cell)`.
  - Skips are never flipped.
  - The position bias is added to the left item's like-logit and to the Bradley–Terry choice
    logit.
- **Replicates.** "≥ 5 seeds" means 5 replicates per user. The hidden taste is fixed, while the
  response draws and the strategy seed change. Replicates are averaged per user before the
  bootstrap over users, so CIs reflect the spread across designers. Curves use ≤ 1,000
  bootstrap resamples; headline metrics and paired comparisons use 10,000.
- **Facet recovery and calibration.**
  - Facets are the `facet_id` groups of `recommend(state, 500, 0)`. A strategy that sets no
    facet id is one facet.
  - Confidence calibration uses `profile().facets[*].confidence`. The outcome is "this facet's
    top-20 has precision ≥ θ = 0.5 against some hidden mode". It is pooled over sessions into
    10-bin reliability tables and ECE.
- **Pairwise accuracy** (the brief's held-out pairs AUC) uses 200 pairs of items unseen in the
  session, half of them containing a relevant item, scored by rank in the 500-item
  recommendation. Unranked items tie, and ties count 0.5.
- **Intra-list distance** is measured in the held-out CLIP space, so diversity is comparable
  across tested spaces.
- **Space kinship** (threat 1) is reported as linear CKA between each tested space and the CLIP
  space, on 2,000 items.
- **Attribute linear probes (threat 2)** are implemented (`metrics.linear_probe`, 5-fold) and
  reported per space; see Results. The imputation sensitivity run (threat 3) was implemented in
  Phase 3 (`[users] g1_impute = "knn"`, `imputation.toml`); see the fifth run's Results.
  - **Deviation from the plan above.** Missing values are imputed by a 10-NN majority vote in
    the held-out CLIP space, not by zero-shot CLIP prompts with a confidence margin.
  - The bundle stores no text-tower prompt scores, and the kNN vote needs no extra model run.
    It also uses the same held-out space as G2, so the imputation never sees the tested spaces.
  - The cost: neighbours share visual style, so an imputed value is a visual guess, not a
    caption.
- **Resumable runs** (added 2026-12-29 after a machine crash lost an unfinished run): each
  finished task is appended to a JSONL checkpoint keyed by a hash of the simulation inputs
  (config, bundle and code), workers default to `min(6, cpus − 1)`, and task submission pauses
  above a 1-minute load average of 16 (`docs/eval/README.md`). None of this changes a number.

### Amendment 2026-12-29: evaluation-user count (power check)

Before the first full run, `users.users_per_type` in `full.toml` went from 50 to **100** for the
main run (5 replicates unchanged; ablation runs unchanged). Basis: a 100-task probe of the same
plan (`--limit 100`) gave per-user SDs of paired NDCG@24 differences of 0.08–0.36 and a
throughput of 4.47 tasks/s on 6 workers. At 100 users per type, the pooled G2 minimum detectable
difference (80% power, α = 0.05) is about 0.023–0.034, and the run fits the 2 h budget. The probe
ran on evaluation users; only its variance and throughput were used, never its means. No
strategy, hyperparameter, response default, relevance definition or gate changed. Reasoning in
[docs/eval/ANALYSIS.md](../eval/ANALYSIS.md#what-was-run) (evaluation-user counts).

### Amendment 2026-12-30: tuning split, reporting fixes (Phase 2 review)

Written before the second evaluation-user run. No gate, response default, relevance definition
or user population changed; the gate block of `full.toml` is identical to the one in the first
run's report (config sha256 prefix `ea419d864fca`), so the config hash changes only because the
ablation runs left the file.

- **Ablations moved to the tuning split (MLR-02).** The first run's ablations (space, PCA,
  exploration) ran on *evaluation* users, so they cannot choose a default. They now live in
  `packages/eval/configs/tuning.toml` (`split = "tuning"`, 30 users per type, 2 replicates,
  G1 + G2, unimodal / multimodal / noisy_20), together with evidence-weight, grid and facet
  runs; `full.toml` keeps only `main`. A run with `reference = "<run>"` is reported as a paired
  difference against that run on common users and replicates (`ablations` in `report.json`).
  Runs can override strategy hyperparameters (`[runs.params.<strategy>]`), which is how the
  tuning study varies them. The first defaults chosen this way are C's merge / prune values
  (ADR-0004 amendment 2026-12-30).
- **The simulated schedule has 4 grids; the product has 1 (P2-COR-06).** The session protocol
  above says "the product schedule". The API's default `stage_targets` is
  `swipe=10,pair=12,grid=1`, so a real user reaches the feed after one grid. The simulation
  keeps 4 grids (14 feed cards): changing it after evaluation users have run would break the
  pre-registration, and the per-stage effect is untested. Results describe the 4-grid
  schedule.
- **Provenance in the report (MLR-06, MLR-15).** `report.json` now records `git_dirty`,
  `code_hash`, `run_key` and `split_hashes` (SHA-256 of each family's tuning and evaluation
  populations: G1 feasible sets, seed clusters, personas), as this ADR required.
- **Statistics (MLR-08, MLR-09).** Pooled comparisons, gates and ablations also report a
  two-stage *taste-group cluster* bootstrap CI (resample hidden-taste seeds, then users), since
  users built from one G1 constraint set, seed cluster or persona prompt are not independent.
  Per-type comparisons carry Holm-adjusted p-values over the types of one family; gates carry a
  Holm p over the gate family. Very small p-values print as `<1e-4`.
- **Shared held-out pairs (MLR-11).** All strategies of a task are now scored on the same 200
  held-out pairs (items unseen by every strategy). The report adds the tie fraction and a
  ranked-only accuracy; the 0.5-for-ties number is labelled "rank-500 pairwise accuracy", not
  AUC.
- **Calibration (MLR-12).** The facet-confidence ECE compares a variance-reduction share with a
  hit outcome; it is kept but labelled a heuristic. A *predictive* calibration is added for
  strategies whose recommendation score is `P(like)` (`bayes_bt`, `multifacet`, `hybrid`):
  score vs the simulated user's true `P(like)`, ECE and expected Brier.
- **Facet recovery (MLR-10, MLR-14).** A strategy's wildcard recommendations (no `facet_id`)
  are no longer counted as one more facet when the strategy sets facet ids. Facet recovery is
  reported for all users with ≥ 2 hidden modes; `tastegraph-eval analyze` also splits out the
  `multimodal` type alone, and docs must say which population they quote. Over-segmentation
  (profile facets minus hidden modes) is reported per cell.
- **Determinism (MLR-07).** Session rows round confidences to 9 digits, and a fresh-process
  test checks byte-identical rows.

### Amendment 2026-12-30 (Phase 3): pre-registered served-default decision

Written on 2026-12-30 at 04:28 CET, **before** any Phase 3 run on evaluation users and before
the hybrid v2 code exists. The last evaluation-split run is the fourth full run below
(run key `2f7020f4f619`). Nothing in this amendment may be changed after the fifth full run
starts; a later change needs a new dated amendment, and the result under this rule is still
reported.

**What changes before the fifth run (all chosen without evaluation users).**

- The strategy registered as `hybrid` is replaced by *hybrid v2* under the same name. v2 ranks
  with `bayes_bt`'s global posterior and takes its facets, profile and slot allocation from
  `multifacet`. Its hyperparameters are chosen on the tuning split only (`make eval-tuning`).
  The fourth run's `hybrid` numbers stay recorded as the previous run.
- C's facet count gets a penalised split / merge criterion (MLR-04 residual). Its penalty is
  chosen on the tuning split only.
- The visible near-duplicate threshold (UX2-17) may change the catalog. If it does, the bundle
  is regenerated before both the tuning run and the fifth run. The comparison with the fourth
  run is then confounded by the catalog, and the reports must say so.
- No gate, response default, relevance definition, user population, schedule, budget or
  bootstrap setting changes. `full.toml`'s gate block stays as it is.

**Decision rule for the served default strategy (applied mechanically to the fifth run).**

hybrid v2 is the served default **iff both** of these hold on the evaluation split (fifth full
run, `make eval`, run `main`, hybrid space, budget 40):

1. **Non-inferiority on ranking.** G2 NDCG@24 (`hybrid − bayes_bt`) has a paired 95% CI lower
   bound **> −0.01**. The non-inferiority margin is 0.01.
   - The CI is the user-level paired percentile bootstrap: 10,000 resamples, seed 7, all G2
     user types pooled. It is the `comparisons` row `strategy = hybrid`,
     `baseline = bayes_bt`, `family = g2_heldout`, `user_type = all`, `metric = ndcg@24`,
     `budget = 40` in `report.json`, which is the same row RESULTS.md prints.
   - The taste-group cluster CI is reported next to it but does not enter the rule.
2. **Facet recovery at least as good as B's.** The mean recovered-mode fraction of `hybrid` on
   G2 `multimodal`-type users is **≥** that of `bayes_bt`.
   - This is the `multimodal_type_only.mean` of the run-`main`, `g2_heldout` rows of
     `tastegraph-eval analyze` (`docs/eval/analysis.json`), compared as point estimates.

Otherwise **`bayes_bt` is the served default**, and hybrid v2 stays available in Lab mode and
through `PUT …/strategy`.

**Exploration default (decided on the tuning split only, before the fifth run).**

- **Current default:** `tastegraph_ml.ledger.DEFAULT_EXPLORATION = 0.5`.
- **Candidates:** 0.1 and 0.3. The Phase 3 tuning config runs `explore_0.1` and `explore_0.3`
  against `tune_base` (0.5). Users, replicates and types are those of `tuning.toml`.
- **Rule.** Consider each candidate `e` that meets all three conditions below for **both**
  `bayes_bt` and `hybrid` (v2). Both are tested because the served strategy is only known
  after the fifth run.
  - (a) The G2 NDCG@24 ablation difference (`e − 0.5`, `ablations` row in
    `docs/eval/tuning/report.json`) has a paired 95% CI lower bound > 0.
  - (b) G2 `multimodal`-type facet recovery at `e` (tuning `analysis.json`) is at least the
    value at 0.5 minus 0.05.
  - (c) G2 ILD@24 at `e` (tuning `report.json` cells, user type `all`) is at least 0.9 times
    the value at 0.5.
- **Outcome.** The default becomes the qualifying `e` with the larger mean G2 NDCG@24
  difference, averaged over the two strategies. If no candidate qualifies, the default stays
  0.5.
- **Scope.** The chosen default applies to every strategy. The fifth run therefore measures the
  configuration that is served. It is applied in `tastegraph_ml` (the single source of the
  default) and recorded in `docs/DECISIONS_LOG.md`.

**Also reported in the fifth run, outside the rule:** the ADR-0007 threat-3 imputation
sensitivity run (missing attributes imputed instead of treated as no match, G1 only), and every
per-type comparison.

### Amendment 2026-12-30 (Phase 5): pre-registration of the Phase 5 tuning and evaluation runs

Written on 2026-12-30, **before** any Phase 5 run, tuning or evaluation, and before the revised
catalog (QA3-X01 / QA3-X02 / UX4-01) exists. No Phase 5 number has been seen. It governs the
Phase 5 `make eval-tuning` run (`packages/eval/configs/tuning.toml`) and the Phase 5 `make eval`
run (`packages/eval/configs/full.toml`), both on the revised catalog. It answers the Phase 4
review findings COR-04 / P4-ML-06, P4-ML-01, P4-ML-02, P4-ML-03, P4-ML-04, P4-ML-07, P4-ML-09
and P3-INT-06. Nothing below may change after the Phase 5 tuning run starts. A later change
needs a new dated amendment, and the result under this one is still reported.

**Commit protocol (P4-ML-09).**

1. This amendment, both configs and the harness code are committed on their own, before the
   tuning run. The commit message carries the SHA-256 of this section.
2. The tuning run starts from that commit with a clean working tree. `tastegraph-eval run` now
   refuses a non-preliminary config on a dirty tree unless `--allow-dirty` is passed.
3. The defaults that the rules below select are committed on their own, before the evaluation
   run, together with the tuning report that selected them. Then the evaluation run starts
   from that commit with a clean tree.
4. A re-run of either config at its commit gives the same rows byte for byte (MLR-07). In
   Phase 5, every tuning run pins its exploration with a `set_exploration` event, so all runs
   key their RNG the same way, and no run is compared with a result from other code.

#### 1. Measurement changes (both configs)

- **Schedule = the product (P4-ML-01, P2-COR-06).** 10 swipes, 12 pairs, **1** grid, then 17
  feed cards (40 interactions). The API's `stage_targets` are `swipe=10,pair=12,grid=1`.
  Checkpoints are at 5, 10, 15, 20, 23, 30 and 40.
- **Headline budget = 23 (P4-ML-01).** Why 23:
  - The product opens its recommendations page after Stage 3. That is after exactly
    10 + 12 + 1 = 23 answers, for every user who reaches recommendations.
  - Feed answers after that are optional, and with no real users their number is unknown.
  - 40 described a schedule the product does not serve (4 grids).

  Cell `metrics`, every gate, every ablation, every per-type comparison and both decision rules
  below are read at 23. The other budgets are reported, never hidden:
  - Pooled (`all`) paired comparisons at every budget give the learning curve of every
    difference. RESULTS.md prints it as "Learning curve of the paired differences", which
    shows where A (rocchio_mmr) leads early.
  - Budget 20 is the brief's "P@10 at 20 interactions".
  - Budget 40 is the end of the schedule.
  - The tuning config reports pooled comparisons at 10, 23 and 40.
- **Served diversity (COR-04 / P4-ML-06).**
  - Every checkpoint list is `recommend(state, 24, 0.3)`.
    `tastegraph_ml.defaults.DEFAULT_DIVERSITY` is the one constant behind the API route
    default, the web client and `measure_diversity`.
  - The diversity-0 list is kept as a secondary curve, `<metric>|div=0`.
  - Facet recovery and pairwise accuracy still use `recommend(state, 500, 0)`, because they
    score the ranking, not the page.
  - Latency `recommend` samples are taken at 0.3.
- **Category confound (P4-ML-02).** Every checkpoint also records three references:
  - the within-category precision lift `catadj_precision@K`;
  - the **category oracle**: the expected NDCG / precision of the best ranking that uses only
    an item's category and the hidden relevance;
  - the **liked-category ranker**: unseen items ranked by how often this session's answers were
    positive about their category.

  Every strategy is compared with both references on the same sessions (`comparisons` rows with
  `baseline` `category_oracle` / `liked_category`). Each user's relevant-set concentration in
  one category is reported (`relevant_top_category_share_median`).

  **The G2 construction is not changed.** This ADR bans a super-category as a G1 mode's *only*
  constraint. A G2 taste is a visual direction, not a category constraint, so the ban does not
  apply. The concentration is now a measured threat (threat 9 below), not a banned
  construction. A cross-category seed variant would redefine the population, so it is not
  adopted.
- **Statistics (P4-ML-07).**
  - Every comparison and ablation row, per-type rows included, carries the taste-group cluster
    CI.
  - `dense_kmeans_k` goes from 24 to **48**, so G2 has up to 24 evaluation seed clusters (12
    before) and G3 up to 24. Clusters under 3 items are dropped.
  - The multi-membership group key for multimodal users is not implemented, so a multimodal
    user still counts in its first mode's group. The cluster CIs of multimodal rows are
    therefore still somewhat anti-conservative. The reports must say so.
- **Fresh evaluation users (P3-INT-06).**
  - `users.evaluation_salt = 5` is appended to every evaluation user's seed spawn key.
  - Tuning users are unchanged.
  - The evaluation taste pool is unchanged: the G1 parity split, the odd k-means seed clusters
    and the 20 evaluation persona prompts.
- **Unchanged.**
  - The response model and every *(Proposed)* response default (except under rule L).
  - The relevance definitions, the bootstrap settings, users per type (100 evaluation, 30
    tuning) and replicates (5 / 2).
  - The 9 Phase 2 gates. They are now read at budget 23.

**Threat 9 (added): category confound.** In a furniture catalog, visual k-means clusters and
CLIP text personas are partly product categories. A G2 taste is therefore partly "likes lamps",
which a category label alone can learn. G2 numbers are read against the category references
above. A strategy whose lead disappears against the liked-category ranker has learned category,
not taste.

#### 2. Tuning grid (tuning split only, `tuning.toml`)

Every run except `tune_base` changes one setting and is compared, on the same users and
replicates, with `tune_base`. `tune_base` is the served configuration: the hybrid space, the
bundle PCA, `grid_pairwise` on, C's prune on, exploration 0.3. The re-mixed `w` runs are
compared with `space_hybrid_w0.5`. Users are G1 + G2 tuning users of types unimodal,
multimodal and noisy_20, 30 per type, with 2 replicates.

| Strategy | Settings varied (one at a time) |
|---|---|
| A `rocchio_mmr` (P4-ML-03: never tuned before) | exploration 0.1 / 0.5 / 0.9; `gamma` 0.1 / 0.5 (default 0.25); `prior_mass` 0.5 / 2 (1); `pair_weight_total` 0.5 / 2 (1); evidence weights ×2; space siglip2 / dinov2 / hybrid w 0.25 / 0.5 / 0.75 |
| B `bayes_bt` | exploration 0.1 / 0.5 / 0.9; `prior_var_w` 1 / 16 (4); PCA 32 / 128 (64); `grid_pairwise` off; evidence weights ×2; same spaces |
| C `multifacet` | exploration; `prior_var_w`; PCA; `grid_pairwise`; weights ×2; spaces; merge / prune off; `merge_quantile` 0.75 / 0.99 (0.95); `min_like_share` 0.5 (0); `birth_quantile` 0.85; `facet_penalty` 1.75 (0) |
| hybrid v2 | everything B and C get (its B and C parameter blocks move together); `facet_blend` 0 (0.5); `facet_selection` false (true) |

A gets 7 runs on its own hyperparameters (the evidence weights included) and B gets 6.
Both also get the 3 exploration runs and the 5 space runs, so A has 15 runs and B has 14
(P4-ML-03). C has 20, because its segmentation parameters are also in the grid (rule C).

#### 3. Rules for the defaults (tuning report, budget 23, applied mechanically)

Notation: Δ is the `ablations` row `run − reference` with `user_type = all` at budget 23.
"Improves" means the Δ paired 95% CI lower bound is above 0. "Non-inferior" means it is above
−0.01, the Phase 3 margin. Facet recovery is the `multimodal_type_only.mean` of
`tastegraph-eval analyze` on the tuning checkpoint, measured at session end. Each rule compares
its candidates with `tune_base` alone. Interactions between adopted changes are not tested;
the evaluation run measures their combination, and the reports must say so.

- **Rule L: like-rate calibration (ADR-0007, P4-ML-04).** For each family, `tune_base`'s
  realized swipe like-rate (`like_rate_checks`) must lie in **[0.10, 0.60]** for the
  `unimodal` and `multimodal` types.
  - *Why this band:* below 0.10, a 10-swipe Stage 1 yields about one like, which is too little
    positive evidence for any learner. Above 0.60, a like carries little information. The band
    is a design choice, not a measurement.
  - *If a family is outside the band:* move its threshold one step toward the band. That is
    `dense_tau_percentile` ±5 for G2 / G3 and `g1_tau` ±0.1 for G1. Then re-run the whole
    tuning study once, and apply the other rules to the re-run.
  - *If it is still outside:* keep the original response defaults and report the miss as a
    limitation.
- **Rule E: exploration, per strategy (P4-ML-03).** For strategy *s* and candidate
  *e* ∈ {0.1, 0.5, 0.9}, *e* qualifies when all three hold:
  - (a) G2 NDCG@24 improves;
  - (b) G2 multimodal facet recovery is at least the 0.3 value minus 0.05 (C and hybrid only);
  - (c) G2 ILD@24 (`cells`, user type `all`) is at least 0.9 times the 0.3 value.

  *s*'s tuned exploration is the qualifying *e* with the largest mean Δ, or 0.3 if none
  qualifies.
  - **The shared served default** (`tastegraph_ml.ledger.DEFAULT_EXPLORATION`, one product
    slider) is the *e* that qualifies for **both** `bayes_bt` and `hybrid` with the largest Δ
    averaged over the two, or else stays 0.3. This is the Phase 3 rule.
  - Every strategy is evaluated in `main` at the shared default, because that is what the
    product serves.
  - A strategy whose own tuned exploration differs from it (A, for example) also gets a
    secondary evaluation run at its own value (`rocchio_own_exploration` in `full.toml`; only
    the exploration value is filled in). That run is reported next to `main`, so A's
    fair-baseline number is published too.
- **Rule A: A's own hyperparameters (P4-ML-03).** Separately for `gamma`, `prior_mass`,
  `pair_weight_total` and the evidence weights, the candidate that improves G2 NDCG@24 and is
  non-inferior on G1 NDCG@24 becomes A's default. If two candidates qualify, the larger G2 mean
  Δ wins.
- **Rule P: prior variance (P4-ML-04).** For each of `bayes_bt`, `multifacet` and `hybrid`, a
  candidate `prior_var_w` qualifies when two things hold:
  - G2 NDCG@24 is non-inferior;
  - the strategy's G2 predictive ECE (`predictive_calibration.ece`, user type `all`) is at
    least 0.02 below `tune_base`'s (point estimates).

  The qualifying candidate with the lowest ECE becomes the default. This is ADR-0004's first
  remedy for B's over-confidence. If none qualifies, B's calibration stays a reported
  limitation.
- **Rule S / W: served space and hybrid weight (P4-ML-04).**
  - SigLIP 2 replaces the hybrid as the served space if `space_siglip2` is non-inferior on G2
    **and** G1 NDCG@24 for **both** `bayes_bt` and `hybrid`. That is equal quality at half the
    dimension (768-d against 1,536-d). DINOv2 alone is reported, not a candidate.
  - Otherwise the hybrid stays. Its `w` becomes 0.25 or 0.75 if that re-mix improves G2
    NDCG@24 for both `bayes_bt` and `hybrid` against `space_hybrid_w0.5`, and is non-inferior
    on G1. If both qualify, the larger averaged Δ wins.
  - A change is applied by the pipeline / API owners (served space, or `HYBRID_W` and a
    re-embed of the hybrid space). If it cannot be applied before the evaluation run, `main`
    stays on the hybrid at 0.5, and the outcome is recorded as a pending product change.
- **Rule C: C's segmentation (QA3-X06, the cheap pre-registered variants).** Among
  `facet_prune_off`, `merge_q0.75`, `merge_q0.99`, `like_share_0.5`, `birth_q0.85` and
  `facet_penalty_1.75`, a variant qualifies when two things hold:
  - G2 multimodal facet recovery for `multifacet` rises by at least 0.05 over `tune_base`;
  - `multifacet`'s G2 NDCG@24 is non-inferior.

  The variant with the largest recovery gain is adopted for `multifacet`, and the same
  parameter change for hybrid's C block. Otherwise C's defaults stay, and QA3-X06 stays a
  reported limitation.
- **Rule H: hybrid's own parameters.** `facet_blend = 0` or `facet_selection = false` is
  adopted if it improves hybrid's G2 NDCG@24 and keeps G2 multimodal recovery at least
  `tune_base`'s minus 0.05.
- **Rule R: the remaining single settings.** PCA 32 / 128, `grid_unary` and `weights_x2` are
  adopted per strategy if they improve G2 NDCG@24 and are non-inferior on G1 NDCG@24.

**Fixed design choices, not tuned (P4-ML-04).**

- **DINOv2 pooling** (CLS against mean-patch) is not tested. It needs a re-embedding of the
  catalog, and the bundle holds only the CLS embeddings. The CLS token stays as a fixed design
  choice. ADR-0002's "fixed by ablation" wording for pooling needs the same correction from its
  owner.
- **Also fixed:** the Thompson temperatures, the explore-share bounds, the EIG nodes and
  shortlists, C's `birth_quantile` outside rule C, A's `alpha` / `beta` / MMR lambdas, and the
  popularity baseline's parameters.
- These stay *(Proposed)* and are named as such in the strategy docstrings.

#### 4. Served-default decision rule (Phase 5 evaluation run)

This is the Phase 3 rule, re-read at the new headline budget. It is applied mechanically to the
Phase 5 `make eval` report, run `main`. `hybrid` is the served default **iff both** hold:

1. **Non-inferior ranking.** The `comparisons` row `strategy = hybrid`, `baseline = bayes_bt`,
   `family = g2_heldout`, `user_type = all`, `metric = ndcg@24`, **`budget = 23`** has a paired
   95% CI lower bound **> −0.01**. That CI is the user-level percentile bootstrap (10,000
   resamples, seed 7). The cluster CI is reported but does not enter the rule.
2. **Facet recovery at least B's.** hybrid's G2 `multimodal`-type mean recovered-mode fraction
   (`analysis.json`, run `main`, measured at session end) is **≥** `bayes_bt`'s, compared as
   point estimates.

Otherwise `bayes_bt` is the served default. Two results are reported next to the rule, without
entering it:

- the same comparison at budgets 10, 20 and 40, from the learning-curve table;
- whether the chosen default passes its liked-category gate.

#### 5. Gates (Phase 5 evaluation run)

All gates are read at budget 23, with the rule `diff_ci_low_gt_0`. They form one Holm family.
A failing gate is reported and is never re-tuned.

- The 9 Phase 2 gates, unchanged: A beats random; B and C beat random and popularity; hybrid
  beats random and popularity on G2 and G1; all on NDCG@24.
- **New (P4-ML-02):** `bayes_bt`, `hybrid` and `rocchio_mmr` each beat the **liked-category**
  ranker on G2 NDCG@24, paired on the same sessions.

#### 6. Product decision recorded with this amendment (UX4-04)

`bayes_bt` keeps one taste direction, and its profile says so honestly:

- after likes in two or more catalog clusters, `profile().notes` carries "one overall taste:
  your likes span *k* catalog clusters …";
- `diagnostics()` reports `liked_clusters`.

B's recommendations do not change, so no number moves. The rejected alternative was B
reporting clustered facets while ranking with one vector, which would make a facet mute or
boost a no-op (ADR-0004 amendment 2026-12-30, Phase 5). The web copy that shows this is the web
owner's.

## Note (Phase 5 re-review, 2026-12-30): measured lists versus served pages (review NEW-02)

Not an amendment of the protocol; a statement of scope. The harness measures every metric on
`Strategy.recommend` (at the served diversity 0.3, review COR-04). The API's served page
builder (`services/api/src/tastegraph_api/serving.py`) then applies rules the harness does not
model: the inactive mask, the family cap (at most 2 of one product family per 24 ranks, UX4-01)
and category coverage (every 12 ranks shared across the liked categories, at most 6 of one
category, UX4-04 / N1; ADR-0005 Phase 5 re-review amendment). The reported NDCG@24 and ILD@24
are therefore measured before these rules. How often the rules fire and how much they change
the metrics is not measured (TBD). The Evaluation page and ANALYSIS.md (caveat 9) say so.
Modelling them in the harness is a Phase 6 option that would need its own pre-registration.

## Results (seventh full run, 2026-12-30, Phase 5)

Governed by the Phase 5 amendment above. Its lines 477–713 hash to
`962759344904734b06debdf6ecf0011217b83c9083b132f24a05c466152e522a`, recomputed before the first
Phase 5 run. The file's mtime was 09:47:41 CET; the first run started at 10:52:42 CET. Every
edit since is below line 713.

- **Setup.**
  - Bundle `pv2-af83dde02a35` (3,465 items, the Phase 5 catalog revision).
  - Code: git `13d3c88` plus the uncommitted Phase 5 tree, code hash `fe5dff08a865` for every
    run, never changed mid-run.
- **Protocol deviation.** Agents may not commit in Phase 5, so commit-protocol steps 1–3 were
  not possible. Every run used `--allow-dirty` (`git_dirty: true`) and is identified by its
  code hash and run key. Re-running the rows from a commit (step 4) is still open.
- **Tuning** (`make eval-tuning`, tuning users). Each pass had 10,440 tasks, 27,000 sessions
  and 0 errors.
  - **First pass** (`901d62f5fd00`, `total=839.8s`): rule L failed. `tune_base`'s G1 `unimodal`
    swipe like-rate was 0.0955, below 0.10. So `g1_tau` 0.5 → 0.4 in both configs, and the
    study was re-run once.
  - **Re-run** (`5ae05c0d1434`, `total=944.1s`): all like-rate checks pass (G1 unimodal 0.115).
  - **Rules E, A, P, S / W, C, H and R adopt nothing.** The shared exploration default stays
    0.3: `bayes_bt` at 0.1 gives +0.036 [−0.002, +0.076].
  - `multifacet` and `hybrid` qualify at 0.1, so `full.toml` got the secondary run
    `own_exploration`. A's own value is 0.3, so there is no `rocchio_own_exploration` run.
  - Details are in ADR-0004, "Tuning-split ablations, fifth run", and
    `docs/eval/tuning/rules.json`.
- **Evaluation** (`make eval` with `--allow-dirty`): 19,000 tasks, 76,000 sessions, 0 errors,
  `total=2574.5s`, run key `bc91abbd2044`. Fresh evaluation users (salt 5); G2 has 44 taste
  groups.
- **Gates: 12 of 12 pass at budget 23,** Holm p < 1e-4 for each.
  - The smallest margin is `hybrid` > `popularity` on G1: +0.046 [0.039, 0.052].
  - Over the liked-category ranker on G2: `bayes_bt` +0.113, `hybrid` +0.111,
    `rocchio_mmr` +0.104.
- **Ranking at 23 (G2 NDCG@24):** `bayes_bt` 0.232, `hybrid` 0.230, `multifacet` 0.224,
  `rocchio_mmr` 0.206, `popularity` 0.135, `random` 0.028. G1: B, C and hybrid 0.118, A
  0.111.
  - Pooled `bayes_bt − rocchio_mmr` by budget: −0.002 at 5, +0.017 at 10, −0.001 at 15,
    −0.007 at 20, +0.026 at 23, +0.067 at 30, +0.127 at 40.
  - A is level with B or ahead at 15–20, and on G1 it is ahead at 10–20.
- **Decision (section 4, applied mechanically):**
  - **(1) holds:** `hybrid − bayes_bt` (G2, all types, NDCG@24, budget 23) is −0.0017
    [**−0.0088**, +0.0054], n 900. The lower bound is above −0.01.
  - **(2) holds:** G2 `multimodal` facet recovery is hybrid 0.387, B 0.325.
  - **`hybrid` is the served default** (`services/api` settings and the compose fallback).
    `bayes_bt` stays in the Lab. Exploration stays 0.3.
  - **Reported, not deciding:**
    - the cluster CI [−0.014, +0.010] (44 groups);
    - the same comparison at 10: −0.011 [−0.017, −0.005];
    - at 20: −0.008 [−0.013, −0.002];
    - at 40: −0.017 [−0.026, −0.008];
    - hybrid passes its liked-category gate.
- **Category (threat 9):**
  - The category oracle scores 0.328 on G2; B is −0.096 below it at 23 and +0.016 above it at
    40.
  - G2 `catadj_precision@10`: B 0.155, hybrid 0.158.
  - The median G2 unimodal user has 72% of their relevant set in one category.
- **Facets:** 453 of 500 G2 `multimodal` C sessions end with fewer facets than modes
  (QA3-X06 stays a limitation). Rule C's prune-off variant raised tuning recovery by +0.128,
  but failed NDCG non-inferiority.
- **Secondary run** `own_exploration` (exploration 0.1): G2 NDCG@24 is C 0.246, hybrid 0.252.
  It is descriptive and not paired with `main`.
- **Commentary** is in [docs/eval/ANALYSIS.md](../eval/ANALYSIS.md). Comparisons with the
  sixth run below are descriptive only: the catalog, schedule, budget, diversity, users and
  `g1_tau` all changed.

## Results (sixth full run, 2026-12-30, Phase 3 gate)

The Phase 3 gate fixed hybrid v2's `recommend`, which returned fewer than `min(n, candidates)`
items when the active facets' regions could not fill the exploit slots (review RV3-03; the
shortfall is now topped up with wildcards). `make eval` was re-run on the same bundle and
config: 9,500 tasks, 57,000 sessions, 0 errors, `total=1145.4s`, code hash `54507dbc9b94`,
run key `63c9007cfdc3`. **9 of 9 gates pass.**

- Every NDCG / precision / ILD / coverage / facet-recovery / facet-confidence ECE cell and
  every `analysis.json` number is identical to the fifth run's. Two groups of hybrid cells
  changed, both computed on its long (500-item) list, which the fix now fills: 8,355 of the
  57,000 rows differ (all hybrid), in `pairwise_accuracy`, `pairwise_accuracy_ranked_only`,
  `pairwise_tie_fraction` and `predictive` only (row-by-row comparison of checkpoints
  `full-afca9453e4f4` and `full-63c9007cfdc3`).
  - Held-out pairwise accuracy: G2 rank-500 0.601 → 0.629 [0.626, 0.632], ranked-only
    0.608 → 0.570, tie fraction 0.725 → 0.617. B stays first (0.656).
  - Predictive calibration (G2): ECE 0.156 → 0.172, expected Brier 0.232 → 0.243; the
    predictive points went from 1,354,260 to 2,250,000 (the wildcards that fill the short
    lists are scored too). G1: ECE 0.289 → 0.280, Brier 0.240 → 0.225; G3: ECE 0.0715 → 0.093,
    Brier 0.159 → 0.188. B's and C's calibration cells are unchanged.
- **The served-default decision stands.** It was taken on the fifth run, and both of its inputs
  (the G2 NDCG@24 comparison row and the G2 multimodal facet recovery) are unchanged in the
  sixth; neither pairwise accuracy nor predictive calibration is an input to it.

**Pre-registration evidence (review P3-INT-05).** The amendment above was hashed with
`sed -n '410,476p' docs/adr/ADR-0007-simulation-ground-truth.md | shasum -a 256`, which gives
`7c4320dce65ad5ac78112a013b806aadc40edf06d10857f94b8051fe3855dd12` (unchanged at the gate). The
hash was written to a scratch file outside the repo at 04:28:50 CET; the fifth run's checkpoint
was created at 05:03:25 CET (`meta.json` `created_at` 04:03:25Z). Because that file is not in
the repo, the timing cannot be checked from the repo alone. Future pre-registrations are to be
committed on their own before the run they govern.

**Held-out caveat (review P3-INT-06).** hybrid v2's design and the 0.01 margin were chosen after
seeing the fourth run's evaluation-split result on the same users and seeds. The rule fixes
the decision procedure, not the design's independence from those users. A fresh
evaluation-user salt, pre-registered before the Phase 6 final run, would give unseen users.

## Results (fifth full run, 2026-12-30, Phase 3)

The run used bundle `pv2-6bf62ff330e9`. That bundle has 4,447 items: visible near-duplicates
were removed (`dedupe/v4`, strict cosine 0.96). The code was hybrid v2, with score parts, C's
penalty pass present but off, and an exploration default of 0.3. Config and gates were
unchanged.

The command was `make eval`: 9,500 tasks, 57,000 sessions, 0 errors, `total=1313.3s`, code
hash `87e7ec75822a`, run key `afca9453e4f4`. It replaces the fourth run's report. The fourth
run's tables are kept in `docs/eval/RESULTS_fourth_run.md` and `analysis_fourth_run.json`.
Commentary is in [docs/eval/ANALYSIS.md](../eval/ANALYSIS.md).

- **Gates: 9 of 9 pass.** Holm p < 1e-4 for each.
- **Ranking accuracy:** `bayes_bt` > `hybrid` ≈ `multifacet` > `rocchio_mmr` > `popularity`
  > `random` in G1, G2 and G3.
  - G2 NDCG@24: 0.435 / 0.420 / 0.419 / 0.249 / 0.079 / 0.028.
  - G1 NDCG@24: 0.212 / 0.185 / 0.187 / 0.169 / 0.103 / 0.055.
- **The pre-registered comparison:** `hybrid − bayes_bt` on G2 is −0.015 [−0.023, −0.006],
  n = 900, wins / losses 413 / 487. The cluster CI is [−0.030, +0.002] over 31 groups.
  - The fourth run had hybrid v1 at −0.036.
  - By type, after Holm over the 9 G2 types, only `drifting` is significant: −0.037
    [−0.060, −0.014], Holm p 0.006.
- **Facet recovery, G2 `multimodal` users:** `hybrid` 0.510 [0.478, 0.544], `multifacet`
  0.507, `bayes_bt` 0.372, `rocchio_mmr` 0.278.
  - Over all G2 users with ≥ 2 modes: 0.498 / 0.494 / 0.392 / 0.271.
  - C still under-segments: 388 of 500 G2 `multimodal` sessions end with fewer facets than
    modes (`hybrid` 385).
- **Lists:** hybrid v2 never returns `bayes_bt`'s exact top 24 (0 of 4,500 G2 sessions). It
  returns C's exact top 24 in 807 of 4,500.
- **Decision (amendment 2026-12-30, applied mechanically):**
  - Condition (1) fails: the lower bound −0.023 is not > −0.01.
  - Condition (2) holds: 0.510 ≥ 0.372.
  - **`bayes_bt` is the served default.** `hybrid` stays available in the Lab.
  - The exploration rule had already moved the default to 0.3, on tuning users before this
    run (ADR-0004, "Tuning-split ablations, fourth run").
- **Confounds.** The catalog, the exploration default and the hybrid code all changed since
  the fourth run. Every strategy's level moved: `bayes_bt` G2 went from 0.371 to 0.435. The
  tuning run's +0.094 for 0.3 vs 0.5 is consistent with the lower exploration share driving
  much of that rise. That is an inference across two runs, not a measurement. Comparisons across runs
  are descriptive.
- **Imputation sensitivity (threat 3):** `imputation.toml` (run key `c5da2ccefb8a`, 24,000
  sessions, 0 errors, `total=556.5s`). Missing material / colour / style values were filled
  by a 10-NN majority in held-out CLIP.
  - The imputed relevant sets are larger, so all levels rise, random included: 0.055 → 0.104.
  - The G1 ordering is unchanged: B 0.338, C 0.322, hybrid 0.322, A 0.242, popularity 0.176.
  - B − hybrid shrinks from +0.026 [0.020, 0.033] to +0.016 [0.009, 0.023] and stays
    detectable.
  - Missing-as-not-relevant therefore does not explain B's G1 lead. The gates were not
    re-applied; this is a sensitivity report.

## Results (fourth full run, 2026-12-30, studio-photo catalog; superseded)

Bundle `pv2-9554f8297ba5` (4,664 items: room-scene photos dropped, 717 items served from a
studio alternate photo, bed pillows and device stands excluded; Phase 2 second fixer pass,
UX2-07), same config, gates and code hash as the third run: `make eval`. 9,500 tasks, 57,000
sessions, 0 errors, `total=1614.8s`; code hash `05a465eefd34`, run key `2f7020f4f619`. It
replaces the third run's `docs/eval/report.json` and `RESULTS.md`; commentary in
[docs/eval/ANALYSIS.md](../eval/ANALYSIS.md).

- **Gates: 9 of 9 pass**, also under the taste-group cluster CI; Holm p < 1e-4 for each.
- **Ranking accuracy:** `bayes_bt` > `multifacet` ≈ `hybrid` > `rocchio_mmr` > `popularity` >
  `random` in G1, G2 and G3. G2 NDCG@24: 0.371 / 0.337 / 0.335 / 0.266 / 0.070 / 0.029.
  `hybrid − bayes_bt` = −0.036 [−0.045, −0.027] on G2 (cluster CI [−0.085, −0.001]); after
  Holm over the 9 G2 types it is significant for 3 (`position_biased`, `fatigued`,
  `noisy_20`).
- **Facet recovery:** `multimodal` G2 users: `multifacet` 0.486, `hybrid` 0.495, `bayes_bt`
  0.354, `rocchio_mmr` 0.302. All G2 users with ≥ 2 modes: 0.482 / 0.487 / 0.369 / 0.284.
  C under-segments: 388 of 500 G2 `multimodal` sessions end with fewer facets than modes.
- **Tuning study** (`make eval-tuning`, same catalog): 5,040 tasks, 15,120 sessions, 0 errors,
  `total=352.1s`, run key `ab03446ee5d8`. Results in ADR-0004 "Tuning-split ablations, third
  run".
- Only the catalog changed from the third run; the run cannot say which part of that change
  moved the numbers.

## Results (third full run, 2026-12-30, curated catalog; superseded)

Bundle `pv2-23bd83d6c991` (4,819 items, bundle format 2 with per-space geometry; ingest
curation and category fixes from the Phase 2 review), same config and gates as the second run:
`make eval`. 9,500 tasks, 57,000 sessions, 0 errors, `total=1688.1s`; code hash
`05a465eefd34`, run key `ed63b8e90128`. It replaces the second run's `docs/eval/report.json`
and `RESULTS.md`; commentary in [docs/eval/ANALYSIS.md](../eval/ANALYSIS.md).

- **Gates: 9 of 9 pass**, also under the taste-group cluster CI; Holm p < 1e-4 for each.
- **Ranking accuracy:** `bayes_bt` > `multifacet` ≈ `hybrid` > `rocchio_mmr` > `popularity` >
  `random` in G1, G2 and G3. G2 NDCG@24: 0.391 / 0.341 / 0.341 / 0.265 / 0.091 / 0.029.
  `hybrid − bayes_bt` = −0.050 [−0.059, −0.041] on G2 (cluster CI [−0.090, −0.019]); after
  Holm over the 9 G2 types it is significant for 7 (not `drifting`, `fatigued`).
- **Facet recovery:** `multimodal` G2 users: `multifacet` 0.553, `hybrid` 0.560, `bayes_bt`
  0.368, `rocchio_mmr` 0.295. All G2 users with ≥ 2 modes: 0.516 / 0.522 / 0.381 / 0.279.
- **Tuning study** (`make eval-tuning`, same catalog): 5,040 tasks, 15,120 sessions, 0 errors,
  `total=394.5s`, run key `ceb94155dfe2`. Results in ADR-0004 "Tuning-split ablations, second
  run". The space runs now use each space's own clusters, medoids and map (MLR-01).
- The run cannot attribute the change from the second run (catalog and code hash both
  changed).

## Results (second full run, 2026-12-30; superseded)

Same bundle and gates as the first run, after the Phase 2 review fixes (ADR-0004 amendments
2026-12-30): `uv run --frozen tastegraph-eval run --config packages/eval/configs/full.toml --out docs/eval --checkpoint-dir data/derived/eval_runs --workers 6`.
9,500 tasks, 57,000 sessions, 0 errors, `total=1286.3s`; code hash `804c0abe156f`, run key
`d793bc4f2ef1`. It replaces the first run's `docs/eval/report.json` and `RESULTS.md`.

- **Gates: 9 of 9 pass**, also under the taste-group cluster CI; Holm p < 1e-4 for each.
- **Ranking accuracy:** `bayes_bt` > `multifacet` ≈ `hybrid` > `rocchio_mmr` > `popularity` >
  `random` in G1, G2 and G3. G2 NDCG@24: 0.365 / 0.347 / 0.345 / 0.234 / 0.145 / 0.029.
  `hybrid − bayes_bt` = −0.021 [−0.029, −0.012] on G2; after Holm over the 9 G2 types it is
  significant only for `noisy_10`.
- **Facet recovery:** `multimodal` G2 users: `multifacet` 0.453, `hybrid` 0.448, `bayes_bt`
  0.359, `rocchio_mmr` 0.279. All G2 users with ≥ 2 modes (adds 49 two-prompt personas):
  0.454 / 0.449 / 0.378 / 0.271.
- **Tuning study** (`docs/eval/tuning/`, tuning users): 5,040 tasks, 15,120 sessions, 0 errors,
  `total=475.9s`. Results are in ADR-0004 "Tuning-split ablations".
- Like-rate calibration on tuning users: still **TBD (Phase 3)**.

## Results (first full run, 2026-12-29; superseded)

`make eval` on bundle `pv2-a9aca7b182b7` (4,872 items): 12,740 tasks, 68,520 sessions, 0
errors, `total=2334.8s` on an Apple M3 Pro with 6 workers. Tables:
[docs/eval/RESULTS.md](../eval/RESULTS.md). Commentary and caveats:
[docs/eval/ANALYSIS.md](../eval/ANALYSIS.md).

- **Gates: 9 of 9 pass.** Headline G2 NDCG@24 differences vs `random` / `popularity`:
  `bayes_bt` +0.351 / +0.235, `hybrid` +0.282 / +0.166, `multifacet` +0.273 / +0.157,
  `rocchio_mmr` +0.205 vs random. All paired 95% CIs exclude 0.
- **Ranking accuracy:** `bayes_bt` > `multifacet` ≈ `hybrid` > `rocchio_mmr` > `popularity` >
  `random` in G1, G2 and G3 alike. G2 NDCG@24: 0.380 / 0.302 / 0.311 / 0.234 / 0.145 / 0.029.
  `bayes_bt − hybrid` = +0.069 [0.061, 0.077] on G2, and B leads for every G2 user type,
  including the misspecified ones (threat 5).
- **Facet recovery** (`multimodal`-type G2 users only): `hybrid` 0.600, `multifacet` 0.590,
  `bayes_bt` 0.368, `rocchio_mmr` 0.279. For all G2 users with ≥ 2 modes the values were
  0.565 / 0.555 / 0.385 / 0.271 (`docs/eval/analysis_first_run.json`, MLR-14).
- **Measurements previously TBD:**
  - Random-item like probability per family: G1 0.064–0.181, G2 0.213–0.233, G3 0.238–0.252
    (main run, per type).
  - G1 relevant-set sizes: min 30, max 1,069, per-type medians 57–274. G2 / G3 relevant set
    = 244 items (5%).
  - G1 users resampled: 2 of 800.
  - Linear CKA vs CLIP: SigLIP 2 0.861, hybrid 0.822, DINOv2 0.727.
  - Linear-probe balanced accuracy in the hybrid space: material 0.709, colour 0.591,
    style 0.596 (balanced chance 0.111 / 0.091 / 0.167). No attribute was dropped.
  - Like-rate calibration on tuning users: still **TBD (Phase 3)**; no tuning-split run yet.

## References

- Brief §2.4 (simulated user types, metrics, protocol).
- ADR-0001 (dataset and normalization), ADR-0002 (models, held-out CLIP), ADR-0004 (likelihood,
  both/neither/skip semantics).
- Bradley & Terry, *Rank analysis of incomplete block designs*, Biometrika 1952.
- Kornblith et al., *Similarity of Neural Network Representations Revisited* (CKA), ICML 2019.
- Kuhn, *The Hungarian method for the assignment problem*, 1955.
- Efron & Tibshirani, *An Introduction to the Bootstrap*, 1993.
- Ie et al., *RecSim: A Configurable Simulation Platform for Recommender Systems*, 2019 (a
  simulation-based recommender evaluation, and its limits).
