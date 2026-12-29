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
~15% of items as liked when only ~0.5% (30 of 6,440) need to match a mode, so most "likes" would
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
  items at 6,440.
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
  evaluation config was frozen before evaluation users were run.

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

The following are all **TBD (Phase 2)**:

- the per-family realized like-rate of a random item, and the G1 relevant-set size distribution;
- like-rate calibration on tuning users;
- the number of G1 users that had to be resampled;
- the per-attribute linear-probe accuracies;
- the CKA between the tested spaces and CLIP space;
- every strategy metric.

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
