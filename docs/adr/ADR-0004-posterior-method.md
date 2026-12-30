# ADR-0004: Posterior method for model B (Bayesian Bradley–Terry + logistic preference model)

- **Status:** Accepted. The PCA dimension and the evidence weights below are **Proposed** defaults. They get fixed by ablation on *tuning* users in Phase 2 (never on evaluation users).
- **Amendment 2026-12-30 (Phase 2 review, MLR-02):** the Phase 2 ablations of the first full run (2026-12-29) were run on **evaluation** users, so they could not fix any default, and none was changed on their basis. Every value in this ADR is still an untuned **Proposed** default. The ablations now live in `packages/eval/configs/tuning.toml` (`split = "tuning"`); its first results are in `docs/eval/tuning/` and "Tuning-split ablations" below. A default is changed only from that study, with its own dated amendment here.
- **Date:** 2026-12-29
- **Interfaces affected:** `packages/ml` (`tastegraph_ml.protocol.Strategy`, `tastegraph_ml.types`, `tastegraph_ml.ledger`, `tastegraph_ml.serialization`). These were frozen in Phase 0 in the same change as this ADR.

## Context

Strategy **B** (`bayes_bt`) models a designer's taste as a weight vector `w ∈ R^d` over item features `z_i ∈ R^d`. The features are the item's embedding reduced by PCA (`CatalogView.reduced`, one embedding space per catalog view). One likelihood has to absorb every interaction type the product collects:

| Observation | Likelihood term |
|---|---|
| Unary like / dislike (swipe, feed, grid pick) | `p(y=1 \| z) = σ(wᵀz + b)` (logistic) |
| Pairwise "left over right" | `p(l ≻ r) = σ(wᵀ(z_l − z_r))` (Bradley–Terry with a logistic link; the bias cancels) |

Each term carries a confidence weight `c ∈ (0, 1.5]` (a weighted log-likelihood). The prior is Gaussian. The posterior is used for three things on the hot path:

1. **Pair selection** by expected information gain (BALD, Houlsby et al. 2011) needs a predictive mean *and variance* of `wᵀx` for many candidate pairs.
2. **Recommendations** by **Thompson sampling** (Russo et al. 2018) need cheap draws `w ~ q(w)`.
3. **Facet confidence** in the profile is derived from posterior variance along the facet direction.

Constraints:

- Latency: next-item selection p95 < 120 ms server-side (brief §1.2). The posterior fit is only one part of that budget.
- `packages/ml` may depend only on numpy and scipy (frozen orchestrator decision). That rules out PyTorch, JAX, Stan and PyMC.
- Determinism: the RNG lives in the strategy state, so `select_next` and `recommend` are pure functions of `(state, args)`. The posterior must be a deterministic function of the observations.
- Editability: `remove_item` must take an item's evidence back out of the posterior, and profile edits must "update recommendations immediately" (brief §1.1.5).
- Scale per session: tens of observations (onboarding is ~8–12 swipes plus ~8–15 pairs plus grids), not thousands.

## Options considered

### 1. Laplace approximation, Newton / IRLS (MacKay 1992)

Find the MAP `ŵ` by Newton steps on the negative log posterior. Use `q(w) = N(ŵ, H⁻¹)`, where `H = Λ₀ + Xᵀ diag(c·σ(1−σ)) X` is the Hessian at the MAP.

- **Pros.** The objective is convex, because the logistic log-likelihood is concave and the prior is Gaussian. Newton therefore converges quadratically and needs no learning rate. The method is a closed-form linear-algebra loop that is a few dozen lines of numpy/scipy. One Cholesky factor of `H` serves the solve, the covariance, and Thompson draws (`w = ŵ + L⁻ᵀε`). The result is deterministic. Refitting from the full observation list makes the MAP order-invariant, and `remove_item` exact (drop the item's rows and refit).
- **Cons.** The posterior is Gaussian at the mode. With few observations and nearly separable data it can be overconfident relative to the true posterior, and it ignores skew. Nickisch & Rasmussen (2008) report EP as more accurate than Laplace for binary GP classification. We accept this risk and measure calibration in Phase 2 (see Consequences).

### 2. Variational Bayes with the Jaakkola–Jordan bound (Jaakkola & Jordan 2000)

This uses a quadratic lower bound on `log σ(·)` with one variational parameter `ξ` per observation, then closed-form EM-style updates of a Gaussian `q(w)` and of `ξ`.

- **Pros.** Every update is closed form and Gaussian. The method optimises a true lower bound on the evidence, which is useful for tuning the prior variance.
- **Cons.** Each iteration costs the same linear algebra as a Newton step (one `d×d` solve), and it usually needs more iterations than Newton. The bound is known to underestimate posterior variance. It gives no benefit over Laplace at our scale and is no easier to explain in a walkthrough.

### 3. Expectation propagation

Use moment matching of site approximations, as in the GP-classification EP algorithms that Nickisch & Rasmussen compare.

- **Pros.** EP is typically the most accurate Gaussian approximation for logistic/probit likelihoods.
- **Cons.** Site updates are sequential and can fail to converge without damping. With damping and multiple sweeps, the cost is several times that of Laplace. The output of a fixed number of sweeps depends on site order, which conflicts with our "same evidence gives the same posterior" property. Implementation and test surface are the largest of the Gaussian options.

### 4. MCMC (HMC/NUTS, or Pólya-Gamma Gibbs for logistic; Polson, Scott & Windle 2013)

- **Pros.** MCMC is asymptotically exact, handles skew and multimodality, and draws are natural for Thompson sampling.
- **Cons.** It needs hundreds to thousands of draws per update, plus convergence diagnostics we cannot run per request. Its output is only reproducible if the sampler RNG is threaded through the state. NUTS is not available under the numpy/scipy-only rule. Pólya-Gamma Gibbs is implementable, but it would turn a sub-millisecond update into a budget problem. MCMC is a good **offline reference** for checking Laplace calibration, not a hot-path method.

### 5. Gaussian-process preference learning (Chu & Ghahramani 2005)

A GP prior over the utility function, with a probit pairwise likelihood, typically fitted with Laplace or EP.

- **Pros.** It is non-parametric and can represent non-linear (for example multi-modal) taste without a separate mixture model.
- **Cons.** The cost is `O(n³)` in the number of *items involved* in observations. Prediction over the catalog needs an `N×n` kernel per request. The model needs kernel hyperparameters and a kernel choice that is hard to justify in a design-embedding space. Multi-modality is already the job of strategy C (`multifacet`), which keeps B simple and interpretable as a linear direction. The brief lists GP preference learning as an optional stretch only ("only if time allows and evaluated properly").

### Comparison summary

| Criterion | Laplace | VB (JJ) | EP | MCMC | GP pref. |
|---|---|---|---|---|---|
| numpy/scipy only | yes | yes | yes | PG-Gibbs only | yes |
| Deterministic given evidence | yes | yes | order-dependent w/ fixed sweeps | needs RNG in state | yes (Laplace/EP inside) |
| Exact `remove_item` | refit | refit | refit | re-sample | refit |
| Hot-path cost per update | 5 Newton solves (measured below) | ≥ Laplace | several × Laplace | 100s–1000s draws | `O(n³)` + `N×n` kernel |
| Thompson draw | 1 triangular solve | 1 triangular solve | 1 triangular solve | free | GP posterior draw over candidates |
| Variance quality | mode-centred; can be overconfident | underestimates | best Gaussian | exact (asymptotically) | method-dependent |

The latency cells for options 2–5 are qualitative. Only the Laplace update was benchmarked (below). The others were not implemented, and no timing numbers are claimed for them.

## Decision

**Use the Laplace approximation, fitted with Newton/IRLS steps, under a diagonal-loaded isotropic Gaussian prior.** The details:

- **Parameters.** `θ = [w; b]` with `w ∈ R^d` (PCA coordinates) and a bias `b`. Only unary terms see `b`; it cancels in pairwise differences.
- **Prior.** `θ ~ N(0, Λ₀⁻¹)` with `Λ₀ = diag(1/σ_w², …, 1/σ_w², 1/σ_b²) + εI`, where `ε = 1e-6` is the diagonal loading. Loading keeps `H` symmetric positive definite (and the Cholesky factorisation defined) even when `σ_w²` is tuned large or the evidence is degenerate. `σ_w²` and `σ_b²` are tuned on tuning users only.
- **Fit.** A Newton/IRLS loop from `θ₀ = 0`, capped at 5 steps, with a gradient-norm stopping tolerance. Each step solves with `scipy.linalg.cho_factor`. If a step does not decrease the objective, halve it (backtracking) so non-convergence can never produce NaNs.
- **Refit from the full observation list on every update.** No online/assumed-density filtering. This gives exact `remove_item`, posterior invariance to observation order (a Hypothesis property test in Phase 2), and identical results after a state round-trip. The observation list is bounded by session length, and the cost is measured below.
- **State.** The state persists the observation list, which is derivable from `InteractionLedger`, plus the cached `ŵ` and the Cholesky factor of `H`. Arrays are encoded as `{dtype, shape, b64}` and carry `schema_version`. Caches are re-validated (rebuilt) on load if absent.
- **Predictive.** Use the predictive `p(y=1|x) ≈ σ(κ(s²)·m)` with `m = ŵᵀx`, `s² = xᵀH⁻¹x` and `κ(s²) = (1 + πs²/8)^{-1/2}`. This is MacKay's probit approximation (MacKay 1992), and the same closed form underlies BALD's approximate mutual information for probit/logistic likelihoods (Houlsby et al. 2011).
- **Pair selection.** BALD/EIG over a candidate shortlist. **Recommendations.** Thompson sampling with `θ̃ = ŵ + τ·L⁻ᵀε`, where the exploration slider sets the temperature `τ`, followed by MMR diversity re-ranking. The shortlist size and `τ(slider)` mapping get fixed in Phase 2 against the latency budget.
- **PCA dimension `d`.** Selected by ablation in Phase 2 from the candidates **32 / 64 / 128**, per embedding model, on tuning users. The default until then is 64, the midpoint, which has no measured advantage.

### How each interaction enters the likelihood

Each confidence weight `c` multiplies the observation's log-likelihood. All weights are Proposed defaults and part of the Phase 2 ablation. The UI semantics drive the choices.

| Event | Rows added | `c` | Justification |
|---|---|---|---|
| swipe **like** / **dislike** | 1 unary, `y = 1 / 0` | 1.0 | Direct absolute judgement. |
| swipe **skip** ("not sure") | **none**; item excluded from re-show | — | "Not sure" is not evidence of either sign. Coding it as a 0.5 label would pull `b` and shrink `w` toward the item for no reason. It is still useful context: the ledger records it so selection never re-asks, and Lab mode can show skip-heavy regions. |
| pair **left** / **right** | 1 pairwise row `x = z_l − z_r`, `y = 1 / 0` | 1.0 | Bradley–Terry (Bradley & Terry 1952). Relative information only, so it is not recorded as a "like" in the ledger. |
| pair **both** | 2 unary rows, `y = 1` each | 0.5 each | "I'd take either" says both are above the user's acceptance threshold (absolute information) but gives no ordering. A tie model (Rao & Kupper 1967; Davidson 1970) only says the utilities are *close*, which the UI does not ask. Weak weights keep one click from counting as two full likes. |
| pair **neither** | 2 unary rows, `y = 0` each | 0.5 each | Symmetric argument: both are below the threshold. |
| grid **picked** item | 1 unary, `y = 1` | 1.0 | "Pick any you love": a deliberate positive. |
| grid **unpicked** item | 1 unary, `y = 0` | 0.25 | Not picking means "not loved", not "disliked". Implicit negatives are weak, and wildcard (exploration) cells are expected to be unpicked more often. Alternative for the ablation: implicit pairwise rows "picked ≻ unpicked" instead of unary negatives. |
| feed **like** / **dislike** | 1 unary | 1.0 | Same as swipe. |
| feed **save** | 1 unary, `y = 1` | 1.5 | Saving costs more effort than liking. The weight is capped so one save does not dominate. |
| `remove_item` | drop every row touching the item, then refit | — | The edit is exact because of the refit-from-list design. |
| `set_exploration` | none; sets Thompson temperature / wildcard share | — | Not evidence. |
| `mute_facet` / `unmute_facet` / `boost_facet` | none in B; B exposes a single facet (the posterior direction) | — | Facet structure belongs to strategy C. In B, muting the single facet switches recommendations to exploration only; `unmute_facet` reverses it. `boost_facet` multiplies the facet's boost and never unmutes. A facet edit naming a facet this strategy does not have is a **no-op** in `update` (never an error), because facet ids are strategy-specific (ADR-0005 decision 4). |
| `undo {target_seq}` | the target event's rows are dropped from the observation list, then refit | — | Applied with `update` like any event: the ledger's `history` (the observation list) loses the target and every derived field, posterior included, is rebuilt from what remains. Exact for the same reason as `remove_item`. `served` / `undo` rows cannot be undone. |
| `served` | none | — | Not evidence. Records an impression and re-keys the RNG to `RngState.for_served(seed, seq)` so that a replay of the full log is bit-for-bit (ADR-0005 decision 1). |
| `dwell_ms` | recorded, **not used** in v1 | — | No evidence yet that dwell is informative for this UI. It stays logged for later analysis (brief §2.6 asks us to document this). |

The ledger in `packages/ml/src/tastegraph_ml/ledger.py` already implements the strategy-independent part of this table: skip is not re-shown, both/neither become liked/disliked, and remove drops evidence and comparisons. Model B builds its observation rows from the ledger.

## Amendment 2026-12-29 (Phase 0 review): undo, unmute, served and the `popularity` baseline

Added before the interface freeze, in response to the Phase 0 review (orchestrator decisions D2-D4).

**Undo and unmute.** The brief requires "undo last" on the swipe deck, and the profile page needs un-mute and un-remove. Two kinds are added to the frozen vocabulary: `unmute_facet(facet_id)` (an edit) and `undo(target_seq)`, which retracts an earlier evidence or edit event that is not yet undone. Both are ordinary `update` inputs. Undo is legal precisely because this ADR refits from the full observation list: the state keeps that list (`InteractionLedger.history`, with each event's `seq`), `update(state, undo)` removes the target and rebuilds from the rest. The earlier claim that a mute is "reversible with a boost of 1.0" is withdrawn: `boost_facet` *multiplies* the boost, so a factor of 1.0 changes nothing, and boosting never unmutes. They are in `tastegraph_ml.types`, the serializers, the OpenAPI `ProfileEdit` union and the migration's `kind_valid` CHECK. The rows in the table above document both kinds.

**`served`.** A third, non-evidence kind records each served selection or recommendation page (impression log) and re-keys the RNG; see the table and ADR-0005 decision 1. It adds no likelihood rows.

**Definition of `popularity` (the "popularity / centroid" baseline of the brief).** ABO has no sales, rating or traffic signal, and `CatalogView` has none either. "Popularity" is therefore an honest **proxy**, computed at strategy init from fields `CatalogView` already has (no `CatalogView` change):

1. **Non-personalized prior = embedding-density score.** `prior(i) = |cluster(i)| / max_k |cluster k|`, the size of the item's k-medoids cluster (`CatalogView.cluster_labels`) normalized to `(0, 1]`. Items in dense regions of the embedding space ("what the catalog has most of") score high. Ties inside a cluster are broken by cosine similarity to that cluster's medoid (`medoid_indices`), then by catalog order, so the ranking is deterministic.
2. **Before the first like:** `select_next` and `recommend` rank unseen items by `prior` alone.
3. **After at least one like:** `recommend` re-ranks by `score(i) = (1 − β) · cos(x_i, ĉ₊) + β · prior(i)`, where `ĉ₊` is the L2-normalized centroid of the liked items' embeddings (the ledger's `liked`, which includes pair-both and grid picks) and `β = 0.2` (**Proposed**, tuned on tuning users only). This is the brief's "popularity/centroid" baseline. Dislikes and strict left/right pair outcomes are not used: the baseline is deliberately simple and pairwise-blind.
4. **Selection:** swipe / grid / feed serve the top `k` unseen items by the current ranking; pairs use the top two unseen items of different clusters. Every slot is `exploit`, except that one slot in ten is `explore` (a uniform unseen item), so that its selections do not collapse into one cluster. Diversity is a plain MMR re-rank with the same `diversity` argument as the other strategies.

The name stays `popularity`, matching `STRATEGY_NAMES` (whose docstring records this definition), the OpenAPI `StrategyName` enum and DESIGN.md. Lab mode and the eval report must describe it as "density prior (cluster size) + centroid of likes" and state that it is a proxy, not real-world popularity. If a real popularity signal is ever added to the data, that will be a `CatalogView` amendment and a new strategy name, not a silent change to this baseline.

**Implementation notes (Phase 1, 2026-12-29).** `tastegraph_ml.strategies.popularity` implements the definition above. Where the definition left a detail open, the implementation does the following. None of these changes an interface.

- **Clusters without a medoid.** If a cluster has no entry in `medoid_indices`, its L2-normalized cluster centroid stands in for the medoid when breaking ties.
- **"One slot in ten".** This is counted over the session, not per call. A slot is `explore` when its global position (items already seen plus its position in the call) is ≡ 9 (mod 10). That way the rate also holds for `k = 1` swipe calls.
- **Pairs.** If every remaining unseen item is in one cluster, the second item of a pair is simply the next-best unseen item.
- **Recommendations.** `recommend` excludes every seen or removed item, has no explore slots (exploration is selection-only, as specified above), and uses the plain MMR re-rank.
- **Facets.** The baseline has no facets. Facet edits are no-ops, and `set_exploration` is recorded but does not change the fixed rate.
- **Hyperparameters.** `beta`, `explore_every = 10` and the MMR shortlist size (200) are frozen into the persisted state at `init_state`.
- **Prior-only order (Phase 1 review, finding ML-1).** Before the first like, the ranking is a size-ordered round robin over clusters: the most typical item (highest cosine to the medoid) of the largest cluster, then of the 2nd largest, and so on, then every cluster's 2nd most typical item. This is the "best seller of each category, biggest category first" analogue. The tie-break of point 1 alone (every item of the largest cluster first) made prior-only `select_next` and `recommend` walk one cluster item by item, which contradicts point 4's intent and made the baseline weaker than `random`. `score` and `prior` are unchanged. No interface change.

**Implementation notes for `rocchio_mmr` (Phase 1 review, 2026-12-29, finding ML-2).** A strict left/right outcome is relative information (table above: "not recorded as a like"). `rocchio_mmr` therefore adds it to the taste vector as the difference `c · (x_winner − x_loser)` with `c = pair_weight_total = 1.0` (the Bradley-Terry row weight), applied symmetrically outside Rocchio's `beta` / `gamma`, and adds `c` per pair to the shared normalizer. The first implementation split it into per-item weights `+0.5` / `−0.5`, which the asymmetric `beta = 1` / `gamma = 0.25` turned into roughly 80 % "like the winner" (measured by the reviewer: cosine 0.987 of the evidence direction to `Σ x_w`, 0.379 to `Σ (x_w − x_l)`), and made pair winners count as likes for explanations, representatives, wildcard clusters and the coverage exit. The state's `SCHEMA_VERSION` is now 2 (the param was renamed); the API rebuilds v1 snapshots from the event log (ADR-0005 decision 1). No interface change.

## Implementation (Phase 2, `packages/ml`)

Strategy B is `tastegraph_ml.strategies.bayes_bt` (`bayes_bt`). The shared Laplace code is `strategies/_posterior.py`, the ledger-to-rows fold is `strategies/_evidence.py`, and the selection helpers are `strategies/_picker.py`. Strategy C (`multifacet`, `strategies/multi_facet.py`) and `hybrid` (`strategies/hybrid.py`) reuse all three. The module docstrings carry the math and the references. These are the implementation choices that refine or depart from the Decision above:

- **Features.** `z = (reduced - mean) / s`, where `s` is the root-mean-square row norm of the centered PCA coordinates, so a typical `‖z‖ = 1` at every `d` and one `σ_w²` works across 32 / 64 / 128. The feature space is cached per `CatalogView`.
- **Fit.** Newton/IRLS from `θ = 0` with Armijo backtracking, at most `newton_steps = 5` steps, `grad_tol = 1e-8`. Inside the quadratic region, where the predicted decrease `gᵀH⁻¹g/2` falls below `1e-12·max(1, |f|)`, the line search is skipped because objective comparisons are rounding noise there, and the full Newton step is taken. Property tests check: Newton matches a BFGS brute-force optimum; `H = LLᵀ` with a PSD covariance that is never larger than the prior covariance; separable data stays finite; zero rows return the prior.
- **Grid unpicked.** The default is the ablation alternative, implicit pairwise rows "picked ≻ unpicked" (`grid_pairwise = True`), whenever at least one cell was picked. **Amendment 2026-12-30 (MLR-05):** each row gets `c = 0.25 / n_picked`, so every unpicked cell carries 0.25 in total, as in the table. The first version gave every (picked, unpicked) pair 0.25, so a 9-cell grid with 4 picks added 4 × 5 × 0.25 = 5.0 of comparison mass (more than five explicit left/right answers) instead of 1.25. A grid with no picks ("none of these") falls back to unary `y = 0` rows at 0.25. Pairwise rows say "less loved than the pick" without pulling the bias `b` down for wildcard cells. `grid_pairwise = False` restores the table's unary rule; it is the `grid_unary` run of the tuning study. An implicit negative never overrides an explicit verdict on the same item.
- **Pairs and `remove_item`.** A pair event is dropped entirely if either item had been removed *before* it. This mirrors the ledger, so `ledger.liked` and the positive rows always agree. A Hypothesis test found the case where they did not.
- **State.** The payload is `{ledger, params}` only. The cached `ŵ` and the Cholesky factor are **not** persisted. They are derived lazily on first use from the observation list (one fit, timed as `update+refit` below). A loaded state is bit-identical to the live one because the fit is a deterministic function of the list. This departs from "persists … the cached `ŵ` and the Cholesky factor" above. Persisting only the list makes a stale cache impossible, and the refit costs less than decoding the arrays. Hyperparameters are frozen into the state at `init_state`. `SCHEMA_VERSION` is 1 for `bayes_bt` and 2 for `multifacet` and `hybrid` (2026-12-30: C's params gained `min_facet_mass` and `min_like_share`). A snapshot with another version is rebuilt from the log (ADR-0005 decision 1).
- **EIG.** BALD `I = h(E σ(f)) − E h(σ(f))` with `f ~ N(m, s²)`, computed by Gauss–Hermite quadrature. The same rule evaluates both terms, so `I ≥ 0` by Jensen (round-off is clipped at 0). The default is 32 nodes (`eig_nodes`), chosen from the measured error against Monte Carlo below. The pair shortlist (`pair_shortlist = 48`) is the top `(1 − share)` rows by posterior mean plus the top `share` rows by predictive variance, where `share` is the current exploration share. The argmax over all pairs in it is served with slot `uncertainty` and `score = EIG` in bits.
- **Thompson.** `θ̃ = θ̂ + τ·L⁻ᵀε` with `τ = tau_min + (tau_max − tau_min)·exploration`, defaults 0.5 → 1.5 (Proposed). Thompson draws fill the swipe / feed / grid **exploit** slots. **Recommendations** are the posterior-mean ranking, optionally with a UCB bonus `rec_ucb·sd` (default 0), re-ranked by MMR (Carbonell & Goldstein 1998). A `round(n·share)` share of the slots is Thompson wildcards from clusters with no likes yet (slot `explore`). This departs from "Recommendations: Thompson sampling" above. A sampled list would re-shuffle on every page load, and the moderated `σ(κ m)` score shown in the UI would no longer match the order.
- **Exploration share.** In selections it is `explore_min + (explore_max − explore_min)·exploration` (0.1 → 0.5), and in recommendations it is `rec_explore_max·exploration` (≤ 0.3), each divided by the facet boost. Coverage (Stage 1) lasts until the evidence mass reaches `coverage_mass = 6` **and** at least one item is liked (feed mode has no coverage phase). Muting `f0` makes every slot `explore`.
- **Profile confidence** is `1 − uᵀΣ_w u / σ_w²` along `u = ŵ/‖ŵ‖`: the share of prior variance removed along the taste direction (0 before any evidence). It is computed as `‖L⁻¹[u; 0]‖²` with one triangular solve (2026-12-30, MLR-07): the earlier form read the full inverse `H⁻¹`, whose last-ulp value depended on the BLAS summation order, which made `make eval` rows differ in the 16th digit between runs. It is a variance-reduction share, **not** a probability that the facet is right. `diagnostics` reports the posterior entropy (nats), `tr Σ_w`, the top variances, the effective evidence `Σ c`, the gradient norm and steps, and the EIG of the last answered pair under the posterior before it was answered.
- **Strategy C** keeps one ADR-0004 posterior per facet. Facets come from online DP-means (Kulis & Jordan 2012), a CRP-like birth rule, over the likes in the served embedding space. The birth threshold is the q75 cosine of 4,096 seeded random catalog pairs, and a facet's id is `"f" + blake2b(founder item id)`. Each facet's likelihood gets its own likes, dislikes soft-assigned by a softmax over `cos/0.1`, and the comparisons whose winner is nearest to it. Recommendations interleave facets by smooth weighted round-robin over `weight × boost` (0 if muted), with MMR across facets.
  - **Amendment 2026-12-30 (MLR-04): merge and prune.** Growth alone over-segmented noisy users (main run: 4.34 profile facets per G2 `noisy_20` session, 302 of 500 at the cap of 5; 2.54 for unimodal users against 2.38 for 2-mode users), and every spurious facet took recommendation slots. After the online pass, clusters whose centroids have drifted to `cos ≥ τ_birth` are **merged** (the older founder keeps its id). A cluster becomes a slot-holding facet only when its member weight reaches `min_facet_mass` (2.0, two likes) and its like share in its region (likes over likes plus the dislikes nearest to it within `τ_birth`) reaches `min_like_share` (0.5); lighter or mostly-rejected clusters stay *candidates* whose likes still feed the global posterior. At most `max_facets = 5` facets (the heaviest), of up to 20 tracked clusters. Both new parameters are **Proposed**; the tuning study's `facet_prune_off` and `facet_mass_only` runs measure them. Facet ids stay stable for appended likes; a facet can disappear by merging into an older one, at the cap, or when later dislikes push its like share below the threshold.
  - **Labels (UX2-03).** With a `label_vocabulary` (`tastegraph_ml.labels`: about 100 aesthetic phrases embedded with the SigLIP 2 text tower), a facet is named by the two phrases closest to its representatives' mean image vector that clear a margin over the median phrase score; otherwise by its dominant categories. Labels never rank (tested).
- **`hybrid`** = coverage plus Rocchio before the first like, B's EIG pairs for pair mode, and C's facets for swipe / grid / feed, the profile and recommendations. Since 2026-12-30 "before the first like" is literal: once any like exists, `recommend` uses C, which ranks by its global posterior until a cluster holds slots (before, Rocchio also covered every session where C had no facet). Facet edits reach C only (B's and Rocchio's `f0` is not a hybrid facet).

## Consequences

- B's update cost is a handful of small dense solves, so the posterior can stay in-process in the API (consistent with ADR-0006's real-time/async split). The fit itself uses well under 1% of the selection budget at every candidate `d` (measured below). The remaining budget goes to EIG scoring and catalog scans, which are **TBD (measured in Phase 2)**.
- Laplace can be **overconfident** early in a session. Phase 2 will add a calibration check of predictive probabilities on held-out simulated pairs (reliability curve and Brier score). It will also run an offline comparison against a Pólya-Gamma Gibbs reference on a few logged sessions. **Status 2026-12-30 (MLR-12):** the eval harness now reports a *predictive* calibration of the recommendation score `P(like)` against the simulated user's true `P(like)` (ECE and expected Brier, `predictive_calibration` in `report.json`) for B, C and the hybrid. Calibration of pairwise `P(a ≻ b)` and the Pólya-Gamma reference are **TBD (Phase 3)**. The earlier facet-confidence ECE compares a variance-reduction share with an outcome and is reported as a heuristic only. If calibration is poor, the first remedy is a larger prior variance or a variance inflation factor, not a new inference method. A switch to EP would need an amendment to this ADR.
- B is **unimodal by construction** (one linear direction). The "two distinct aesthetics" case is left to C (`multifacet`) and the hybrid. The eval harness reports B's failure on multi-modal users honestly rather than hiding it.
- Refit-from-list makes the state grow linearly with interactions. At brief-scale sessions this is negligible. A cap (for example, keep the last N observations plus a summarised prior) is the documented escape hatch if feed sessions ever grow long.
- `scipy` is used for `cho_factor` / `cho_solve` / `expit`. **mypy --strict needs `scipy-stubs`** in the workspace dev group, which this agent does not own. It is flagged to the orchestrator.

## Measurements

One Laplace update: 40 observations (20 pairwise plus 20 unary rows; each row independently gets weak weight 0.5 with probability 0.25), 5 Newton steps with a Cholesky solve each, then the full covariance `H⁻¹`. 2000 timed repeats after 50 warm-up runs, on synthetic unit-norm features. Benchmark source: `packages/ml/benchmarks/bench_laplace.py`.

Command, run on 2026-12-29 from the repo root in the synced uv workspace:

```
$ uv run --frozen python packages/ml/benchmarks/bench_laplace.py
python=3.12.5 numpy=2.6.0 scipy=1.18.1 machine=arm64 system=Darwin
    d  n_obs  steps   p50 ms   p95 ms   p99 ms     |grad|
   32     40      5    0.191    0.196    0.200   3.99e-16
   64     40      5    0.244    0.250    0.255   6.35e-16
  128     40      5    0.502    0.517    1.021   5.27e-16
```

An earlier run of the same script, in a scratch venv (Python 3.12.14, same numpy/scipy), gave p95 0.197 / 0.259 / 0.541 ms for d = 32 / 64 / 128. A `--json` run in that venv gave p95 0.198 / 0.261 / 0.545 ms. The p95 differences between runs are within 5%. The single d = 128 p99 of 1.021 ms above is a tail outlier (that venv's p99 was 0.553 ms).

- Machine: Apple M3 Pro (`sysctl -n machdep.cpu.brand_string`). numpy's BLAS is Accelerate (`numpy.show_config()`).
- `|grad|` is the gradient norm of the negative log posterior at the returned mean. It is ~1e-16 at every `d`, so 5 Newton steps reached machine-precision convergence on this synthetic problem. Real sessions with near-separable evidence may need the backtracking path. That is **TBD (Phase 2)**, covered by a property test that every fit returns finite values.
- Arithmetic from the numbers above: the worst p95 across all three runs (d = 128, 0.545 ms) is 0.45% of the 120 ms selection budget.
- **Measured in Phase 2** (below): EIG scoring over the shortlist, Thompson draws and full-catalog scoring inside `select_next` / `recommend`, and fits with 24 and 120 interactions. End-to-end p95 *inside the API* is measured by the API's own benchmarks, not here.
- **ML-8 (deferred).** The table above was recorded with numpy 2.6.0, and the lockfile now pins 2.5.5. Re-running `bench_laplace.py` is deferred again in Phase 2. The load average during this work was 9.6–48 (`uptime`), so new numbers would measure the machine's contention, not the code.

### Phase 2 measurements (`packages/ml`)

**EIG quadrature vs Monte Carlo.** These are the largest absolute errors in bits of the Gauss–Hermite BALD estimate over a 41 × 41 grid of `|m| ≤ 4`, `sd ≤ 4`, against a Monte Carlo reference (400,000 antithetic draws per point, seed 0), with the median cost of scoring one 48-row shortlist (the full 48 × 48 matrix that `pair_eig` evaluates, i.e. 1,128 distinct pairs). Re-measured 2026-12-30 with the committed benchmark (MLR-03; the 2026-12-29 table came from uncommitted scripts and is superseded), load average 3.6 at the start:

```
$ VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
    uv run --frozen python packages/ml/benchmarks/bench_eig.py
python=3.12.5 numpy=2.5.5 machine=arm64 |m|<=4.0 sd<=4.0 grid=41x41 mc=400000
```

| nodes | max error (bits) | ms per 1,128 pairs |
|---|---|---|
| 16 | 1.06e-2 | 0.522 |
| 24 | 3.22e-3 | 0.802 |
| 32 | 1.45e-3 | 1.040 |
| 48 | 7.51e-4 | 1.502 |

With `--sd-max 8 --nodes 16 32 48 64` the worst errors were 8.52e-2 / 2.70e-2 / 1.09e-2 / 5.27e-3 bits. The Monte Carlo reference is itself noisy: each entropy term lies in [0, 1] bit, so its standard error is at most 1/√400,000 ≈ 1.6e-3 bits per grid point, and errors of about 1e-3 or less (the 32- and 48-node rows) cannot be told apart from the reference's noise. The default stays 32 nodes: error about 1.5e-3 bits for `sd ≤ 4` at about 1 ms per shortlist; `tests/test_posterior.py` keeps the 32-node Monte Carlo check at tolerance 2e-3 and `tests/test_bench_eig.py` runs the benchmark on a small grid.

**End-to-end strategy calls.** `packages/ml/benchmarks/bench_strategies.py` times every strategy at N = 1k / 5k / 10k and D × d = 768 × 64, 768 × 128, 1536 × 64 and 1536 × 128 (1,536 = the `hybrid` embedding). Each timing is a cold state copy (posterior and facets refit inside the call) after a 24-interaction session (12 swipes, 10 pairs, 2 grids), with 50 repeats. Command, 2026-12-29:

```
$ VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    uv run --frozen python packages/ml/benchmarks/bench_strategies.py --repeats 50
python=3.12.5 numpy=2.5.5 machine=arm64 system=Darwin blas_threads=1
```

Load averages were 15.9 at the start and 9.6 at the end (`uptime`), so the machine was **busy** and the p95s include scheduler noise. Re-measuring on an idle machine stays deferred (ML-8). The worst p95 over the whole grid, by strategy (ms):

| strategy | worst `select_next` p95 (config) | worst `recommend n=24` p95 (config) | worst `update+refit` p95 |
|---|---|---|---|
| bayes_bt | 13.9 (grid, 10k, 1536 × 128) | 5.2 (1k, 1536 × 128) | 3.0 |
| multifacet | 49.1 (grid, 10k, 1536 × 128) | 23.0 (5k, 768 × 128) | 12.4 |
| hybrid | 77.4 (grid, 10k, 768 × 128; p50 38.7) | 87.5 (5k, 768 × 128; p50 26.4) | 14.6 |

Every p95 is under the ADR-0006 budgets (selection < 120 ms, recommendations < 300 ms). The first run of the same command, before the MMR similarity update in C was restricted to the facet heads, had load average 43.6 and a worst selection p95 of 106.1 ms (`hybrid` feed, 1k, 1536 × 64; p50 16.8 ms). That outlier came from the load, not the size: the 10k rows of the same run were lower. With 120 interactions instead of 24 (`--strategies bayes_bt multifacet hybrid --sizes 10000 --configs 1536x128 --history 120`), the worst p95 was 77.0 ms (`hybrid` feed, p50 27.9) and the worst `recommend` p95 was 31.8 ms (`multifacet`).

**State size.** The serialized `to_dict()` JSON for a 10k × 768 × 128 synthetic session is 4,906 / 5,007 / 5,869 bytes (`bayes_bt` / `multifacet` / `hybrid`) after 24 interactions, and 20,594 / 20,751 / 21,602 bytes after 120. That is the ledger plus params; nothing scales with `d`. A persisted `d = 128` covariance would have been 129² float64 = 133 KB per facet.

### Tuning-split ablations (2026-12-30, first tuning run, catalog `pv2-a9aca7b182b7`; superseded)

`uv run --frozen tastegraph-eval run --config packages/eval/configs/tuning.toml --out docs/eval/tuning --checkpoint-dir data/derived/eval_runs --workers 5`: 5,040 tasks, 15,120 sessions, 0 errors, `total=475.9s` (code hash `804c0abe156f`, run key `205d52bf4709`). **Tuning** users only: 30 per type, 2 replicates, G1 + G2, types unimodal / multimodal / noisy_20, i.e. 90 users per family. Paired NDCG@24 differences against `tune_base` (served defaults) after 40 interactions; tables in [docs/eval/tuning/RESULTS.md](../eval/tuning/RESULTS.md), facet counts from `tastegraph-eval analyze` ([analysis.json](../eval/tuning/analysis.json)). The 95% CI half-widths of these paired differences are 0.009–0.057, so at 80% power the runs detect differences of roughly 0.013–0.081 (≈ 1.43 × the half-width); smaller effects read as "no difference found".

- **C merge / prune (chosen here).** Before the final defaults, a scoping run on the same tuning users (`multifacet` only; merge quantile 0.75 / 0.90 / 0.95 / 0.99 and like share 0 / 0.3 / 0.5) (scratch config, not committed; its comparisons are repeated by the committed study below) showed the trade-off: merging at the birth threshold (0.75) collapsed multi-modal G2 users to about one facet and dropped mode recovery to B's level, while 0.99 kept spurious facets. The defaults `merge_quantile = 0.95`, `min_facet_mass = 2`, `min_like_share = 0` were then checked in the full tuning study:
  - `facet_prune_off` (no merge, no mass threshold, as in the first full run): NDCG@24 **−0.050 [−0.083, −0.018]** (C, G2) and −0.042 [−0.062, −0.023] (C, G1); profile facets for `noisy_20` users 4.60 (G2) / 4.32 (G1) against 1.43 / 1.65 at the defaults; multi-mode recovery 0.575 against 0.464 (G2). The prune costs some recovery and buys accuracy and far fewer spurious facets.
  - `merge_q0.75`: +0.022 [−0.003, 0.048] (C, G2), but recovery 0.308 (G2), i.e. B's level (0.336). `merge_q0.99`: −0.032 [−0.051, −0.015] (C, G2), noisy_20 facets 2.22.
  - `like_share_0.5`: −0.003 [−0.036, 0.031] (C, G2), recovery 0.386, so the like-share prune stays off.
  - `birth_q0.85`: −0.002 [−0.020, 0.017] (C, G2); the birth quantile stays 0.75.
- **Not changed yet** (each would need its own amendment and a new evaluation run):
  - **Exploration** is the largest effect: at 0.1, +0.134 [0.092, 0.175] (B, G2), +0.102 [0.060, 0.144] (C), +0.111 [0.071, 0.151] (hybrid); at 0.9, −0.046 to −0.064. NDCG penalizes the wildcard slots by construction, so the choice also needs a diversity / discovery criterion. The slider default belongs to the API and the UI (outside `packages/ml`).
  - **Grid evidence:** `grid_unary` is +0.034 [0.011, 0.056] for C and +0.034 [0.012, 0.057] for the hybrid on G2, +0.008 [−0.013, 0.030] for B. Unary negatives may suit C better than the normalized pairwise rows; a candidate for the next tuning round.
  - **PCA dimension:** 32 vs 64, +0.032 [−0.011, 0.072] (B, G2); 128, −0.027 [−0.065, 0.011]. No detectable difference; 64 stays.
  - **Evidence weights ×2** (both / neither and unpicked): +0.014 [−0.020, 0.048] (B, G2). No detectable difference.
  - **Space:** DINOv2 −0.109 [−0.152, −0.068] (C, G2), −0.039 [−0.081, 0.002] (B, G2); SigLIP 2 alone −0.002 [−0.045, 0.041] (B, G2). The served hybrid space stays.

### Tuning-split ablations, second run (2026-12-30, catalog `pv2-23bd83d6c991`; superseded)

`make eval-tuning` (= `uv run tastegraph-eval run --config packages/eval/configs/tuning.toml --out docs/eval/tuning --checkpoint-dir data/derived/eval_runs`, 6 workers): 5,040 tasks, 15,120 sessions, 0 errors, `total=394.5s` (code hash `05a465eefd34`, run key `ceb94155dfe2`), same tuning users and config as the first tuning run, on the curated catalog and bundle format 2. The 95% CI half-widths of the B / C / hybrid comparisons are 0.005–0.052; 68 comparisons, no multiplicity correction. It supersedes the first tuning run above; the first run's **space** results used the hybrid space's clusters, medoids and map for every space (MLR-01) and are void.

- **C merge / prune:** `facet_prune_off` −0.040 [−0.073, −0.008] (C, G2), −0.014 [−0.035, 0.005] (C, G1); `noisy_20` facets 4.23 vs 1.55 at the defaults; multi-mode recovery 0.503 vs 0.378 (G2). `merge_q0.75` +0.043 [0.014, 0.074] and `like_share_0.5` +0.034 [0.004, 0.066] (C, G2), but recovery 0.306 / 0.358, about B's 0.322. `merge_q0.99` −0.031 [−0.049, −0.013]. `birth_q0.85` +0.008 [−0.010, 0.026]. **No default changed**: the chosen point stays a compromise between accuracy and recovery; a change needs its own amendment and evaluation run.
- **Exploration** 0.1: +0.112 [0.064, 0.162] (B), +0.116 [0.066, 0.165] (C), +0.109 [0.063, 0.153] (hybrid) on G2; 0.9: −0.049 to −0.073. Not changed here (API / UI default).
- **Grid evidence:** `grid_unary` +0.028 [0.006, 0.052] (C, G2), +0.009 for B and the hybrid (CIs include 0).
- **Space (per-space geometry):** DINOv2 −0.058 [−0.102, −0.011] (B), −0.091 [−0.133, −0.048] (C), −0.096 [−0.139, −0.052] (hybrid) on G2; SigLIP 2 alone −0.022 [−0.068, 0.026] (B). The served hybrid space stays.
- **PCA / weights:** PCA 128 −0.062 [−0.105, −0.018] (B, G2); PCA 32 +0.036 [−0.015, 0.089] (B), +0.060 [0.014, 0.107] (C; cluster CI includes 0); weights × 2 +0.030 [−0.011, 0.071] (B), +0.047 [0.007, 0.086] (C; cluster CI includes 0). 64 dimensions and the weights stay.

### Tuning-split ablations, third run (2026-12-30, catalog `pv2-9554f8297ba5`)

`make eval-tuning`, same command, users and config as the second run, on the studio-photo catalog of the Phase 2 second fixer pass (4,664 items; UX2-07): 5,040 tasks, 15,120 sessions, 0 errors, `total=352.1s` (code hash `05a465eefd34`, run key `ab03446ee5d8`). The 95% CI half-widths of the B / C / hybrid comparisons are 0.007–0.048; 68 comparisons, no multiplicity correction. It supersedes the second tuning run; commentary in `docs/eval/ANALYSIS.md`.

- **C merge / prune:** `facet_prune_off` −0.051 [−0.081, −0.021] (C, G2), −0.023 [−0.042, −0.005] (C, G1); `noisy_20` facets 4.37 vs 1.37 at the defaults; multi-mode recovery 0.483 vs 0.414 (G2). `merge_q0.75` +0.016 [−0.007, 0.039] and `like_share_0.5` +0.009 [−0.021, 0.039] (C, G2), with recovery 0.319 / 0.342, about B's 0.322. `merge_q0.99` −0.026 [−0.041, −0.012]. `birth_q0.85` −0.022 [−0.043, −0.001]. **No default changed.**
- **Exploration** 0.1: +0.095 [0.049, 0.142] (B), +0.103 [0.061, 0.146] (C), +0.120 [0.078, 0.161] (hybrid) on G2; 0.9: −0.049 to −0.057. Not changed here (API / UI default).
- **Grid evidence:** `grid_unary` −0.005 [−0.027, 0.016] (C, G2), +0.014 (B) and +0.001 (hybrid), CIs include 0.
- **Space (per-space geometry):** DINOv2 −0.009 [−0.049, 0.034] (B), −0.130 [−0.169, −0.090] (C), −0.118 [−0.157, −0.078] (hybrid) on G2; SigLIP 2 alone +0.007 [−0.042, 0.053] (B). The served hybrid space stays.
- **PCA / weights:** PCA 128 −0.001 (B, G2), −0.035 [−0.073, 0.004] (C); PCA 32 +0.046 [0.000, 0.091] (B; cluster CI includes 0); weights × 2 +0.019 [−0.011, 0.050] (B), +0.011 [−0.025, 0.049] (C). 64 dimensions and the weights stay.

## Amendment 2026-12-30 (Phase 3): hybrid v2, C's penalised split / merge, score parts

Written before any Phase 3 tuning run. Selection rules for the new defaults are fixed here
first, then applied to the tuning-split results; the evaluation split is never used for them
(ADR-0007 amendment 2026-12-30, Phase 3).

- **C's penalised split / merge (MLR-04 residual).** New `MultiFacetParams.facet_penalty`
  (default 0 = off, the Phase 2 behaviour). After the online DP-means pass and the quantile
  merge, clusters are split (deterministic weighted 2-means) while the drop in weighted SSE
  exceeds `lambda`, then merged (smallest Ward cost first) while the Ward cost is below `lambda`.
  This is coordinate descent on the DP-means objective `SSE + lambda K` (Kulis & Jordan 2012),
  with `lambda = facet_penalty x 2 (1 - tau_birth)`: in units of the cost the online pass
  already charges for opening a cluster. Splits keep the founder's id on the founder's side.
- **hybrid v2.** `hybrid` ranks every exploit recommendation with `bayes_bt`'s global
  posterior inside `multifacet`'s facet regions (nearest facet centroid). C's allocation sets
  the slot counts; the profile and the editable facets are C's. New `HybridParams.facet_blend`
  (weight of the facet posterior in the in-region relevance, default 0) and
  `facet_selection` (swipe / grid / feed from C, default True, or from B). Docstring:
  `tastegraph_ml.strategies.hybrid`.
- **Score parts (P2-COR-05).** Every strategy writes the additive parts of `Scored.score`
  into the frozen `Scored.tags` field as `score_part:<name>=<value>`.
  `tastegraph_ml.score_parts` reads them back. For a posterior strategy, the parts are
  `taste_match = sigma(w^T z + b)` and `uncertainty = P(like) - taste_match`. Each strategy's
  names are listed in that module.
- **Selection rules (tuning split, `packages/eval/configs/tuning_p3_scoping.toml`,
  reference run `p3_base`):**
  - *C's facet defaults.* Candidates: `facet_penalty` in {0, 0.5, 1, 2} and `min_facet_mass` in
    {2, 1}, as run in the config. Choose the candidate with the highest G2 `multimodal` facet
    recovery for `multifacet` (`tastegraph-eval analyze`), subject to two conditions:
    - (i) its G2 NDCG@24 ablation difference vs `p3_base` has a paired 95% CI lower bound
      > −0.01;
    - (ii) the mean profile facet count of G2 `unimodal` sessions is at most the base value
      + 0.25.
    Ties go to the candidate closest to the base.
  - *hybrid v2.* Candidates: `facet_blend` in {0, 0.25, 0.5} and `facet_selection` in
    {True, False}, as run. Choose the candidate with the highest G2 NDCG@24 for `hybrid`, among
    those whose G2 `multimodal` facet recovery is ≥ `bayes_bt`'s in `p3_base`. If none
    qualifies, choose the highest facet recovery.
  - If C's defaults change, the hybrid candidates are re-checked with the new C defaults in
    the final `make eval-tuning` run before the defaults are frozen.

### Phase 3 scoping result and stage 2 (pre-registered 2026-12-30, after the scoping run)

The scoping run is `tuning_p3_scoping.toml`: run key `d060eaae06da`, 3,600 tasks, 6,480
sessions, 0 errors, `total=205.7s`. It ran on bundle `pv2-6bf62ff330e9` (4,447 items,
near-duplicate cosine 0.96). The tables are in `docs/eval/tuning/p3_scoping/`. The penalised
runs used a single split-then-merge pass. The code now alternates the two passes until neither
changes anything, which is a fixed point of the objective. Each rule above was applied as
written:

- **C's facet defaults: the rule keeps the base** (`facet_penalty` 0, `min_facet_mass` 2). No
  other candidate meets both conditions.
  - Condition (i) fails for every candidate: each G2 NDCG@24 CI lower bound is ≤ −0.017
    (90 G2 users).
  - Condition (ii) fails for every candidate that improves facet recovery. With
    `min_facet_mass` 1, G2 `multimodal` facet recovery rises to 0.611 (base 0.481), but G2
    `unimodal` sessions carry 1.82 facets against a limit of 1.37.
  - `facet_penalty` 2 removes the over-segmentation: 1.02 facets for unimodal sessions and 1.07
    for `noisy_20`. But it lowers multimodal recovery to 0.408.
  - `facet_penalty` 1 sits between: 1.73 unimodal facets, recovery 0.597.
- **hybrid v2: `facet_blend` 0.5, `facet_selection` True.** Every hybrid candidate's G2
  multimodal recovery (0.475–0.492) is ≥ `bayes_bt`'s 0.311. The highest G2 NDCG@24 is at
  blend 0.5 (0.348). The others: blend 0.25 0.346, blend 0 0.344, selections from B 0.340.

**Provenance and code drift (Phase 3 gate, reviews P3-INT-01 and P3-INT-04).**

- The `run_key` and `code_hash` inside `docs/eval/tuning/p3_scoping/report.json` (`d0430d843557`
  / `8a1dabe2755b`) and `docs/eval/tuning/p3_stage2/report.json` (`56a7b737d979` /
  `3e239ee795b9`) were taken at the **end** of those runs, after source files had been edited
  while the runs were in flight. The checkpoint keys `d060eaae06da` (scoping) and
  `374c92045c15` (stage 2) are the authoritative provenance: they were fixed at the start of each
  run, and the spawned workers imported the code once, at the start. The runner now takes both
  values once at the start and flags a change during the run (`code_changed_during_run`,
  `code_hash_end`, and a warning in RESULTS.md; `packages/eval/tests/test_checkpoint.py`).
- Besides the penalised C runs, **hybrid's code also changed after the scoping run**. Its rows
  do not reproduce at code hash `87e7ec75822a`; the multifacet rows of the same tasks do. The
  hybrid defaults chosen here (blend 0.5, selection True, a +0.004 margin, which is noise) were
  re-checked on the final code in run `51ee172b21c5` (`hybrid_blend_0`, `hybrid_select_bayes`
  below), and neither alternative beat them.

**Stage 2 (C only).** Written before it runs; its results are the ones that count. The scoping
frontier lies between penalties 1 and 2, and 90 users cannot resolve a 0.01 margin (CI
half-width about 0.026). So stage 2 runs the same rule with more power.

- **Setup:** `packages/eval/configs/tuning_p3_stage2.toml`, tuning split, G2 only, types
  `unimodal` / `multimodal` / `noisy_20`, 200 users per type, 2 replicates, `multifacet` only,
  the fixed-point code.
- **Candidates:** `facet_penalty` in {1.25, 1.5, 1.75} × `min_facet_mass` in {2, 1}, against
  the base (0, 2).
- **Rule:** unchanged. Highest G2 multimodal recovery, subject to (i) a G2 NDCG@24 CI lower
  bound > −0.01 vs the base and (ii) unimodal facets ≤ base + 0.25. If nothing qualifies, the
  base stays and MLR-04's residual is reported as not fixed.

### Phase 3 stage 2 result: C's penalty stays off (MLR-04 residual not fixed)

The stage-2 run is `tuning_p3_stage2.toml`: run key `374c92045c15`, 8,400 tasks, 8,400
sessions, 0 errors, `total=393.6s`. Output is in `docs/eval/tuning/p3_stage2/`; facet numbers
come from `tastegraph-eval analyze`. All rows are G2 users of the tuning split, 600 per
candidate (200 per type).

| Candidate | NDCG@24 | diff vs base [95% CI] | multimodal recovery | facets: unimodal / multimodal / noisy_20 |
|---|---:|---|---:|---|
| base (penalty 0, mass 2) | 0.351 | — | 0.512 | 1.23 / 1.59 / 1.43 |
| penalty 1.25, mass 2 | 0.324 | −0.027 [−0.038, −0.017] | 0.561 | 1.46 / 1.74 / 1.41 |
| penalty 1.25, mass 1 | 0.325 | −0.026 [−0.037, −0.015] | 0.578 | 1.44 / 1.75 / 1.42 |
| penalty 1.5, mass 2 | 0.340 | −0.012 [−0.023, −0.001] | 0.520 | 1.25 / 1.54 / 1.18 |
| penalty 1.5, mass 1 | 0.342 | −0.010 [−0.021, +0.001] | 0.536 | 1.24 / 1.56 / 1.18 |
| penalty 1.75, mass 2 | 0.357 | +0.006 [−0.005, +0.016] | 0.485 | 1.10 / 1.39 / 1.07 |
| penalty 1.75, mass 1 | 0.357 | +0.006 [−0.005, +0.017] | 0.500 | 1.10 / 1.41 / 1.07 |

- **Applying the rule.** Only penalty 1.75 passes condition (i), and its multimodal recovery
  is below the base's. **The default stays `facet_penalty = 0`.** No other default changes.
- **The trade-off is clear.**
  - A smaller penalty (more splits) gives multimodal users more facets and better recovery,
    but costs ranking accuracy.
  - A larger penalty removes C's over-segmentation of unimodal and noisy users. For
    `noisy_20` sessions it goes from 1.43 to 1.07 facets, with no loss of NDCG. But it also
    merges true second tastes.
  - No setting on this frontier improves multimodal recovery while keeping NDCG within the
    0.01 margin.
- **MLR-04's residual (C under-segments multi-modal users) is therefore not fixed.** The
  penalised pass stays in the code (`facet_penalty`, off by default). Its frontier is
  documented here, in `docs/eval/tuning/p3_stage2/` and in `docs/eval/ANALYSIS.md`.

### Tuning-split ablations, fourth run (2026-12-30, Phase 3, catalog `pv2-6bf62ff330e9`)

The run is `make eval-tuning` (`tuning.toml` plus `explore_0.3`, `facet_penalty_1.75`,
`hybrid_blend_0` and `hybrid_select_bayes`): run key `51ee172b21c5`, code hash `3e239ee795b9`,
6,480 tasks, 18,000 sessions, 0 errors, `total=501.5s`. It ran with the Phase 3 code at the
defaults then in force: hybrid v2 with `facet_blend` 0.5, C's penalty off, exploration
**0.5**. So `tune_base` is the 0.5 reference that the exploration rule compares against.

*Reproducibility (Phase 3 gate, review P3-INT-02).* The run took exploration 0.5 from the then
ledger default, which is 0.3 since. `tuning.toml` now pins `exploration = 0.5` in `tune_base`
and in every run that is not an `explore_*` run, so a re-run measures the same design (0.5 base;
the other ablations at 0.5) instead of silently comparing `explore_0.3` with 0.3. The pin sends
a `set_exploration` event at session start, which re-keys the strategies' RNG, so the rows are
not byte-identical: a re-run of 8 evenly spaced tasks of this checkpoint with the pinned config
gave 1 of 8 identical rows (the `explore_*` task; `det.py` sample, 2026-12-30). Byte-identical
reproduction of `51ee172b21c5` needs code hash `3e239ee795b9` (ledger default 0.5). All the
non-exploration ablations below were measured at exploration 0.5, not at the served 0.3; a
default chosen from them later needs a re-run at 0.3.

Tables: `docs/eval/tuning/RESULTS.md`. Facet numbers come from
`docs/eval/tuning/analysis.json`. All values below are G2, paired vs `tune_base`, with the
95% CI over 90 users.

- **`tune_base` NDCG@24:** `bayes_bt` 0.354, `hybrid` (v2) 0.348, `multifacet` 0.347,
  `rocchio_mmr` 0.291. Multimodal facet recovery: 0.311 / 0.489 / 0.481 / 0.317.
- **Exploration.** This is the pre-registered rule; the decision is in the ADR-0007 amendment
  and `docs/DECISIONS_LOG.md`.

  | Run | `bayes_bt` diff | `hybrid` diff | ILD@24 ratio vs 0.5 (B / hybrid) | multimodal recovery (B / hybrid) |
  |---|---|---|---|---|
  | `explore_0.1` | +0.133 [+0.096, +0.172] | +0.092 [+0.057, +0.127] | 0.847 / 0.855 | 0.364 / 0.475 |
  | `explore_0.3` | +0.094 [+0.056, +0.133] | +0.070 [+0.030, +0.109] | 0.903 / 0.905 | 0.356 / 0.503 |
  | `explore_0.9` | −0.056 [−0.087, −0.025] | −0.043 [−0.080, −0.005] | n/a | 0.300 / 0.444 |

  0.1 fails condition (c): it loses more than 10% of the diversity. **0.3 qualifies, so the
  default becomes 0.3** (`tastegraph_ml.ledger.DEFAULT_EXPLORATION`).
- **hybrid v2 around its defaults.**
  - `facet_blend` 0 (pure B ranking): −0.004 [−0.009, +0.001].
  - Selections from B: −0.006 [−0.042, +0.029], multimodal recovery 0.492 vs 0.489.
  - Neither beats the chosen defaults.
- **`facet_penalty` 1.75:** −0.001 [−0.028, +0.027] for `multifacet`, with multimodal recovery
  0.453 vs 0.481. Not adopted (stage-2 rule above).
- **Observation outside the pre-registered set (no default changed):** `pca_32` gives
  `hybrid` +0.042 [+0.004, +0.081] and `multifacet` +0.046 [+0.012, +0.082]. A future tuning
  round could pick that up with its own pre-registered rule.

## Amendment 2026-12-30 (Phase 5): review fixes in `packages/ml`, tuning grid pointer

This amendment was written before any Phase 5 tuning or evaluation run. No default value
changes here. The defaults that Phase 5 may change are chosen by the rules pre-registered in
ADR-0007 ("Amendment 2026-12-30 (Phase 5)").

- **UX4-04: B shows its single taste honestly.**
  - **The decision.** `bayes_bt` ranks with one posterior direction, and its profile keeps one
    facet (`f0`).
  - **New in the profile and diagnostics.** After positives in two or more k-medoids clusters
    (`CatalogView.cluster_labels`), `profile().notes` adds "one overall taste: your likes span
    *k* catalog clusters, and this model keeps a single taste direction, so they are averaged
    into one; the multi-facet model keeps separate looks". `diagnostics()` (and hybrid's,
    through `posterior_diagnostics`) reports `liked_clusters`.
  - **Rejected alternative.** Clustered profile facets over a single-vector ranker would show
    facets that a mute or boost cannot act on. A coverage cap in `recommend()` would change B's
    ranking. That would need a new persisted parameter (`BayesParams` decodes its keys
    strictly) and a new pre-registration.
  - **Effect.** No ranking changes, so no evaluation number moves. The UI copy that shows the
    note belongs to the web owner.
- **COR-06: Rocchio wildcards carry no facet id.** `rocchio_mmr.recommend` used to tag its
  explore slots with `facet_id = "f0"`, so a muted `f0` still looked active on every
  wildcard. Explore slots now have `facet_id = None`, as in `bayes_bt`. The harness excludes
  wildcards from a faceted strategy's facet groups (MLR-10). A's facet recovery is therefore
  measured on its exploit slots only from Phase 5 on.
- **COR-04: one served-diversity constant.** `tastegraph_ml.defaults.DEFAULT_DIVERSITY = 0.3`
  is exported from `tastegraph_ml` and is the harness's `measure_diversity`. This change is
  additive. The API route default and the web client still carry their own literal 0.3, and
  their owners should switch to the constant.
- **P4-ML-03 / P4-ML-04: the tuning grid.** The grid now covers A's `gamma`, `prior_mass` and
  `pair_weight_total`, and the evidence weights. It covers B's, C's and hybrid's
  `prior_var_w` in {1, 4, 16}, the hybrid weight `w` in {0.25, 0.5, 0.75} (re-mixed from the
  bundle) and every strategy's own exploration. Rules E, A, P, S / W, C, H and R of the ADR-0007
  Phase 5 amendment choose from it.
- **P4-ML-10: docstrings.** The strategy docstrings now name what was tuned (C's merge /
  prune and penalty, and the shared exploration default) and what is still *(Proposed)*. They
  no longer say "pending" or "tuned in Phase 2".

### Tuning-split ablations, fifth run (2026-12-30, Phase 5, catalog `pv2-af83dde02a35`)

These runs follow the ADR-0007 Phase 5 pre-registration (section SHA-256 `96275934…`, written
before any Phase 5 run), on the revised 3,465-item catalog. The rules were applied by
`tastegraph_eval.phase5_rules` (`packages/eval/src/tastegraph_eval/phase5_rules.py`). Its output is
`docs/eval/tuning/rules_first_pass.json` (first pass) and `docs/eval/tuning/rules.json`
(the re-run that counts). Both runs were `make eval-tuning` with `--allow-dirty`, because agents
may not commit in Phase 5. Both ran at git `13d3c88` plus the uncommitted Phase 5 tree, with code
hash `fe5dff08a865`. Each had 10,440 tasks, 27,000 sessions and 0 errors.

- **First pass:** run key `901d62f5fd00`, `total=839.8s`.
  - **Rule L failed.** `tune_base`'s G1 `unimodal` swipe like-rate was 0.0955, below the
    [0.10, 0.60] band. The other three checks passed: G1 multimodal 0.220, G2 unimodal 0.235,
    G2 multimodal 0.223.
  - The rule's remedy was applied: `g1_tau` 0.5 → 0.4 in both `tuning.toml` and `full.toml`.
    Then the whole study was re-run once.
- **Re-run:** run key `5ae05c0d1434`, `total=944.1s`, config sha256 prefix `33e6d7aefc96`.
  - Rule L passes: G1 unimodal 0.115, G1 multimodal 0.256, G2 unimodal 0.235, G2 multimodal
    0.223.
  - `g1_tau` touches only G1. All 5,220 G2 tasks have identical session rows in both passes,
    apart from the latency timings.
  - Every rule below reads the re-run.

All Δ values are G2 NDCG@24 at budget 23, paired against `tune_base`, with the 95% user CI
over 90 users (30 per type × 3 types, 2 replicates). At that n, a CI half-width is about 0.03 to
0.05, so only large effects can qualify. `tune_base` G2 NDCG@24 is: `bayes_bt` 0.295, `multifacet`
0.275, `hybrid` 0.270, `rocchio_mmr` 0.265. G2 multimodal facet recovery is 0.325 / 0.406 /
0.400 / 0.239 in the same order.

| Rule | Outcome | Deciding numbers |
|---|---|---|
| E (exploration) | **shared default stays 0.3**. Tuned per strategy: A 0.3, B 0.3, C **0.1**, hybrid **0.1** | At 0.1: B +0.036 [−0.002, +0.076] (fails (a)); C +0.035 [+0.0004, +0.069]; hybrid +0.037 [+0.003, +0.070]. Both pass (b) and (c): ILD 0.377 / 0.378 vs 0.398 / 0.404. A at 0.1 / 0.5 / 0.9: −0.004 / +0.000 / −0.005, none qualifies. 0.5 and 0.9 do not qualify for any strategy |
| A (A's own) | nothing adopted | Best G2 Δ: `prior_mass` 0.5 +0.021 [−0.010, +0.055]; `pair_weight_total` 0.5 +0.015 [−0.010, +0.041]; weights ×2 +0.015 [−0.011, +0.043]; `gamma` 0.5 +0.010 [−0.022, +0.044]. None has a lower bound above 0 |
| P (prior variance) | nothing adopted | `prior_var_w` 1 cuts G2 ECE for B 0.080 → 0.027, C 0.095 → 0.043, hybrid 0.112 → 0.055. But it is not non-inferior on NDCG: B −0.006 [−0.040, +0.028], C −0.010 [−0.042, +0.022], hybrid −0.005 [−0.039, +0.027]. 16 is worse on both counts. B's calibration stays a reported limitation |
| S / W (space) | hybrid at w 0.5 stays | SigLIP 2 alone: B G2 +0.012 [−0.038, +0.061], G1 +0.004 [−0.022, +0.031]; hybrid G2 +0.023 [−0.020, +0.066], G1 +0.024 [−0.003, +0.051]. Its lower bounds are below −0.01. w 0.75 vs 0.5: B +0.002, hybrid +0.014, neither improves. w 0.25 is worse (hybrid −0.073 [−0.114, −0.033]). DINOv2 alone (reported only): −0.056 to −0.076 for every strategy |
| C (C's segmentation, QA3-X06) | nothing adopted | `facet_prune_off` raises multimodal recovery 0.406 → 0.533 (+0.128) but G2 Δ is −0.017 [−0.044, +0.012] (fails non-inferiority). `birth_q0.85`: +0.044, below the +0.05 bar. `merge_q0.75`, `like_share_0.5` and `facet_penalty_1.75` lower recovery. `merge_q0.99` changes nothing (+0.000) |
| H (hybrid's own) | nothing adopted | `facet_blend` 0: +0.007 [−0.002, +0.016]. `facet_selection` false: +0.009 [−0.024, +0.043], recovery 0.467 vs 0.400 |
| R (PCA, grid, weights) | nothing adopted | No G2 Δ has a lower bound above 0. The best is B `grid_unary` +0.005 [−0.004, +0.016] |

**Consequences.**

- No default in `tastegraph_ml` changes. `DEFAULT_EXPLORATION` stays 0.3.
- `full.toml` gains the pre-registered secondary run `own_exploration`, with `multifacet` and
  `hybrid` at their tuned 0.1. It is reported next to `main`.
- A's tuned exploration equals the shared default, so it gets no `rocchio_own_exploration` run.
- Interactions between settings are not tested. Since nothing is adopted, `main` measures the
  served configuration unchanged.

## References

- Bradley, R. A. & Terry, M. E. (1952). *Rank analysis of incomplete block designs: I. The method of paired comparisons.* Biometrika 39(3/4), 324–345.
- Chu, W. & Ghahramani, Z. (2005). *Preference learning with Gaussian processes.* Proc. ICML 2005, 137–144.
- MacKay, D. J. C. (1992). *The evidence framework applied to classification networks.* Neural Computation 4(5), 720–736. (Laplace approximation for classification; probit approximation to the predictive.)
- Houlsby, N., Huszár, F., Ghahramani, Z. & Lengyel, M. (2011). *Bayesian active learning for classification and preference learning.* arXiv:1112.5745. (BALD.)
- Russo, D., Van Roy, B., Kazerouni, A., Osband, I. & Wen, Z. (2018). *A tutorial on Thompson sampling.* Foundations and Trends in Machine Learning 11(1), 1–96.
- Thompson, W. R. (1933). *On the likelihood that one unknown probability exceeds another in view of the evidence of two samples.* Biometrika 25(3/4), 285–294.
- Carbonell, J. & Goldstein, J. (1998). *The use of MMR, diversity-based reranking for reordering documents and producing summaries.* Proc. SIGIR 1998, 335–336.
- Kulis, B. & Jordan, M. I. (2012). *Revisiting k-means: new algorithms via Bayesian nonparametrics.* Proc. ICML 2012. (DP-means, used by strategy C.)
- Jaakkola, T. S. & Jordan, M. I. (2000). *Bayesian parameter estimation via variational methods.* Statistics and Computing 10, 25–37.
- Nickisch, H. & Rasmussen, C. E. (2008). *Approximations for binary Gaussian process classification.* JMLR 9, 2035–2078.
- Polson, N. G., Scott, J. G. & Windle, J. (2013). *Bayesian inference for logistic models using Pólya–Gamma latent variables.* JASA 108(504), 1339–1349.
- Rao, P. V. & Kupper, L. L. (1967). *Ties in paired-comparison experiments: a generalization of the Bradley–Terry model.* JASA 62(317), 194–204.
- Davidson, R. R. (1970). *On extending the Bradley–Terry model to accommodate ties in paired comparison experiments.* JASA 65(329), 317–328.
