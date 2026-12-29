# ADR-0004: Posterior method for model B (Bayesian Bradley–Terry + logistic preference model)

- **Status:** Accepted. The PCA dimension and the evidence weights below are **Proposed** defaults. They get fixed by ablation on *tuning* users in Phase 2 (never on evaluation users).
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

## Consequences

- B's update cost is a handful of small dense solves, so the posterior can stay in-process in the API (consistent with ADR-0006's real-time/async split). The fit itself uses well under 1% of the selection budget at every candidate `d` (measured below). The remaining budget goes to EIG scoring and catalog scans, which are **TBD (measured in Phase 2)**.
- Laplace can be **overconfident** early in a session. Phase 2 will add a calibration check of predictive probabilities on held-out simulated pairs (reliability curve and Brier score). It will also run an offline comparison against a Pólya-Gamma Gibbs reference on a few logged sessions. If calibration is poor, the first remedy is a larger prior variance or a variance inflation factor, not a new inference method. A switch to EP would need an amendment to this ADR.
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
- **Not measured yet: TBD (measured in Phase 2).** These include EIG scoring over the candidate-pair shortlist, Thompson draws plus scoring of the full catalog (`N × d` matvec), end-to-end `select_next` / `recommend` p95 inside the API, and fits with more than 40 observations.

## References

- Bradley, R. A. & Terry, M. E. (1952). *Rank analysis of incomplete block designs: I. The method of paired comparisons.* Biometrika 39(3/4), 324–345.
- Chu, W. & Ghahramani, Z. (2005). *Preference learning with Gaussian processes.* Proc. ICML 2005, 137–144.
- MacKay, D. J. C. (1992). *The evidence framework applied to classification networks.* Neural Computation 4(5), 720–736. (Laplace approximation for classification; probit approximation to the predictive.)
- Houlsby, N., Huszár, F., Ghahramani, Z. & Lengyel, M. (2011). *Bayesian active learning for classification and preference learning.* arXiv:1112.5745. (BALD.)
- Russo, D., Van Roy, B., Kazerouni, A., Osband, I. & Wen, Z. (2018). *A tutorial on Thompson sampling.* Foundations and Trends in Machine Learning 11(1), 1–96.
- Jaakkola, T. S. & Jordan, M. I. (2000). *Bayesian parameter estimation via variational methods.* Statistics and Computing 10, 25–37.
- Nickisch, H. & Rasmussen, C. E. (2008). *Approximations for binary Gaussian process classification.* JMLR 9, 2035–2078.
- Polson, N. G., Scott, J. G. & Windle, J. (2013). *Bayesian inference for logistic models using Pólya–Gamma latent variables.* JASA 108(504), 1339–1349.
- Rao, P. V. & Kupper, L. L. (1967). *Ties in paired-comparison experiments: a generalization of the Bradley–Terry model.* JASA 62(317), 194–204.
- Davidson, R. R. (1970). *On extending the Bradley–Terry model to accommodate ties in paired comparison experiments.* JASA 65(329), 317–328.
