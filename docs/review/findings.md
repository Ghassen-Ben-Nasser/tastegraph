# Phase 4 independent review: consolidated findings

Scope: HEAD `e07faf6`. Four independent reviewers (correctness, security, ml-method, ux) reviewed the product against the brief, and a separate verify pass checked every finding. Severities below are the **verified** severities. Findings that share a root cause are merged, and every original id is kept (joined with `+`). Refuted findings are listed in the appendix.

Severity scale: **blocker** breaks the demo or safety. **major** would be noticed by a demanding client or reviewer, or produces wrong numbers. **minor** is everything else.

Scratch evidence (test harnesses, scripts, screenshots) is under `/private/tmp/claude-601/s/386490371734/scratchpad/p4-*/`.

## Summary

| Severity \ Owner | api | ml-eval | pipeline | web | docs-infra | Total |
|---|---|---|---|---|---|---|
| blocker | 0 | 0 | 0 | 0 | 0 | 0 |
| major | 5 | 6 | 0 | 3 | 1 | 15 |
| minor | 3 | 4 | 0 | 8 | 3 | 18 |
| **Total** | 8 | 10 | 0 | 11 | 4 | 33 |

Refuted: 1 (UX4-10).

Merges:
- `correctness:COR-04` + `ml-method:P4-ML-06`: the eval measures at diversity 0, while the product serves 0.3.
- `correctness:COR-05` + `ml-method:P4-ML-08`: CI does not run e2e, eval-smoke or the pipeline DB tests, and the committed smoke output is stale.

Related findings kept separate because the root causes differ:
- SEC-P4-01 (loop blocking) is made cheaper by SEC-P4-02 (unserved or repeated swipes) and is not contained because of SEC-P4-07 (no resource limits).
- UX4-01 (one product family floods the list) and UX4-04 (B collapses to one category) both produce single-category pages, but their mechanisms and fixes differ.

---

## Major

### 1. correctness:COR-01 | major | api | confirmed
**Re-embedding is not possible without downtime. Sessions pinned to an old model version answer 503 permanently.**

- **Problem.** Every session is pinned to `(embedding_model, embedding_model_version)`. `CatalogStore` loads only the active version, and `ensure_loaded()` never reloads after its first success (catalog_store.py:529-543). `_ctx()` turns a `by_version()` miss into a 503. The documented flip (ARCHITECTURE.md:213, ADR-0006:22, "no downtime is needed") therefore needs an API restart. After the restart, every pre-flip session returns 503 on /session, /next, /profile and /recommendations. This contradicts the brief's requirement that re-embedding work without downtime. No builder doc defers it.
- **Repro.** Use the API test harness with `TG_API_TEST_PG_*`. Create a session, then run `UPDATE sessions SET embedding_model_version='v0'`. GET /v1/sessions/{id}, /next?mode=swipe, /profile and /recommendations then all return 503 "The catalog version this session was created with is not loaded." (scratch `p4-cor/t/test_version.py`).
- **Fix.**
  1. In `SessionService._ctx`, when `by_version()` misses, fall back to the loaded catalog for the same `embedding_model`. Rebuild state from the log (the `_decode` path already replays on CatalogMismatch). In write transactions, migrate the row with `UPDATE sessions SET embedding_model_version=:new`. Return 503 only if the replay fails.
  2. Have `ensure_loaded` re-check the active projection ids every `catalog_retry_s` and atomically swap when they change, or keep the previous version loaded while sessions still reference it.
  3. Add an API test that flips the version under a live session.
  4. If a restart stays necessary, correct ARCHITECTURE.md and ADR-0006.

### 2. correctness:COR-02 | major | api | confirmed
**Deactivated catalog items break every session whose log references them.**

- **Problem.** When the pipeline is re-run with a different slice, dropped items get `items.is_active=false`. load.py:5-6 says these rows are kept "because sessions may reference them", but the API's CatalogView loads only active embeddings (catalog_store.py:89, `AND i.is_active`). The replay then raises UnknownItemError, and /profile, /next and /recommendations return 503 "cannot be rebuilt" on every request. GET /session still returns 200, so the web resume flow drops the user into a session of error panels.
- **Repro.** `p4-cor/t/test_deact.py` drives a bayes_bt session (swipes, a pair, a grid), sets one liked item to `is_active=false`, then starts a new app. GET / returns 200, while /profile, /next and /recommendations return 503.
- **Fix.** Load inactive items that have embeddings into the CatalogView with an `active` mask, and add that mask to the strategies' `blocked`/`excluded` masks in select_next and recommend. Old evidence then still folds in, and inactive items are never served. The alternative is to treat events on unknown items as no-ops during replay while keeping seq numbering. Make GET /session report the same unavailability so the client can offer "start new". Add a deactivate-and-restart API test.

### 3. correctness:COR-03 | major | api, web | confirmed
**Lab "active" list is not what the active strategy served, so `overlap_with_active` is wrong. Challenges the completeness of the QA3-X03 fix.**

- **Problem.** `Insights._compute` re-ranks the active strategy with `strategy.recommend(job.active_state, …)`. For Thompson-sampled strategies, the stored state's RNG was re-keyed by `update(served)` after the page was drawn, so the Lab shows a third list that the user never saw. Every other strategy's overlap is measured against that list. `LabBody.fetchAll` also fires getRecommendations and compareStrategies in parallel (lab-view.tsx:91), which makes the result race-dependent.
- **Repro.** `p4-cor/t/test_repro.py -k lab_vs` (bayes_bt, seed 7): GET /recommendations?n=12&diversity=0.3, then POST /lab {n:12, diversity:0.3}. One rank differs (11 of 12 overlap) and the equality assert fails. The differing rank changes from run to run.
- **Fix.** In `lab_compare`, for the active strategy use the memoised `row.pending["recommendations"]` when `memo.diversity == diversity and memo.n >= req.n`. Build its ScoredItems the way `_recs_out` does and compute overlap from those ids. Use the same diversity quantization in both paths. With no memo, serve one first or label the entry "not yet served". In `LabBody.fetchAll`, await `getRecommendations(COMPARE_N)` before `compareStrategies`. Add an API test that the active Lab entry equals GET /recommendations for bayes_bt.

### 4. correctness:COR-04 + ml-method:P4-ML-06 | major | ml-eval | confirmed
**Evaluation measures diversity=0 (MMR off), while the product always serves diversity=0.3.**

- **Problem.** Every checkpoint metric in docs/eval/report.json comes from `strategy.recommend(state, n, 0.0)` (session.py:191, used at :236 and :260). That covers NDCG@24, P@10, facet recovery and the "Diversity (ILD@24)" series on the Evaluation page. The served default is 0.3: routes.py:321-322, the web calls that pass no diversity, and api.ts:259 for the Lab. The bayes_bt default and the exploration=0.3 choice were therefore decided on lists users never see, and the page's "Diversity" metric describes an MMR-off list. The effect on tuning users is small but systematic: NDCG@24 drops by 0.006 for B, hybrid and A, and ILD rises by +0.008 (B), +0.006 (hybrid) and +0.024 (A). The only disclosure is a single line in docs/eval/README.md:142, and the UI has none.
- **Repro.** `grep -n "recommend(self.state, n, 0.0)" packages/eval/src/tastegraph_eval/session.py` and compare with routes.py:322 / api.ts:259. `uv run python …/p4-ml/scripts/div.py` gives bayes_bt NDCG@24 / P@10 / ILD of 0.470 / 0.682 / 0.329 at 0, against 0.464 / 0.670 / 0.337 at 0.3.
- **Fix.** Add a `measure.diversity` config key that defaults to a single shared constant (0.3), also used by routes.py and the web. Re-run `make eval`, or report both 0 and 0.3 with the headline at 0.3. Facet recovery can stay at 0. At minimum, state "measured at diversity 0; the product serves 0.3" on the Evaluation page next to NDCG and ILD. Document the choice in ADR-0007 "Implementation".

### 5. correctness:COR-05 + ml-method:P4-ML-08 | major | docs-infra | confirmed
**CI does not run the e2e/axe/visual suite, eval-smoke or the pipeline DB tests. The committed smoke report is stale.**

- **Problem.**
  - ci.yml:52 (`# TODO Phase 2: make eval-smoke`) and ci.yml:79 (`# TODO Phase 1: Playwright E2E…`) are still open after Phase 3. Brief line 168 requires "Playwright against docker-compose stack, eval smoke test (small N). All must pass."
  - The pipeline DB integration tests skip because nothing sets `TG_TEST_DATABASE_URL`: test_load_integration.py:63/170/194, test_labels.py:79 and test_phase2.py:591.
  - The web FakeBackend (apps/web/src/test/fake-backend.ts) implements neither the `not-served` 422 nor the recommendation memo.
  - docs/eval/smoke/report.json dates from git `54723783` (bundle format 1). A fresh run gives format 2, and comparisons[0].mean is 0.1024 against 0.1159 committed.
  - `make eval-smoke` writes into the tracked docs/eval/smoke by default (Makefile:31), so running it dirties the tree.
- **Repro.** `grep -n TODO .github/workflows/ci.yml`. `uv run pytest -rs services/pipeline/tests` reports 7 skipped with reason "set TG_TEST_DATABASE_URL". Pointed at a DB, the same tests pass (41 passed). `make eval-smoke EVAL_SMOKE_OUT=<scratch>`, then compare the output with the committed report.
- **Fix.**
  1. Add a pgvector `services:` container to the python job and export TG_TEST_DATABASE_URL.
  2. Add an e2e job: `playwright install --with-deps chromium && E2E_MOCK=1 pnpm -C apps/web exec playwright test`. Optionally add a nightly compose-stack job with a synthetic seed.
  3. Add `make eval-smoke EVAL_SMOKE_OUT=$RUNNER_TEMP/smoke`, failing on errors>0 and on non-determinism (run twice, compare with timings stripped).
  4. Regenerate docs/eval/smoke at HEAD, or untrack it.
  5. Add the not-served path and the recommendation memo to the FakeBackend.
  6. Delete the stale TODOs.

### 6. security:SEC-P4-01 | major | api | confirmed
**One anonymous client can block the single event loop. Per-request strategy CPU runs inline.**

- **Problem.**
  - These calls run synchronously on the asyncio loop: select_next (service.py:767), update (:963, :1304), recommend (:1108), profile (:1192) and the Lab diagnostics (insights.py:309). Only the Lab replay is moved off the loop.
  - A session can be filled cheaply. `GET /next?mode=grid&k=48` is allowed (routes.py:207), and repeated swipes can fill up to the 2,000-row cap.
  - On a heavy session, each /profile or /recommendations call takes 0.15 to 0.9 s of loop time. The deployment default is workers=1.
  - The rate limiter charges cost=1 per request (middleware.py:188), so cost does not matter to it.
- **Repro.** Local API with a 4,447-item synthetic catalog (`dev_seed --n 4447`). Run 93 grid rounds at k=48, then repeat swipes until 422 session-event-limit. /profile takes about 150 to 230 ms and the Lab about 3.2 s. Three client threads looping /profile, under the rate limit, raise another client's /v1/health from p50 2.7 ms / max 6.7 ms to p50 93 ms / max 242 ms. On a 10k catalog, /health stays at 0.6 to 1.7 s.
- **Fix.**
  1. Run every strategy call (select_next, update, recommend, profile, diagnostics, init_state) through a bounded executor sized by `TASTEGRAPH_STRATEGY_WORKERS`. When it is full, shed with 503 + Retry-After. Add a per-session asyncio.Lock.
  2. Cap grid `k` and `GridEvent.shown_ids` at 12. Add a `max_session_evidence` limit that answers 422.
  3. Make the rate-limit cost proportional to the session's event count for /profile, /recommendations and /next.
  4. Add a regression test: with a full session and 3 concurrent /profile calls, /v1/health p95 stays under 50 ms.

### 7. ml-method:P4-ML-01 | major | ml-eval | confirmed
**The served-default decision was read on a 4-grid simulated schedule. The product serves 1 grid. Challenges the P2-COR-06 deferral, which only added a caveat.**

- **Problem.** Every headline, gate and the pre-registered default rule is read at budget 40 of a schedule with 4 grids (full.toml [schedule]: swipes 10, pairs 12, grids 4, feed 14). B leads A only inside the extra-grid window. At budget 20, A leads: G2 P@10 0.380 [0.365, 0.395] against B 0.332 [0.319, 0.345], G2 NDCG@24 0.249 against 0.221, and G1 P@10 0.128 against 0.112. The brief's results table asks for P@10 at 20 interactions. Under the product schedule (grids=1, feed=17) on tuning users, NDCG@24 at 40 is B 0.342, hybrid 0.370 and A 0.277. B-A shrinks from 0.111 to 0.065 (se 0.048), and hybrid ranks above B. Budget 20 falls inside the pairs stage, so "A leads at 20" holds under both schedules.
- **Repro.** Read docs/eval/report.json curves at budgets 20/30/40. Then run `…/p4-ml/scripts/grid.py` (tuning split, 60 G2 users, `dataclasses.replace(cfg.schedule, grids=1, feed=17)`).
- **Fix.** Add a reported secondary run `product_schedule` (grids=1, feed=17, same users and seeds) to full.toml and to the tuning config. State in ADR-0007 that the rule was decided on 4 grids, and re-check it on tuning users under the product schedule before Phase 6. Either pre-register the rule on the product schedule or change the product to 4 grids. Add P@10 and NDCG at budget 20 (and about 23, the end of Stage 3) to RESULTS.md and to the Evaluation page findings.

### 8. ml-method:P4-ML-02 | major | ml-eval | confirmed
**G2 "taste" ground truth is mostly product category, so the headline numbers partly measure category detection.**

- **Problem.** G2 seed directions are means of 3 items from one CLIP k-means cluster, and in a furniture catalog those clusters are mostly categories. For G2 unimodal users, the relevant set (top 5%) is a median 57% one category (75% one super-category), and P(relevant | that category) is 0.45, against served B P@10 of 0.606. Text personas show 0.62 and 0.37. ADR-0007:87 bans category-only constraints in G1 for this exact reason, but there is no G2 guard and no threat-list entry.
- **Repro.** `uv run python …/p4-ml/scripts/purity.py` prints g2 unimodal 0.57 / 0.60 / 0.45, text_persona 0.62 / 0.58 / 0.37 and g1 0.28 / 0.33 / 0.17.
- **Fix.** Add the category confound to ADR-0007's threats and to ANALYSIS. Report a "category oracle" reference (rank by liked-category frequency) and a within-category G2 metric. Optionally add a cross-category seed variant. Read the B-vs-A gaps against the oracle.

### 9. ml-method:P4-ML-03 | major | ml-eval | confirmed
**Baseline fairness. Strategy A (Rocchio) was never tuned and is evaluated at an exploration setting that the tuning split shows hurts it.**

- **Problem.** No `[runs.params.rocchio_mmr]` block exists in any config. B, C and hybrid got many tuning runs. `DEFAULT_EXPLORATION=0.3` was chosen by a rule that looks only at bayes_bt and hybrid and is applied to every strategy. For rocchio_mmr, explore_0.3 against tune_base (0.5) is G1 -0.035 [-0.060, -0.012] and G2 -0.029 [-0.065, +0.006]. This is the "unfair baseline" pattern the brief asks reviewers to check.
- **Repro.** In docs/eval/tuning/report.json, filter the ablations to run ∈ {explore_0.1, explore_0.3}, strategy rocchio_mmr, user_type all, ndcg@24. `grep -rn rocchio packages/eval/configs/tuning*.toml` finds no params.
- **Fix.** Give A the same tuning budget on the tuning split: per-strategy exploration, gamma, prior_mass and pair_weight_total. Evaluate each strategy at its own tuned exploration, or state clearly that all share B's. Re-report A in the Phase 6 run.

### 10. ml-method:P4-ML-04 | major | ml-eval | confirmed
**Promised tuning was never run, and the evidence does not support serving the hybrid space.**

- **Problem.** ADR-0007:190 lists priors, hybrid w, DINOv2 pooling and like-rate calibration as tuned on tuning users. None was run: there is no `prior_var`, `HYBRID_W` or pooling in the configs, and embedders.py fixes `HYBRID_W=0.5`. ADR-0002 still says "Proposed … fixed by ablation in Phase 2", and ADR-0007:626/654 still say "TBD (Phase 3)". On the tuning split, siglip2 minus hybrid is B G1 +0.022 [0.001, 0.044], B G2 +0.020 [-0.020, 0.059] and C G2 +0.043 [0.004, 0.083]. No row favours hybrid, and hybrid costs 1,536-d against 768-d. B's P(like) is overconfident: in G2, the 0.6-0.7 bin has confidence 0.654 against accuracy 0.469, the 0.7-0.8 bin 0.747 against 0.581, and ECE is G1 0.300 / G2 0.153. ADR-0004 names a larger prior variance as the first remedy, and it was never tuned.
- **Repro.** `grep -rn -E 'prior_var|HYBRID_W|pooling' packages/eval/configs/` returns only facet_pool hits. Then read the space_* ablations in docs/eval/tuning/report.json and `predictive_calibration.bins` for bayes_bt g2_heldout in docs/eval/report.json.
- **Fix.** Run the promised ablations on the tuning split, pre-registered before Phase 6: w ∈ {0.25, 0.5, 0.75}, DINOv2 CLS against mean-patch, prior_var_w ∈ {1, 4, 16}. Otherwise amend ADR-0002/0007 to say they were not run, and justify serving hybrid over SigLIP 2 explicitly. Add like-rate calibration or delete the claim.

### 11. ml-method:P4-ML-05 | major | web | confirmed
**The Evaluation page says "overlapping intervals mean the difference is not established". That is false for the paired design, and the page's own decision contradicts it.**

- **Problem.** eval-view.tsx:316. The G2 NDCG@24 marginal CIs of bayes_bt [0.423, 0.447] and hybrid [0.408, 0.433] overlap. The paired difference is -0.015 [-0.023, -0.006] (Wilcoxon p 3e-4), and that row decided the served default. The code comment at :532-533 already says this, but the visible copy was never fixed. A second issue: `servedDefaultText` fails only when `ciLow < -0.01` (:599), while the rule in ADR-0007:438 is "pass iff > -0.01". `ciLow == -0.01` is therefore reported as passing.
- **Repro.** Open /evaluation, section "Method and caveats", and compare it with the served-default sentence on the same page.
- **Fix.** Replace the sentence with: "Intervals are per strategy. Because all strategies face the same users, differences are judged by the paired intervals in the findings and gates; overlapping per-strategy intervals do not by themselves mean there is no difference." Change the comparison to `<=`. Add a vitest for the copy and for the boundary.

### 12. ux:UX4-01 | major | api | confirmed
**One product family floods the recommendations: 22 of 24 near-identical wall clocks. Challenges the QA3-X02 deferral (filed against QA3-X01).**

- **Problem.** The active catalog has 70 items titled exactly "12-inch Wall Clock" (Solimo, black) and 99 clocks in total. One is a coverage medoid and came up in all 7 sampled onboarding decks. Liking it fills the page: bayes_bt returns 22 of 24 clocks (2 of 2 seeds), hybrid 21 to 22, and rocchio_mmr 8 to 21. MMR cannot see the family, because the printed dials make the embeddings differ (served hybrid space). A family cap at serving time leaves the catalog and the eval numbers alone, because eval calls the strategies directly, so the deferral to the catalog revision is not needed.
- **Repro.** Run `make up && make seed`. In Browse (k=3), like "12-inch Wall Clock" and "Talbot Hardwood Sling Chair" and dislike the rest. GET /v1/sessions/{id}/recommendations?n=24 returns 22 clocks. Contact sheet: `…/p4-ux/02-clock-dupes.jpg`.
- **Fix.** In the recommendation page builder that every strategy passes through, add a family cap. The family key is (brand, lowercased title with any trailing " -Variant" suffix stripped). Allow at most 2 per family per 24-item page and back-fill from the next-ranked candidates. Exclude medoids whose family has more than 10 members from the onboarding coverage set, and take the next medoid in that cluster instead. When the catalog revision runs, collapse same-brand, same-title variants in dedupe.

### 13. ux:UX4-03 | major | web | confirmed
**Stage interstitials show the same four items and the same sentence after every stage, and "pieces you liked" counts pair wins. Challenges the QA3-X12 deferral.**

- **Problem.** stage-interstitial.tsx: `summarise()` dedupes `profile.reactions` oldest first and renders `likedItems.slice(0, 4)`, so the screen always shows the first 4 Browse likes. "A first pattern, in our best guess at words" has no stage condition. `POSITIVE` (line 15) includes `pair_won`, so the count reads "22 reactions, 18 pieces you liked", where 18 is 6 likes plus 12 pair wins. These are the screens where a founder looks for the system learning, and they show nothing changing.
- **Repro.** Run the journey with mixed likes. "Good start…", "That narrowed it down…" and "Your recommendations are ready." all show identical plinths and label (`…/p4-ux/04-interstitial-unchanged.png`).
- **Fix.** Build likedItems from the most recent positives (reverse before dedupe). After Compare, prefer the heaviest facet's `representative_items`. Count only liked, saved and grid_picked as "pieces you liked", and phrase pair wins separately ("12 side-by-side choices"). Show "A first pattern" only on the first interstitial. Later ones read "Your pattern so far:" and add a delta line when the label or the number of looks changed.

### 14. ux:UX4-04 | major | ml-eval | confirmed
**The default strategy (bayes_bt) collapses the profile and recommendations onto the last grid picks, which hides the multi-facet story.**

- **Problem.** When a session has Browse likes across categories, one of them lighting, plus 2 to 3 lighting grid picks, bayes_bt's top 12 is 10 to 12 lighting items (seeds 31, 33, 34, 36). The profile shows one facet, while the map beside it shows liked dots across many clusters. Verifier caveats: without lighting likes in Browse, the collapse did not happen (seeds 42 and 43), but other single-category pages did (9 chairs or 8 clocks in the top 12). The finding's claim that switching to Hybrid fixes it does not hold reliably: Hybrid also gave 1 facet and 8 to 11 lighting items in those sessions. The core defect is that the default ranker serves near-single-category pages.
- **Repro.** Like 6 cards of different categories in Browse, pick the 3 lamps in the grid, open Recommendations: 11 of 12 are light fixtures. The profile shows a single facet. Screenshots: `…/p4-ux/06-recs-all-lighting.jpg` and `…/p4-ux/08-profile.jpg`.
- **Fix.** Keep B as the ranker and add a coverage constraint to its `recommend()`. Allocate the 24 slots across the clusters of liked items (the precomputed k-medoids ids) in proportion to positives, with at most 6 per category in the first 12. Alternatively, have B's `profile()` report the multi-facet clustering of positives so the profile matches the map. Because this changes B's output, re-run the gate or make it a pre-registered amendment for Phase 6.

### 15. ux:UX4-07 | major | web | confirmed
**Mobile facet card: "Remove from profile" buttons cover the thumbnails.**

- **Problem.** facet-card.tsx:79 sets `size-6` and `[@media(pointer:coarse)]:size-8`, and hides the button only under `hover:hover`. On an iPhone 13 viewport, each 58×58 px thumbnail carries a 32×32 px opaque × that covers about half of the object. The inspectable centrepiece reads as four delete buttons and invites accidental removals.
- **Repro.** Playwright `devices['iPhone 13']`, finish the journey, open /s/{id}/profile (`…/p4-ux/mobile-sheet.jpg`).
- **Fix.** Under pointer:coarse, draw a 20 px × offset `-top-2 -right-2` outside the plinth, keeping a 44 px hit area through an invisible `::before`. Alternatively, move removal into a tap-to-open item sheet (DESIGN 9.6). Make the thumbnails at least 72 px on mobile and let grid-cols-4 fill the card width.

---

## Minor

### 16. correctness:COR-06 | minor | web, ml-eval | confirmed
**The strategy-switch dialog says facet edits do not carry over, but they do. Challenges the QA3-X16 fix.**

- **Problem.** strategy-switcher.tsx:75 says edits "do not carry over". Facet state folds by facet id, and the ids are shared: rocchio_mmr.py:231 and bayes_bt.py:175 both use `FACET_ID="f0"`, and multifacet and hybrid share the founder-hash ids. A mute therefore carries over between those pairs. In addition, once Rocchio's f0 is muted, every recommendation is an `explore` slot that is still tagged `facet_id "f0"`.
- **Repro.** `p4-cor/t/test_carry.py`: mute f0 under rocchio_mmr, then PUT strategy bayes_bt. The profile shows `[('f0', True)]`, and the Rocchio recs show `{('explore','f0')}`.
- **Fix.** Make the copy accurate ("carry over when the new model has the same facet: Rocchio ↔ Bayes, Multi-facet ↔ Hybrid; otherwise kept but without effect"), or namespace the ids per strategy. In `RocchioMMRStrategy._scored`, pass `facet_id=None` for EXPLORE slots.

### 17. correctness:COR-07 | minor | api | confirmed (narrowed)
**The OpenAPI draft has drifted from the FastAPI schema, and the TS client is generated from the draft.**

- **Problem.** Verified drift covers only 2 properties. `PostEventRequest.selection_id` has maxLength 128 live and no bound in the draft. `UndoEdit.target_seq` has maximum 2^53-1 live and only minimum 1 in the draft. The other 3 claimed drifts are covered via `$ref` FacetId/ItemId. openapi-typescript does not emit bounds, so schema.d.ts is unaffected. The structural point stands: package.json `generate` defaults to docs/api/openapi.yaml, while brief line 70 asks for generation from the FastAPI schema, and test_openapi_equivalence skips bounds.
- **Repro.** Dump `create_app(Settings()).openapi()` and compare the bounds with docs/api/openapi.yaml, resolving `$ref`.
- **Fix.** Add the 2 constraints to the draft. Extend test_openapi_equivalence to compare minimum, maximum, minLength, maxLength and pattern after resolving `$ref`. Alternatively, generate the client from the live schema (`generate:live`) in CI and fail on a diff.

### 18. security:SEC-P4-02 | minor | api | confirmed
**Swipe and feed events are not checked against served items. Repeats count as new evidence.**

- **Problem.** `_check_served` (service.py:657-683) covers only pair and grid events. A client can complete stage 1 by liking one item 10 times, give one item unbounded weight, and write fabricated rows into the events table that the brief calls the basis for analytics. This also made the SEC-P4-01 fill cheap (1,797 repeat swipes on one item).
- **Repro.** GET /next?mode=swipe&k=3, then post 15 likes on the first served id with fresh Idempotency-Keys. All return 201 and progress shows 15 of 10, so current_stage becomes 2. A feed save on a never-recommended item also returns 201.
- **Fix.** Add SwipeEvent and FeedEvent branches to `_check_served`. The item must appear in a served row of the same mode and must not already be answered unless undone (in the style of `_ANSWERED_PAIR`). Otherwise return 422 `not-served`. Keep the undo-then-re-answer flow working. Add tests for a duplicate swipe and an unserved feed.

### 19. security:SEC-P4-03 | minor | api | confirmed
**/metrics, /docs and /redoc are public, and /metrics, /v1/health and /v1/ready are exempt from rate limiting.**

- **Problem.** main.py:169 creates FastAPI with default docs URLs. Redoc loads from cdn.jsdelivr.net without SRI. /metrics exposes 346 tastegraph_* series. `_UNVERSIONED_EXEMPT` (middleware.py:36) exempts /metrics, /v1/health and /v1/ready, and /v1/ready runs 2 DB queries on every call with no cache (runtime.py:109-116).
- **Repro.** curl /docs, /redoc, /openapi.json and /metrics: all return 200. 1,000 concurrent /v1/ready requests all return 200, with no 429s.
- **Fix.** Protect /metrics with `TASTEGRAPH_METRICS_TOKEN` (404 without the token), or serve it on an internal port. Create FastAPI with `docs_url=None, redoc_url=None` unless `TASTEGRAPH_EXPOSE_DOCS=1`. Cache readiness for 1 to 2 s, or rate-limit /v1/ready.

### 20. security:SEC-P4-04 | minor | docs-infra | confirmed (challenges the SEC-01 deferral)
**The API connects to Postgres as a superuser.**

- **Problem.** docker-compose.yml:15 and :54 use POSTGRES_USER=tastegraph, which is a superuser, so a leaked URL or a future injection gives full cluster control (`COPY … TO PROGRAM`). SEC-01 deferred this to Phase 4, which is now, and it is still not done. There is no current injection path, so this is defense in depth.
- **Repro.** `select rolname, rolsuper from pg_roles where rolname=current_user` returns `tastegraph|t`.
- **Fix.** Add infra/db/init/002_roles.sql that creates `tastegraph_app NOSUPERUSER` with CONNECT, schema USAGE, DML on all tables, sequence USAGE and ALTER DEFAULT PRIVILEGES. Run migrations through `TASTEGRAPH_MIGRATION_DATABASE_URL` (alembic env.py and the entrypoint) on the owner role, and point `TASTEGRAPH_DATABASE_URL` at tastegraph_app.

### 21. security:SEC-P4-05 | minor | docs-infra | confirmed
**Build images, the pnpm bootstrap and the CI actions are not pinned by digest, and there is no dependency audit. The compose header overstates the pinning.**

- **Problem.** api/Dockerfile:11-12 and web/Dockerfile:5 pin images by tag only. web/Dockerfile:10 runs `npm install -g pnpm@12.18.0` with no integrity check. CI uses actions by mutable tag. The docker-compose.yml:8 comment claims "pinned by tag and digest", which is true only for postgres and minio. There is no audit step. Audits run today are clean.
- **Repro.** `grep -n 'ARG .*IMAGE' infra/docker/*/Dockerfile` and `grep -n 'uses:' .github/workflows/ci.yml` show no digests or SHAs.
- **Fix.** Pin `@sha256:` digests (from `docker buildx imagetools inspect`) for python, uv and node. Pin pnpm by downloading the tarball and verifying its sha512 against `npm view pnpm@12.18.0 dist.integrity`. Corepack in Node 22.20 cannot run pnpm 12, and `npm i -g --integrity` does not verify a global install, so neither works. Pin actions to full commit SHAs with a `# vX` comment. Add a CI audit job: `pnpm audit --prod --audit-level=high` and `uv export --frozen --no-dev | uvx pip-audit -r /dev/stdin --no-deps`. Correct the compose comment.

### 22. security:SEC-P4-06 | minor | web | confirmed (SEC-08 deferral targeted Phase 4)
**The CSP still allows `script-src 'unsafe-inline'`, and there is no Permissions-Policy.**

- **Problem.** next.config.ts:28 emits `'unsafe-inline'`, and the comment at :18 says this lasts "until the nonce policy (Phase 4)". The resume token is a bearer credential in localStorage. No current XSS sink exists.
- **Repro.** Run `pnpm -C apps/web build && start`, then `curl -sI localhost:3000/ | grep -i content-security-policy`.
- **Fix.** Generate a per-request nonce in `src/proxy.ts` (Next 16): `script-src 'self' 'nonce-…' 'strict-dynamic'`, forwarded through `x-nonce`. Move the CSP there. Add `Permissions-Policy: camera=(), microphone=(), geolocation=(), interest-cohort=()`. Update the SEC-08 vitest. Tradeoff: a nonce CSP forces dynamic rendering, so prerendered pages lose static caching. Decide this explicitly.

### 23. security:SEC-P4-07 | minor | docs-infra | confirmed
**Compose sets no container hardening or resource limits.**

- **Problem.** api, web, postgres and minio run with default capabilities, without no-new-privileges, with writable root filesystems, and with no memory, CPU or PID limits. SEC-P4-01 is therefore not contained on a shared host.
- **Repro.** Grep docker-compose.yml for read_only, cap_drop, security_opt, deploy:, pids or tmpfs: nothing is found. `docker inspect` of a stack container shows `false [] [] 0 <nil>`.
- **Fix.** For api and web, add `read_only: true`, `tmpfs: [/tmp]`, `cap_drop: [ALL]`, `security_opt: ["no-new-privileges:true"]`, `pids_limit: 256` and `deploy.resources.limits` (api 2 CPU / 1 GiB, web 1 CPU / 512 MiB). For postgres and minio, add no-new-privileges and memory limits. Verify with `make up && make seed` and the e2e suite.

### 24. ml-method:P4-ML-07 | minor | ml-eval | confirmed
**Cluster-level dependence is understated: 12 visual seed clusters, not 31.**

- **Problem.** ANALYSIS:103 says "31 G2 seed clusters", which is 12 visual clusters plus 19 personas. 800 of the 900 G2 users and all 200 G3 users come from 12 regions. The per-type comparisons (for example "drifting -0.037, Holm p 0.006", ANALYSIS:48/151) use user-level tests only and are anti-conservative. `taste_group()` (users.py:580) keys on `modes[0]` only.
- **Repro.** Count the distinct taste_group values per (family, user_type) in `data/derived/eval_runs/full-63c9007cfdc3/tasks.jsonl`: 12 for each visual type, 19 for text_persona.
- **Fix.** Correct the wording ("12 visual seed clusters and 19 personas"). Report cluster CIs next to the Holm p for the per-type comparisons. Use a multi-membership group key for multimodal users. For Phase 6, raise dense_kmeans_k.

### 25. ml-method:P4-ML-09 | minor | ml-eval | confirmed
**Pre-registration and the tuning results cannot be checked or reproduced from the repo.**

- **Problem.** The gates, the ADR-0007 amendments and their results land in the same commits (ff63ba3, e07faf6), so "written before the run" cannot be verified. The tuning report that set DEFAULT_EXPLORATION=0.3 came from a dirty tree (code_hash 3e239ee795b9, git_dirty true), and tuning.toml:89 says a re-run "reproduces the study design, not its bytes". This conflicts with the brief's rule that every number comes with a command that reproduces it. The rule itself was applied correctly.
- **Repro.** `git log --format='%h %ad' -- packages/eval/configs/full.toml docs/adr/ADR-0007-simulation-ground-truth.md`. Read `git_sha`, `git_dirty` and `code_hash` from docs/eval/tuning/report.json.
- **Fix.** Commit (and tag) each pre-registration on its own before the run. Make tuning runs byte-reproducible (stop re-keying the RNG by run name) and re-run `make eval-tuning` at a committed SHA. Until then, state in ANALYSIS that the 0.3 decision rests on uncommitted code.

### 26. ml-method:P4-ML-10 | minor | ml-eval | confirmed
**Stale docstrings and ADR text.**

- **Problem.**
  - multi_facet.py:114 says the tuning study is "pending".
  - rocchio_mmr.py:59 says "TBD (Phase 2)" and :247 says "tuned in Phase 2".
  - bayes_bt.py:199 says "all Proposed, tuned in Phase 2".
  - popularity.py:95 has the same stale text.
  - ADR-0007:131 and :160-161 quote a 6,440-item catalog; the bundle has 4,447 items.
  - The math matches the docstrings.
- **Repro.** `grep -n -E 'pending|TBD \(Phase 2\)|tuned in Phase 2' packages/ml/src/tastegraph_ml/strategies/*.py` and `grep -n '6,440' docs/adr/ADR-0007-simulation-ground-truth.md`.
- **Fix.** Name in each docstring which parameters were tuned (citing the ADR-0004 amendment) and which are still Proposed. Add a note to ADR-0007 with the 4,447-item values (5% = 222 items).

### 27. ux:UX4-02 | minor | ml-eval | confirmed (downgraded from major; QA3-X17 deferral stands)
**Every Compare pair is cross-category (rug vs clock, and so on).**

- **Problem.** With bayes_bt at seed 21, all 12 pairs were cross-category. Brief 1.1.3 asks for max-EIG active-learning pairs and forbids rigid categories and hand-written rules, so this is a product trade-off rather than a defect. Any change affects every eval number.
- **Repro.** Finish Browse, open Compare, and read the "Prefer: …" aria-labels: 12 of 12 pairs are cross-category (`…/p4-ux/03-pair-rug-vs-clock.jpg`).
- **Fix.** Run the tuning-split study for a same-super-category restriction on EIG pair candidates, rotated so that no more than 3 consecutive pairs share a super-category. If it does not cost information gain, pre-register it with the Phase 6 run. The change stays local to `select_next(mode=pair)`.

### 28. ux:UX4-05 | minor | web | confirmed (downgraded from major)
**The facet card says "based on 23 picks", but 23 counts every interaction, dislikes included.**

- **Problem.** `supporting_interactions` = 23 = interaction_count (10 swipes + 12 pairs + 1 grid). Brief 1.1.5 defines confidence from the number of supporting interactions, so the number is defensible. The word "picks" is wrong.
- **Repro.** After the journey, GET /profile returns facets[0].supporting_interactions == interaction_count, and the card reads "Fairly sure, based on 23 picks".
- **Fix.** In confidence.ts `supportWords()`, say "based on {n} interactions". Optionally, add a positive-only count field later.

### 29. ux:UX4-06 | minor | web | confirmed (downgraded from major)
**The Evaluation page's first screen has no plain-language summary, shows stale provenance, and has an overlapping axis title.**

- **Problem.** The page opens with "git ff63ba3 (uncommitted changes)" (HEAD is e07faf6), followed by unexplained toggles and a dense first finding. The rotated "NDCG@24" y-axis title overlaps the 0.250 tick. The brief's evaluator is technical, so this is a minor issue, but the overlap and the provenance line are cheap to fix.
- **Repro.** Render /evaluation at 1440 px (`…/p4-ux/11-evaluation.jpg`).
- **Fix.** Add a 3-sentence summary generated from report.json above the filters (what was tested, who won, by how much against random, why Hybrid is not the default). Give each metric toggle a one-line tooltip. Move provenance to a small "Report details" footer. Move the rotated axis label left of the tick labels, or drop it in favour of the chart title.

### 30. ux:UX4-08 | minor | web | confirmed
**The Pick grid caps picks at 3, while the brief and DESIGN say "pick any you love".**

- **Problem.** use-pick-grid.ts:15 sets `MAX_PICKS = 3` and :107 refuses a 4th pick. pick-grid.tsx:166 reads "Pick up to three". Brief line 38, DESIGN 447/686 and ADR-0004:103 all say "any". No decision record exists.
- **Repro.** Select 3 tiles: the other 6 dim, and a 4th click is ignored.
- **Fix.** Set `MAX_PICKS = 9` and restore the DESIGN copy (grid evidence is already normalised per grid, MLR-05). Otherwise, record the cap and its reason in DECISIONS_LOG and update DESIGN 9.5/13.

### 31. ux:UX4-09 | minor | web | confirmed
**Lab "Why these items" repeats the slot word, and the score caption is wrong for grids.**

- **Problem.** last-selection.tsx prefixes `s.slot`, and the reasoning text already starts with the slot, so rows read "explore: explore: …". The caption says "expected information gain for B", but grid scores are posterior P(like).
- **Repro.** Finish a grid under bayes_bt and open the Lab drawer (`…/p4-ux/09-lab-drawer.jpg`).
- **Fix.** Strip a leading `${s.slot}:` from `s.reasoning`. Make the caption mode-aware: "expected information gain" for pair, "posterior P(like)" for grid and feed, and "coverage score" for swipe.

### 32. ux:UX4-11 | minor | web | confirmed
**The landing CTA row wraps at 1440 px, and the landing page has no Lab or Evaluation entry point.**

- **Problem.** With a stored session, "Resume where you left off" and "How it works" each wrap to 2 lines. The header shows only "Resume", while the DESIGN 9.1 wireframe shows "Resume  Lab".
- **Repro.** Start a session, return to /, and look at the CTA row (`…/p4-ux/12-landing-cta-wrap.png`).
- **Fix.** Add `whitespace-nowrap` to both links, or flex-wrap the row so whole links drop below the CTA. Add a "Lab" or "Evaluation" link to the landing SiteHeader actions.

### 33. ux:UX4-12 | minor | web | confirmed
**The Lab latency table overflows the 440 px drawer.**

- **Problem.** The scroll container is 429 px wide against a 416 px client width, so the n column is clipped. p50/p95 values and call names wrap. latency-panel.tsx has no `table-fixed` or `whitespace-nowrap`.
- **Repro.** Open the Lab drawer at 1440 px after an edit and look at the Latency table.
- **Fix.** Use `table-fixed` with explicit column widths (call 40%, recent 30%, p50/p95/n 10% each) and `whitespace-nowrap` on numeric cells. Use the Evaluation page's 2-significant-digit formatter. Shrink the sparkline, or make it responsive.

---

## Phase 5 plan (grouped by owner)

**api** (#1, #2, #3, #6, #12, #17, #18, #19)
1. Catalog lifecycle: fall back across versions with migration on replay, hot reload of the active projection, and inactive items loaded with a serve mask (#1, #2). Add flip and deactivate API tests. Correct ARCHITECTURE/ADR-0006 if needed.
2. Event-loop safety: move strategy calls to a bounded executor with a per-session lock and 503 shedding, add grid k ≤ 12 and an evidence cap, and charge cost-aware rate limits. Add the /health p95 regression test (#6).
3. Event integrity: served checks for swipe and feed (#18).
4. Lab: use the memoised active page and await recs before compare (#3, together with web).
5. Serving-time family cap and onboarding medoid exclusion (#12).
6. Ops surface: metrics token, docs off by default, readiness cache (#19). Contract drift fix and a bounds-aware equivalence test (#17).

**ml-eval** (#4, #7, #8, #9, #10, #14, #24, #25, #26, #27)
1. Eval protocol before Phase 6: `measure.diversity=0.3` (#4), the `product_schedule` run and budget-20 reporting (#7), the category oracle and a within-category metric (#8), Rocchio tuning and per-strategy exploration (#9), the w, pooling and prior_var ablations with calibration, or ADR amendments (#10).
2. B's coverage-constrained `recommend()`, or a multi-facet profile for B (#14), and the same-super-category pair study (#27). Both are pre-registered amendments.
3. Statistics and reporting: cluster CIs per type and corrected counts (#24). Committed, separately tagged pre-registration and byte-reproducible tuning (#25). Docstring and ADR cleanup (#26).

**web** (#11, #13, #15, #16, #22, #28–#33)
1. Copy and number correctness: the paired-interval sentence and the `<=` boundary (#11), interstitial recency and positive counts (#13), "interactions" wording (#28), switch-dialog copy (#16), Lab reasoning and caption (#31).
2. Layout: mobile facet × buttons (#15), the Evaluation summary, axis and provenance (#29), landing CTA and Lab link (#32), latency table (#33).
3. The pick cap decision (#30). The nonce CSP and Permissions-Policy (#22). The Lab await-order part of #3.

**docs-infra** (#5, #20, #21, #23)
1. CI: a pgvector service with TG_TEST_DATABASE_URL, a Playwright `E2E_MOCK=1` job, deterministic eval-smoke, an audit job, actions pinned by SHA, regenerated or untracked smoke output, FakeBackend parity (#5, #21).
2. Infra hardening: a least-privilege DB role with a separate migration URL (#20), image digests and verified pnpm (#21), compose security options and resource limits (#23).

**pipeline**: no open findings. The dedupe of same-brand, same-title variants is tied to #12 and the catalog revision.

---

## Appendix: Refuted

| id | claim | reason |
|---|---|---|
| ux:UX4-10 | The taste map clips facet regions at the edge | `mapBounds` (map-geometry.ts) pads the data bounds by 4% on every side. The cited region (x=0.024, y=0.905, r=0.042) spans -0.018 to 0.947, inside the padded bounds of -0.04 to about 0.98. In the reviewer's own screenshot the circle is tangent to the edge, not cut off, and the label sits inside the canvas. A second edge facet (seed 36) was also fully drawn. At most this is an edge-crowding cosmetic. |

Narrowed, not refuted: COR-07 (2 of 5 drifts are real), UX4-04 (the "Hybrid fixes it" contrast is not reliable), UX4-02, UX4-05 and UX4-06 (downgraded to minor), SEC-P4-05 (the pnpm and corepack parts of the fix were corrected), P4-ML-08 (the wins 8 vs 6 detail did not reproduce: both reports show 11).
