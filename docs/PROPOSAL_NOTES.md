# Proposal notes

Material for the application: what was built, the measured results, and drafted answers to the
screening questions. Every number here comes from a committed report or a command shown next to
it. If something has not been measured, it says TBD.

- Live demo: https://tastegraph-delta.vercel.app
- Walkthrough video: TBD (being recorded). The script is in [WALKTHROUGH_SCRIPT.md](WALKTHROUGH_SCRIPT.md).
- Repository: https://github.com/Ghassen-Ben-Nasser/tastegraph

## 1. What was built and compared

- **A working product, not a notebook.** Tastegraph is a web app (Next.js, FastAPI, Postgres
  with pgvector). A designer reacts to furniture photos in three stages: 10 swipes, 12
  "which do you prefer?" pairs (with "I like both" and "Neither is for me"), and one 3×3 grid.
  The app then shows an editable taste profile and recommendations that explain themselves. No
  sign-up, no questionnaire, no style words as input.
- **A cleaned public catalog.** I started from the 147,702 listings in Amazon Berkeley Objects
  (CC BY 4.0) and kept 3,465 items. The rules, the thresholds and the count each rule removed
  are in [pipeline_report.md](data/pipeline_report.md). The items are embedded with SigLIP 2 and
  DINOv2 into a joint 1,536-d space ([ADR-0002](adr/ADR-0002-embedding-models.md)).
- **Six strategies behind one interface, switchable live in the Lab.** Random, popularity,
  A: Rocchio + MMR, B: Bayesian pairwise (Bradley–Terry with a Laplace posterior), C: multi-facet
  (one cluster per distinct look), and a hybrid of B and C. The app serves the hybrid by
  default. The Lab shows each strategy's posterior state, why it picked the next items, and the
  server time of each call.
- **An evaluation harness with simulated designers.** 76,000 sessions, 0 errors. The hidden
  tastes come from three families: catalog attributes (G1), a held-out CLIP space the
  strategies never see (G2, the headline), and the strategies' own space (G3, an upper bound
  only). Results have 95% bootstrap CIs, and all 12 pre-registered quality gates pass. The
  served default was picked by a rule written down before the run.
- **Production checks.** On the current catalog, the in-process strategy calls have a p95 of
  3.8 ms for the next item and 50.4 ms for hybrid recommendations. Through the real API, on
  the current build and catalog, a load test with 50 concurrent hybrid sessions measured a
  slowest p95 of 33.5 ms for a reaction plus the next selection (budget 120 ms) and 131.3 ms
  for recommendations (budget 300 ms), with 0 errors in 14,530 requests. Two repeats of that
  run on the same shared laptop gave recommendations p95s of 420.4 and 172.1 ms, so the
  recommendations budget is not reliably met at this load there. Every strategy had 0 errors;
  multi-facet (C, not served) missed the recommendations budget at 351.7 ms. Lighthouse desktop scored 97–99 for performance and 100 for accessibility and best
  practices on all six pages of the earlier build. On the current build (synthetic catalog) it
  scores 97–99 / 100 / 100 on all six pages, with 96 on the Evaluation page. That page scored 90
  until it switched to a summary view of the 8.3 MB report. The CI workflow runs lint, types, unit, property, E2E, axe and an eval smoke test.
  Every CI job has been run locally as a make target. Two infrastructure fixes it needed (a
  MinIO image that left Docker Hub, a Linux `stat` bug in the seed script) are committed; it
  has not run on GitHub yet.

Sources: [docs/eval/RESULTS.md](eval/RESULTS.md) (header and "Quality gates"),
[docs/perf.md](perf.md) ("Summary"), [docs/data/pipeline_report.md](data/pipeline_report.md)
(funnel and "Dedupe (manifest)").

## 2. Results

**Setup.** G2 held-out CLIP users (900 users, 5 replicates each), run `main`, report
`docs/eval/report.json` (run key `bc91abbd2044`, code hash `fe5dff08a865`), catalog
`pv2-af83dde02a35` (3,465 items). Recommendations are scored at the served diversity of 0.3.
Brackets are 95% bootstrap CIs over users.

| Strategy | Interactions to P@10 ≥ 0.6 (mean, unreached = 40) | Users reaching P@10 ≥ 0.6 by 40 | P@10 at 20 interactions | P@10 at 23 (headline) | Diversity, ILD@24 at 23 | p95 in-process, select_next / recommend (ms) | p95 API end-to-end, next / recommendations (ms) |
|---|---:|---:|---|---|---|---:|---|
| Hybrid (served) | 29.6 | 0.60 | 0.253 [0.242, 0.263] | 0.346 [0.334, 0.358] | 0.386 [0.383, 0.389] | 3.8 / 50.4 | 39.0 / 131.3 (repeats: 81.8 / 420.4, 37.7 / 172.1) |
| B: Bayesian pairwise | 28.8 | 0.63 | 0.261 [0.250, 0.272] | 0.351 [0.339, 0.363] | 0.379 [0.377, 0.382] | 3.6 / 14.2 | 41.4 / 109.2 |
| C: Multi-facet | 29.1 | 0.60 | 0.257 [0.245, 0.267] | 0.338 [0.326, 0.350] | 0.384 [0.381, 0.386] | 4.1 / 29.1 | 66.1 / **351.7** (over the 300 ms budget) |
| A: Rocchio + MMR | 31.2 | 0.42 | 0.278 [0.266, 0.290] | 0.319 [0.306, 0.332] | 0.380 [0.377, 0.383] | 6.3 / 17.8 | 43.9 / 61.9 |
| Popularity | 32.0 | 0.26 | 0.222 [0.205, 0.240] | 0.219 [0.202, 0.236] | 0.302 [0.301, 0.304] | 1.7 / 12.5 | 19.0 / 49.8 |
| Random | 40.0 | 0.00 | 0.049 [0.047, 0.051] | 0.049 [0.047, 0.051] | 0.578 [0.578, 0.579] | 0.5 / 1.2 | 17.0 / 17.3 |

**How to read it.**

- **Threshold.** The threshold was pre-registered in `packages/eval/configs/full.toml`
  (`thresholds = [0.6, 0.4]`, `threshold_metric = "precision@10"`). "Interactions to
  threshold" is the first checkpoint (5, 10, 15, 20, 23, 30 or 40 interactions) at which a
  user's P@10 reaches 0.6. Users who never reach it count as 40. Because of that cap, the mean
  is a censored mean, and the next column says how many users got there.
- **Why 20 and 23 differ.** The brief asks for P@10 at 20 interactions, so the table shows it.
  At 20, though, the simulated designer is still in the pairs stage. The product first shows
  recommendations at 23 (10 swipes + 12 pairs + 1 grid), which is the pre-registered headline
  budget. A leads at 20, and B, the hybrid and C lead from 23 on.
- **Diversity.** ILD@24 is the mean pairwise visual distance in the top 24. Random is the most
  "diverse" because its lists are unrelated pieces.
- **Latency, in-process.** These are per-call timings inside the evaluation harness on the
  3,465-item catalog, single BLAS thread, on a shared laptop. They are not deterministic.
- **Latency, API.** These come from the k6 load test in [perf.md](perf.md): 50 concurrent
  sessions, 5 minutes steady, 0 errors. "next" is the slowest `GET …/next` p95 (swipe, pair or
  grid), and "recommendations" is `GET …/recommendations?n=24`. All rows are from the
  Phase 7 re-run on the current build and the 3,465-item catalog ("Phase 7 re-run" in perf.md),
  one run per strategy (P7-1, P7-5 to P7-9), with the API and k6 sharing a laptop that other
  projects were also using. C missed the recommendations budget in its run (93.6 % within
  300 ms server side); C is not served, only reachable through Lab. Hybrid was run three times:
  its recommendations p95 was 131.3, 420.4 and 172.1 ms, so a single run is good to about a
  factor of 3 on this machine, and small gaps between strategies in this column are not
  meaningful. Latency on a dedicated or deployment host is TBD.

**Reproduce the table** (reads the committed report; prints the first seven columns):

```bash
python3 -I -c '
import json
r = json.load(open("docs/eval/report.json"))
lat = r["latency"]["main"]
cells = {c["strategy"]: c for c in r["cells"]
         if c["run"] == "main" and c["family"] == "g2_heldout" and c["user_type"] == "all"}
def ci(e): return "%.3f [%.3f, %.3f]" % (e["mean"], e["ci_low"], e["ci_high"])
for s in ["hybrid", "bayes_bt", "multifacet", "rocchio_mmr", "popularity", "random"]:
    c = cells[s]; t = c["interactions_to_threshold"]["precision@10>=0.6"]
    p20 = next(p for p in c["curves"]["precision@10"] if p["budget"] == 20)
    print(s, "%.1f" % t["interactions_censored_mean"]["mean"], "%.2f" % t["reached_fraction"]["mean"],
          ci(p20), ci(c["metrics"]["precision@10"]), ci(c["metrics"]["ild@24"]),
          "%.1f / %.1f" % (lat[s]["select_next"]["p95_ms"], lat[s]["recommend"]["p95_ms"]))
'
```

The budget-20 column comes from the learning curves, whose CIs use at most 1,000 resamples
([SCHEMA.md](eval/SCHEMA.md)). The budget-23 columns are the headline metrics, with 10,000
resamples, and they match [RESULTS.md](eval/RESULTS.md). To regenerate the report itself, run
`make eval` (about 43 minutes on the machine above: `total=2574.5s`).

**The decision that matters.** At 23 interactions the hybrid and B are statistically
indistinguishable on G2 NDCG@24: hybrid − B = −0.002 [−0.009, +0.005]. The hybrid recovers
more of a multi-modal designer's distinct looks: 0.387 against 0.325 for B. The pre-registered
rule asked for both conditions, so the hybrid is served. The full argument, including the
budgets where the hybrid trails, is in [ANALYSIS.md](eval/ANALYSIS.md).

## 3. What surprised me, and what I'd do with your real catalog

### What surprised me

1. **Category explains a large part of the score, but not all of it.** A "category oracle"
   ranks items using only their category and each category's hidden relevance. On G2 it scores
   NDCG@24 0.328, above every learned strategy at 23 interactions (B 0.232). A fair category
   baseline that learns only from the user's answers scores 0.119, and B, the hybrid and A beat
   it by +0.104 to +0.113. Within the categories they recommend, B, C and the hybrid lift P@10
   by 0.154 to 0.158 over the category base rate. So the models do learn visual taste beyond
   "she likes chairs", but a lot of the easy signal is category, and I report the two
   separately. (RESULTS.md, "Category references".)
2. **The served default changed twice, both times by a rule I wrote before seeing the
   numbers.** In an earlier run, on a 4,447-item catalog, the hybrid trailed B by −0.015
   [−0.023, −0.006]. That failed the −0.01 non-inferiority margin, so B became the default. In
   the final run, after a catalog revision and a measurement fix, it was −0.0017 [−0.0088,
   +0.0054], so the rule switched back to the hybrid. The lower bound cleared the margin by
   0.0012. At every other budget from 10 to 40 interactions the hybrid trails B slightly
   (−0.006 to −0.017, CIs below 0); it leads only at 5 (+0.002). The honest summary is that the two are about tied on
   accuracy, the hybrid finds more distinct looks, and the Lab lets you check both.
   (DECISIONS_LOG.md; ANALYSIS.md, "The pre-registered served-default decision";
   EVALUATION.md §7.)
3. **The worst problems a user would notice were in the catalog and the product layer, not in
   the model.** At 23 interactions, B, the hybrid and C are within 0.008 NDCG of each other.
   Meanwhile, one "12-inch Wall Clock" design had 70 copies in the catalog. It opened every
   onboarding deck and filled 22 of 24 recommendation slots. Grouping variants into design
   families and capping each family at 3 items fixed that. A second example: the page-level
   category coverage I added for multi-category users silently cancelled the "Boost ×2"
   control. The adversarial review found it, and after the fix the boosted look's share grew
   in 97 of 97 offline sessions. (pipeline_report.md, "Phase 5 catalog revision";
   reports/PHASE-5.md.)

### What I'd do with your real catalog

1. **Separate the photo from the piece.** The ABO set is mostly studio shots. I removed 156
   lifestyle photos and swapped in a studio alternate for 526 items. A real design catalog
   will be mostly room scenes, where an image embedding captures the room as much as the
   piece. I would crop to the product (detector or segmentation) before embedding and keep
   one canonical image per piece. I would also dedupe at the maker level (same design sold by
   several retailers, or in several finishes), which needs your SKU and maker data. In this
   dataset I had to approximate it from brand plus title stem plus image similarity.
2. **Cold start for new inventory, and better signals than taps.** A new piece has an image
   embedding from day one, so it can be ranked without any interaction history. That is an
   advantage of this design over collaborative filtering. I would add a small exploration
   quota so new pieces get seen. Then I would log dwell time, zoom and save as extra
   evidence, weighted below an explicit like, and test whether they improve the model before
   trusting them.
3. **Replace simulated designers with real ones.** Everything above is measured on simulated
   users, and G2 is a proxy for taste. With real traffic I would run an A/B test of the
   hybrid against B. The primary metric would be saves or enquiries per session from the
   recommendations page, with interactions-to-first-save and profile edits as secondary
   metrics. I would also run a small panel of designers who rate recommendation lists blind.
   I would pre-register the decision rule the same way I did here.

## 4. Drafted answers

### "What techniques would you use to clean a data set?"

> I start by writing down what "in scope" means and then measure every rule I apply. On my
> most recent project, a furniture-taste recommender built on the public Amazon Berkeley
> Objects dataset, cleaning took 147,702 raw listings down to 3,465 items a designer would
> actually want to see. Each step is logged with the count it removed.
>
> 1. **Scope filters with guards.** Category rules, an English name and a main image brought it
>    to 9,525 unique listings. Then I applied an explicit allowlist. 419 listings went under the
>    original rules (cushion covers 169, bedding 77, string lights 68, ...) and 841 under the
>    stricter furniture-and-decor list (throw pillows 249, frames 162, storage bins 114,
>    laundry 84, ...). A "furniture noun" guard keeps things like "Sofa with Storage Basket".
> 2. **Balance.** At most 2 variants per product family, a cap of 4 per branded design family,
>    and per-category caps, so no single category dominates: 5,965 items.
> 3. **Image-level checks with a vision-language model.** Zero-shot prompts flag non-product
>    shots (16 removed), lifestyle and room-scene photos (156 removed) and brand marks or badge
>    strips printed on the photo (114 removed). Where the main photo was not on a white
>    background, I swapped in a studio alternate from the same listing (526 items).
> 4. **Deduplication in three layers.** Embedding near-duplicates at cosine ≥ 0.92 (871),
>    perceptual-hash near-duplicates (53), and variants of the same design family or model
>    line (1,274), plus a hard cap of 3 per family (16 more). This is what removed 70 copies of
>    one wall clock that had been flooding the recommendations.
> 5. **Thresholds from evidence, not guesses.** Every threshold came from contact sheets of
>    pairs sorted by score, and I checked it afterwards. For example, 24 of 25 random
>    badge-strip removals did show the strip. I also re-run title probes: "Wall Clock" fell from
>    96 to 19 items and "Picture Frame" from 34 to 0.
> 6. **Normalise, validate and make it reproducible.** Titles are cleaned (brand prefixes,
>    sizes and pack counts removed), and ids are validated against an allow-list. One of my own
>    id rules turned out to be too strict and silently dropped 17,226 listings (111 items of
>    the capped catalog at the time). I found it by
>    auditing the funnel counts, which is why every stage now writes a manifest with
>    counts per rule. Every removal is recorded with its reason, every stage is cached by a
>    hash of its code and inputs, and one command (`make seed`) rebuilds the whole thing.
>
> With your catalog I would add maker-level deduplication from your SKU data, and product
> cropping for lifestyle photos.

Sources: [pipeline_report.md](data/pipeline_report.md), sections "Phase 5 catalog revision",
"1. ingest" and "Second fixer pass run". The funnel numbers are the `funnel` key of the ingest
manifest (`data/derived/ingest/160165acd12d09cc/manifest.json`, rebuilt by `make seed`).

### "Describe your recent experience with similar projects."

> My most recent project is Tastegraph, a visual furniture-taste discovery engine I built end
> to end as a portfolio piece for exactly this kind of problem. A designer reacts to photos
> (swipes, pairwise choices, a pick-any grid), and the system learns their aesthetic without
> any style words or questionnaire. It then shows an editable taste map and recommendations
> that explain themselves ("because you liked these 2 pieces").
>
> - **ML:** I compared six strategies behind one interface: random, popularity, Rocchio with
>   MMR, Bayesian Bradley–Terry with active pair selection, a multi-facet model for designers
>   with more than one look, and a hybrid. They run on SigLIP 2 + DINOv2 embeddings of a
>   3,465-item catalog that I cleaned from a public dataset.
> - **Evaluation:** a simulation harness with 76,000 sessions and bootstrap CIs. The
>   decision rules were written before the runs. The headline simulated tastes are defined in
>   a held-out model space (CLIP), so the strategies are not graded in their own space. When results
>   surprised me, I reported them. For example, a category-only oracle beats every model at
>   23 interactions, and the served default flipped twice under the pre-registered rule.
> - **Engineering:** Next.js and TypeScript strict, FastAPI, Postgres with pgvector, Docker
>   Compose, and a CI workflow with lint, types, about 1,500 automated tests (pytest and
>   vitest, including property tests), Playwright E2E and axe. In three 50-session load-test
>   runs of the served strategy on the current catalog, the p95 was 34–100 ms for a reaction
>   plus the next item and 131–420 ms for recommendations, against budgets of 120 and 300 ms,
>   on a shared laptop whose load varied between runs; production latency is not measured yet. Lighthouse desktop gave 97–99 for performance
>   and 100 for accessibility on that build. On the current build all six pages score 97–99,
>   with 96 on the Evaluation page once it loaded a summary of its 8 MB report. CI runs every job
>   locally; it has not run on GitHub yet.
> - **Process:** a review loop covering code, UX, security and the ML method, with every major
>   finding fixed under a regression test, except one: the multi-facet model under-segments
>   (it often shows one look where a designer has two). That is mitigated in the UI and
>   documented as a limit, after a pre-registered tuning round in which no fix qualified.
>
> Demo: https://tastegraph-delta.vercel.app. Walkthrough video: TBD (being recorded). Code:
> https://github.com/Ghassen-Ben-Nasser/tastegraph.

Sources for the numbers in this answer: [RESULTS.md](eval/RESULTS.md) (sessions),
[perf.md](perf.md) (latency, Lighthouse, including "Phase 6 re-check", "Phase 6 fix" and "Phase 7 re-run"), [EVALUATION.md](EVALUATION.md)
§6.8 (under-segmentation), [PHASE-5.md](reports/PHASE-5.md) ("My own
verification": `make test-py` 1,264 passed, `make test-web` 263 passed, which is about 1,500 in
total).
