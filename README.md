# Tastegraph

[![CI](https://github.com/Ghassen-Ben-Nasser/tastegraph/actions/workflows/ci.yml/badge.svg)](https://github.com/Ghassen-Ben-Nasser/tastegraph/actions/workflows/ci.yml)

Tastegraph learns a designer's furniture taste from how they react to images. They swipe on
pieces, choose between pairs and pick favourites from a grid. There are no style categories, no
questionnaire and no hand-written rules. From those reactions it builds a taste profile the
designer can inspect and edit, and recommendations that say why each piece is there. It was built
as a working answer to a problem a design-discovery platform faces: people cannot reliably name
their aesthetic in words. Six preference-learning strategies sit behind one interface. They are
compared in a simulation harness with pre-registered rules, and the one served by default was
picked by a rule written before the run.

- **Live demo:** https://tastegraph.gbncoretech.com (web on Vercel, API on Fly.io in iad, images on Tigris)
- **Walkthrough video:** TBD (being recorded). The script is in [`docs/WALKTHROUGH_SCRIPT.md`](docs/WALKTHROUGH_SCRIPT.md).
- **Catalog:** 3,465 cleaned products from the Amazon Berkeley Objects dataset (CC BY 4.0), see [`DATA_LICENSE.md`](DATA_LICENSE.md).

![The journey: browse, compare, pick, profile, recommendations, Lab](docs/media/journey.gif)

*One real session on the local stack with the full catalog, played at 2.5× speed (25 s). It shows
swipes, pairs, the grid, the profile, recommendations with "Why this?", then the Lab.*

## Contents

- [Screenshots](#screenshots)
- [Quickstart](#quickstart)
- [Architecture](#architecture)
- [Results](#results)
- [What's inside](#whats-inside)
- [Documentation](#documentation)
- [CI](#ci)
- [Data and license](#data-and-license)

## Screenshots

Every screenshot comes from a real session against a clean clone of this commit's stack (`make up
&& make seed`, full catalog), driven by a Playwright script. The products come from the dataset;
nothing was arranged by hand. Desktop shots are 1440 × 900.

### The journey

| | |
|---|---|
| ![Landing page with the "Start discovering" button](docs/media/desktop-landing.webp) | ![Stage 1: swipe card with Not for me, Not sure and Like](docs/media/desktop-browse.webp) |
| **Landing.** One line of value proposition and one button. No sign-up: the session is anonymous and resumable. | **Stage 1: browse.** About 10 swipes on a deliberately diverse deck (k-medoids coverage). Keyboard ← ↓ →, touch, or buttons. |
| ![Stage 2: two products side by side with I like both and Neither](docs/media/desktop-compare.webp) | ![Stage 3: 3 × 3 grid with picked tiles and Wildcard tags](docs/media/desktop-pick.webp) |
| **Stage 2: compare.** About 12 pairs chosen by active learning. "I like both" and "Neither is for me" are modelled, not discarded. | **Stage 3: pick.** A 3 × 3 grid of best guesses plus exploration slots. The exploration slots carry a visible "Wildcard" tag. |

### Profile, recommendations and Lab

![Profile: catalog map with liked items and two taste regions, two facet cards with confidence, mute and boost controls](docs/media/desktop-profile.webp)

**Profile with two facets** (after 48 reactions; this session liked lights and rugs). The map is
a UMAP projection of the whole catalog, precomputed offline. Each facet has representative
pieces, a confidence level, its share of the likes, and Mute / ×1.5 / ×2 controls. Edits update
recommendations at once. The words on each facet come from zero-shot text probes and are only
labels; the page says so. Here "bohemian · coastal" for a group of rugs shows how loose those
labels can be. With fewer likes, or tastes that sit close together, the profile often shows one
look: the multi-facet strategy under-segments, which is a known limit (see
[`docs/EVALUATION.md`](docs/EVALUATION.md)).

| | |
|---|---|
| ![Recommendations grid with an open "Why this?" popover showing three liked rugs](docs/media/desktop-recommendations.webp) | ![Swipe stage with the Lab drawer open: strategy switch, per-item selection reasoning and latency](docs/media/desktop-browse-lab-drawer.webp) |
| **Recommendations.** Ranked over the full catalog with diversity re-ranking. "Why this?" shows the nearest liked pieces and the facet. Like, Pass and Save keep training the profile. | **Lab drawer on a live stage** (press <kbd>`</kbd>). The active strategy, why each candidate was chosen with its score, and the server time of each call. |
| ![Lab page: strategy switcher with Hybrid active, reasoning for each item, model state](docs/media/desktop-lab.webp) | ![Lab page: confirmation before switching to B, Bayesian pairwise](docs/media/desktop-lab-switch-confirm.webp) |
| **Lab page.** Six strategies, switchable live. Each selected item shows its reasoning, and the model state (posterior, routing, Newton steps) is visible. | **Switching strategy.** The session's reactions are replayed into the new model. Nothing is lost, and you can switch back. |

### Evaluation page

| | |
|---|---|
| ![Evaluation page: summary, user group, type, metric and budget selectors](docs/media/desktop-evaluation.webp) | ![NDCG@24 by number of interactions for the six strategies with 95% bands](docs/media/desktop-evaluation-chart.webp) |
| The page reads the committed `docs/eval/report.json`. You choose the user group, user type, metric, diversity setting and interaction budget. | The convergence chart. The shaded bands are 95% bootstrap intervals over users. |

### Mobile (iPhone 13 viewport)

| Browse | Compare | Recommendations |
|---|---|---|
| ![Mobile swipe card with the reaction bar at the bottom](docs/media/mobile-browse.webp) | ![Mobile pair with I like both and Neither](docs/media/mobile-compare.webp) | ![Mobile recommendations in two columns with Why this?](docs/media/mobile-recommendations.webp) |

## Quickstart

**Prerequisites:** Docker with compose v2, [uv](https://docs.astral.sh/uv/) (it installs
Python 3.12), and Node 22 with pnpm (Node is only needed for the web tests and tooling, not for
the stack). On Apple silicon the pipeline embeds on MPS; elsewhere it uses CUDA or the CPU.

```bash
git clone <this repo> tastegraph && cd tastegraph
make up      # postgres + pgvector, MinIO, API, web (docker compose, builds two images)
make seed    # downloads ABO if missing, runs the cleaning/embedding pipeline, loads Postgres + media
curl -s localhost:${API_PORT:-8000}/v1/ready   # wait for "catalog":"ok"
open http://localhost:${WEB_PORT:-3000}
```

Every host port can be moved (`WEB_PORT`,
`API_PORT`, `POSTGRES_PORT`, `MINIO_PORT`, `MINIO_CONSOLE_PORT`), and all of them bind to
127.0.0.1. Operations, troubleshooting and every environment variable are in
[`docs/RUNBOOK.md`](docs/RUNBOOK.md).

**Time and disk.** On an M3 Pro with warm caches, `make up` took 34.6 s and `make seed` 2 min 12 s
(ABO files and pipeline caches already on disk). A build from an empty Docker cache and a seed
from nothing have not been timed: TBD. Plan for about 12.4 GB of disk (ABO downloads 3.4 GB,
model weights 3.6 GB, ABO originals 1.3 GB, and about 4.1 GB of thumbnails, pipeline caches,
Docker images, the Postgres volume and the Python environment) plus 5 GiB of headroom.
The measurements and the per-path table are in [RUNBOOK §1](docs/RUNBOOK.md#1-prerequisites).

> **Known issue, fixed in this tree, not yet re-verified on a clean machine.** The upstream
> `minio/minio` image left Docker Hub, so the compose file now pins the community build
> `pgsty/minio` by digest (`make check-images` checks every pinned image), and `make seed`'s file
> size check now works with GNU `stat` on Linux. The timings above were taken before both fixes,
> on a machine that had the old image cached. A cold-cache `make up` on a fresh machine: TBD.

### The other entry points

```bash
make install        # uv sync + pnpm install (for tests and tooling)
make test           # pytest (coverage gate >= 85% on the ML and eval packages) + vitest, about 2.7 min.
                    # The DB and S3 integration tests skip unless TG_TEST_* is set (RUNBOOK §4);
                    # jsdom's "Not implemented: HTMLCanvasElement's getContext()" lines are expected.
make lint           # ruff + eslint
make typecheck      # mypy --strict + tsc
make eval-smoke     # small synthetic evaluation, about 10 s. It checks determinism and errors=0;
                    # some quality gates print "fail" on this tiny bundle by design (they fail the
                    # run only with --strict-gates).
make eval           # full evaluation: regenerates docs/eval/* (the committed run took 2,574.5 s with 6 workers)
make e2e            # Playwright, desktop + mobile, against the running stack
make help           # everything else
```

## Architecture

All embeddings, projections and thumbnails are computed offline. Each reaction updates the
session's posterior inside the API process, in milliseconds, with no network hop to a model
server. Sessions are stored as an event log, so switching strategy replays the same reactions
into the new model.

```mermaid
flowchart LR
  subgraph Offline["Offline: make seed"]
    ABO[["ABO listings and images<br/>CC BY 4.0"]]
    PIPE["services/pipeline<br/>clean, dedupe, embed,<br/>UMAP, k-medoids, thumbnails"]
    BUNDLE[("eval bundle<br/>data/derived")]
  end
  subgraph Online["Online: make up"]
    WEB["apps/web<br/>Next.js, typed client"]
    API["services/api<br/>FastAPI /v1"]
    ML["packages/ml<br/>6 strategies, in process"]
    PG[("PostgreSQL 16 + pgvector<br/>items, embeddings,<br/>session event log")]
    MEDIA[("media<br/>local /media or S3 / MinIO")]
  end
  subgraph Eval["Evaluation: make eval"]
    EV["packages/eval<br/>simulated designers"]
    REP[("docs/eval/report.json")]
  end
  ABO --> PIPE
  PIPE -->|load| PG
  PIPE -->|thumbnails| MEDIA
  PIPE --> BUNDLE
  WEB -->|"/v1 JSON"| API
  WEB -->|images| MEDIA
  API --> ML
  API <--> PG
  BUNDLE --> EV
  EV -->|imports| ML
  EV --> REP
  REP -->|"GET /v1/eval/report"| API
```

The strategies in `packages/ml` are pure numpy + scipy with no web dependencies. The API and
the evaluation harness import the same code, so the strategy that was measured is the strategy
that is served. Components, the request path for one swipe, storage, catalog versioning and
security are in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

**Latency.** In the evaluation run on the current catalog, the in-process strategy calls had a
p95 of 3.8 ms for choosing the next item and 50.4 ms for a page of recommendations with `hybrid`
(14.2 ms with `bayes_bt`), on a loaded laptop ([`docs/EVALUATION.md` §6.9](docs/EVALUATION.md#69-latency)).
Through the real API, on the current build and the full 3,465-item catalog, a k6 load test with
50 concurrent `hybrid` sessions for 5 minutes measured next-item p95 16.0–39.0 ms (target
120 ms) and recommendations p95 131.3 ms (target 300 ms; p99 435.7 ms), with 0 errors in 14,530
requests. Two repeats on the same shared laptop gave recommendations p95s of 420.4 and
172.1 ms, so that budget is not reliably met there. All six strategies were run once each with 0
errors: next-item p95 ≤ 66.1 ms for every strategy (one run each; the `hybrid` repeat P7-3 reached 81.8 ms); recommendations p95 109.2 ms (`bayes_bt`),
351.7 ms (`multifacet`, over budget; it is not served), 61.9 ms (`rocchio_mmr`), 49.8 ms
(`popularity`), 17.3 ms (`random`). Latency on a deployment host is TBD
([`docs/perf.md`](docs/perf.md#phase-7-re-run-on-the-current-build-2026-12-30)).

**Lighthouse (desktop).** On the earlier full catalog: 97–99 performance, 100 accessibility and
100 best practices on all six pages. The current build was measured on the synthetic catalog.
`/evaluation` had dropped to 90 because it waited for the whole 8.3 MB evaluation report. The
page now loads a summary view of the report (605 KB gzipped instead of 1.42 MB, same printed
numbers). After that fix, all six pages score 97–99 / 100 / 100, and `/evaluation` scores 96
(runs 95, 96, 96). A run on the full catalog is TBD
([`docs/perf.md`](docs/perf.md#phase-6-fix-the-evaluation-page-loads-a-summary-view)).

## Results

The question the evaluation answers is which strategy should be served. Simulated designers each
have a hidden taste the strategies cannot see. They react to what each strategy shows them, and
the harness scores the recommendations those reactions produce. Headline users (G2) have tastes
defined in a held-out CLIP space that none of the strategies uses, so a strategy cannot win by
sharing the simulator's geometry. The run had 76,000 sessions, 0 errors, and 12 of 12
pre-registered gates passed.

**G2 held-out users, 900 per strategy, read after 23 interactions** (the end of Stage 3, when
recommendations first appear), with lists scored at the served diversity of 0.3. Means come with
95% bootstrap CIs over users.

| Strategy | What it does | NDCG@24 [95% CI] | P@10 [95% CI] |
|---|---|---|---|
| B: Bayesian pairwise (`bayes_bt`) | Bradley–Terry / logistic posterior (Laplace); picks the most informative pair | **0.232** [0.223, 0.241] | 0.351 [0.339, 0.363] |
| **Hybrid (served default)** | C's facets allocate the slots; inside each, a 50/50 blend of B's posterior and the facet's own ranks the items | 0.230 [0.221, 0.239] | 0.346 [0.334, 0.358] |
| C: Multi-facet (`multifacet`) | Clusters likes into facets, Thompson sampling per facet | 0.224 [0.215, 0.233] | 0.338 [0.326, 0.350] |
| A: Rocchio + MMR (`rocchio_mmr`) | Rocchio taste vector (mean of likes minus mean of dislikes), MMR diversity | 0.206 [0.197, 0.216] | 0.319 [0.306, 0.332] |
| Popularity (baseline) | A proxy, since the dataset has no sales signal: cluster size blended with the centroid of likes | 0.135 [0.124, 0.147] | 0.219 [0.202, 0.236] |
| Random (baseline) | Uniform | 0.028 [0.027, 0.028] | 0.049 [0.047, 0.051] |

**Why the served default is `hybrid` and not the top row.** The rule was written in ADR-0007
before the run. Hybrid would be served if (1) it is non-inferior to B on this metric, meaning
the lower CI bound of hybrid − B is above −0.01, and (2) it recovers two-taste users' separate
looks at least as well as B. The outcomes:

- **Condition 1 holds:** hybrid − B = −0.0017 [−0.0088, +0.0054]. The margin is thin: the bound
  clears −0.01 by 0.0012.
- **Condition 2 holds:** facet recovery on G2 multimodal users is 0.387 for hybrid against
  0.325 for B.
- **Disclosed:** the other budgets do not decide, but B leads at every one of them from 10 to 40
  (hybrid − B from −0.006 to −0.017, every CI below 0). Hybrid leads only at 5 (+0.002).

**What this shows and what it does not.**

- **Category does much of the work.** A ranker that knows only the category and the hidden
  relevance would score 0.328, above every learner (B 0.232). It is not attainable; the
  attainable category ranker, which learns categories from the user's own answers, scores 0.119,
  and every learner beats it by 0.10 to 0.11 ([`EVALUATION.md` §6.6](docs/EVALUATION.md#66-how-much-of-the-score-is-just-the-right-category)).
- **The users are simulated.** Their answers follow a logistic model like B's own likelihood,
  and G2 tastes are defined in CLIP space, which is close to SigLIP 2. The ranking of strategies
  is evidence; the absolute numbers are not predictions for real designers
  ([§9](docs/EVALUATION.md#9-limits-of-the-simulation)).
- **The served default won by 0.0012.** A different set of tastes could flip it; an A/B test on
  real designers would settle it.

B stays one click away in the Lab. The full decision is in
[`docs/eval/ANALYSIS.md`](docs/eval/ANALYSIS.md). The chosen and rejected options, the
surprises, and the limits of simulation are in [`docs/EVALUATION.md`](docs/EVALUATION.md).

Reproduce the table from the committed report (code hash `fe5dff08a865`, run key `bc91abbd2044`):

```bash
python3 -c "
import json
r = json.load(open('docs/eval/report.json'))
for c in r['cells']:
    if (c['run'], c['family'], c['user_type']) == ('main', 'g2_heldout', 'all'):
        print(c['strategy'], *('%s %.3f [%.3f, %.3f]' % (k, *(c['metrics'][k][f] for f in ('mean', 'ci_low', 'ci_high'))) for k in ('ndcg@24', 'precision@10')))
for x in r['comparisons']:
    if x['run'] == 'main' and (x['strategy'], x['baseline'], x['family'], x['user_type'], x['metric']) == ('hybrid', 'bayes_bt', 'g2_heldout', 'all', 'ndcg@24'):
        print('hybrid - bayes_bt at', x['budget'], '%+.4f [%+.4f, %+.4f]' % (x['mean'], x['ci_low'], x['ci_high']))
"
```

Regenerate the report itself with `make eval`. It needs the eval bundle that `make seed` writes,
and the committed run took 2,574.5 s. The generated tables are in
[`docs/eval/RESULTS.md`](docs/eval/RESULTS.md).

## What's inside

```
apps/web/              Next.js App Router, TypeScript strict, Tailwind. Stages, profile and taste map,
                       recommendations, Lab, Evaluation page. Vitest unit tests, Playwright e2e + axe.
services/api/          FastAPI, Pydantic v2, SQLAlchemy 2 Core on asyncpg, Alembic. Versioned /v1,
                       sessions as an event log, strategy switch by replay, rate limits, readiness.
services/pipeline/     Typer CLI: ingest, curation, image checks, embeddings (SigLIP 2, DINOv2,
                       held-out CLIP), near-duplicate and variant removal, UMAP, k-medoids, thumbnails, load.
packages/ml/           The six strategies and the frozen Strategy protocol. numpy + scipy only.
packages/eval/         Simulated designers (G1 attribute, G2 held-out CLIP, G3 in-space upper bound),
                       metrics, bootstrap CIs, pre-registered gates, report.json and charts.
packages/api-client/   TypeScript client generated from the API's OpenAPI schema.
infra/                 docker compose (Postgres 16 + pgvector, MinIO, API, web), Dockerfiles, seed script,
                       docker-compose.prod.yml (production-mode stack: make up-prod / seed-prod /
                       smoke-prod / down-prod), Fly.io deploy template (not executed; the Vercel
                       config is apps/web/vercel.json).
scripts/               CI helpers, perf (k6, Lighthouse), benchmarks, dataset survey.
docs/                  Architecture, evaluation, runbook, ADRs, decisions log, perf, data and QA reports.
.github/workflows/     CI (ci.yml).
```

## Documentation

| Document | What it covers |
|---|---|
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | Components, data flow, session model, strategy protocol, catalog versioning, security, latency |
| [`docs/EVALUATION.md`](docs/EVALUATION.md) | The strategies compared, simulated users, protocol, results with CIs, chosen vs rejected, limits of simulation |
| [`docs/RUNBOOK.md`](docs/RUNBOOK.md) | Running the stack, evaluation, tests and CI jobs locally, operations, troubleshooting, environment variables |
| [`docs/DEPLOY.md`](docs/DEPLOY.md) | Deployment guide (not deployed yet): what was tested locally on the production-mode stack, costs, every step in order, and the steps that need the owner's go-ahead |
| [`docs/WALKTHROUGH_SCRIPT.md`](docs/WALKTHROUGH_SCRIPT.md) | Script for the walkthrough video, with timestamps |
| [`docs/PROPOSAL_NOTES.md`](docs/PROPOSAL_NOTES.md) | Summary, results table, surprises, what would change with a real catalog |
| [`docs/adr/`](docs/adr/README.md) | Nine architecture decision records: dataset, embeddings, vector store, posterior, persistence, real-time vs offline, simulation ground truth, images, deployment |
| [`docs/DECISIONS_LOG.md`](docs/DECISIONS_LOG.md) | Trade-offs and surprises, in order |
| [`docs/eval/RESULTS.md`](docs/eval/RESULTS.md), [`docs/eval/ANALYSIS.md`](docs/eval/ANALYSIS.md) | Generated result tables, and the written analysis of them |
| [`docs/perf.md`](docs/perf.md) | Load test, Lighthouse, and the fixes they led to |
| [`docs/data/pipeline_report.md`](docs/data/pipeline_report.md) | Every cleaning step, its threshold and its counts |
| [`DATA_LICENSE.md`](DATA_LICENSE.md) | Dataset and model licenses, attribution |

**How the catalog was cleaned** (counts from the seed log; the method is in
[`docs/data/pipeline_report.md`](docs/data/pipeline_report.md)). 5,965 candidates remained after
the furniture and decor allowlist and the category caps. Cleaning removed 2,500 of them, leaving
3,465:

| Removed | Count |
|---|---:|
| Colour and size variants of the same design | 1,274 |
| Near-duplicates, embedding cosine | 871 |
| Near-duplicates, perceptual hash | 53 |
| Lifestyle (room-scene) photos | 156 |
| Images carrying a brand mark | 114 |
| Not product shots (zero-shot) | 16 |
| Over the per-design-family cap | 16 |

## CI

`.github/workflows/ci.yml` defines every gate, to run on each push and pull request. **It has not
run on GitHub yet** (the repository has not been pushed), so its status is TBD (after push).
The jobs are:

- ruff and mypy;
- pytest with the 85% coverage gate, plus the DB and S3 integration tests (pgvector service, MinIO);
- the eval smoke test, run twice to check it is deterministic and that the committed report is fresh;
- vitest and `next build`;
- Playwright against the mock API (Linux visual baselines), and against the docker compose stack seeded with a synthetic catalog;
- a dependency audit, a check that every pinned container image still resolves, and a compose config check.

Every job is a make target, and each has been run locally. [`docs/RUNBOOK.md`](docs/RUNBOOK.md) maps each
job to its command.

```bash
make eval-smoke-check   # CI job eval-smoke
make e2e-linux          # CI job e2e-mock (pinned Playwright image)
make e2e-stack          # CI job e2e-stack (compose stack + synthetic seed, then teardown)
make audit              # CI job audit
```

## Data and license

Product images and metadata come from the
[Amazon Berkeley Objects dataset](https://amazon-berkeley-objects.s3.us-east-1.amazonaws.com/index.html)
(CC BY 4.0). Images are resized and filtered. Tastegraph is an independent demo and is not
affiliated with the dataset's publishers. Attribution, model licenses and font licenses are in
[`DATA_LICENSE.md`](DATA_LICENSE.md).

Source code: all rights reserved, published for evaluation only; see [`LICENSE`](LICENSE). Contact me to license it.
