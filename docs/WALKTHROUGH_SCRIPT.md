# Walkthrough script (about 7.5 minutes)

A recording script for the demo video. Each segment lists what is on screen (exact routes and UI
labels from `apps/web`), what to say, and a backup line in case something is slow. Every number
spoken comes from a committed report. The source is named under each segment.

| Time | Segment | Length |
|---|---|---|
| 0:00–0:30 | 1. Problem framing | 30 s |
| 0:30–2:30 | 2. Live demo of the journey | 2 min |
| 2:30–3:30 | 3. Lab: switching the algorithm | 1 min |
| 3:30–5:30 | 4. Evaluation results and surprises | 2 min |
| 5:30–6:30 | 5. Architecture and production considerations | 1 min |
| 6:30–7:30 | 6. What I'd do next with a real catalog | 1 min |

Live demo URL: https://tastegraph-delta.vercel.app (or record against the local stack).

## Pre-recording checklist

**Stack**

- [ ] `make up && make seed` on the full catalog (no `SEED_LIMIT`). The last full seed run took
      462.6 s ([pipeline_report.md](data/pipeline_report.md), "Phase 5 catalog revision"). A
      fresh clone downloads the 3.25 GB ABO image archive first.
- [ ] `curl -s localhost:${API_PORT:-8000}/v1/ready` reports ready, and `/v1/catalog/map` serves
      `pv2-af83dde02a35` (3,465 items).
- [ ] The served default is `hybrid` (`TASTEGRAPH_DEFAULT_STRATEGY` unset, so the compose
      default `hybrid` applies). Confirm in the Lab that **Hybrid** is the active strategy for
      a new session.
- [ ] The machine is quiet: `uptime` 1-minute load under 4, other containers and heavy apps
      stopped. The Lab latency panel shows live numbers, and a busy machine makes them look
      worse than [perf.md](perf.md).

**Sessions** (prepare them in the same browser profile you record with; the resume tokens
live in that profile's `localStorage`, and it keeps up to 5 sessions)

- [ ] **Session P (prepared)**, created first. Do 10 swipes and 12 pairs. After the 12th pair
      the interstitial "That narrowed it down. Now pick favourites." appears: click **Start
      picking**, then **stop at the grid** (`/s/<P>/pick`, "Pick any you love. Or none."). Like two clearly different looks,
      for example warm wooden seating and brass or globe lighting, and pass on most other
      things.
- [ ] Open `/s/<P>/profile` once to check what the profile will show. If it shows
      "One look so far", that is acceptable: C under-segments (453 of 500 G2 multi-modal
      sessions end with fewer facets than hidden modes, [ANALYSIS.md](eval/ANALYSIS.md)). You
      can redo P with a sharper contrast, or use the backup line in segment 2.
- [ ] **Session L (live)** is not prepared. It is created on camera with "Start discovering".
      Because P exists first, the landing page's "Resume" link will point at P until then.
      That is fine; do not click it.

**Browser**

- [ ] Chrome, a clean profile, no extensions visible, bookmarks bar hidden, zoom 100%.
- [ ] Window 1440 × 900 (desktop layout; the grid shows 3 × 3 and the Lab drawer fits beside
      the stage). Record at that size, or at 1920 × 1080 with the window centred.
- [ ] Reduced motion off in the OS, so the swipe animation shows.
- [ ] Keyboard shortcuts on (press `?` to open the shortcut sheet and check the switch).
- [ ] Tabs, in order:
  1. `http://localhost:3000/` (landing; use your `WEB_PORT` if you moved it)
  2. `http://localhost:3000/s/<P>/pick`
  3. `http://localhost:3000/evaluation`
  4. [ARCHITECTURE.md](ARCHITECTURE.md), the diagram under "Components", rendered (GitHub or
     an editor preview)
  5. [PROPOSAL_NOTES.md](PROPOSAL_NOTES.md), section 2 results table, rendered

**Rate limits to keep in mind**

- The Lab endpoints allow 1 request per second with a burst of 5 (`TASTEGRAPH_LAB_RATE_*`,
  [perf.md](perf.md), "Rate limits used"). Switch strategy at most twice on camera and pause a
  second between clicks.
- If a toast says "Too many requests in a short time. Wait a few seconds, then try again.",
  wait 3 seconds and repeat the action.

---

## 1. Problem framing (0:00–0:30)

**On screen.** Tab 1, the landing page: "Taste, without the adjectives." and the **Start
discovering** link (styled as a button; the other calls to action below are links too). Do not click yet.

**Say.**

> Designers struggle to put their taste into words. "Warm" or "sculptural" means something
> different to everyone, and style categories are too coarse. Tastegraph learns a designer's
> furniture taste only from how they react to images: swipes, pairwise choices and a pick-any
> grid. It turns that into a taste profile they can see and edit, and recommendations that
> explain themselves. I'll show the product, then how I chose between algorithms, with real
> numbers.

**Backup.** Nothing loads here, so there is nothing to wait for.

## 2. Live demo of the journey (0:30–2:30)

**On screen, step by step.**

1. **0:30.** Click **Start discovering**. You are at `/s/<L>/browse`: one piece on a plinth,
   with the buttons **Not for me** (←), **Not sure** (↓) and **Like** (→), plus **Undo** (U).
2. **0:35–1:00.** Swipe about 10 pieces with the arrow keys. Press **U** once to show undo.
   The header stepper marks **Browse** as the current stage (at 1440 px there is no count;
   the "Browse, n of about 10" line appears only on mobile).
3. **1:00.** The interstitial appears: "Good start. Now a few side-by-side choices.", with
   "A first pattern, in our best guess at words: …". Click **Start comparing** to go to
   `/s/<L>/compare`, "Which do you prefer?".
4. **1:05–1:20.** Answer 3 pairs: press **1** (left), **B** ("I like both") and **N**
   ("Neither is for me"). The counter "n of about 12" under the title moves with each answer.
5. **1:20.** Switch to tab 2, session P at `/s/<P>/pick`: "Pick any you love. Or none." Point
   at a tile with the **Wildcard** tag. Pick 2 pieces, then click **Continue with 2 picks**.
6. **1:30.** The interstitial reads "Your recommendations are ready." Click **See
   recommendations** to go to `/s/<P>/recommendations`, "Recommended for you".
7. **1:35–1:50.** On one card, click **Why this?** to show "Because you liked these 2 pieces"
   (the number depends on the session) with thumbnails. Then click **Pass** (or press x) on
   three cards. After the third, the nudge "Your list has new suggestions." appears: click
   **Refresh list**. (The nudge needs 3 reactions; it does not appear after one.)
8. **1:50–2:30.** Click **Profile** in the header to go to `/s/<P>/profile`, "Your taste, so
   far".
   - Point at the map "Your taste on the catalog map" (liked and passed pieces, and the taste
     regions).
   - Point at the looks list ("2 looks so far", or "One look so far") and the line "Labels
     are our best guess at words for what you picked. They don't steer your
     recommendations. Your picks do."
   - Click **Mute** on one look. The recommendations strip below updates.
   - Click **×2** in that look's boost control.
   - Move the slider from "Stay close to my picks" towards "Show me surprises".
   - Click the **Undo** button at the top right once. After an edit it names the last edit,
     for example "Undo: boosted … ×2" (it reads "Undo last edit" only before any edit).

**Say.**

> *(swiping)* Stage one is a deck chosen for coverage of the whole catalog, not for my taste
> yet. I can like, pass or say "not sure", with keys, touch or buttons, and undo.
>
> *(pairs)* Stage two is pairwise. The next pair is the one the model is most uncertain
> about, and "both" and "neither" are real answers that the model uses, not skips.
>
> *(grid, in the prepared session)* To save time I'll switch to a session I took through the
> first two stages before recording. Stage three is a grid. Most tiles are the model's best
> guesses, and the ones tagged "wildcard" are deliberate exploration, labelled so it's
> honest.
>
> *(recommendations)* Every recommendation can say why: these are the pieces I liked that
> are nearest to it. Feedback here keeps updating the profile, so the loop never ends.
>
> *(profile)* This is the profile: my reactions on a map of the whole catalog, and the looks
> it found. The words are a zero-shot guess, used as labels only, never as rules. I can mute
> a look, boost one, or turn exploration up, and the recommendations change right away.
> Every edit can be undone.

**Backup lines.**

- A card or grid is slow to load: "The server keeps every reaction, so a refresh resumes
  exactly here." Then reload (Cmd+R) and continue.
- The profile shows one look only: "This session found one look. The multi-facet model tends
  to merge looks rather than split them. That's a measured weakness, and I'll show the
  numbers in a minute."
- The interstitial lingers on "Your reactions are saved.": click its button. The next stage
  loads on its own.

## 3. Lab: switching the algorithm (2:30–3:30)

**On screen.**

1. **2:30.** On the recommendations or profile page of P, press **`** (backtick). The **Lab**
   drawer opens beside the page, marked **Live**, and the header shows a **Lab on** pill.
2. **2:40.** Click **Full Lab** in the drawer to go to `/s/<P>/lab`.
   - **Strategy** panel: **Hybrid** is active.
   - **Why these items**: the last selection, each item with its slot, reasoning and score.
   - **Model state** and **Facets**: the n, weight, confidence and boost of each facet.
   - **Latency**: the server time per call.
3. **3:00.** In **Strategy**, click **B: Bayesian pairwise**. The confirmation reads
   "Switch to B: Bayesian pairwise? Your reactions are kept and replayed into the new model."
   Click **Switch**. The Facets panel now shows a single facet.
4. **3:15.** Scroll to **Same events, different strategies**: the top recommendations of each
   strategy on the same event log, with their overlap.
5. **3:25.** Click **Hybrid**, then **Switch**, to restore the served default.

**Say.**

> This is the Lab, for evaluators. It shows which model is live, why it picked each item, its
> internal state, and how long each call took on the server. I can switch the algorithm
> live. The session's full event log is replayed into the new model, so nothing is lost. B,
> the Bayesian pairwise model, keeps a single taste vector with uncertainty. The hybrid keeps
> one cluster per look and ranks inside each with a blend of B's posterior and that look's
> own. Here are all of them, fed
> the same answers, side by side. I'll switch back to the hybrid, which is what the product
> serves, and the next part explains why.

**Backup lines.**

- The switch takes a moment: "It's replaying every event into the new model. That's the same
  code path the evaluation uses."
- A rate-limit toast: "The Lab is rate-limited on purpose. I'll give it a second." Wait, then
  repeat.

## 4. Evaluation results and surprises (3:30–5:30)

**On screen.**

1. **3:30.** Tab 3, `/evaluation`. Point at the summary "12 of 12 quality gates pass"
   (expand it briefly).
2. **3:40.** Filters: **Users** = **G2 (headline)**, **Read at** = **23 interactions**. Show
   the chart "NDCG@24 by number of interactions" and the table under "Every metric at 23
   interactions".
3. **4:20.** Scroll to **Beyond category**: the category oracle and the liked-category
   ranker.
4. **4:50.** Scroll to **Facet recovery**.
5. **5:10.** Tab 5, PROPOSAL_NOTES section 2, for the one-table summary.

**Say.**

> I couldn't test on real designers, so I simulated 76,000 sessions. The headline users'
> hidden tastes live in a different model's space, CLIP, which the strategies never see.
> Every number has a 95% confidence interval, and the rules for picking the default were
> written down before the run. All 12 quality gates pass.
>
> At 23 interactions, when the product first shows recommendations, the Bayesian model scores
> NDCG 0.232, the hybrid 0.230, multi-facet 0.224, Rocchio 0.206, popularity 0.135 and random
> 0.028. The hybrid and B are statistically tied: the difference is minus 0.002, with an
> interval from minus 0.009 to plus 0.005. But the hybrid recovers more of a multi-modal
> designer's looks, 0.387 against 0.325. That met the pre-registered rule, so the hybrid is
> served.
>
> Three things surprised me. First, category explains a lot. An oracle that knows only which
> categories a user likes scores 0.328, above every model at 23 interactions. Against a fair
> category baseline that learns from the same answers, the models win by about 0.11, so they
> do learn visual taste. But I report the two separately.
>
> Second, the default flipped twice. In an earlier run the hybrid missed the margin and B was served.
> After the catalog was cleaned, the hybrid cleared the margin by just 0.0012 and came back.
> It's close, and I say so.
>
> Third, the biggest quality problem a user would see wasn't the algorithm at all. One wall
> clock had 70 near-copies in the catalog and filled 22 of 24 recommendation slots. Fixing
> the catalog mattered more than any model change.

Sources: [RESULTS.md](eval/RESULTS.md) (G2 table, gates, "Category references");
[ANALYSIS.md](eval/ANALYSIS.md) (served-default decision); [DECISIONS_LOG.md](DECISIONS_LOG.md)
(Phase 3, fifth run); [pipeline_report.md](data/pipeline_report.md) ("Phase 5 catalog
revision").

**Backup lines.**

- The evaluation page is slow (it loads the whole committed report, about 8 MB before gzip):
  "It's loading the committed report, the same JSON that `make eval` writes." Meanwhile, switch to tab 5 and read the
  numbers from the table.
- A chart does not render: read the same numbers from tab 5.

## 5. Architecture and production considerations (5:30–6:30)

**On screen.** Tab 4, [ARCHITECTURE.md](ARCHITECTURE.md), the diagram under "Components". If
there is time, scroll to "Deployment view" and "Production considerations".

**Say.**

> It's a monorepo. The strategies are a pure numpy and scipy library behind one interface,
> and the evaluation harness imports exactly the code the API serves. The FastAPI service
> keeps the catalog's embeddings in memory and scores the whole catalog exactly on every
> request; at this size that beats an approximate index, and Postgres with pgvector stays the
> system of record. Every reaction is an event in an append-only log, so a session can be
> rebuilt bit for bit, which is what makes the live switch safe.
>
> On performance: under 50 concurrent sessions on the current catalog, the slowest p95 was
> 39 milliseconds for the next item, against 120, and 131 for recommendations, against 300,
> with no errors. On a busy laptop that number moves: two repeats gave 172 and 420
> milliseconds, so the recommendations path is the first thing I would optimise.
> Lighthouse gives 97 to 99 on every page. The evaluation page used to score 90 because it
> loaded an 8-megabyte report. It now loads a summary with the same numbers and scores 96. The deployment target and its config templates
> are written, but nothing is deployed yet.

Sources: [perf.md](perf.md) ("Summary", runs 1–4, "Phase 6 re-check", "Phase 6 fix", "Phase 7 re-run"); [EVALUATION.md](EVALUATION.md)
§6.9 (in-process latency); `infra/deploy/` (templates); [ADR-0003](adr/ADR-0003-vector-store.md);
[ADR-0005](adr/ADR-0005-state-persistence.md); [ADR-0009](adr/ADR-0009-deployment-target.md)
(status Proposed).

**Backup line.** The diagram does not render: "The same diagram is in the repo as Mermaid."
Then talk over the component table under "Components".

## 6. What I'd do next for a real catalog (6:30–7:30)

**On screen.** Back to tab 2, the recommendations page of P (`/s/<P>/recommendations`), or
PROPOSAL_NOTES section 3.

**Say.**

> With a real design catalog, three things come first. One: photos. This dataset is mostly
> studio shots, and I removed room scenes. A real catalog is mostly lifestyle photography,
> where the embedding sees the room as much as the piece, so I'd crop to the product before
> embedding. I'd also dedupe at the maker level, using SKU and maker data instead of the
> title heuristics I had to use here.
>
> Two: new inventory. Every piece has an image embedding from day one, so new pieces can be
> recommended without any history. I'd give them a small exploration quota, and test signals
> like dwell time and saves against explicit likes before trusting them.
>
> Three: real designers instead of simulated ones. I'd A/B test the hybrid against the
> Bayesian model, with saves or enquiries per session as the primary metric, and I'd
> pre-register the decision rule the same way I did here.
>
> Thanks for watching. The repo, the evaluation report and the decision log are linked
> below.

**Backup line.** None needed. If you are over time, cut point two.

---

## After recording

- Replace "TBD (after deployment)" in this file and in [PROPOSAL_NOTES.md](PROPOSAL_NOTES.md)
  with the demo and video URLs once they exist.
- If the stack was re-seeded or re-evaluated before recording, re-check every spoken number
  against `docs/eval/RESULTS.md` and `docs/perf.md`. The numbers above are from run key
  `bc91abbd2044`, the Phase 7 `hybrid` load test (current 3,465-item catalog) and the Phase 6
  Lighthouse runs (re-check and the run after the report fix).
