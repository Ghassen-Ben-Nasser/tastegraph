import { existsSync, readFileSync } from "node:fs";
import { resolve } from "node:path";

import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";

import type { EvalReport, Facet, Selection } from "@/lib/api";
import { parseReport } from "@/lib/eval-report";
import { saveSession } from "@/lib/session-store";
import { singleTasteNote } from "@/lib/strategies";
import { resetBackend } from "@/test/msw/server";
import { renderWithProviders, sessionFor } from "@/test/render";

import { EvalView, servedDefaultText } from "../eval/eval-view";
import { LastSelection, reasoningText, scoreCaption } from "../lab/last-selection";
import { FacetCard } from "../profile/facet-card";
import { RecommendationsView } from "../session/recommendations-view";

vi.mock("next/navigation", () => ({ useRouter: () => ({ push: vi.fn() }), usePathname: () => "/evaluation" }));

/**
 * Phase 5 re-review regressions (docs/review/phase5-fixes.md, "Phase 5 re-review"): UX4-09 under
 * Hybrid / C, N3 single-taste profile copy, N-05 (b) the Evaluation page's served-default text and
 * facet caveat, N-05 (a) the grid-pick cap, NEW-02 the served-page rules the metrics do not include.
 */

const item = (id: string) => ({
  id,
  title: `Item ${id}`,
  category: "lamp",
  image: { url: `/media/${id}.svg`, width: 256, height: 256, alt: `Item ${id}`, blur_data_url: null, variants: [] },
});

describe("UX4-09 under Hybrid and C", () => {
  const hybridSelection: Selection = {
    selection_id: "s",
    mode: "grid",
    k: 2,
    strategy: "hybrid",
    state_version: 3,
    latency_ms: 4,
    served_seq: 1,
    progress: { stage: 3, mode: "grid", completed: 0, target: 1, stage_complete: false },
    items: [
      {
        item: item("a"),
        slot: "exploit",
        reasoning: "[stage 3 - multifacet] exploit: Thompson draw (tau=0.80) for look 1, confidence 0.40,; P(like) 0.53",
        score: 0.5349,
        facet_id: "ff71c7748",
      },
      {
        item: item("b"),
        slot: "uncertainty",
        reasoning: "[stage 3 - multifacet] uncertainty: hot Thompson draw (tau=1.20); P(like) 0.41",
        score: 0.41,
        facet_id: "ff71c7748",
      },
    ],
  } as unknown as Selection;

  it("drops the slot word after a component tag, keeping the tag", () => {
    render(<LastSelection selection={hybridSelection} />);
    const rows = within(screen.getByTestId("lab-reasoning")).getAllByRole("listitem");
    expect(rows[0]).toHaveTextContent("exploit, facet ff71c7748: [stage 3 - multifacet] Thompson draw (tau=0.80)");
    expect(rows[0]).not.toHaveTextContent("exploit: Thompson");
    expect(rows[1]).toHaveTextContent("uncertainty, facet ff71c7748: [stage 3 - multifacet] hot Thompson draw");
    expect(reasoningText("exploit", "[bayes_bt] exploit: Thompson draw")).toBe("[bayes_bt] Thompson draw");
    expect(reasoningText("exploit", "[stage 2 - bayes_bt] explore: far away")).toBe("[stage 2 - bayes_bt] explore: far away");
  });

  it("captions Hybrid and C scores by mode", () => {
    render(<LastSelection selection={hybridSelection} />);
    expect(screen.getByTestId("lab-score-caption")).toHaveTextContent("posterior P(like) (Hybrid)");
    expect(scoreCaption("hybrid", "pair")).toBe("expected information gain of the pair (Hybrid)");
    expect(scoreCaption("multifacet", "swipe")).toBe("posterior P(like) (C)");
  });
});

describe("N3: a single-taste model's lone facet does not promise a second look", () => {
  const facet = {
    id: "f0",
    label: "warm wood",
    label_candidates: [],
    weight: 1,
    confidence: 0.6,
    supporting_interactions: 9,
    representative_items: [item("a"), item("b")],
    muted: false,
    boost: 1,
    region: null,
  } as unknown as Facet;
  const card = (singleTaste: boolean) =>
    render(
      <ul>
        <FacetCard facet={facet} index={0} only singleTaste={singleTaste} onMute={() => {}} onBoost={() => {}} onRemoveItem={() => {}} />
      </ul>,
    );

  it("says the model folds every like into one look under A / B", () => {
    card(true);
    expect(screen.getByTestId("facet-share")).toHaveTextContent("this model folds every like into this one look");
    expect(screen.getByTestId("facet-share")).not.toHaveTextContent("until a second look forms");
  });

  it("keeps the wildcard copy for models that can form a second look", () => {
    card(false);
    expect(screen.getByTestId("facet-share")).toHaveTextContent("until a second look forms");
  });

  it("softens the claim that Hybrid keeps separate looks", () => {
    expect(singleTasteNote("bayes_bt")).toContain("can keep separate looks when your likes form distinct groups");
    expect(singleTasteNote("hybrid")).toBeNull();
  });
});

function report(over: Record<string, unknown> = {}): EvalReport {
  const cmp = (budget: number, m: number[]) => ({
    run: "main",
    strategy: "hybrid",
    baseline: "bayes_bt",
    family: "g2_heldout",
    user_type: "all",
    metric: "ndcg@24",
    budget,
    mean: m[0],
    ci_low: m[1],
    ci_high: m[2],
    n: 900,
  });
  const recovery = (strategy: string, mean: number) => ({
    run: "main",
    strategy,
    family: "g2_heldout",
    user_type: "multimodal",
    n_users: 100,
    metrics: {},
    facet_recovery: { n_users: 100, recovered_fraction: { mean, ci_low: mean - 0.02, ci_high: mean + 0.02, n: 100 } },
  });
  return {
    schema_version: 2,
    generated_at: "2026-12-30T04:20:00Z",
    command: "make eval",
    git_sha: "abc",
    config: {
      runs: [{ name: "main", headline: true }],
      schedule: { budgets: [5, 10, 23, 40], swipes: 10, pairs: 12, grids: 1, feed: 17 },
      headline_budget: 23,
      responses: { max_grid_picks: 4 },
    },
    families: { g2_heldout: { label: "G2", headline: true } },
    strategies: { main: ["bayes_bt", "multifacet", "hybrid"] },
    bundle: { n_items: 3465 },
    timings: { sessions: 76000 },
    cells: [
      { run: "main", strategy: "bayes_bt", family: "g2_heldout", user_type: "all", n_users: 800, metrics: { "ndcg@24": { mean: 0.2, ci_low: 0.19, ci_high: 0.21 } } },
      { run: "main", strategy: "hybrid", family: "g2_heldout", user_type: "all", n_users: 800, metrics: { "ndcg@24": { mean: 0.2, ci_low: 0.19, ci_high: 0.21 } } },
      { run: "main", strategy: "multifacet", family: "g2_heldout", user_type: "all", n_users: 800, metrics: { "ndcg@24": { mean: 0.19, ci_low: 0.18, ci_high: 0.2 } } },
      recovery("hybrid", 0.3873),
      recovery("bayes_bt", 0.3253),
    ],
    comparisons: [cmp(23, [-0.0017, -0.0088, 0.0054]), cmp(5, [0.0023, 0.0004, 0.0042]), cmp(10, [-0.0109, -0.0166, -0.0053]), cmp(40, [-0.0172, -0.0258, -0.0083])],
    ...over,
  } as unknown as EvalReport;
}

describe("N-05 (b): the Evaluation page names the served default", () => {
  it("says Hybrid is served, the margin it clears and the budgets where it trails B", () => {
    const text = servedDefaultText(parseReport(report()));
    expect(text).toMatch(/^Served default: Hybrid/);
    expect(text).toContain("at the headline budget (23 answers) is −0.002 [−0.009, +0.005]");
    expect(text).toContain("clears the −0.010 margin by 0.0012");
    expect(text).toContain("At budgets 10 and 40 Hybrid trails B");
    expect(text).not.toContain("budgets 5");
    expect(text).toContain("facet recovery on G2 multimodal users is 0.387 for Hybrid and 0.325 for B");
  });

  it("P5V-03: reads condition (2) too: B is named when Hybrid's facet recovery is below B's", () => {
    const r = report() as unknown as { cells: { strategy: string; user_type: string; facet_recovery?: { recovered_fraction: { mean: number } } }[] };
    for (const c of r.cells) if (c.user_type === "multimodal" && c.strategy === "hybrid") c.facet_recovery!.recovered_fraction.mean = 0.3;
    const text = servedDefaultText(parseReport(r as unknown as EvalReport));
    expect(text).toMatch(/^Served default: B: Bayesian pairwise/);
    expect(text).toContain("the lower bound (−0.009) holds, but facet recovery on G2 multimodal users is 0.300 for Hybrid and 0.325 for B");
  });

  it("P5V-03: names no default when the report lacks condition (2)", () => {
    const r = report() as unknown as { cells: { user_type: string }[] };
    r.cells = r.cells.filter((c) => c.user_type !== "multimodal");
    const text = servedDefaultText(parseReport(r as unknown as EvalReport));
    expect(text).toMatch(/^Served default: not stated here\./);
    expect(text).not.toContain("Served default: Hybrid");
    expect(text).toContain("docs/eval/ANALYSIS.md");
  });

  it("states the grid-pick cap, the served-page rules and the Phase 5 rule-C outcome", async () => {
    resetBackend({ evalReport: report() });
    renderWithProviders(<EvalView />);
    await screen.findByTestId("eval-report");
    expect(screen.getByTestId("eval-grid-picks-caveat")).toHaveTextContent("picks at most 4 of the 9 grid tiles");
    expect(screen.getByTestId("eval-serving-caveat")).toHaveTextContent("at most 2 items of one product family per 24 ranks");
    expect(screen.getByTestId("eval-serving-caveat")).toHaveTextContent("has not been measured");
    const facets = screen.getByTestId("eval-facet-count-caveat");
    expect(facets).toHaveTextContent("six segmentation variants were pre-registered (rule C)");
    expect(facets).not.toHaveTextContent("penalised split/merge");
  });

  const full = resolve(__dirname, "../../../../../docs/eval/report.json");
  it.skipIf(!existsSync(full))("reads the committed report: Hybrid served, trailing B at other budgets", () => {
    const text = servedDefaultText(parseReport(JSON.parse(readFileSync(full, "utf8")) as EvalReport));
    expect(text).toMatch(/^Served default: Hybrid/);
    expect(text).toContain("Hybrid trails B");
    expect(text).toContain("facet recovery on G2 multimodal users is 0.387 for Hybrid and 0.325 for B");
  });
});

describe("N2: the recommendations header counts reactions live", () => {
  it("adds each accepted Pass to 'Based on N reactions' without a reload", async () => {
    const backend = resetBackend({ swipeTarget: 10 });
    const { id, token } = sessionFor(backend);
    saveSession(id, token);
    const user = userEvent.setup();
    renderWithProviders(<RecommendationsView sessionId={id} />);
    expect(await screen.findByTestId("recs-basis")).toHaveTextContent("Based on 0 reactions so far.");
    const grid = await screen.findByTestId("rec-grid");
    const passes = within(grid).getAllByRole("button", { name: "Pass: not for me" });
    await user.click(passes[0]!);
    await waitFor(() => expect(screen.getByTestId("recs-basis")).toHaveTextContent("Based on 1 reaction so far."));
    await user.click(passes[1]!);
    await waitFor(() => expect(screen.getByTestId("recs-basis")).toHaveTextContent("Based on 2 reactions so far."));
  });
});
