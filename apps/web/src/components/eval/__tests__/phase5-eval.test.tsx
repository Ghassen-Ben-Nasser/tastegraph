import { existsSync, readFileSync } from "node:fs";
import { resolve } from "node:path";

import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";

import type { EvalReport } from "@/lib/api";
import { defaultMetric, isPrimaryMetric, metricHelp, metricName, parseMetricKey, parseReport } from "@/lib/eval-report";
import { resetBackend } from "@/test/msw/server";
import { renderWithProviders } from "@/test/render";

import { diversityText, EvalView, findingsText, servedDefaultText, summaryText } from "../eval-view";
import { LineChart } from "../line-chart";

vi.mock("next/navigation", () => ({ useRouter: () => ({ push: vi.fn() }), usePathname: () => "/evaluation" }));

/**
 * Phase 5 regressions for the Evaluation page (docs/review/findings.md #11 P4-ML-05, #29 UX4-06,
 * the web part of #4 COR-04). Structural fixture: the fifth full run's G2 NDCG@24 numbers as in
 * findings.test.ts, plus a budget-20 comparison row in the shape the harness writes.
 */
function report(over: Record<string, unknown> = {}): EvalReport {
  const est = (mean: number, ci_low: number, ci_high: number) => ({ mean, ci_low, ci_high, n: 800 });
  const cell = (strategy: string, family: string, e: ReturnType<typeof est>, at20: ReturnType<typeof est>) => ({
    run: "main",
    strategy,
    family,
    user_type: "all",
    n_users: 800,
    metrics: { "ndcg@24": e },
    curves: { "ndcg@24": [{ budget: 20, ...at20 }, { budget: 40, ...e }] },
  });
  const cmp = (strategy: string, baseline: string, budget: number, m: number[]) => ({
    run: "main",
    strategy,
    baseline,
    family: "g2_heldout",
    user_type: "all",
    metric: "ndcg@24",
    budget,
    mean: m[0],
    ci_low: m[1],
    ci_high: m[2],
    n: 900,
    wilcoxon_p: 3e-4,
  });
  return {
    schema_version: 2,
    generated_at: "2026-12-30T04:20:00Z",
    command: "make eval",
    git_sha: "5472378",
    config: { runs: [{ name: "main", headline: true }], schedule: { budgets: [5, 10, 20, 30, 40] } },
    families: { g2_heldout: { label: "G2", headline: true } },
    strategies: { main: ["random", "bayes_bt", "hybrid"] },
    bundle: { n_items: 4447 },
    timings: { sessions: 57000 },
    cells: [
      cell("bayes_bt", "g2_heldout", est(0.43476, 0.42281, 0.4468), est(0.3, 0.29, 0.31)),
      cell("hybrid", "g2_heldout", est(0.42019, 0.40768, 0.43341), est(0.33, 0.32, 0.34)),
      cell("random", "g2_heldout", est(0.02831, 0.02739, 0.02925), est(0.02, 0.01, 0.03)),
    ],
    comparisons: [
      cmp("hybrid", "bayes_bt", 40, [-0.014574, -0.022751, -0.006123]),
      cmp("bayes_bt", "random", 40, [0.40645, 0.3941, 0.4188]),
      cmp("hybrid", "random", 40, [0.39188, 0.3791, 0.4045]),
      cmp("hybrid", "bayes_bt", 20, [0.03, 0.02, 0.04]),
    ],
    ...over,
  } as unknown as EvalReport;
}

describe("P4-ML-05: paired intervals, not overlapping marginals", () => {
  it("explains what the per-strategy intervals do and do not say", async () => {
    resetBackend({ evalReport: report() });
    renderWithProviders(<EvalView />);
    const caveat = await screen.findByTestId("eval-interval-caveat");
    expect(caveat).toHaveTextContent("Intervals are per strategy. Because all strategies face the same users");
    expect(caveat).toHaveTextContent("overlapping per-strategy intervals do not by themselves mean there is no difference");
    expect(screen.getByTestId("eval-report")).not.toHaveTextContent("Overlapping intervals mean the difference is not established");
  });

  it("shows the paired difference interval where strategies are compared", async () => {
    resetBackend({ evalReport: report() });
    const user = userEvent.setup();
    renderWithProviders(<EvalView />);
    const paired = await screen.findByTestId("eval-paired");
    // Default baseline: the served default B. Hybrid − B at 40 interactions, signed.
    expect(paired).toHaveTextContent("−0.015 [−0.023, −0.006]");
    expect(within(paired).getByRole("img").getAttribute("aria-label")).toContain("mean and 95% paired interval over 900 users");
    expect(paired.querySelector("[data-zero]")).not.toBeNull();
    // A row stored the other way round (B − Random) is flipped into Random − B, not dropped.
    expect(paired).toHaveTextContent("Random−0.406 [−0.419, −0.394]");
    // Signed axis: one 0 tick, no "+0.000" from a floating-point floor.
    const ticks = [...paired.querySelectorAll("svg > g > text")].map((t) => t.textContent);
    expect(ticks.filter((t) => /0\.000$/.test(t ?? ""))).toEqual(["0.000"]);
    await user.click(within(screen.getByRole("radiogroup", { name: "Compared with" })).getByRole("radio", { name: "Random" }));
    expect(screen.getByTestId("eval-paired")).toHaveTextContent("+0.406 [+0.394, +0.419]");
  });

  it("the served-default rule fails at exactly the margin (pass iff lower bound > −0.01)", () => {
    // Condition (2) of the rule (facet recovery on G2 multimodal users) holds in this fixture.
    const recovery = (strategy: string, mean: number) => ({ run: "main", strategy, family: "g2_heldout", user_type: "multimodal", n_users: 100, metrics: {}, facet_recovery: { n_users: 100, recovered_fraction: { mean, ci_low: mean - 0.02, ci_high: mean + 0.02, n: 100 } } });
    const at = (low: number) =>
      servedDefaultText(
        parseReport(
          report({
            cells: [recovery("hybrid", 0.387), recovery("bayes_bt", 0.325)],
            comparisons: [{ run: "main", strategy: "hybrid", baseline: "bayes_bt", family: "g2_heldout", user_type: "all", metric: "ndcg@24", budget: 40, mean: 0, ci_low: low, ci_high: 0.01 }],
          }),
        ),
      );
    expect(at(-0.01)).toMatch(/^Served default: B: Bayesian pairwise/);
    expect(at(-0.0099)).toMatch(/^Served default: Hybrid, by the rule pre-registered in ADR-0007/);
  });
});

describe("P4-ML-01 support: findings and paired differences at another budget", () => {
  it("offers a budget when the report has comparisons at more than one, and reads both at it", async () => {
    resetBackend({ evalReport: report() });
    const user = userEvent.setup();
    renderWithProviders(<EvalView />);
    await screen.findByTestId("eval-report");
    const findings = screen.getByTestId("eval-findings");
    expect(findings).toHaveTextContent("B: Bayesian pairwise leads NDCG@24 at 40 interactions with 0.435");
    await user.click(within(screen.getByRole("radiogroup", { name: "Read at" })).getByRole("radio", { name: "20 interactions" }));
    expect(screen.getByTestId("eval-findings")).toHaveTextContent("Hybrid leads NDCG@24 at 20 interactions with 0.330");
    expect(screen.getByTestId("eval-findings")).toHaveTextContent("it leads B: Bayesian pairwise by +0.030 [+0.020, +0.040]");
    expect(screen.getByTestId("eval-paired")).toHaveTextContent("+0.030 [+0.020, +0.040]");
  });

  it("has no budget selector with comparisons at one budget only", async () => {
    const r = report() as unknown as { comparisons: { budget: number }[] };
    r.comparisons = r.comparisons.filter((c) => c.budget === 40);
    resetBackend({ evalReport: r as unknown as EvalReport });
    renderWithProviders(<EvalView />);
    await screen.findByTestId("eval-report");
    expect(screen.queryByRole("radiogroup", { name: "Read at" })).not.toBeInTheDocument();
  });

  it("findingsText reads curve points at a non-final budget", () => {
    const parsed = parseReport(report());
    expect(findingsText(parsed, parsed.cells, "ndcg@24", 20)[0]!.text).toContain("with 0.330 [0.320, 0.340]");
  });
});

describe("COR-04 (web): the measurement diversity is stated against the served one", () => {
  it("words a report without measure.diversity, one at the served value and one off it", () => {
    expect(diversityText(null)).toContain("scored at diversity 0");
    expect(diversityText(null)).toContain("The product serves diversity 0.3");
    expect(diversityText(0.3)).toBe("Recommendation lists are scored at diversity 0.3, the value the product serves.");
    expect(diversityText(0)).toContain("the product serves 0.3");
  });

  it("parses the harness's config.measure_diversity and renders it", async () => {
    resetBackend({ evalReport: report({ config: { runs: [{ name: "main", headline: true }], schedule: { budgets: [20, 40] }, measure_diversity: 0.3 } }) });
    renderWithProviders(<EvalView />);
    expect(await screen.findByTestId("eval-diversity-caveat")).toHaveTextContent("scored at diversity 0.3, the value the product serves");
  });
});

describe("UX4-06: first screen, metric help, provenance footer, axis title", () => {
  it("summarises the report in plain sentences from its own numbers", () => {
    const parsed = parseReport(report());
    const lines = summaryText(parsed, parsed.cells);
    expect(lines[0]).toBe(
      "What was tested: 3 strategies (Random, B: Bayesian pairwise, Hybrid) over 57,000 simulated sessions on a 4,447-piece catalog; each simulated designer has a hidden taste, and the strategies see only the reactions.",
    );
    expect(lines[1]).toBe("Who leads: B: Bayesian pairwise on G2 users, NDCG@24 0.435 after 40 interactions, +0.406 [+0.394, +0.419] over Random paired on the same users.");
    expect(lines[2]).toContain("Why Hybrid is not the default");
    expect(lines[2]).toContain("it is −0.023.");
  });

  it("puts the summary before the filters, explains the metric and moves provenance to the footer", async () => {
    resetBackend({ evalReport: report() });
    renderWithProviders(<EvalView />);
    const summary = await screen.findByTestId("eval-summary");
    const filters = screen.getByTestId("eval-filters");
    expect(summary.compareDocumentPosition(filters) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    expect(screen.getByTestId("eval-metric-help")).toHaveTextContent("NDCG@24: Ranking quality of the list");
    const provenance = screen.getByTestId("eval-provenance");
    expect(provenance.closest("footer")).not.toBeNull();
    const method = screen.getByRole("heading", { name: "Method and caveats" });
    expect(method.compareDocumentPosition(provenance) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  });

  it("draws the y-axis title horizontally above the ticks, not rotated over them", () => {
    render(
      <LineChart
        series={[{ id: "bayes_bt", n: 1, points: [{ x: 5, mean: 0.25, lo: 0.2, hi: 0.3 }, { x: 10, mean: 0.3, lo: 0.25, hi: 0.35 }] }]}
        xLabel="Interactions"
        yLabel="NDCG@24"
        caption="c"
      />,
    );
    const label = screen.getByTestId("line-chart-y-label");
    expect(label).toHaveTextContent("NDCG@24");
    expect(label.getAttribute("transform")).toBeNull();
  });

  it("words metrics the page does not know yet instead of showing raw keys", () => {
    expect(metricName("within_category_ndcg@24")).toBe("Within category NDCG@24");
    expect(metricName("precision@20")).toBe("P@20");
    expect(metricName("some_new_metric")).toBe("Some new metric");
    expect(metricHelp("within_category_ndcg@24")).toContain("Scored within each piece's category.");
    expect(metricHelp("unknown")).toBeNull();
  });
});

describe("Report keys the Phase 5 harness adds (render if present, ignore if absent)", () => {
  /** The same fixture with secondary-diversity curves, category references and a headline budget of 20. */
  function extended(): EvalReport {
    const r = report() as unknown as { config: Record<string, unknown>; cells: Record<string, Record<string, unknown>>[] };
    r.config = { ...r.config, headline_budget: 20, measure_diversity: 0.3, secondary_diversity: [0] };
    for (const c of r.cells) {
      const base = c.metrics!["ndcg@24"] as unknown as { mean: number };
      const e = (m: number) => ({ mean: m, ci_low: m - 0.01, ci_high: m + 0.01, n: 800 });
      c.metrics = {
        ...c.metrics,
        "ndcg@24|div=0": e(base.mean + 0.006) as never,
        "liked_category:ndcg@24": e(0.2) as never,
        "category_oracle:ndcg@24": e(0.25) as never,
        "catadj_precision@24": e(0.1) as never,
      };
      c.curves = {
        ...c.curves,
        "ndcg@24|div=0": [{ budget: 40, ...e(base.mean + 0.006) }] as never,
        "category_oracle:ndcg@24": [{ budget: 40, ...e(0.25) }] as never,
        "catadj_precision@24": [{ budget: 40, ...e(0.1) }] as never,
      };
    }
    return r as unknown as EvalReport;
  }

  it("splits reference and secondary-diversity keys off the metric choices", () => {
    expect(parseMetricKey("category_oracle:ndcg@24")).toEqual({ ref: "category_oracle", base: "ndcg@24", div: null });
    expect(parseMetricKey("ndcg@24|div=0")).toEqual({ ref: null, base: "ndcg@24", div: 0 });
    expect(isPrimaryMetric("ndcg@24")).toBe(true);
    expect(isPrimaryMetric("liked_category:precision@10")).toBe(false);
    expect(isPrimaryMetric("ild@24|div=0")).toBe(false);
    expect(metricName("category_oracle:ndcg@24")).toBe("Category oracle NDCG@24");
    expect(metricName("liked_category:precision@10")).toBe("Liked-category ranker P@10");
    expect(metricName("ndcg@24|div=0")).toBe("NDCG@24 (diversity 0)");
    expect(metricName("catadj_precision@24")).toBe("Within-category lift P@24");
    expect(defaultMetric(parseReport(extended()).cells)).toBe("ndcg@24");
  });

  it("reads headline numbers at headline_budget, offers the secondary diversity, shows category references", async () => {
    resetBackend({ evalReport: extended() });
    const user = userEvent.setup();
    renderWithProviders(<EvalView />);
    await screen.findByTestId("eval-report");
    const metric = screen.getByRole("radiogroup", { name: "Metric" });
    expect(within(metric).queryByRole("radio", { name: /oracle|diversity 0/ })).not.toBeInTheDocument();
    expect(within(metric).getByRole("radio", { name: "Within-category lift P@24" })).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "Every metric at 20 interactions" })).toBeInTheDocument();
    // The cells' metrics are the headline (20) values; the findings read them at 20 by default.
    expect(screen.getByTestId("eval-findings")).toHaveTextContent("at 20 interactions with 0.435");

    const refs = screen.getByTestId("eval-category-table");
    expect(within(refs).getAllByRole("columnheader").map((h) => h.textContent)).toEqual([
      "Strategy",
      "Strategy's list",
      "Liked-category ranker",
      "Category oracle",
    ]);
    expect(refs).toHaveTextContent("0.250");

    await user.click(within(screen.getByRole("radiogroup", { name: "Lists scored at" })).getByRole("radio", { name: "diversity 0" }));
    expect(screen.getByRole("heading", { name: "NDCG@24 (diversity 0) by number of interactions" })).toBeInTheDocument();
  });

  it("the current report (no new keys) has neither control nor the references section", async () => {
    resetBackend({ evalReport: report() });
    renderWithProviders(<EvalView />);
    await screen.findByTestId("eval-report");
    expect(screen.queryByRole("radiogroup", { name: "Lists scored at" })).not.toBeInTheDocument();
    expect(screen.queryByTestId("eval-category-table")).not.toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "Every metric at 40 interactions" })).toBeInTheDocument();
  });
});

describe("the committed report renders", () => {
  const full = resolve(__dirname, "../../../../../../docs/eval/report.json");
  it.skipIf(!existsSync(full))("docs/eval/report.json gives a summary, paired rows and no NaN or undefined", async () => {
    const raw = JSON.parse(readFileSync(full, "utf8")) as EvalReport;
    const parsed = parseReport(raw);
    const lines = summaryText(parsed, parsed.cells);
    expect(lines.length).toBeGreaterThanOrEqual(2);
    for (const l of lines) expect(l).not.toMatch(/NaN|undefined|null/);
    resetBackend({ evalReport: raw });
    renderWithProviders(<EvalView />);
    const paired = await screen.findByTestId("eval-paired", {}, { timeout: 4000 });
    expect(paired.querySelectorAll("circle").length).toBeGreaterThan(0);
    expect(screen.getByTestId("eval-report")).not.toHaveTextContent(/NaN|undefined/);
  });
});
