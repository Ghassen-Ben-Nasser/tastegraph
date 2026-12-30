import { existsSync, readFileSync } from "node:fs";
import { resolve } from "node:path";

import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";

import type { EvalReport } from "@/lib/api";
import { defaultMetric, parseReport, ruleWords } from "@/lib/eval-report";
import { resetBackend } from "@/test/msw/server";
import { renderWithProviders } from "@/test/render";

import { spreadLabels } from "../line-chart";
import { EvalView } from "../eval-view";

vi.mock("next/navigation", () => ({ useRouter: () => ({ push: vi.fn() }), usePathname: () => "/evaluation" }));

/** A structural fixture: placeholder values in the report's shape (SCHEMA.md v1), not results. */
function fixture(): EvalReport {
  const est = (mean: number) => ({ mean, ci_low: mean - 0.05, ci_high: mean + 0.05, n: 4 });
  const curve = (base: number) => [5, 10, 20].map((budget, i) => ({ budget, ...est(base + i * 0.1) }));
  const cell = (strategy: string, family: string, base: number, user_type = "all") => ({
    run: "main",
    strategy,
    family,
    user_type,
    upper_bound: family === "g3_inspace",
    n_users: 4,
    metrics: { "ndcg@24": est(base), "precision@10": est(base / 2) },
    curves: { "ndcg@24": curve(base), "precision@10": curve(base / 2) },
    interactions_to_threshold: { "precision@10>=0.4": { reached_fraction: est(0.5) } },
    facet_recovery: strategy === "multifacet" ? { recovered_fraction: est(0.5), matched_precision: est(0.5) } : null,
    coverage: 0.25,
  });
  return {
    schema_version: 1,
    generated_at: "2026-01-01T00:00:00Z",
    command: "tastegraph-eval run --config fixture.toml --out /tmp/x",
    git_sha: "0123456789abcdef",
    preliminary: true,
    label: "fixture",
    config: { runs: [{ name: "main", headline: true }], schedule: { budgets: [5, 10, 20] } },
    families: {
      g1_attributes: { label: "G1 fixture users", headline: true },
      g2_heldout: { label: "G2 fixture users", headline: true },
      g3_inspace: { label: "G3 fixture users, upper bound only", headline: false },
    },
    bundle: { synthetic: true, n_items: 10 },
    strategies: { main: ["random", "rocchio_mmr", "multifacet"] },
    cells: [
      cell("random", "g1_attributes", 0.1),
      cell("rocchio_mmr", "g1_attributes", 0.3),
      cell("multifacet", "g1_attributes", 0.35),
      cell("rocchio_mmr", "g1_attributes", 0.2, "multimodal"),
      cell("random", "g2_heldout", 0.12),
      cell("rocchio_mmr", "g2_heldout", 0.25),
      cell("rocchio_mmr", "g3_inspace", 0.6),
    ],
    latency: { main: { rocchio_mmr: { select_next: { p50_ms: 1, p95_ms: 2 }, recommend: { p50_ms: 3, p95_ms: 4 }, init_state: { p50_ms: 1, p95_ms: 1 } } } },
    gates: [
      { name: "A beats random", rule: "diff_ci_low_gt_0", strategy: "rocchio_mmr", baseline: "random", metric: "ndcg@24", family: "g2_heldout", status: "pass", observed: est(0.1) },
      { name: "C recovers facets", rule: "mean_ge", threshold: 0.6, strategy: "multifacet", metric: "facet_recovery", status: "fail", observed: est(0.5) },
      { name: "Hybrid gate", rule: "mean_ge", threshold: 0.1, strategy: "hybrid", status: "skipped", reason: "not evaluated" },
    ],
    n_errors: 0,
  } as unknown as EvalReport;
}

describe("Evaluation page", () => {
  it("renders an honest 'not yet run' state when the API has no report", async () => {
    resetBackend();
    renderWithProviders(<EvalView />);
    const empty = await screen.findByTestId("eval-empty");
    expect(within(empty).getByRole("heading", { name: "No evaluation report yet." })).toBeInTheDocument();
    expect(empty).toHaveTextContent("make eval");
    expect(screen.queryByTestId("line-chart")).not.toBeInTheDocument();
    expect(screen.queryByRole("table")).not.toBeInTheDocument();
  });

  it("says when the report cannot be loaded", async () => {
    const backend = resetBackend();
    backend.failNext(/^GET \/v1\/eval\/report$/, 503);
    renderWithProviders(<EvalView />);
    expect(await screen.findByText("Couldn't load the evaluation report.")).toBeInTheDocument();
  });

  it("renders gates, curves, the metric table, families with the G3 caveat, and provenance", async () => {
    resetBackend({ evalReport: fixture() });
    const user = userEvent.setup();
    renderWithProviders(<EvalView />);
    await screen.findByTestId("eval-report");

    expect(screen.getByRole("note")).toHaveTextContent(/Preliminary report on a synthetic catalog: fixture/);
    expect(screen.getByTestId("eval-provenance")).toHaveTextContent("tastegraph-eval run --config fixture.toml");
    expect(screen.getByTestId("eval-provenance")).toHaveTextContent("git 0123456,");

    const gates = within(screen.getByTestId("eval-gates")).getAllByRole("listitem");
    expect(gates.map((g) => g.textContent?.slice(0, 4))).toEqual(["Pass", "Fail", "skip"]);
    expect(gates[0]).toHaveTextContent("the 95% interval of the difference stays above 0");

    // QA3: the page opens on the headline view, G2 users and NDCG@24.
    const users = screen.getByRole("radiogroup", { name: "Users" });
    expect(within(users).getByRole("radio", { name: "G2 (headline)" })).toHaveAttribute("aria-checked", "true");
    expect(screen.getByRole("heading", { name: "NDCG@24 by number of interactions" })).toBeInTheDocument();
    await user.click(within(users).getByRole("radio", { name: "G1" }));
    // One series per strategy.
    const chart = screen.getByTestId("line-chart");
    expect(chart.querySelectorAll("[data-series]")).toHaveLength(3);
    await user.click(screen.getByRole("radio", { name: "P@10" }));
    expect(screen.getByRole("heading", { name: "P@10 by number of interactions" })).toBeInTheDocument();
    await user.click(screen.getByRole("radio", { name: "NDCG@24" }));
    expect(screen.getByRole("heading", { name: "NDCG@24 by number of interactions" })).toBeInTheDocument();

    // Table view of the chart carries every value.
    await user.click(within(chart).getByRole("button", { name: "Table view" }));
    expect(within(chart).getByRole("table")).toHaveTextContent("Interactions 20");

    // Phase 2 QA (axe scrollable-region-focusable on the real report, mobile): the wide tables
    // scroll inside named regions that keyboard users can focus.
    expect(within(chart).getByRole("region", { name: /^Data table: / })).toHaveAttribute("tabindex", "0");
    expect(screen.getByRole("region", { name: "Metrics per strategy" })).toHaveAttribute("tabindex", "0");

    const table = screen.getByTestId("eval-metric-table");
    expect(within(table).getAllByRole("row")).toHaveLength(4);
    expect(table).toHaveTextContent("A: Rocchio + MMR");

    // G3 is never offered as a headline filter, and it carries the upper-bound caveat.
    expect(within(users).getAllByRole("radio").map((r) => r.textContent)).toEqual(["G1", "G2 (headline)"]);
    expect(screen.getByText("G3 fixture users, upper bound only")).toBeInTheDocument();
    expect(screen.getByText(/An upper bound only/)).toBeInTheDocument();

    // User types and families switch the selection.
    await user.click(within(screen.getByRole("radiogroup", { name: "Type" })).getByRole("radio", { name: "Multimodal" }));
    expect(within(screen.getByTestId("eval-metric-table")).getAllByRole("row")).toHaveLength(2);
    await user.click(within(users).getByRole("radio", { name: "G2 (headline)" }));
    await waitFor(() => expect(within(screen.getByTestId("eval-metric-table")).getAllByRole("row")).toHaveLength(3));

    // Latency shows the protocol calls only, with the brief's targets.
    expect(screen.getByRole("heading", { name: "Next items (select_next)" })).toBeInTheDocument();
    expect(screen.queryByRole("heading", { name: /init_state/ })).not.toBeInTheDocument();
    expect(screen.getByText(/Methods and caveats|Method and caveats/)).toBeInTheDocument();
  });

  it("states the 4-grid schedule caveat, the facet-recovery population and taste-group intervals", async () => {
    const report = fixture() as unknown as Record<string, unknown>;
    report.config = { runs: [{ name: "main", headline: true }], schedule: { budgets: [5, 10, 20], swipes: 10, pairs: 12, grids: 4, feed: 14 } };
    const cells = report.cells as Record<string, unknown>[];
    cells[2]!.facet_recovery = { n_users: 149, recovered_fraction: { mean: 0.5, ci_low: 0.45, ci_high: 0.55 } };
    const gates = report.gates as Record<string, unknown>[];
    gates[0]!.observed = { mean: 0.1, ci_low: 0.05, ci_high: 0.15, cluster_ci_low: 0.02, cluster_ci_high: 0.18 };
    gates[0]!.holm_p = 1e-9;
    resetBackend({ evalReport: report as unknown as EvalReport });
    renderWithProviders(<EvalView />);
    await screen.findByTestId("eval-report");
    await userEvent.setup().click(within(screen.getByRole("radiogroup", { name: "Users" })).getByRole("radio", { name: "G1" }));
    expect(screen.getByTestId("eval-schedule-caveat")).toHaveTextContent(
      "Each simulated session runs 10 swipes, 12 pairs, 4 grids and 14 feed reactions. The product shows one grid before the feed",
    );
    expect(screen.getByText(/two-persona text users \(149 users\)/)).toBeInTheDocument();
    const first = within(screen.getByTestId("eval-gates")).getAllByRole("listitem")[0]!;
    expect(first).toHaveTextContent("Taste-group interval [0.020, 0.180].");
    expect(first).toHaveTextContent("Holm p < 0.0001.");
  });

  it("MLR-04: states that C under-segments whenever C is in the report", async () => {
    resetBackend({ evalReport: fixture() });
    renderWithProviders(<EvalView />);
    await screen.findByTestId("eval-report");
    expect(screen.getByTestId("eval-facet-count-caveat")).toHaveTextContent(
      "fewer facets than the simulated user has tastes (under-segmentation)",
    );
  });

  it("MLR-04: omits the facet-count caveat when C was not evaluated", async () => {
    const report = fixture() as unknown as Record<string, unknown>;
    report.strategies = { main: ["random", "rocchio_mmr"] };
    report.cells = (report.cells as Record<string, unknown>[]).filter((c) => c.strategy !== "multifacet");
    report.gates = [];
    resetBackend({ evalReport: report as unknown as EvalReport });
    renderWithProviders(<EvalView />);
    await screen.findByTestId("eval-report");
    expect(screen.queryByTestId("eval-facet-count-caveat")).not.toBeInTheDocument();
  });

  it("omits the schedule caveat when the simulation shows one grid, as the product does", async () => {
    const report = fixture() as unknown as Record<string, unknown>;
    report.config = { runs: [{ name: "main", headline: true }], schedule: { budgets: [5], grids: 1 } };
    resetBackend({ evalReport: report as unknown as EvalReport });
    renderWithProviders(<EvalView />);
    await screen.findByTestId("eval-report");
    expect(screen.queryByTestId("eval-schedule-caveat")).not.toBeInTheDocument();
  });

  it("UX2-18: hero chart first, gates as a one-line summary, findings, fixed 3 decimals, embedding empty state", async () => {
    resetBackend({ evalReport: fixture() });
    renderWithProviders(<EvalView />);
    await screen.findByTestId("eval-report");
    await userEvent.setup().click(within(screen.getByRole("radiogroup", { name: "Users" })).getByRole("radio", { name: "G1" }));
    const curves = screen.getByRole("heading", { name: /by number of interactions/ });
    const summary = screen.getByTestId("eval-gates-summary");
    // The convergence chart comes before the gates in reading order.
    expect(curves.compareDocumentPosition(summary) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    expect(summary.tagName).toBe("DETAILS");
    expect(within(summary).getByText(/1 of 3 quality gates pass, 1 fail/)).toBeInTheDocument();

    // Findings read off the cells: NDCG@24 on G1, multifacet leads (0.350), random lowest (0.100).
    const findings = screen.getByTestId("eval-findings");
    expect(findings).toHaveTextContent("C: Multi-facet leads NDCG@24 at 20 interactions with 0.350 [0.300, 0.400]");
    expect(findings).toHaveTextContent("Lowest: Random, 0.100 [0.050, 0.150]");
    // No paired comparison in this fixture: the marginal fallback says so.
    expect(findings).toHaveTextContent("this report has no paired comparison, so that gap is not established");

    // Every metric in the table uses three decimals.
    const table = screen.getByTestId("eval-metric-table");
    expect(table).toHaveTextContent("0.150");
    expect(table).toHaveTextContent("[0.100, 0.200]");
    expect(table).toHaveTextContent("0.250");

    expect(screen.getByTestId("eval-embeddings-empty")).toHaveTextContent("the embedding ablation is in the tuning report");
  });

  it("UX2-18: draws the embedding ablation from the report's space runs", async () => {
    const report = fixture() as unknown as { config: { runs: { name: string }[] }; cells: Record<string, unknown>[] };
    report.config.runs.push({ name: "space_siglip2" }, { name: "space_dinov2" });
    const base = report.cells.find((c) => c.strategy === "rocchio_mmr" && c.family === "g2_heldout")!;
    report.cells.push({ ...base, run: "space_siglip2" }, { ...base, run: "space_dinov2" });
    resetBackend({ evalReport: report as unknown as EvalReport });
    renderWithProviders(<EvalView />);
    const panels = await screen.findByTestId("eval-embeddings");
    expect(within(panels).getByRole("heading", { name: "SigLIP 2" })).toBeInTheDocument();
    expect(within(panels).getByRole("heading", { name: "DINOv2" })).toBeInTheDocument();
  });

  const smoke = resolve(__dirname, "../../../../../../docs/eval/smoke/report.json");
  it.skipIf(!existsSync(smoke))("parses the harness's real smoke report without dropping sections", () => {
    const report = parseReport(JSON.parse(readFileSync(smoke, "utf8")) as EvalReport);
    expect(report.cells.length).toBeGreaterThan(0);
    expect(report.families.find((f) => f.id === "g3_inspace")?.headline).toBe(false);
    expect(report.gates.length).toBeGreaterThan(0);
    expect(report.latency.length).toBeGreaterThan(0);
    expect(report.budgets.length).toBeGreaterThan(0);
    expect(defaultMetric(report.cells)).toBe("ndcg@24");
    expect(report.preliminary).toBe(true);
  });
});

describe("eval helpers", () => {
  it("parses tolerant of missing sections", () => {
    const r = parseReport({ schema_version: 1, generated_at: "2026-01-01T00:00:00Z", command: "make eval" } as EvalReport);
    expect(r.cells).toEqual([]);
    expect(r.gates).toEqual([]);
    expect(r.preliminary).toBe(false);
    expect(defaultMetric([])).toBeNull();
  });

  it("words gate rules", () => {
    expect(ruleWords({ rule: "mean_le", threshold: 0.2 })).toBe("mean at most 0.2");
    expect(ruleWords({ rule: "custom", threshold: null })).toBe("custom");
  });

  it("spreads end labels at least 14px apart", () => {
    const out = spreadLabels([
      { id: "a", y: 100 },
      { id: "b", y: 105 },
      { id: "c", y: 300 },
    ]);
    expect(out.get("b")! - out.get("a")!).toBeGreaterThanOrEqual(14);
    expect(out.get("c")).toBe(300);
  });
});
