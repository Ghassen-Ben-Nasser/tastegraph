import { describe, expect, it } from "vitest";

import type { EvalReport } from "@/lib/api";
import { formatMs, pairedDiff, parseReport, userTypeWords } from "@/lib/eval-report";

import { findingsText, servedDefaultText } from "../eval-view";

/**
 * Review P3-INT-03. The numbers are the fifth full run's (docs/eval/report.json, run key
 * afca9453e4f4, NDCG@24 at 40 interactions, all user types): the marginal intervals of the leader
 * and the runner-up overlap on both headline families, but the paired differences are above 0.
 */
function fifthRun(): EvalReport {
  const est = (mean: number, ci_low: number, ci_high: number) => ({ mean, ci_low, ci_high, n: 800 });
  const cell = (strategy: string, family: string, e: ReturnType<typeof est>) => ({
    run: "main",
    strategy,
    family,
    user_type: "all",
    n_users: 800,
    metrics: { "ndcg@24": e },
    curves: { "ndcg@24": [{ budget: 40, ...e }] },
  });
  const cmp = (strategy: string, baseline: string, family: string, m: number[]) => ({
    run: "main",
    strategy,
    baseline,
    family,
    user_type: "all",
    metric: "ndcg@24",
    budget: 40,
    mean: m[0],
    ci_low: m[1],
    ci_high: m[2],
    cluster_ci_low: m[3],
    cluster_ci_high: m[4],
  });
  return {
    schema_version: 2,
    generated_at: "2026-12-30T04:20:00Z",
    command: "make eval",
    git_sha: "5472378",
    config: { runs: [{ name: "main", headline: true }], schedule: { budgets: [5, 10, 20, 30, 40] } },
    families: {
      g1_attributes: { label: "G1", headline: true },
      g2_heldout: { label: "G2", headline: true },
    },
    cells: [
      cell("bayes_bt", "g1_attributes", est(0.21155, 0.19775, 0.22572)),
      cell("multifacet", "g1_attributes", est(0.18655, 0.17537, 0.19793)),
      cell("random", "g1_attributes", est(0.0553, 0.05214, 0.05856)),
      cell("bayes_bt", "g2_heldout", est(0.43476, 0.42281, 0.4468)),
      cell("hybrid", "g2_heldout", est(0.42019, 0.40768, 0.43341)),
      cell("random", "g2_heldout", est(0.02831, 0.02739, 0.02925)),
    ],
    comparisons: [
      cmp("bayes_bt", "multifacet", "g1_attributes", [0.025006, 0.018544, 0.03176, 0.008796, 0.046493]),
      // stored as hybrid - B: the lookup flips it
      cmp("hybrid", "bayes_bt", "g2_heldout", [-0.014574, -0.022751, -0.006123, -0.029991, 0.001889]),
    ],
  } as unknown as EvalReport;
}

describe("Findings (P3-INT-03)", () => {
  it("judges the lead on the paired comparison, not on overlapping marginal intervals", () => {
    const report = parseReport(fifthRun());
    const [g1, g2] = findingsText(report, report.cells, "ndcg@24");
    expect(g1!.text).toContain("B: Bayesian pairwise leads NDCG@24 at 40 interactions with 0.212 [0.198, 0.226]");
    expect(g1!.text).toContain("it leads C: Multi-facet by +0.025 [+0.019, +0.032], so the lead is established");
    expect(g1!.text).toContain("over taste groups [+0.009, +0.046], established too");
    expect(g2!.text).toContain("it leads Hybrid by +0.015 [+0.006, +0.023], so the lead is established");
    expect(g2!.text).toContain("over taste groups [−0.002, +0.030], not established");
    for (const f of [g1!, g2!]) expect(f.text).not.toContain("overlaps");
  });

  it("states the pre-registered served default from the report's lower bound", () => {
    const report = parseReport(fifthRun());
    expect(servedDefaultText(report)).toBe(
      "Served default: B: Bayesian pairwise, by the rule pre-registered in ADR-0007. Hybrid is served only if Hybrid − B on G2 NDCG@24 has a 95% lower bound above −0.010 and its facet recovery on G2 multimodal users is at least B's; the lower bound is −0.023. Hybrid stays available in the Lab.",
    );
  });

  it("flips a stored comparison and returns null when there is none", () => {
    const report = parseReport(fifthRun());
    const q = { run: "main", family: "g2_heldout", metric: "ndcg@24", budget: 40 };
    const ab = pairedDiff(report, { ...q, a: "hybrid", b: "bayes_bt" })!;
    const ba = pairedDiff(report, { ...q, a: "bayes_bt", b: "hybrid" })!;
    expect(ba.diff.mean).toBeCloseTo(-ab.diff.mean, 12);
    expect(ba.diff.ciLow).toBeCloseTo(-ab.diff.ciHigh!, 12);
    expect(ba.clusterCi!.high).toBeCloseTo(-ab.clusterCi!.low, 12);
    expect(pairedDiff(report, { ...q, a: "random", b: "bayes_bt" })).toBeNull();
    expect(servedDefaultText(parseReport({ ...fifthRun(), comparisons: [] } as unknown as EvalReport))).toBeNull();
  });
});

describe("Evaluation copy helpers (QA3)", () => {
  it("names user types and rounds latencies", () => {
    expect(userTypeWords("noisy_05")).toBe("Noisy 5%");
    expect(userTypeWords("noisy_20")).toBe("Noisy 20%");
    expect(userTypeWords("text_persona")).toBe("Text persona");
    expect(formatMs(0.3045)).toBe("0.3");
    expect(formatMs(0.6561)).toBe("0.66");
    expect(formatMs(0.02756)).toBe("0.028");
    expect(formatMs(13.7)).toBe("14");
    expect(formatMs(197.4)).toBe("197");
  });
});
