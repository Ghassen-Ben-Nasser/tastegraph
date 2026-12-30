"use client";

import { CircleCheck, CircleX, TriangleAlert } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";

import { createPublicApi, type PublicApi } from "@/lib/api";
import { useBodyFlag } from "@/lib/body-flag";
import {
  defaultMetric,
  familyWords,
  formatMetric,
  formatP,
  LATENCY_CALLS,
  metricName,
  parseReport,
  PRODUCT_GRIDS,
  ruleWords,
  userTypeWords,
  type Cell,
  type Estimate,
  type Gate,
  type ParsedReport,
} from "@/lib/eval-report";
import { asApiError } from "@/lib/retry";
import { strategyMeta, strategyOrder } from "@/lib/strategies";
import { cn } from "@/lib/utils";

import { formatNumber } from "../lab/lab-data";
import { SiteHeader } from "../site-header";
import { DotIntervalChart } from "./dot-interval";
import { EvalHeaderActions } from "./eval-header-actions";
import { LineChart } from "./line-chart";

type Load = { state: "loading" } | { state: "absent" } | { state: "error" } | { state: "ready"; report: ParsedReport };

const TABLE_METRICS = ["ndcg@24", "precision@24", "ndcg@10", "precision@10", "pairwise_accuracy", "ild@24"] as const;
const LATENCY_TARGETS: Record<string, number> = { select_next: 120, recommend: 300 };
const CALL_WORDS: Record<string, string> = {
  select_next: "Next items (select_next)",
  update: "Learning from a reaction (update)",
  recommend: "Recommendations (recommend)",
  profile: "Profile (profile)",
};

function Segmented({
  label,
  options,
  value,
  onChange,
}: {
  label: string;
  options: { id: string; label: string }[];
  value: string;
  onChange: (id: string) => void;
}) {
  return (
    <div className="flex flex-wrap items-center gap-2">
      <span className="text-lab text-lab-ink-2">{label}</span>
      <div role="radiogroup" aria-label={label} className="flex flex-wrap gap-1 rounded-control bg-lab-panel p-1">
        {options.map((o) => (
          <button
            key={o.id}
            type="button"
            role="radio"
            aria-checked={o.id === value}
            onClick={() => onChange(o.id)}
            className={cn(
              "min-h-8 rounded-full px-3 text-lab font-medium text-lab-ink-2 hover:bg-lab-raised hover:text-lab-ink [@media(pointer:coarse)]:min-h-12",
              o.id === value && "bg-lab-accent text-lab-bg hover:bg-lab-accent hover:text-lab-bg",
            )}
          >
            {o.label}
          </button>
        ))}
      </div>
    </div>
  );
}

function Section({ title, id, children, className }: { title: string; id: string; children: React.ReactNode; className?: string }) {
  return (
    <section aria-labelledby={id} className={cn("flex flex-col gap-4 rounded-control bg-lab-panel p-4 sm:p-6", className)}>
      <h2 id={id} className="text-h3 font-semibold text-lab-ink">
        {title}
      </h2>
      {children}
    </section>
  );
}

const byStrategy = (a: { strategy: string }, b: { strategy: string }) => strategyOrder(a.strategy) - strategyOrder(b.strategy);

export function EvalView({ api }: { api?: PublicApi }) {
  useBodyFlag("lab-page");
  const [load, setLoad] = useState<Load>({ state: "loading" });
  const heading = useRef<HTMLHeadingElement>(null);

  useEffect(() => {
    let cancelled = false;
    (api ?? createPublicApi())
      .getEvalReport()
      .then((r) => !cancelled && setLoad({ state: "ready", report: parseReport(r) }))
      .catch((e: unknown) => {
        if (cancelled) return;
        setLoad(asApiError(e).kind === "not-found" ? { state: "absent" } : { state: "error" });
      });
    return () => {
      cancelled = true;
    };
  }, [api]);

  return (
    <div data-register="lab" data-lab-page className="flex flex-1 flex-col bg-lab-bg text-lab-ink">
      <SiteHeader actions={<EvalHeaderActions />} />
      <main className="mx-auto flex w-full max-w-[1280px] flex-1 flex-col gap-6 px-5 pt-4 pb-20 sm:px-8 sm:pt-8 lg:px-16">
        <h1 ref={heading} tabIndex={-1} className="text-h1 font-medium text-lab-ink focus:outline-none">
          Evaluation
        </h1>
        {load.state === "loading" && (
          <div aria-busy="true" className="flex flex-col gap-4">
            <div className="h-6 w-96 max-w-full rounded-control bg-lab-panel" />
            <div className="h-80 rounded-control bg-lab-panel" />
          </div>
        )}
        {load.state === "absent" && (
          <div className="max-w-[66ch] rounded-control bg-lab-panel p-6" data-testid="eval-empty">
            <h2 className="text-h3 font-semibold text-lab-ink">No evaluation report yet.</h2>
            <p className="mt-2 text-body text-lab-ink-2">
              Run <code className="font-mono text-lab-mono text-lab-ink">make eval</code> to generate{" "}
              <code className="font-mono text-lab-mono text-lab-ink">docs/eval/report.json</code>; the API serves it from
              there. Nothing on this page is drawn until a real report exists.
            </p>
          </div>
        )}
        {load.state === "error" && (
          <div role="alert" className="max-w-[66ch] rounded-control bg-lab-panel p-6">
            <h2 className="text-h3 font-semibold text-lab-error">Couldn&apos;t load the evaluation report.</h2>
            <p className="mt-2 text-body text-lab-ink-2">The API didn&apos;t respond. Reload the page to try again.</p>
          </div>
        )}
        {load.state === "ready" && <ReportBody report={load.report} />}
      </main>
    </div>
  );
}

export function ReportBody({ report }: { report: ParsedReport }) {
  const run = report.headlineRun;
  const cells = useMemo(() => report.cells.filter((c) => c.run === (run ?? c.run)), [report.cells, run]);
  const families = report.families.map((f) => f.id);
  const info = (id: string) => {
    const f = report.families.find((x) => x.id === id);
    return { short: familyWords(id).short, title: f?.label ?? familyWords(id).title, upperBound: f ? !f.headline : familyWords(id).upperBound };
  };
  const headlineFamilies = families.filter((f) => !info(f).upperBound);
  const [family, setFamily] = useState(headlineFamilies[0] ?? families[0] ?? "");
  const userTypes = [...new Set(cells.filter((c) => c.family === family).map((c) => c.userType))].sort((a, b) =>
    a === "all" ? -1 : b === "all" ? 1 : a.localeCompare(b),
  );
  const [userType, setUserType] = useState("all");
  const ut = userTypes.includes(userType) ? userType : (userTypes[0] ?? "all");
  const metrics = [...new Set(cells.flatMap((c) => Object.keys(c.curves)))];
  const [metric, setMetric] = useState(defaultMetric(cells) ?? "");

  const selected = cells.filter((c) => c.family === family && c.userType === ut).sort(byStrategy);
  const finalBudget = report.budgets[report.budgets.length - 1];

  const provenance = [
    `generated ${new Date(report.generatedAt).toISOString().slice(0, 16).replace("T", " ")} UTC`,
    report.gitSha ? `git ${report.gitSha.slice(0, 10)}` : null,
    report.configName ? `config ${report.configName}` : null,
    report.nItems !== null ? `${report.nItems.toLocaleString("en-US")} catalog items` : null,
    report.sessions !== null ? `${report.sessions.toLocaleString("en-US")} simulated sessions` : null,
  ].filter(Boolean);

  return (
    <div className="flex flex-col gap-6" data-testid="eval-report">
      <div className="flex flex-col gap-2">
        <p className="max-w-[80ch] text-lab text-lab-ink-2" data-testid="eval-provenance">
          Simulated designers with hidden tastes; {provenance.join(", ")}. Reproduce with{" "}
          <code className="font-mono text-lab-mono text-lab-ink">{report.command}</code>.
        </p>
        {(report.preliminary || report.synthetic) && (
          <p role="note" className="flex max-w-[80ch] items-start gap-2 rounded-control bg-lab-raised p-3 text-lab text-lab-warn">
            <TriangleAlert aria-hidden="true" className="mt-0.5 size-4 shrink-0" strokeWidth={1.5} />
            <span>
              Preliminary report{report.synthetic ? " on a synthetic catalog" : ""}
              {report.label ? `: ${report.label}` : ""}. These numbers are real output of the command above, but they check
              the harness; they are not the evaluation result.
            </span>
          </p>
        )}
      </div>

      {/* One filter row above the charts it scopes (dataviz interaction rules). */}
      <div className="flex flex-col gap-3 lg:flex-row lg:flex-wrap lg:gap-6" data-testid="eval-filters">
        {headlineFamilies.length > 0 && (
          <Segmented
            label="Users"
            options={headlineFamilies.map((f) => ({ id: f, label: info(f).short }))}
            value={family}
            onChange={setFamily}
          />
        )}
        {userTypes.length > 1 && (
          <Segmented label="Type" options={userTypes.map((u) => ({ id: u, label: userTypeWords(u) }))} value={ut} onChange={setUserType} />
        )}
        {metrics.length > 1 && (
          <Segmented label="Metric" options={metrics.map((m) => ({ id: m, label: metricName(m) }))} value={metric} onChange={setMetric} />
        )}
      </div>

      <Section title={`${metricName(metric)} by number of interactions`} id="eval-curves">
        <p className="text-lab text-lab-ink-2">{info(family).title}. Shaded bands are 95% bootstrap intervals over users.</p>
        <CurveChart cells={selected} metric={metric} report={report} />
      </Section>

      {/* The hero chart comes first; the gates follow as a one-line, expandable summary (UX2-18). */}
      <GatesSummary gates={report.gates} />

      <Findings report={report} cells={cells} metric={metric} />

      <Section title={`Every metric at ${finalBudget ?? "the final"} interactions`} id="eval-table">
        <MetricTable cells={selected} />
      </Section>

      <div className="grid gap-6 lg:grid-cols-2">
        <Section title="By ground-truth family" id="eval-families">
          <p className="text-lab text-lab-ink-2">
            {metricName(metric)} at the final budget, all user types. G1 and G2 tastes live outside the tested embedding
            spaces, so they are the fair comparison.
          </p>
          {families.map((f) => {
            const rows = cells
              .filter((c) => c.family === f && c.userType === "all")
              .sort(byStrategy)
              .map((c) => ({ id: `${f}-${c.strategy}`, strategy: c.strategy, value: c.metrics[metric] }))
              .filter((r): r is { id: string; strategy: string; value: NonNullable<typeof r.value> } => r.value !== undefined);
            return (
              <div key={f} className={cn("flex flex-col gap-2", info(f).upperBound && "rounded-control border border-dashed border-lab-edge p-3")}>
                <h3 className="text-lab font-medium text-lab-ink">{info(f).title}</h3>
                {info(f).upperBound && (
                  <p className="text-lab text-lab-warn">
                    An upper bound only: these users are defined in the space the strategies run in, which favours them. Never
                    read it as the headline.
                  </p>
                )}
                <DotIntervalChart rows={rows} format={formatMetric} caption={`${metricName(metric)}, ${info(f).short}, mean and 95% interval`} />
              </div>
            );
          })}
        </Section>

        <div className="flex flex-col gap-6">
          <Section title="Facet recovery" id="eval-facets">
            <p className="text-lab text-lab-ink-2">
              Share of hidden tastes that a strategy&apos;s facets match (Hungarian matching), over every user with two or
              more hidden tastes: multi-modal users and two-persona text users
              {(() => {
                const n = selected.find((c) => c.facetUsers !== null)?.facetUsers;
                return n ? ` (${n} users)` : "";
              })()}
              . Strategies without facets have no value here.
            </p>
            <DotIntervalChart
              rows={selected
                .filter((c) => c.facetRecovered)
                .map((c) => ({ id: c.strategy, strategy: c.strategy, value: c.facetRecovered! }))}
              caption="Fraction of hidden modes recovered, mean and 95% interval"
              domainMax={1}
              format={formatMetric}
            />
          </Section>
          <Section title="How often each reaches the target" id="eval-threshold">
            {(() => {
              const keys = [...new Set(selected.flatMap((c) => Object.keys(c.thresholds)))].sort();
              if (keys.length === 0) return <p className="text-lab text-lab-ink-2">Not in this report.</p>;
              return keys.map((k) => (
                <DotIntervalChart
                  key={k}
                  rows={selected.filter((c) => c.thresholds[k]).map((c) => ({ id: c.strategy, strategy: c.strategy, value: c.thresholds[k]! }))}
                  caption={`Share of users reaching ${k.replace("precision@", "P@").replace(">=", " ≥ ")} within the budget`}
                  domainMax={1}
                  format={formatMetric}
                />
              ));
            })()}
          </Section>
        </div>
      </div>

      <EmbeddingAblation report={report} metric={metric} />

      <Section title="Latency per call" id="eval-latency">
        <p className="text-lab text-lab-ink-2">
          Strategy call time inside the harness (machine-dependent, not deterministic). Dashed lines are the targets from the
          brief: next items 120 ms and recommendations 300 ms, p95.
        </p>
        <LatencyCharts report={report} />
      </Section>

      <Section title="Method and caveats" id="eval-method">
        <ul className="flex max-w-[80ch] list-disc flex-col gap-2 pl-5 text-lab text-lab-ink-2">
          <li>
            Each simulated designer has a hidden taste and reacts through a logistic response model, including noise. The
            strategies see only the reactions, never the taste.
          </li>
          <li>
            Means come with 95% percentile-bootstrap intervals over users. Overlapping intervals mean the difference is not
            established. Simulated users share hidden tastes, so gates also show a wider taste-group interval and a
            Holm-adjusted p-value.
          </li>
          {report.schedule.grids !== null && report.schedule.grids > PRODUCT_GRIDS && (
            <li data-testid="eval-schedule-caveat">
              Each simulated session runs {report.schedule.swipes ?? "?"} swipes, {report.schedule.pairs ?? "?"} pairs,{" "}
              {report.schedule.grids} grids and {report.schedule.feed ?? "?"} feed reactions. The product shows{" "}
              {PRODUCT_GRIDS === 1 ? "one grid" : `${PRODUCT_GRIDS} grids`} before the feed, so the simulated Stage 3 is
              longer than a real user&apos;s, and results at budgets inside it do not match the product flow exactly.
            </li>
          )}
          {report.strategies.includes("multifacet") && (
            <li data-testid="eval-facet-count-caveat">
              C&apos;s number of facets only loosely follows the number of hidden tastes: it often ends a session with fewer
              facets than the simulated user has tastes (under-segmentation). Session counts are in ANALYSIS.md; a penalised
              rule for when to split or merge facets is planned for Phase 3.
            </li>
          )}
          <li>
            G1 tastes are built from catalog attributes and G2 tastes from a held-out embedding model no strategy uses. G3
            tastes live in the tested space itself, so G3 is shown only as an upper bound.
          </li>
          <li>Simulation predicts ranking quality, not real engagement. Real designers are the next test.</li>
          {report.notes.map((n) => (
            <li key={n}>{n}</li>
          ))}
        </ul>
        <p className="text-lab text-lab-ink-2">
          Reproduce: <code className="font-mono text-lab-mono text-lab-ink">{report.command}</code>
          {report.errors !== null && <>; {report.errors} session errors in this run.</>}
        </p>
      </Section>
    </div>
  );
}

function CurveChart({ cells, metric, report }: { cells: Cell[]; metric: string; report: ParsedReport }) {
  const series = cells
    .filter((c) => c.curves[metric])
    .map((c) => ({
      id: c.strategy,
      n: c.nUsers,
      points: c.curves[metric]!.map((p) => ({ x: p.budget, mean: p.mean, lo: p.ciLow, hi: p.ciHigh })),
    }));
  if (series.length === 0) return <p className="text-lab text-lab-ink-2">This report has no curve for {metricName(metric)}.</p>;
  const n = cells[0]?.nUsers;
  return (
    <LineChart
      series={series}
      xLabel="Interactions"
      yLabel={metricName(metric)}
      format={formatMetric}
      caption={`${metricName(metric)} after each interaction budget${n ? `, ${n} users per strategy` : ""}. Generated by ${report.command}.`}
    />
  );
}

function MetricTable({ cells }: { cells: Cell[] }) {
  const present = TABLE_METRICS.filter((m) => cells.some((c) => c.metrics[m]));
  const extra = [...new Set(cells.flatMap((c) => Object.keys(c.metrics)))].filter((m) => !present.includes(m as never)).slice(0, 4);
  const cols = [...present, ...extra];
  if (cells.length === 0) return <p className="text-lab text-lab-ink-2">No results for this selection.</p>;
  return (
    // Focusable so keyboard users can scroll the wide table (axe scrollable-region-focusable).
    <div className="overflow-x-auto rounded-sm focus-visible:outline-2 focus-visible:outline-offset-2" tabIndex={0} role="region" aria-label="Metrics per strategy">
      <table className="w-full min-w-[720px] text-left text-lab tabular-nums" data-testid="eval-metric-table">
        <caption className="sr-only">Metrics per strategy with 95% intervals</caption>
        <thead className="text-lab-ink-2">
          <tr>
            <th scope="col" className="py-2 pr-4 font-medium">
              Strategy
            </th>
            <th scope="col" className="py-2 pr-4 text-right font-medium">
              Users
            </th>
            {cols.map((m) => (
              <th key={m} scope="col" className="py-2 pr-4 text-right font-medium">
                {metricName(m)}
              </th>
            ))}
            <th scope="col" className="py-2 text-right font-medium">
              Coverage
            </th>
          </tr>
        </thead>
        <tbody>
          {cells.map((c) => (
            <tr key={c.strategy} className="border-t border-lab-edge/40">
              <th scope="row" className="py-2 pr-4 font-normal text-lab-ink">
                {strategyMeta(c.strategy).name}
              </th>
              <td className="py-2 pr-4 text-right text-lab-ink-2">{c.nUsers ?? "–"}</td>
              {cols.map((m) => {
                const e = c.metrics[m];
                return (
                  <td key={m} className="py-2 pr-4 text-right text-lab-ink">
                    {e ? formatMetric(e.mean) : "–"}
                    {e && e.ciLow !== null && e.ciHigh !== null && (
                      <span className="block text-lab-mono text-lab-ink-2">
                        [{formatMetric(e.ciLow)}, {formatMetric(e.ciHigh)}]
                      </span>
                    )}
                  </td>
                );
              })}
              <td className="py-2 text-right text-lab-ink">{c.coverage !== null ? formatMetric(c.coverage) : "–"}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function LatencyCharts({ report }: { report: ParsedReport }) {
  const calls = LATENCY_CALLS.filter((c) => report.latency.some((l) => l.call === c));
  if (calls.length === 0) return <p className="text-lab text-lab-ink-2">Not in this report.</p>;
  return (
    <div className="grid gap-6 lg:grid-cols-2">
      {calls.map((call) => {
        const rows = report.latency
          .filter((l) => l.call === call && l.p95 !== null)
          .sort(byStrategy)
          .map((l) => ({
            id: `${call}-${l.strategy}`,
            strategy: l.strategy,
            value: { mean: l.p95!, ciLow: l.p50, ciHigh: l.p95 },
          }));
        const target = LATENCY_TARGETS[call];
        return (
          <div key={call} className="flex flex-col gap-1">
            <h3 className="text-lab font-medium text-lab-ink">{CALL_WORDS[call] ?? call}</h3>
            <DotIntervalChart
              rows={rows}
              unit=" ms"
              caption={`${call}: the dot is p95, the line runs from p50 to p95, in ms`}
              reference={target !== undefined ? { value: target, label: `target ${target} ms` } : undefined}
              valueText={(v) => `p50 ${v.ciLow !== null ? formatNumber(v.ciLow) : "–"}, p95 ${formatNumber(v.mean)} ms`}
            />
          </div>
        );
      })}
    </div>
  );
}

function GatesSummary({ gates }: { gates: Gate[] }) {
  if (gates.length === 0) return null;
  const passed = gates.filter((g) => /^pass/i.test(g.status)).length;
  const failed = gates.filter((g) => /^fail/i.test(g.status)).length;
  return (
    <details className="rounded-control bg-lab-panel p-4 sm:p-5" data-testid="eval-gates-summary">
      <summary className="cursor-pointer text-lab font-semibold text-lab-ink">
        {passed} of {gates.length} quality gates pass
        {failed > 0 ? `, ${failed} fail` : ""}
        <span className="ml-2 font-normal text-lab-ink-2">Pre-registered; expand for each rule</span>
      </summary>
      <div className="mt-3">
          <ul className="flex flex-col gap-2 text-lab" data-testid="eval-gates">
            {gates.map((g) => {
              const pass = /^pass/i.test(g.status);
              const fail = /^fail/i.test(g.status);
              return (
                <li key={g.name} className="grid grid-cols-[auto_1fr] gap-x-3 gap-y-0.5 border-t border-lab-edge/40 pt-2">
                  <span className={cn("inline-flex items-center gap-1.5 font-medium", pass ? "text-lab-accent" : fail ? "text-lab-error" : "text-lab-warn")}>
                    {pass ? (
                      <CircleCheck aria-hidden="true" className="size-4" strokeWidth={1.5} />
                    ) : fail ? (
                      <CircleX aria-hidden="true" className="size-4" strokeWidth={1.5} />
                    ) : (
                      <TriangleAlert aria-hidden="true" className="size-4" strokeWidth={1.5} />
                    )}
                    {pass ? "Pass" : fail ? "Fail" : g.status}
                  </span>
                  <span className="text-lab-ink">
                    {g.name}
                    <span className="block text-lab-ink-2">
                      Passes when {ruleWords(g)}
                      {g.metric ? ` (${metricName(g.metric)}${g.family ? `, ${familyWords(g.family).short}` : ""})` : ""}.
                      {g.observed
                        ? ` ${g.rule === "diff_ci_low_gt_0" ? "Observed difference" : "Observed"} ${formatMetric(g.observed.mean)}${g.observed.ciLow !== null && g.observed.ciHigh !== null ? ` [${formatMetric(g.observed.ciLow)}, ${formatMetric(g.observed.ciHigh)}]` : ""}.${g.clusterCi ? ` Taste-group interval [${formatMetric(g.clusterCi.low)}, ${formatMetric(g.clusterCi.high)}].` : ""}${g.holmP !== null ? ` Holm p ${formatP(g.holmP)}.` : ""}`
                        : g.reason
                          ? ` ${g.reason}`
                          : ""}
                    </span>
                  </span>
                </li>
              );
            })}
          </ul>
      </div>
    </details>
  );
}

/**
 * What won and what lost (brief 1.1.8). The report's own `findings` when it ships them; otherwise
 * the leader and the trailer at the final budget per headline family, read straight off the cells
 * (no number here is typed by hand), plus a pointer to the written analysis.
 */
function Findings({ report, cells, metric }: { report: ParsedReport; cells: Cell[]; metric: string }) {
  const final = report.budgets[report.budgets.length - 1];
  const derived = report.families
    .filter((f) => f.headline)
    .map((f) => {
      const rows = cells
        .filter((c) => c.family === f.id && c.userType === "all" && c.metrics[metric])
        .map((c) => ({ strategy: c.strategy, e: c.metrics[metric]! }))
        .sort((a, b) => b.e.mean - a.e.mean);
      if (rows.length < 2) return null;
      const best = rows[0]!;
      const worst = rows[rows.length - 1]!;
      const second = rows[1]!;
      const separated = best.e.ciLow !== null && second.e.ciHigh !== null && best.e.ciLow > second.e.ciHigh;
      const interval = (e: Estimate) => (e.ciLow !== null && e.ciHigh !== null ? ` [${formatMetric(e.ciLow)}, ${formatMetric(e.ciHigh)}]` : "");
      return {
        id: f.id,
        text: `${familyWords(f.id).title}: ${strategyMeta(best.strategy).name} leads ${metricName(metric)}${final ? ` at ${final} interactions` : ""} with ${formatMetric(best.e.mean)}${interval(best.e)}; ${separated ? `its interval clears the runner-up, ${strategyMeta(second.strategy).name}` : `its interval overlaps the runner-up, ${strategyMeta(second.strategy).name}, so that gap is not established`}. Lowest: ${strategyMeta(worst.strategy).name}, ${formatMetric(worst.e.mean)}${interval(worst.e)}.`,
      };
    })
    .filter((x): x is { id: string; text: string } => x !== null);
  return (
    <Section title="Findings" id="eval-findings">
      <ul className="flex max-w-[80ch] list-disc flex-col gap-2 pl-5 text-lab text-lab-ink-2" data-testid="eval-findings">
        {report.findings.length > 0
          ? report.findings.map((f) => <li key={f}>{f}</li>)
          : derived.map((d) => <li key={d.id}>{d.text}</li>)}
        {report.findings.length === 0 && derived.length === 0 && <li>Not enough results in this report to compare strategies.</li>}
      </ul>
      <p className="text-lab text-lab-ink-2">
        The written analysis (what surprised, ablations, caveats) is in{" "}
        <code className="font-mono text-lab-mono text-lab-ink">docs/eval/ANALYSIS.md</code>.
      </p>
    </Section>
  );
}

/** Embedding ablation (DESIGN.md 9.9): the same users and strategies in each embedding space. */
function EmbeddingAblation({ report, metric }: { report: ParsedReport; metric: string }) {
  const spaceRuns = report.runs.filter((r) => /^space_/.test(r));
  const family = report.families.find((f) => f.id === "g2_heldout" && f.headline) ?? report.families.find((f) => f.headline);
  const panels = spaceRuns
    .map((run) => ({
      run,
      space: run.replace(/^space_/, ""),
      rows: report.cells
        .filter((c) => c.run === run && c.family === family?.id && c.userType === "all" && c.metrics[metric])
        .sort(byStrategy)
        .map((c) => ({ id: `${run}-${c.strategy}`, strategy: c.strategy, value: c.metrics[metric]! })),
    }))
    .filter((p) => p.rows.length > 0);
  const domainMax = Math.max(0, ...panels.flatMap((p) => p.rows.map((r) => r.value.ciHigh ?? r.value.mean)));
  return (
    <Section title="Embedding ablation" id="eval-embeddings">
      {panels.length === 0 || !family ? (
        <p className="text-lab text-lab-ink-2" data-testid="eval-embeddings-empty">
          This report has no per-embedding runs: TBD (Phase 3).
        </p>
      ) : (
        <>
          <p className="text-lab text-lab-ink-2">
            {metricName(metric)} at the final budget, {familyWords(family.id).title.toLowerCase()}, all user types: the same
            users in each embedding space, on one shared scale.
          </p>
          <div className="grid grid-cols-[minmax(0,1fr)] gap-6 lg:grid-cols-3" data-testid="eval-embeddings">
            {panels.map((p) => (
              <div key={p.run} className="flex min-w-0 flex-col gap-1">
                <h3 className="text-lab font-medium text-lab-ink">{SPACE_WORDS[p.space] ?? p.space}</h3>
                <DotIntervalChart
                  rows={p.rows}
                  format={formatMetric}
                  domainMax={domainMax || undefined}
                  caption={`${metricName(metric)} in the ${SPACE_WORDS[p.space] ?? p.space} space, mean and 95% interval`}
                />
              </div>
            ))}
          </div>
        </>
      )}
    </Section>
  );
}

const SPACE_WORDS: Record<string, string> = { siglip2: "SigLIP 2", dinov2: "DINOv2", hybrid: "Hybrid (SigLIP 2 + DINOv2)" };
