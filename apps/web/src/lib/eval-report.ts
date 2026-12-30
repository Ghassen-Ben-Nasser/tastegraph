/**
 * Reader for `GET /v1/eval/report` (docs/eval/report.json). The OpenAPI contract fixes only the
 * provenance fields; the body is owned by `packages/eval` (`tastegraph_eval.report`). Everything
 * here is parsed defensively: a missing or malformed section is dropped, never invented, and the
 * page says so instead of drawing a placeholder.
 */
import type { EvalReport } from "./api";

/** Every metric on the Evaluation page: a fixed 3 decimals in text, tables and charts (UX2-18). */
export function formatMetric(n: number): string {
  return Number.isFinite(n) ? n.toFixed(3) : String(n);
}

export interface Estimate {
  mean: number;
  ciLow: number | null;
  ciHigh: number | null;
}

export interface CurvePoint extends Estimate {
  budget: number;
}

export interface Cell {
  run: string;
  family: string;
  userType: string;
  strategy: string;
  nUsers: number | null;
  metrics: Record<string, Estimate>;
  coverage: number | null;
  curves: Record<string, CurvePoint[]>;
  thresholds: Record<string, Estimate>;
  facetRecovered: Estimate | null;
  facetPrecision: Estimate | null;
  /** Users behind `facetRecovered`: every user with two or more hidden tastes (MLR-14). */
  facetUsers: number | null;
  space: string | null;
  upperBound: boolean;
}

export interface FamilyInfo {
  id: string;
  label: string;
  headline: boolean;
}

export interface Gate {
  name: string;
  rule: string;
  threshold: number | null;
  strategy: string | null;
  status: string;
  metric: string | null;
  family: string | null;
  userType: string | null;
  baseline: string | null;
  observed: Estimate | null;
  /** Taste-group (cluster) bootstrap interval of the observed difference (review MLR-08). */
  clusterCi: { low: number; high: number } | null;
  /** Holm-adjusted p-value over the gate family (review MLR-09). */
  holmP: number | null;
  reason: string | null;
}

/** The simulated session schedule (`config.schedule`), for the "4 grids vs 1" caveat. */
export interface Schedule {
  swipes: number | null;
  pairs: number | null;
  grids: number | null;
  feed: number | null;
}

export interface LatencyRow {
  strategy: string;
  call: string;
  p50: number | null;
  p95: number | null;
}

/** A paired difference `strategy - baseline` over the same users (report `comparisons`). */
export interface Comparison {
  run: string;
  strategy: string;
  baseline: string;
  family: string;
  userType: string;
  metric: string;
  budget: number | null;
  diff: Estimate;
  /** Taste-group (cluster) bootstrap interval (review MLR-08). */
  clusterCi: { low: number; high: number } | null;
}

export interface ParsedReport {
  generatedAt: string;
  command: string;
  gitSha: string | null;
  /** The working tree had uncommitted changes when the report was generated. */
  gitDirty: boolean;
  schemaVersion: number;
  preliminary: boolean;
  synthetic: boolean;
  label: string | null;
  configName: string | null;
  nItems: number | null;
  sessions: number | null;
  errors: number | null;
  headlineRun: string | null;
  runs: string[];
  families: FamilyInfo[];
  budgets: number[];
  schedule: Schedule;
  strategies: string[];
  cells: Cell[];
  gates: Gate[];
  comparisons: Comparison[];
  latency: LatencyRow[];
  notes: string[];
  /** Written findings shipped in the report (`findings: string[]`), if any. */
  findings: string[];
  charts: string[];
}

type R = Record<string, unknown>;
const isRecord = (v: unknown): v is R => typeof v === "object" && v !== null && !Array.isArray(v);
const num = (v: unknown): number | null => (typeof v === "number" && Number.isFinite(v) ? v : null);
const str = (v: unknown): string | null => (typeof v === "string" && v.length > 0 ? v : null);

export function estimate(v: unknown): Estimate | null {
  if (typeof v === "number" && Number.isFinite(v)) return { mean: v, ciLow: null, ciHigh: null };
  if (!isRecord(v)) return null;
  const mean = num(v.mean ?? v.value);
  if (mean === null) return null;
  return { mean, ciLow: num(v.ci_low ?? v.lo), ciHigh: num(v.ci_high ?? v.hi) };
}

function curve(v: unknown): CurvePoint[] {
  if (!Array.isArray(v)) return [];
  const out: CurvePoint[] = [];
  for (const p of v) {
    if (!isRecord(p)) continue;
    const budget = num(p.budget ?? p.interactions ?? p.x);
    const e = estimate(p);
    if (budget !== null && e) out.push({ budget, ...e });
  }
  return out.sort((a, b) => a.budget - b.budget);
}

function record<T>(v: unknown, map: (x: unknown) => T | null): Record<string, T> {
  const out: Record<string, T> = {};
  if (!isRecord(v)) return out;
  for (const [k, x] of Object.entries(v)) {
    const m = map(x);
    if (m !== null) out[k] = m;
  }
  return out;
}

function cell(v: unknown): Cell | null {
  if (!isRecord(v)) return null;
  const strategy = str(v.strategy);
  const family = str(v.family);
  if (!strategy || !family) return null;
  const fr = isRecord(v.facet_recovery) ? v.facet_recovery : null;
  return {
    run: str(v.run) ?? "default",
    family,
    userType: str(v.user_type) ?? "all",
    strategy,
    nUsers: num(v.n_users),
    metrics: record(v.metrics, estimate),
    coverage: num(v.coverage),
    curves: record(v.curves, (c) => {
      const pts = curve(c);
      return pts.length > 0 ? pts : null;
    }),
    thresholds: record(v.interactions_to_threshold, (t) => (isRecord(t) ? estimate(t.reached_fraction) : null)),
    facetRecovered: fr ? estimate(fr.recovered_fraction) : null,
    facetPrecision: fr ? estimate(fr.matched_precision) : null,
    facetUsers: fr ? num(fr.n_users) : null,
    space: str(v.space),
    upperBound: v.upper_bound === true || /inspace/.test(family),
  };
}

function gate(v: unknown): Gate | null {
  if (!isRecord(v)) return null;
  const name = str(v.name);
  const status = str(v.status);
  if (!name || !status) return null;
  return {
    name,
    rule: str(v.rule) ?? "",
    threshold: num(v.threshold),
    strategy: str(v.strategy),
    status,
    metric: str(v.metric),
    family: str(v.family),
    userType: str(v.user_type),
    baseline: str(v.baseline),
    observed: estimate(v.observed),
    clusterCi: (() => {
      const o = isRecord(v.observed) ? v.observed : {};
      const low = num(o.cluster_ci_low);
      const high = num(o.cluster_ci_high);
      return low !== null && high !== null ? { low, high } : null;
    })(),
    holmP: num(v.holm_p),
    reason: str(v.reason),
  };
}

function comparison(v: unknown): Comparison | null {
  if (!isRecord(v)) return null;
  const strategy = str(v.strategy);
  const baseline = str(v.baseline);
  const family = str(v.family);
  const metric = str(v.metric);
  const diff = estimate(v);
  if (!strategy || !baseline || !family || !metric || !diff) return null;
  const low = num(v.cluster_ci_low);
  const high = num(v.cluster_ci_high);
  return {
    run: str(v.run) ?? "default",
    strategy,
    baseline,
    family,
    userType: str(v.user_type) ?? "all",
    metric,
    budget: num(v.budget),
    diff,
    clusterCi: low !== null && high !== null ? { low, high } : null,
  };
}

/**
 * The paired difference `a - b` (run, family, all users, metric, budget), in either orientation
 * of the stored row: `b - a` rows are negated, intervals flipped. Null when the report has none.
 */
export function pairedDiff(
  report: Pick<ParsedReport, "comparisons">,
  q: { run: string | null; family: string; metric: string; budget: number | undefined; a: string; b: string },
): { diff: Estimate; clusterCi: { low: number; high: number } | null } | null {
  const match = (c: Comparison, s: string, t: string) =>
    c.strategy === s &&
    c.baseline === t &&
    c.family === q.family &&
    c.userType === "all" &&
    c.metric === q.metric &&
    (q.run === null || c.run === q.run) &&
    (q.budget === undefined || c.budget === null || c.budget === q.budget);
  const direct = report.comparisons.find((c) => match(c, q.a, q.b));
  if (direct) return { diff: direct.diff, clusterCi: direct.clusterCi };
  const flipped = report.comparisons.find((c) => match(c, q.b, q.a));
  if (!flipped) return null;
  const neg = (x: number | null) => (x === null ? null : -x);
  return {
    diff: { mean: -flipped.diff.mean, ciLow: neg(flipped.diff.ciHigh), ciHigh: neg(flipped.diff.ciLow) },
    clusterCi: flipped.clusterCi ? { low: -flipped.clusterCi.high, high: -flipped.clusterCi.low } : null,
  };
}

/** The protocol calls shown; per-mode `select_next:<mode>` and `init_state` stay in the raw report. */
export const LATENCY_CALLS = ["select_next", "update", "recommend", "profile"] as const;

function latency(v: unknown, run: string | null): LatencyRow[] {
  if (!isRecord(v)) return [];
  // `{run: {strategy: {call: {p50_ms, p95_ms}}}}`, or one level less without runs.
  const byRun = run && isRecord(v[run]) ? (v[run] as R) : v;
  const rows: LatencyRow[] = [];
  for (const [strategy, calls] of Object.entries(byRun)) {
    if (!isRecord(calls)) continue;
    for (const [call, stat] of Object.entries(calls)) {
      if (!isRecord(stat) || !(LATENCY_CALLS as readonly string[]).includes(call)) continue;
      const p50 = num(stat.p50_ms);
      const p95 = num(stat.p95_ms);
      if (p50 !== null || p95 !== null) rows.push({ strategy, call, p50, p95 });
    }
  }
  return rows;
}

export function parseReport(report: EvalReport): ParsedReport {
  const r = report as unknown as R;
  const config = isRecord(r.config) ? r.config : {};
  const runsRaw = Array.isArray(config.runs) ? config.runs.filter(isRecord) : [];
  const runs = runsRaw.map((x) => str(x.name)).filter((x): x is string => x !== null);
  const headline = str(runsRaw.find((x) => x.headline === true)?.name) ?? runs[0] ?? null;
  const schedule = isRecord(config.schedule) ? config.schedule : {};
  const budgets = Array.isArray(schedule.budgets) ? schedule.budgets.map(num).filter((x): x is number => x !== null) : [];
  const cells = (Array.isArray(r.cells) ? r.cells : []).map(cell).filter((c): c is Cell => c !== null);
  const strategiesByRun = isRecord(r.strategies) ? r.strategies : {};
  const listed = headline && Array.isArray(strategiesByRun[headline]) ? (strategiesByRun[headline] as unknown[]) : [];
  const strategies = [
    ...new Set([...listed.map(str).filter((x): x is string => x !== null), ...cells.map((c) => c.strategy)]),
  ];
  const famRaw = isRecord(r.families) ? r.families : {};
  const familyIds = [...new Set([...Object.keys(famRaw), ...cells.map((c) => c.family)])];
  const families: FamilyInfo[] = familyIds
    .filter((id) => cells.some((c) => c.family === id))
    .map((id) => {
      const f = isRecord(famRaw[id]) ? (famRaw[id] as R) : {};
      const fallback = familyWords(id);
      const upper = f.headline === false || cells.some((c) => c.family === id && c.upperBound);
      return { id, label: str(f.label) ?? fallback.title, headline: !upper };
    });
  const bundle = isRecord(r.bundle) ? r.bundle : {};
  const timings = isRecord(r.timings) ? r.timings : {};
  const notes = Array.isArray(r.notes) ? r.notes.map(str).filter((x): x is string => x !== null) : typeof r.notes === "string" ? [r.notes] : [];
  return {
    generatedAt: report.generated_at,
    command: report.command,
    gitSha: report.git_sha ?? null,
    gitDirty: r.git_dirty === true,
    schemaVersion: report.schema_version,
    preliminary: r.preliminary === true,
    synthetic: bundle.synthetic === true,
    label: str(r.label),
    configName: str(r.config_name),
    nItems: num(bundle.n_items),
    sessions: num(timings.sessions),
    errors: num(r.n_errors),
    headlineRun: headline,
    runs: runs.length > 0 ? runs : [...new Set(cells.map((c) => c.run))],
    families,
    budgets,
    schedule: {
      swipes: num(schedule.swipes),
      pairs: num(schedule.pairs),
      grids: num(schedule.grids),
      feed: num(schedule.feed),
    },
    strategies,
    cells,
    gates: (Array.isArray(r.gates) ? r.gates : []).map(gate).filter((g): g is Gate => g !== null),
    comparisons: (Array.isArray(r.comparisons) ? r.comparisons : [])
      .map(comparison)
      .filter((c): c is Comparison => c !== null),
    latency: latency(r.latency, headline),
    notes,
    findings: Array.isArray(r.findings) ? r.findings.map(str).filter((x): x is string => x !== null) : [],
    charts: Array.isArray(r.charts) ? r.charts.map(str).filter((x): x is string => x !== null) : [],
  };
}

/** Grids the product's Stage 3 shows before the feed (API `stage_targets`: grid=1). */
export const PRODUCT_GRIDS = 1;

/** p-values in words: `< 0.0001` instead of `0.0000` (review MLR-09). */
export function formatP(p: number): string {
  return p < 1e-4 ? "< 0.0001" : p.toFixed(4);
}

/** Families as ADR-0007 names them; G3 (in-space) is an upper bound and never a headline. */
export const FAMILY_WORDS: Record<string, { short: string; title: string; upperBound: boolean }> = {
  g1_attributes: { short: "G1", title: "G1: users defined by catalog attributes", upperBound: false },
  g2_heldout: { short: "G2", title: "G2: users defined in a held-out CLIP space", upperBound: false },
  g3_inspace: { short: "G3", title: "Upper bound: users defined in the same embedding space", upperBound: true },
};

export function familyWords(id: string) {
  return FAMILY_WORDS[id] ?? { short: id, title: id, upperBound: /inspace|in_space|g3/i.test(id) };
}

const METRIC_NAMES: Record<string, string> = {
  "ndcg@24": "NDCG@24",
  "precision@24": "P@24",
  "ndcg@10": "NDCG@10",
  "precision@10": "P@10",
  pairwise_accuracy: "Pairwise accuracy",
  "ild@24": "Diversity (ILD@24)",
  "mean_utility@24": "Mean utility@24",
  pairwise_accuracy_ranked_only: "Pairwise accuracy (ranked pairs only)",
  pairwise_tie_fraction: "Tied held-out pairs",
};

/** Plain words for a gate rule (SCHEMA.md, Gate). */
export function ruleWords(g: Pick<Gate, "rule" | "threshold">): string {
  if (g.rule === "diff_ci_low_gt_0") return "the 95% interval of the difference stays above 0";
  if (g.rule === "mean_ge") return `mean at least ${g.threshold ?? "the threshold"}`;
  if (g.rule === "mean_le") return `mean at most ${g.threshold ?? "the threshold"}`;
  return g.rule;
}

export function metricName(id: string): string {
  return METRIC_NAMES[id] ?? id;
}

/**
 * The page opens on the report's headline metric, NDCG@24 (ADR-0007; QA3: it used to open on
 * P@10), else Precision@10, else any curve.
 */
export function defaultMetric(cells: readonly Cell[]): string | null {
  const keys = new Set(cells.flatMap((c) => Object.keys(c.curves)));
  for (const k of ["ndcg@24", "precision@10"]) if (keys.has(k)) return k;
  return [...keys][0] ?? null;
}

/** The headline family the page opens on: G2 (held-out users), else the first headline one. */
export function defaultFamily(headlineFamilies: readonly string[]): string | null {
  return headlineFamilies.includes("g2_heldout") ? "g2_heldout" : (headlineFamilies[0] ?? null);
}

/** `noisy_05` -> `Noisy 5%`, `text_persona` -> `Text persona` (QA3: no raw keys on the page). */
export function userTypeWords(id: string): string {
  if (id === "all") return "All types";
  const noisy = /^noisy_0*(\d+)$/.exec(id);
  if (noisy) return `Noisy ${noisy[1]}%`;
  return id.replace(/[_-]+/g, " ").replace(/^./, (c) => c.toUpperCase());
}

/** Latency in ms at 2 significant digits (QA3: `0.3045` read as false precision). */
export function formatMs(ms: number): string {
  if (!Number.isFinite(ms)) return String(ms);
  if (ms >= 100) return ms.toFixed(0);
  return Number(ms.toPrecision(2)).toString();
}
