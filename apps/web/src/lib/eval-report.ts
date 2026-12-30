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
  /** Users in the pairing (`n`). */
  n: number | null;
  /** Two-sided Wilcoxon signed-rank p over the paired users. */
  wilcoxonP: number | null;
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
  /**
   * The diversity (MMR weight) the recommendation lists were scored at: `config.measure.diversity`
   * (review COR-04). Null when the report does not record it; the harness before that setting
   * ranked every measured list at 0.
   */
  measureDiversity: number | null;
  /**
   * The budget the headline metrics (`cells[].metrics`), gates and per-type comparisons are read
   * at: `headline_budget` (review P4-ML-01), else the last checkpoint. Null without budgets.
   */
  headlineBudget: number | null;
  /**
   * The most grid tiles a simulated user picks (`config.responses.max_grid_picks`), or null when
   * the report does not record it (review N-05: the product lets a user pick all nine).
   */
  maxGridPicks: number | null;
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
    n: num(v.n),
    wilcoxonP: num(v.wilcoxon_p),
  };
}

/**
 * The paired difference `a - b` (run, family, all users, metric, budget), in either orientation
 * of the stored row: `b - a` rows are negated, intervals flipped. Null when the report has none.
 */
export function pairedDiff(
  report: Pick<ParsedReport, "comparisons">,
  q: { run: string | null; family: string; metric: string; budget: number | undefined; a: string; b: string; userType?: string },
): { diff: Estimate; clusterCi: { low: number; high: number } | null; n: number | null; wilcoxonP: number | null } | null {
  const userType = q.userType ?? "all";
  const match = (c: Comparison, s: string, t: string) =>
    c.strategy === s &&
    c.baseline === t &&
    c.family === q.family &&
    c.userType === userType &&
    c.metric === q.metric &&
    (q.run === null || c.run === q.run) &&
    (q.budget === undefined || c.budget === null || c.budget === q.budget);
  const direct = report.comparisons.find((c) => match(c, q.a, q.b));
  if (direct) return { diff: direct.diff, clusterCi: direct.clusterCi, n: direct.n, wilcoxonP: direct.wilcoxonP };
  const flipped = report.comparisons.find((c) => match(c, q.b, q.a));
  if (!flipped) return null;
  const neg = (x: number | null) => (x === null ? null : -x);
  return {
    diff: { mean: -flipped.diff.mean, ciLow: neg(flipped.diff.ciHigh), ciHigh: neg(flipped.diff.ciLow) },
    clusterCi: flipped.clusterCi ? { low: -flipped.clusterCi.high, high: -flipped.clusterCi.low } : null,
    n: flipped.n,
    wilcoxonP: flipped.wilcoxonP,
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
  const measure = isRecord(config.measure) ? config.measure : {};
  const responses = isRecord(config.responses) ? config.responses : {};
  const lastBudget = budgets[budgets.length - 1] ?? null;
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
    // `config.measure_diversity` (harness Config); `config.measure.diversity` is accepted too.
    measureDiversity: num(config.measure_diversity) ?? num(measure.diversity) ?? num(r.measure_diversity),
    headlineBudget: num(r.headline_budget) ?? num(config.headline_budget) ?? lastBudget,
    maxGridPicks: num(responses.max_grid_picks),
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

/**
 * A metric key, split: `category_oracle:ndcg@24` is the `category_oracle` reference of
 * `ndcg@24`; `ndcg@24|div=0` is `ndcg@24` scored at secondary diversity 0 (review COR-04).
 */
export function parseMetricKey(key: string): { ref: string | null; base: string; div: number | null } {
  const [head, divPart] = key.split("|div=");
  const colon = head!.indexOf(":");
  const ref = colon > 0 ? head!.slice(0, colon) : null;
  const base = colon > 0 ? head!.slice(colon + 1) : head!;
  const div = divPart !== undefined && divPart !== "" && Number.isFinite(Number(divPart)) ? Number(divPart) : null;
  return { ref, base, div };
}

/** A metric the page offers as a choice: not a category reference, not a secondary diversity. */
export function isPrimaryMetric(key: string): boolean {
  const k = parseMetricKey(key);
  return k.ref === null && k.div === null && !key.includes("|");
}

const REF_WORDS: Record<string, string> = { category_oracle: "Category oracle", liked_category: "Liked-category ranker" };

function baseMetricName(id: string): string {
  const known = METRIC_NAMES[id];
  if (known) return known;
  const cat = /^catadj_precision@(\d+)$/.exec(id);
  if (cat) return `Within-category lift P@${cat[1]}`;
  const m = /^(.*?)(ndcg|precision|ild|mean_utility)@(\d+)$/.exec(id);
  if (m) {
    const base = { ndcg: "NDCG", precision: "P", ild: "ILD", mean_utility: "Mean utility" }[m[2] as "ndcg"];
    const prefix = m[1]!.replace(/[_-]+/g, " ").trim();
    const name = `${base}@${m[3]}`;
    return prefix ? `${prefix.replace(/^./, (c) => c.toUpperCase())} ${name}` : name;
  }
  return id.replace(/[_-]+/g, " ").replace(/^./, (c) => c.toUpperCase());
}

/**
 * A metric's display name. Keys this page does not know yet (the harness may add metrics) are
 * worded from their parts instead of shown raw: `within_category_ndcg@24` -> `Within category
 * NDCG@24`, `category_oracle:ndcg@24` -> `Category oracle NDCG@24`, `ndcg@24|div=0` ->
 * `NDCG@24 (diversity 0)`.
 */
export function metricName(id: string): string {
  const k = parseMetricKey(id);
  const ref = k.ref ? `${REF_WORDS[k.ref] ?? baseMetricName(k.ref)} ` : "";
  return `${ref}${baseMetricName(k.base)}${k.div !== null ? ` (diversity ${k.div})` : ""}`;
}

const METRIC_HELP: Record<string, string> = {
  ndcg: "Ranking quality of the list: liked pieces near the top score more (1 is a perfect order).",
  precision: "Share of the first K recommendations the simulated user would like.",
  ild: "Diversity: average visual distance between the recommended pieces (higher is more varied).",
  catadj_precision:
    "Precision beyond category: P@K minus what picking the same categories at random would score (0 means category alone explains it).",
  mean_utility: "Average hidden-taste score of the recommended pieces.",
  pairwise_accuracy: "How often the ranking orders two held-out pieces the way the user would.",
  pairwise_accuracy_ranked_only: "Pairwise accuracy over pairs where both pieces were ranked.",
  pairwise_tie_fraction: "Share of held-out pairs the ranking cannot order (both unranked).",
};

/** One line on what a metric measures (UX4-06), or null for a metric this page does not know. */
export function metricHelp(id: string): string | null {
  if (METRIC_HELP[id]) return METRIC_HELP[id]!;
  const m = /(catadj_precision|ndcg|precision|ild|mean_utility)@\d+$/.exec(id);
  const base = m ? METRIC_HELP[m[1]!] : undefined;
  if (!base) return null;
  return /^within_category/.test(id) ? `${base} Scored within each piece's category.` : base;
}

/**
 * `metric` of `cell` at `budget`: the final-budget estimate when `budget` is the last one (or not
 * given), otherwise the curve point at that budget. Null when the report has neither.
 */
export function estimateAt(cell: Cell, metric: string, budget: number | undefined, finalBudget: number | undefined): Estimate | null {
  if (budget === undefined || budget === finalBudget) return cell.metrics[metric] ?? null;
  const p = cell.curves[metric]?.find((x) => x.budget === budget);
  return p ? { mean: p.mean, ciLow: p.ciLow, ciHigh: p.ciHigh } : null;
}

/** Budgets at which the report has paired comparisons (ascending); a budget selector needs two. */
export function comparisonBudgets(report: Pick<ParsedReport, "comparisons">): number[] {
  return [...new Set(report.comparisons.map((c) => c.budget).filter((b): b is number => b !== null))].sort((a, b) => a - b);
}

/**
 * The page opens on the report's headline metric, NDCG@24 (ADR-0007; QA3: it used to open on
 * P@10), else Precision@10, else any curve.
 */
export function defaultMetric(cells: readonly Cell[]): string | null {
  const keys = new Set(cells.flatMap((c) => Object.keys(c.curves)).filter(isPrimaryMetric));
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
