import type { ItemSummary, LabComparison, ScoredItem, StrategyName } from "@/lib/api";
import { strategyOrder } from "@/lib/strategies";

function isRecord(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

/** One strategy's recommendations for the same event log, shown side by side in the Lab. */
export interface Comparison {
  strategy: StrategyName;
  items: ItemSummary[];
  /** Strategy recommend time for this call, in ms (null when unknown). */
  recommendMs: number | null;
  /** Time spent replaying the log into this strategy's state, in ms. */
  replayMs: number | null;
  replayedEvents: number | null;
  /** Share of these items the active strategy also ranks (null for the active one). */
  overlap: number | null;
  cached: boolean;
}

/** `POST /v1/sessions/{id}/lab`: active strategy first, then the others in the fixed order. */
export function fromLabComparison(c: LabComparison): Comparison[] {
  return [...c.results]
    .sort((a, b) => Number(b.active) - Number(a.active) || strategyOrder(a.strategy) - strategyOrder(b.strategy))
    .map((r) => ({
      strategy: r.strategy,
      items: scoredToItems(r.items),
      recommendMs: r.recommend_ms,
      replayMs: r.replay_ms,
      replayedEvents: r.replayed_events,
      overlap: r.active ? null : r.overlap_with_active,
      cached: r.cached,
    }));
}

export function scoredToItems(items: readonly ScoredItem[]): ItemSummary[] {
  return items.map((s) => s.item);
}

/** `posterior_var_top` -> "Posterior var top". */
export function humanKey(key: string): string {
  const words = key.replace(/[_-]+/g, " ").replace(/([a-z])([A-Z])/g, "$1 $2").trim();
  return words.charAt(0).toUpperCase() + words.slice(1);
}

export function formatNumber(n: number): string {
  if (!Number.isFinite(n)) return String(n);
  if (Number.isInteger(n)) return n.toLocaleString("en-US");
  const abs = Math.abs(n);
  if (abs !== 0 && (abs < 0.001 || abs >= 1e6)) return n.toExponential(2);
  return n.toLocaleString("en-US", { maximumSignificantDigits: 4 });
}

/** Lab raw-state viewer: long numeric arrays and base64 blobs are summarised, never dumped. */
export function summariseValue(v: unknown): unknown {
  if (Array.isArray(v)) {
    if (v.length > 16 && v.every((x) => typeof x === "number")) return `float[${v.length}]`;
    return v.map(summariseValue);
  }
  if (typeof v === "string" && v.length > 64 && /^[A-Za-z0-9+/=]+$/.test(v)) return `bytes[${Math.floor((v.length * 3) / 4)}] (b64)`;
  if (isRecord(v)) return Object.fromEntries(Object.entries(v).map(([k, x]) => [k, summariseValue(x)]));
  return v;
}

/** Latency targets from the brief (server-side p95), labelled "target" in the UI. */
export const LATENCY_TARGET_MS: Partial<Record<string, number>> = { select_next: 120, recommend: 300 };
