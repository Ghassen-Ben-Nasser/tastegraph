import { TriangleAlert } from "lucide-react";

import type { LabState } from "@/lib/api";

import { LATENCY_TARGET_MS, formatNumber } from "./lab-data";

const CALL_WORDS: Record<string, string> = {
  select_next: "Next items",
  update: "Learn from a reaction",
  recommend: "Recommendations",
  profile: "Profile",
};

/** Sparkline of recent samples for one call, with the target as a dashed reference line. */
export function Sparkline({ values, target, label }: { values: number[]; target?: number; label: string }) {
  const w = 160;
  const h = 32;
  if (values.length === 0) return <span className="text-lab-ink-2">no samples</span>;
  const max = Math.max(...values, target ?? 0) * 1.1 || 1;
  const x = (i: number) => (values.length === 1 ? w / 2 : (i / (values.length - 1)) * w);
  const y = (v: number) => h - (v / max) * h;
  const d = values.map((v, i) => `${i === 0 ? "M" : "L"}${x(i).toFixed(1)},${y(v).toFixed(1)}`).join(" ");
  return (
    <svg width={w} height={h} viewBox={`0 0 ${w} ${h}`} role="img" aria-label={label} className="overflow-visible">
      {target !== undefined && (
        <line x1={0} x2={w} y1={y(target)} y2={y(target)} stroke="#6b7b77" strokeDasharray="3 3" strokeWidth={1} />
      )}
      <path d={d} fill="none" stroke="#7fc8b9" strokeWidth={2} strokeLinejoin="round" strokeLinecap="round" />
      <circle cx={x(values.length - 1)} cy={y(values[values.length - 1]!)} r={2.5} fill="#7fc8b9" />
    </svg>
  );
}

/** Per-call latency: last, p50, p95 (from the API), against the brief's targets. */
export function LatencyPanel({ lab }: { lab: LabState }) {
  const calls = Object.keys({ select_next: 1, update: 1, recommend: 1, ...lab.latency_by_call });
  return (
    <table className="w-full text-left text-lab tabular-nums" data-testid="latency-table">
      <caption className="sr-only">Server-side latency per call, in milliseconds</caption>
      <thead className="text-lab-ink-2">
        <tr>
          <th scope="col" className="py-1 pr-3 font-medium">
            Call
          </th>
          <th scope="col" className="py-1 pr-3 font-medium">
            Recent
          </th>
          <th scope="col" className="py-1 pr-3 text-right font-medium">
            p50
          </th>
          <th scope="col" className="py-1 pr-3 text-right font-medium">
            p95
          </th>
          <th scope="col" className="py-1 text-right font-medium">
            n
          </th>
        </tr>
      </thead>
      <tbody>
        {calls.map((call) => {
          const stat = lab.latency_by_call[call];
          // QA3: only the active strategy's samples, like the p50 / p95 / n columns (after a switch
          // the earlier strategy's curve sat next to n = 0).
          const samples = lab.recent_latencies.filter((s) => s.call === call && s.strategy === lab.strategy).map((s) => s.ms);
          const target = LATENCY_TARGET_MS[call];
          const over = target !== undefined && stat?.p95_ms != null && stat.p95_ms > target;
          return (
            <tr key={call} className="border-t border-lab-edge/40 align-middle">
              <th scope="row" className="py-2 pr-3 font-normal text-lab-ink">
                {CALL_WORDS[call] ?? call}
                {target !== undefined && <span className="block text-lab-mono text-lab-ink-2">target {target} ms p95</span>}
              </th>
              <td className="py-2 pr-3">
                <Sparkline values={samples} target={target} label={`${CALL_WORDS[call] ?? call}: ${samples.length} recent samples`} />
              </td>
              <td className="py-2 pr-3 text-right text-lab-ink">{stat?.p50_ms != null ? `${formatNumber(stat.p50_ms)} ms` : "–"}</td>
              <td className={over ? "py-2 pr-3 text-right text-lab-warn" : "py-2 pr-3 text-right text-lab-ink"}>
                {stat?.p95_ms != null ? `${formatNumber(stat.p95_ms)} ms` : "–"}
                {over && (
                  <span className="ml-1 inline-flex items-center gap-1">
                    <TriangleAlert aria-hidden="true" className="size-3.5" strokeWidth={1.5} />
                    over
                  </span>
                )}
              </td>
              <td className="py-2 text-right text-lab-ink-2">{stat?.count ?? 0}</td>
            </tr>
          );
        })}
      </tbody>
    </table>
  );
}
