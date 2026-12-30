"use client";

import { useId, useState, type KeyboardEvent, type PointerEvent } from "react";

import { strategyMeta } from "@/lib/strategies";

import { Marker } from "../lab/series-key";
import { formatNumber } from "../lab/lab-data";

export interface LinePoint {
  x: number;
  mean: number;
  lo: number | null;
  hi: number | null;
}

export interface LineSeries {
  id: string;
  points: LinePoint[];
  n?: number | null;
}

const W = 720;
const H = 320;
// The y-axis title sits above the tick labels, horizontally (UX4-06: a rotated title overlapped the
// widest tick, "0.250").
const M = { top: 30, right: 132, bottom: 40, left: 52 };

function niceMax(v: number): number {
  if (v <= 0) return 1;
  const p = 10 ** Math.floor(Math.log10(v));
  for (const m of [1, 2, 2.5, 5, 10]) if (m * p >= v) return m * p;
  return 10 * p;
}

/** Spread end labels vertically so they never overlap (min 14 px apart). */
export function spreadLabels(ys: { id: string; y: number }[], min = 14, top = 0, bottom = H): Map<string, number> {
  const sorted = [...ys].sort((a, b) => a.y - b.y);
  for (let i = 1; i < sorted.length; i++) {
    if (sorted[i]!.y - sorted[i - 1]!.y < min) sorted[i]!.y = sorted[i - 1]!.y + min;
  }
  const overflow = (sorted[sorted.length - 1]?.y ?? 0) - bottom;
  if (overflow > 0) for (const s of sorted) s.y = Math.max(top, s.y - overflow);
  return new Map(sorted.map((s) => [s.id, s.y]));
}

/**
 * Learning-curve chart (dataviz method, DESIGN.md 9.9): one y-axis, 2px lines with >= 8px
 * shape markers, CI as a 16% band of the series colour, recessive grid, direct end labels plus a
 * legend, and a crosshair that snaps to the nearest budget with a tooltip listing every series.
 * Arrow keys move the crosshair when the chart is focused. A table view carries every value.
 */
export function LineChart({
  series,
  xLabel,
  yLabel,
  caption,
  format = formatNumber,
}: {
  series: LineSeries[];
  xLabel: string;
  yLabel: string;
  caption: string;
  /** Number format for ticks, tooltips and the table view. */
  format?: (n: number) => string;
}) {
  const id = useId();
  const [hoverX, setHoverX] = useState<number | null>(null);
  const [table, setTable] = useState(false);
  const xs = [...new Set(series.flatMap((s) => s.points.map((p) => p.x)))].sort((a, b) => a - b);
  const yMax = niceMax(Math.max(0, ...series.flatMap((s) => s.points.map((p) => p.hi ?? p.mean))));
  const xMin = xs[0] ?? 0;
  const xMax = xs[xs.length - 1] ?? 1;
  const px = (x: number) => M.left + ((x - xMin) / (xMax - xMin || 1)) * (W - M.left - M.right);
  const py = (y: number) => H - M.bottom - (y / yMax) * (H - M.top - M.bottom);
  const ticks = [0, 0.25, 0.5, 0.75, 1].map((t) => t * yMax);

  const ends = spreadLabels(
    series
      .map((s) => ({ id: s.id, y: s.points.length ? py(s.points[s.points.length - 1]!.mean) : NaN }))
      .filter((e) => Number.isFinite(e.y)),
    14,
    M.top,
    H - M.bottom,
  );

  const nearest = (clientX: number, rect: DOMRect) => {
    const x = ((clientX - rect.left) / rect.width) * W;
    let best: number | null = null;
    let bestD = Infinity;
    for (const v of xs) {
      const d = Math.abs(px(v) - x);
      if (d < bestD) {
        bestD = d;
        best = v;
      }
    }
    return best;
  };

  const onMove = (e: PointerEvent<SVGRectElement>) => setHoverX(nearest(e.clientX, e.currentTarget.ownerSVGElement!.getBoundingClientRect()));
  const onKey = (e: KeyboardEvent<HTMLDivElement>) => {
    if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
    e.preventDefault();
    const i = hoverX === null ? -1 : xs.indexOf(hoverX);
    const next = e.key === "ArrowRight" ? Math.min(xs.length - 1, i + 1) : Math.max(0, i < 0 ? xs.length - 1 : i - 1);
    setHoverX(xs[next] ?? null);
  };

  const readout =
    hoverX === null
      ? []
      : series
          .map((s) => ({ s, p: s.points.find((p) => p.x === hoverX) }))
          .filter((r): r is { s: LineSeries; p: LinePoint } => r.p !== undefined)
          .sort((a, b) => b.p.mean - a.p.mean);

  return (
    <figure className="flex flex-col gap-3" data-testid="line-chart">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <ul className="flex flex-wrap gap-x-4 gap-y-1 text-lab text-lab-ink-2" aria-label="Legend">
          {series.map((s) => (
            <li key={s.id} className="inline-flex items-center gap-1.5">
              <LegendKey id={s.id} />
              {strategyMeta(s.id).name}
            </li>
          ))}
        </ul>
        <button
          type="button"
          aria-pressed={table}
          onClick={() => setTable((t) => !t)}
          className="min-h-8 rounded-control px-2 text-lab font-medium text-lab-accent hover:bg-lab-raised"
        >
          {table ? "Chart view" : "Table view"}
        </button>
      </div>
      {table ? (
        <ChartTable series={series} xs={xs} xLabel={xLabel} caption={caption} format={format} />
      ) : (
        <div
          className="relative"
          tabIndex={0}
          role="group"
          aria-label={`${caption}. Arrow keys step through ${xLabel.toLowerCase()}.`}
          onKeyDown={onKey}
          onBlur={() => setHoverX(null)}
        >
          <svg viewBox={`0 0 ${W} ${H}`} className="h-auto w-full" aria-hidden="true">
            {ticks.map((t) => (
              <g key={t}>
                <line x1={M.left} x2={W - M.right} y1={py(t)} y2={py(t)} stroke="#6b7b77" strokeOpacity={0.4} strokeWidth={1} />
                <text x={M.left - 8} y={py(t)} dy="0.32em" textAnchor="end" fontSize={12} fill="#a5b2ae" className="tabular-nums">
                  {format(t)}
                </text>
              </g>
            ))}
            {xs.map((x) => (
              <text key={x} x={px(x)} y={H - M.bottom + 18} textAnchor="middle" fontSize={12} fill="#a5b2ae">
                {x}
              </text>
            ))}
            <text x={(M.left + W - M.right) / 2} y={H - 4} textAnchor="middle" fontSize={12} fill="#a5b2ae">
              {xLabel}
            </text>
            <text x={4} y={14} textAnchor="start" fontSize={12} fill="#a5b2ae" data-testid="line-chart-y-label">
              {yLabel}
            </text>
            {series.map((s) => {
              const meta = strategyMeta(s.id);
              const band = s.points.filter((p) => p.lo !== null && p.hi !== null);
              const area =
                band.length > 1
                  ? `M${band.map((p) => `${px(p.x)},${py(p.hi!)}`).join(" L")} L${[...band]
                      .reverse()
                      .map((p) => `${px(p.x)},${py(p.lo!)}`)
                      .join(" L")} Z`
                  : null;
              const line = s.points.map((p, i) => `${i ? "L" : "M"}${px(p.x)},${py(p.mean)}`).join(" ");
              return (
                <g key={s.id} data-series={s.id}>
                  {area && <path d={area} fill={meta.dark} fillOpacity={meta.baseline ? 0.08 : 0.16} stroke="none" />}
                  <path d={line} fill="none" stroke={meta.dark} strokeWidth={2} strokeDasharray={meta.dash ?? undefined} strokeLinejoin="round" />
                  {meta.marker &&
                    s.points.map((p) => (
                      <g key={p.x}>
                        <circle cx={px(p.x)} cy={py(p.mean)} r={6} fill="#1f2a2f" />
                        <Marker shape={meta.marker!} x={px(p.x)} y={py(p.mean)} color={meta.dark} />
                      </g>
                    ))}
                  {ends.has(s.id) && (
                    <text x={W - M.right + 8} y={ends.get(s.id)} dy="0.32em" fontSize={12} fill="#e4eae7">
                      {meta.short === meta.name ? meta.name : meta.name.split(":")[0]}
                    </text>
                  )}
                </g>
              );
            })}
            {hoverX !== null && (
              <line x1={px(hoverX)} x2={px(hoverX)} y1={M.top} y2={H - M.bottom} stroke="#e4eae7" strokeOpacity={0.6} strokeWidth={1} />
            )}
            <rect
              x={M.left}
              y={M.top}
              width={W - M.left - M.right}
              height={H - M.top - M.bottom}
              fill="transparent"
              onPointerMove={onMove}
              onPointerLeave={() => setHoverX(null)}
            />
          </svg>
          {hoverX !== null && readout.length > 0 && (
            <div
              role="status"
              id={`${id}-tip`}
              className="pointer-events-none absolute top-2 z-10 min-w-52 rounded-control bg-lab-raised p-3 text-lab shadow-float"
              style={px(hoverX) / W > 0.55 ? { right: `${(1 - px(hoverX) / W) * 100 + 2}%` } : { left: `${(px(hoverX) / W) * 100 + 2}%` }}
            >
              <p className="mb-1 text-lab-ink-2">
                {xLabel}: <span className="text-lab-ink tabular-nums">{hoverX}</span>
              </p>
              <ul className="flex flex-col gap-0.5">
                {readout.map(({ s, p }) => (
                  <li key={s.id} className="flex items-center gap-2 tabular-nums">
                    <LegendKey id={s.id} />
                    <span className="font-medium text-lab-ink">{format(p.mean)}</span>
                    {p.lo !== null && p.hi !== null && (
                      <span className="text-lab-ink-2">
                        [{format(p.lo)}, {format(p.hi)}]
                      </span>
                    )}
                    <span className="ml-auto pl-2 text-lab-ink-2">{strategyMeta(s.id).short}</span>
                  </li>
                ))}
              </ul>
            </div>
          )}
        </div>
      )}
      <figcaption className="text-lab text-lab-ink-2">{caption}</figcaption>
    </figure>
  );
}

function LegendKey({ id }: { id: string }) {
  const meta = strategyMeta(id);
  return (
    <svg width="20" height="10" viewBox="0 0 20 10" aria-hidden="true" className="shrink-0">
      <line x1="1" x2="19" y1="5" y2="5" stroke={meta.dark} strokeWidth="2" strokeDasharray={meta.dash ?? undefined} />
      {meta.marker && <Marker shape={meta.marker} x={10} y={5} color={meta.dark} />}
    </svg>
  );
}

function ChartTable({
  series,
  xs,
  xLabel,
  caption,
  format,
}: {
  series: LineSeries[];
  xs: number[];
  xLabel: string;
  caption: string;
  format: (n: number) => string;
}) {
  return (
    // Focusable so keyboard users can scroll a wide table (axe scrollable-region-focusable).
    <div className="overflow-x-auto rounded-sm focus-visible:outline-2 focus-visible:outline-offset-2" tabIndex={0} role="region" aria-label={`Data table: ${caption}`}>
      <table className="w-full text-left text-lab tabular-nums">
        <caption className="sr-only">{caption}</caption>
        <thead className="text-lab-ink-2">
          <tr>
            <th scope="col" className="py-1 pr-3 font-medium">
              Strategy
            </th>
            {xs.map((x) => (
              <th key={x} scope="col" className="py-1 pr-3 text-right font-medium">
                {xLabel} {x}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {series.map((s) => (
            <tr key={s.id} className="border-t border-lab-edge/40">
              <th scope="row" className="py-1.5 pr-3 font-normal text-lab-ink">
                {strategyMeta(s.id).name}
              </th>
              {xs.map((x) => {
                const p = s.points.find((q) => q.x === x);
                return (
                  <td key={x} className="py-1.5 pr-3 text-right text-lab-ink">
                    {p ? format(p.mean) : "–"}
                    {p && p.lo !== null && p.hi !== null && (
                      <span className="block text-lab-mono text-lab-ink-2">
                        [{format(p.lo)}, {format(p.hi)}]
                      </span>
                    )}
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
