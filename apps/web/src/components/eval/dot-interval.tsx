"use client";

import { useState } from "react";

import type { Estimate } from "@/lib/eval-report";
import { strategyMeta } from "@/lib/strategies";

import { formatNumber } from "../lab/lab-data";
import { Marker } from "../lab/series-key";

export interface DotRow {
  id: string;
  /** Row label; defaults to the strategy's UI name. */
  label?: string;
  strategy: string;
  value: Estimate;
}

/**
 * Dot + 95% interval per row (one shared x-axis from 0), with an optional reference line
 * (a target). Colour follows the strategy; every value is also printed at the row's end, so
 * nothing depends on colour or hover.
 */
export function DotIntervalChart({
  rows,
  caption,
  unit = "",
  domainMax,
  reference,
  valueText,
  format = formatNumber,
}: {
  rows: DotRow[];
  caption: string;
  unit?: string;
  domainMax?: number;
  reference?: { value: number; label: string };
  /** Text printed at the row's end (default: mean and interval). */
  valueText?: (v: Estimate) => string;
  /** Number format for ticks and values (the Evaluation page uses fixed 3 decimals). */
  format?: (n: number) => string;
}) {
  const [hover, setHover] = useState<string | null>(null);
  const W = 640;
  const rowH = 28;
  const left = 150;
  const right = 180;
  const H = rows.length * rowH + 28;
  const dataMax = Math.max(1e-9, ...rows.map((r) => r.value.ciHigh ?? r.value.mean));
  // A reference far off the data's scale would crush every dot to the left; it is named instead.
  const showRef = reference !== undefined && reference.value <= dataMax * 4;
  const max = domainMax ?? Math.max(dataMax, showRef ? reference.value : 0) * 1.08;
  const x = (v: number) => left + (Math.max(0, v) / max) * (W - left - right);
  if (rows.length === 0) return <p className="text-lab text-lab-ink-2">Not in this report.</p>;
  return (
    <figure className="flex flex-col gap-2" data-testid="dot-interval">
      <svg viewBox={`0 0 ${W} ${H}`} className="h-auto w-full" role="img" aria-label={caption}>
        {[0, 0.5, 1].map((t) => (
          <g key={t}>
            <line x1={x(t * max)} x2={x(t * max)} y1={0} y2={H - 20} stroke="#6b7b77" strokeOpacity={0.4} />
            <text x={x(t * max)} y={H - 6} textAnchor="middle" fontSize={11} fill="#a5b2ae">
              {format(t * max)}
              {unit}
            </text>
          </g>
        ))}
        {reference && showRef && (
          <g>
            <line x1={x(reference.value)} x2={x(reference.value)} y1={0} y2={H - 20} stroke="#e8bc63" strokeDasharray="4 3" />
            <text x={x(reference.value) + 4} y={10} fontSize={11} fill="#e8bc63">
              {reference.label}
            </text>
          </g>
        )}
        {rows.map((r, i) => {
          const meta = strategyMeta(r.strategy);
          const cy = i * rowH + rowH / 2 + 4;
          const v = r.value;
          const active = hover === r.id;
          return (
            <g key={r.id} onPointerEnter={() => setHover(r.id)} onPointerLeave={() => setHover(null)}>
              <rect x={0} y={cy - rowH / 2} width={W} height={rowH} fill={active ? "#28353b" : "transparent"} />
              <text x={left - 10} y={cy} dy="0.32em" textAnchor="end" fontSize={12} fill="#e4eae7">
                {r.label ?? meta.name}
              </text>
              {v.ciLow !== null && v.ciHigh !== null && (
                <line x1={x(v.ciLow)} x2={x(v.ciHigh)} y1={cy} y2={cy} stroke={meta.dark} strokeWidth={2} strokeLinecap="round" />
              )}
              <circle cx={x(v.mean)} cy={cy} r={6} fill="#1f2a2f" />
              <Marker shape={meta.marker ?? "circle"} x={x(v.mean)} y={cy} color={meta.dark} />
              <text x={W - right + 10} y={cy} dy="0.32em" fontSize={12} fill="#e4eae7" className="tabular-nums">
                {valueText
                  ? valueText(v)
                  : `${format(v.mean)}${unit}${v.ciLow !== null && v.ciHigh !== null ? ` [${format(v.ciLow)}, ${format(v.ciHigh)}]` : ""}`}
              </text>
            </g>
          );
        })}
      </svg>
      <figcaption className="text-lab text-lab-ink-2">
        {caption}
        {reference && !showRef && `. Every value is far below the ${reference.label}, which is off the scale.`}
      </figcaption>
    </figure>
  );
}
