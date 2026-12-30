import { strategyMeta } from "@/lib/strategies";

/** Line key in the strategy's series colour (shape marker for A/B/C/Hybrid; dashes for baselines). */
export function SeriesKey({ id, dark = true }: { id: string; dark?: boolean }) {
  const meta = strategyMeta(id);
  const color = dark ? meta.dark : meta.light;
  return (
    <svg width="22" height="10" viewBox="0 0 22 10" aria-hidden="true" className="shrink-0">
      <line x1="1" x2="21" y1="5" y2="5" stroke={color} strokeWidth="2" strokeDasharray={meta.dash ?? undefined} />
      {meta.marker && <Marker shape={meta.marker} x={11} y={5} color={color} />}
    </svg>
  );
}

export function Marker({ shape, x, y, color, size = 8 }: { shape: string; x: number; y: number; color: string; size?: number }) {
  const r = size / 2;
  if (shape === "square") return <rect x={x - r} y={y - r} width={size} height={size} fill={color} />;
  if (shape === "triangle") return <path d={`M${x},${y - r} L${x + r},${y + r} L${x - r},${y + r} Z`} fill={color} />;
  if (shape === "diamond") return <path d={`M${x},${y - r} L${x + r},${y} L${x},${y + r} L${x - r},${y} Z`} fill={color} />;
  return <circle cx={x} cy={y} r={r} fill={color} />;
}

