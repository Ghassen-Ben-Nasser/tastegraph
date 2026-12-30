import { formatNumber, humanKey } from "./lab-data";

function isRecord(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

/** Thin horizontal bars for a short numeric list (e.g. top posterior variances, facet weights). */
function MiniBars({ values, label }: { values: number[]; label: string }) {
  const max = Math.max(...values.map(Math.abs), 1e-12);
  return (
    <span className="flex flex-col gap-0.5" role="img" aria-label={`${label}: ${values.map(formatNumber).join(", ")}`}>
      {values.slice(0, 8).map((v, i) => (
        <span key={i} className="flex items-center gap-2">
          <span className="h-1.5 rounded-r-full bg-lab-accent/70" style={{ width: `${Math.max(2, (Math.abs(v) / max) * 96)}px` }} />
          <span className="min-w-0 text-lab-mono text-lab-ink-2 tabular-nums wrap-anywhere">{formatNumber(v)}</span>
        </span>
      ))}
      {values.length > 8 && <span className="text-lab-mono text-lab-ink-2">+{values.length - 8} more</span>}
    </span>
  );
}

function Value({ k, v }: { k: string; v: unknown }) {
  // wrap-anywhere: a long number in a deeply nested table may break rather than widen a phone
  // page (second fixer pass: a 7-character score pushed the Lab 3 px past a 412 px viewport).
  if (typeof v === "number") return <span className="tabular-nums text-lab-ink wrap-anywhere">{formatNumber(v)}</span>;
  if (typeof v === "boolean") return <span className="text-lab-ink">{v ? "yes" : "no"}</span>;
  if (v === null || v === undefined) return <span className="text-lab-ink-2">none</span>;
  if (typeof v === "string") return <span className="break-words text-lab-ink">{v}</span>;
  if (Array.isArray(v)) {
    if (v.length > 0 && v.length <= 64 && v.every((x) => typeof x === "number")) return <MiniBars values={v as number[]} label={humanKey(k)} />;
    if (v.every((x) => typeof x !== "object" || x === null)) return <span className="break-words text-lab-ink">{v.map(String).join(", ")}</span>;
    return (
      <span className="flex flex-col gap-2">
        {v.slice(0, 12).map((x, i) => (
          <span key={i} className="rounded-control bg-lab-bg/60 p-2">
            {isRecord(x) ? <SummaryTable data={x} nested /> : <Value k={k} v={x} />}
          </span>
        ))}
      </span>
    );
  }
  if (isRecord(v)) return <SummaryTable data={v} nested />;
  return <span className="break-words text-lab-ink">{String(v)}</span>;
}

/**
 * `LabState.state_summary` is `Strategy.diagnostics(state)`: strategy-specific keys (posterior
 * uncertainty, evidence counts, facets...). It is rendered generically so every strategy's own
 * reasoning shows verbatim, with numbers in tabular figures.
 */
export function SummaryTable({ data, nested = false }: { data: Record<string, unknown>; nested?: boolean }) {
  const entries = Object.entries(data).filter(([k]) => k !== "comparisons");
  if (entries.length === 0) return <p className="text-lab text-lab-ink-2">No diagnostics reported.</p>;
  return (
    <dl className={nested ? "grid grid-cols-[minmax(0,6rem)_minmax(0,1fr)] gap-x-3 gap-y-1 text-lab-mono" : "grid grid-cols-[minmax(0,9rem)_minmax(0,1fr)] gap-x-4 gap-y-2 text-lab"}>
      {entries.map(([k, v]) => (
        <div key={k} className="contents">
          <dt className="min-w-0 break-words text-lab-ink-2">{humanKey(k)}</dt>
          <dd className="min-w-0">
            <Value k={k} v={v} />
          </dd>
        </div>
      ))}
    </dl>
  );
}
