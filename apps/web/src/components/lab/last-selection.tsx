import type { Selection } from "@/lib/api";

import { formatNumber } from "./lab-data";

/**
 * "Why these items": the strategy's own reasoning and score for each item of its last selection.
 * Shared by the Lab page and the Lab drawer.
 */
export function LastSelection({ selection }: { selection: Selection | null }) {
  if (!selection || selection.items.length === 0) {
    return <p className="text-lab text-lab-ink-2">Nothing selected yet in this session.</p>;
  }
  return (
    <>
      <p className="text-lab text-lab-ink-2">
        Last selection: {selection.mode}, {selection.items.length} items, chosen in{" "}
        <span className="tabular-nums text-lab-ink">{formatNumber(selection.latency_ms)} ms</span>. Score is the
        strategy&apos;s own selection score (expected information gain for B).
      </p>
      <ol className="flex flex-col gap-2 text-lab" data-testid="lab-reasoning">
        {selection.items.map((s, i) => (
          <li key={`${s.item.id}-${i}`} className="grid grid-cols-[2rem_minmax(0,1fr)_auto] gap-2 border-t border-lab-edge/40 pt-2">
            <span className="tabular-nums text-lab-ink-2">#{i + 1}</span>
            <span className="min-w-0">
              <span className="line-clamp-1 text-lab-ink">{s.item.title}</span>
              <span className="block break-words text-lab-ink-2">
                {s.slot}
                {s.facet_id ? `, facet ${s.facet_id}` : ""}: {s.reasoning}
              </span>
            </span>
            <span className="text-right tabular-nums text-lab-ink">{s.score != null ? formatNumber(s.score) : "–"}</span>
          </li>
        ))}
      </ol>
    </>
  );
}
