import type { Selection } from "@/lib/api";

import { formatNumber } from "./lab-data";

/**
 * The reasoning without a leading copy of the slot word: strategies start it with the slot
 * ("explore: most uncertain ..."), and the row already prints the slot (UX4-09). Hybrid and C
 * put a component tag first ("[stage 3 - multifacet] exploit: ..."); the tag is kept, the slot
 * word after it is dropped.
 */
export function reasoningText(slot: string, reasoning: string): string {
  const word = slot.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  const prefix = new RegExp(`^\\s*(\\[[^\\]]*\\]\\s*)?${word}\\s*:\\s*`, "i");
  return reasoning.replace(prefix, (_match, tag: string | undefined) => tag ?? "");
}

const MODEL_LETTER: Record<string, string> = { bayes_bt: "B", multifacet: "C", hybrid: "Hybrid" };

/**
 * What the score column means for this selection (UX4-09). B, C and Hybrid score a pair by the
 * pair's expected information gain and every other mode by the posterior P(like) (tastegraph_ml
 * bayes_bt, multi_facet; Hybrid's pairs come from B, its other items from C or B); the other
 * strategies' scores are their own selection scores.
 */
export function scoreCaption(strategy: string, mode: string): string {
  const letter = MODEL_LETTER[strategy];
  if (!letter) return "the strategy's own selection score";
  return mode === "pair" ? `expected information gain of the pair (${letter})` : `posterior P(like) (${letter})`;
}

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
        <span className="tabular-nums text-lab-ink">{formatNumber(selection.latency_ms)} ms</span>. Score:{" "}
        <span data-testid="lab-score-caption">{scoreCaption(selection.strategy, selection.mode)}</span>.
      </p>
      <ol className="flex flex-col gap-2 text-lab" data-testid="lab-reasoning">
        {selection.items.map((s, i) => (
          <li key={`${s.item.id}-${i}`} className="grid grid-cols-[2rem_minmax(0,1fr)_auto] gap-2 border-t border-lab-edge/40 pt-2">
            <span className="tabular-nums text-lab-ink-2">#{i + 1}</span>
            <span className="min-w-0">
              <span className="line-clamp-1 text-lab-ink">{s.item.title}</span>
              <span className="block break-words text-lab-ink-2">
                {s.slot}
                {s.facet_id ? `, facet ${s.facet_id}` : ""}: {reasoningText(s.slot, s.reasoning)}
              </span>
            </span>
            <span className="text-right tabular-nums text-lab-ink">{s.score != null ? formatNumber(s.score) : "–"}</span>
          </li>
        ))}
      </ol>
    </>
  );
}
