"use client";

import { useId, useRef, useState, type KeyboardEvent } from "react";

import type { StrategyName } from "@/lib/api";
import { STRATEGIES, strategyMeta, strategyOrder } from "@/lib/strategies";
import { cn } from "@/lib/utils";

export interface StrategySwitcherProps {
  active: StrategyName;
  available: readonly StrategyName[];
  busy?: boolean;
  onSwitch: (strategy: StrategyName) => void;
}

/**
 * Facet edits (mute, boost) are kept per facet id and fold into whichever model has that id
 * (review COR-06): A (Rocchio) and B (Bayes) share their single facet `f0`; C (Multi-facet) and
 * Hybrid share their founder-hash ids; Random and Popularity have no facets.
 */
const FACET_FAMILY: Partial<Record<StrategyName, string>> = {
  rocchio_mmr: "single",
  bayes_bt: "single",
  multifacet: "multi",
  hybrid: "multi",
};

/** What happens to facet edits on a switch from `from` to `to` (COR-06: they can carry over). */
export function facetEditsNote(from: StrategyName, to: StrategyName): string {
  const a = FACET_FAMILY[from];
  const b = FACET_FAMILY[to];
  if (a && a === b)
    return `Facet edits (boost, mute) carry over: ${strategyMeta(to).name} uses the same facets as ${strategyMeta(from).name}.`;
  return "Facet edits (boost, mute) are kept, but they only take effect in a model with the same facets (A and B share one; C and Hybrid share theirs), so here they have no effect.";
}

/**
 * Segmented strategy control (radio group, arrow keys move). Choosing another strategy asks to
 * confirm in place, because switching replays the whole log into the new model (DESIGN.md 9.8).
 */
export function StrategySwitcher({ active, available, busy = false, onSwitch }: StrategySwitcherProps) {
  const switchQId = useId();
  const [proposed, setProposed] = useState<StrategyName | null>(null);
  const buttons = useRef<(HTMLButtonElement | null)[]>([]);
  const ordered = [...available].sort((a, b) => strategyOrder(a) - strategyOrder(b));
  const shown = ordered.length > 0 ? ordered : STRATEGIES.map((s) => s.id);

  const onKeyDown = (e: KeyboardEvent<HTMLDivElement>) => {
    const i = buttons.current.findIndex((b) => b === document.activeElement);
    if (i < 0) return;
    const delta = e.key === "ArrowRight" || e.key === "ArrowDown" ? 1 : e.key === "ArrowLeft" || e.key === "ArrowUp" ? -1 : 0;
    if (!delta) return;
    e.preventDefault();
    buttons.current[(i + delta + shown.length) % shown.length]?.focus();
  };

  return (
    <div className="flex flex-col gap-3">
      <div
        role="radiogroup"
        aria-label="Strategy"
        onKeyDown={onKeyDown}
        className="flex flex-wrap gap-1 rounded-control bg-lab-panel p-1"
        data-testid="strategy-switcher"
      >
        {shown.map((id, i) => {
          const meta = strategyMeta(id);
          const isActive = id === active;
          return (
            <button
              key={id}
              ref={(el) => {
                buttons.current[i] = el;
              }}
              type="button"
              role="radio"
              aria-checked={isActive}
              tabIndex={isActive ? 0 : -1}
              disabled={busy}
              onClick={() => setProposed(isActive ? null : id)}
              className={cn(
                "min-h-9 rounded-full px-3 text-lab font-medium text-lab-ink-2 hover:bg-lab-raised hover:text-lab-ink disabled:opacity-50 [@media(pointer:coarse)]:min-h-12",
                isActive && "bg-lab-accent text-lab-bg hover:bg-lab-accent hover:text-lab-bg",
                proposed === id && !isActive && "ring-1 ring-lab-accent",
              )}
              data-strategy={id}
            >
              {meta.name}
            </button>
          );
        })}
      </div>
      {proposed && (
        <div role="alertdialog" aria-labelledby={switchQId} className="flex flex-wrap items-center gap-3 rounded-control bg-lab-raised p-3 text-lab text-lab-ink">
          <p id={switchQId} className="mr-auto max-w-[52ch]">
            Switch to {strategyMeta(proposed).name}? Your reactions are kept and replayed into the new model.{" "}
            <span data-testid="switch-edits-note">{facetEditsNote(active, proposed)}</span>
          </p>
          <button
            type="button"
            autoFocus
            disabled={busy}
            onClick={() => {
              onSwitch(proposed);
              setProposed(null);
            }}
            className="min-h-9 rounded-control bg-lab-accent px-3 font-medium text-lab-bg disabled:opacity-50"
          >
            Switch
          </button>
          <button
            type="button"
            onClick={() => setProposed(null)}
            className="min-h-9 rounded-control px-3 font-medium text-lab-ink-2 ring-1 ring-lab-edge hover:text-lab-ink"
          >
            Cancel
          </button>
        </div>
      )}
    </div>
  );
}
