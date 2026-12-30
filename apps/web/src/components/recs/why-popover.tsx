"use client";

import { useState } from "react";

import type { Explanation, ItemSummary, ScoredItem, SessionApi } from "@/lib/api";
import { recallItems } from "@/lib/item-cache";

import { Plinth, SkeletonPlinth } from "../plinth";
import { Popover, PopoverContent, PopoverTrigger } from "../ui/popover";

const POSITIVE = new Set(["liked", "saved", "pair_won", "grid_picked"]);

type Load =
  | { state: "idle" }
  | { state: "loading" }
  | { state: "ready"; explanation: Explanation }
  | { state: "failed" };

function heading(count: number): string {
  if (count === 0) return "Why this piece";
  return count === 1 ? "Because you liked this piece" : `Because you liked these ${count} pieces`;
}

/**
 * "Why this?" (DESIGN.md 9.7): the nearest liked pieces as thumbnails, the facet in italic serif
 * (a guessed word), then the full item name. Neighbours come from the explanation endpoint;
 * if that is unavailable, from `because_item_ids` and the items seen earlier in this session.
 */
export function WhyPopover({
  rec,
  api,
  open,
  onOpenChange,
}: {
  rec: ScoredItem;
  api: SessionApi;
  open: boolean;
  onOpenChange: (open: boolean) => void;
}) {
  const [load, setLoad] = useState<Load>({ state: "idle" });

  const fetchExplanation = () => {
    if (load.state === "loading" || load.state === "ready") return;
    setLoad({ state: "loading" });
    api
      .getExplanation(rec.item.id)
      .then((explanation) => setLoad({ state: "ready", explanation }))
      .catch(() => setLoad({ state: "failed" }));
  };

  let neighbours: ItemSummary[] = [];
  let facetLabel: string | null = null;
  let reasoning = rec.reasoning;
  if (load.state === "ready") {
    neighbours = load.explanation.because.filter((b) => POSITIVE.has(b.reaction)).map((b) => b.item);
    facetLabel = load.explanation.facet?.label ?? null;
    reasoning = load.explanation.reasoning || rec.reasoning;
  } else if (load.state === "failed") {
    neighbours = recallItems(api.sessionId, rec.because_item_ids);
  }
  neighbours = neighbours.slice(0, 3);

  return (
    <Popover
      open={open}
      onOpenChange={(next) => {
        if (next) fetchExplanation();
        onOpenChange(next);
      }}
    >
      <PopoverTrigger className="rounded-control text-label font-medium text-verdigris underline-offset-4 hover:underline [@media(pointer:coarse)]:inline-flex [@media(pointer:coarse)]:min-h-11 [@media(pointer:coarse)]:items-center [@media(pointer:coarse)]:px-1">
        Why this?
      </PopoverTrigger>
      <PopoverContent
        // Right-hand tiles: stay inside the viewport instead of running off the edge (UX2-13).
        // Above the trigger, over the photo, so the card's feedback row below stays visible and
        // usable while the reason is open (QA3-X13); it flips below only without room above.
        side="top"
        align="end"
        avoidCollisions
        collisionPadding={16}
        className="w-[min(20rem,calc(100vw-2rem))] gap-3 rounded-control bg-plinth p-4 text-ink shadow-float ring-0"
        aria-label={`Why ${rec.item.title} is recommended`}
      >
        {load.state === "loading" || load.state === "idle" ? (
          <div className="flex flex-col gap-3" aria-busy="true">
            <p className="text-label font-medium">Finding the pieces behind this one</p>
            <div className="grid grid-cols-3 gap-2">
              <SkeletonPlinth />
              <SkeletonPlinth />
              <SkeletonPlinth />
            </div>
          </div>
        ) : (
          <div className="flex flex-col gap-3">
            <p className="text-label font-medium">{heading(neighbours.length)}</p>
            {neighbours.length > 0 ? (
              <ul className="grid grid-cols-3 gap-2" aria-label="Pieces you liked">
                {neighbours.map((n) => (
                  <li key={n.id}>
                    <Plinth item={n} sizes="88px" onShelf />
                  </li>
                ))}
              </ul>
            ) : (
              reasoning && <p className="text-label text-ink-2">{reasoning}</p>
            )}
            {facetLabel && (
              <p className="text-label text-ink-2">
                Part of a look we&apos;re calling <span className="hedge text-body text-ink">{facetLabel}</span>
              </p>
            )}
            <p className="text-caption text-ink-3">{rec.item.title}</p>
          </div>
        )}
      </PopoverContent>
    </Popover>
  );
}
