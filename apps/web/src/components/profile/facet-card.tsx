"use client";

import { X } from "lucide-react";

import type { Facet, ItemSummary } from "@/lib/api";
import { confidenceStep, confidenceWords, supportWords } from "@/lib/confidence";
import { cn } from "@/lib/utils";

import { Plinth } from "../plinth";
import { Button } from "../ui/button";

export const BOOST_LEVELS = [1, 1.5, 2] as const;
export type BoostLevel = (typeof BOOST_LEVELS)[number];

/** The boost step closest to the facet's current boost (the API stores a free multiplier). */
export function nearestBoost(boost: number): BoostLevel {
  let best: BoostLevel = 1;
  for (const b of BOOST_LEVELS) if (Math.abs(b - boost) < Math.abs(best - boost)) best = b;
  return best;
}

/** `boost_facet` multiplies the current boost, so reaching a target needs target / current. */
export function boostFactor(current: number, target: number): number {
  return target / (current > 0 ? current : 1);
}

function shareWords(weight: number): string {
  if (weight >= 0.6) return "most of your likes";
  if (weight >= 0.3) return "a good share of your likes";
  return "a small share of your likes";
}

function boostLabel(b: number): string {
  return b === 1 ? "×1" : `×${b}`;
}

export interface FacetCardProps {
  facet: Facet;
  index: number;
  /** The profile's only facet (QA3): its share of likes and its boost read differently. */
  only?: boolean;
  /**
   * The active model keeps one overall taste (A, B): a second look never forms, so the lone
   * facet's copy must not promise one (review N3).
   */
  singleTaste?: boolean;
  disabled?: boolean;
  onMute: (muted: boolean) => void;
  onBoost: (target: BoostLevel) => void;
  onRemoveItem: (item: ItemSummary) => void;
}

/**
 * One facet of the person's taste: four representative plinths, the guessed label in italic serif,
 * confidence in words with a three-step meter and its supporting count, a share-of-likes bar, and
 * the edits (mute, boost, remove a piece). Muting dims the facet's pieces, never its controls.
 */
export function FacetCard({ facet, index, only = false, singleTaste = false, disabled = false, onMute, onBoost, onRemoveItem }: FacetCardProps) {
  const step = confidenceStep(facet.confidence, facet.supporting_interactions);
  const boost = nearestBoost(facet.boost);
  const titleId = `facet-${facet.id}-title`;
  const label = facet.label ?? "A look we can't name yet";

  return (
    <article
      aria-labelledby={titleId}
      className="flex flex-col gap-4 rounded-control bg-shelf p-3 sm:p-5"
      data-testid="facet-card"
      data-facet-id={facet.id}
      data-muted={facet.muted || undefined}
    >
      <ul
        className="grid grid-cols-4 gap-1 sm:gap-2"
        aria-label={`Pieces that represent ${label}`}
      >
        {facet.representative_items.slice(0, 4).map((item) => (
          <li key={item.id} className="group relative flex flex-col">
            {/* Muting dims the piece, never its remove control (axe color-contrast on the touch label). */}
            <Plinth
              item={item}
              sizes="(max-width: 640px) 80px, 96px"
              maxObjectPx={96}
              className={cn("transition-opacity duration-(--duration-quick)", facet.muted && "opacity-50")}
            />
            {/*
              UX4-07: with a mouse the × sits on the thumbnail's corner and shows on hover or focus.
              On touch (no hover) it never covers the photo: it is a full-width 44 px row under the
              thumbnail with a visible word, so the piece stays inspectable and removal is deliberate.
            */}
            <button
              type="button"
              disabled={disabled}
              aria-label={`Remove from profile: ${item.title}`}
              onClick={() => onRemoveItem(item)}
              className={cn(
                "absolute top-1 right-1 inline-flex size-6 items-center justify-center gap-1 rounded-full bg-plinth text-ink-2 ring-1 ring-control-edge hover:text-ink focus-visible:opacity-100",
                "[@media(hover:hover)]:opacity-0 [@media(hover:hover)]:group-hover:opacity-100",
                "[@media(pointer:coarse)]:static [@media(pointer:coarse)]:h-11 [@media(pointer:coarse)]:w-full [@media(pointer:coarse)]:rounded-control [@media(pointer:coarse)]:bg-transparent [@media(pointer:coarse)]:text-caption [@media(pointer:coarse)]:ring-0 [@media(pointer:coarse)]:opacity-100",
              )}
              data-testid="remove-item"
            >
              <X aria-hidden="true" className="size-3.5 shrink-0" strokeWidth={1.5} />
              <span className="hidden [@media(pointer:coarse)]:inline">Remove</span>
            </button>
          </li>
        ))}
      </ul>

      <div className="flex flex-col gap-1">
        <h3 id={titleId} className={cn("hedge text-facet text-ink", facet.muted && "text-ink-2")}>
          <span className="sr-only">Facet {index + 1}: </span>
          {label}
        </h3>
        <p className="flex items-center gap-2 text-label text-ink-2" data-testid="facet-confidence">
          <span aria-hidden="true" className="inline-flex gap-0.5">
            {[1, 2, 3].map((i) => (
              <span key={i} className={cn("h-3 w-1.5 rounded-[1px]", i <= step ? "bg-verdigris" : "bg-hairline ring-1 ring-control-edge ring-inset")} />
            ))}
          </span>
          {confidenceWords(facet.confidence, facet.supporting_interactions)}, {supportWords(facet.supporting_interactions)}
        </p>
        {only ? (
          // QA3: `weight` is this facet's share of the facets' mass, which is 1 for a lone facet
          // whatever share of the likes it holds, so "holds most of your likes" overstated it.
          <p className="mt-1 text-caption text-ink-3" data-testid="facet-share">
            {singleTaste
              ? "Your overall taste: this model folds every like into this one look."
              : "Your only look so far; likes far from it count as wildcards until a second look forms."}
          </p>
        ) : (
          <div className="mt-1 flex items-center gap-2 text-caption text-ink-3" data-testid="facet-share">
            <span aria-hidden="true" className="h-1 w-24 overflow-hidden rounded-full bg-hairline">
              <span className="block h-full bg-ink-2" style={{ width: `${Math.round(facet.weight * 100)}%` }} />
            </span>
            <span>Holds {shareWords(facet.weight)}</span>
          </div>
        )}
      </div>

      <div className="flex flex-wrap items-center gap-3">
        <Button
          variant="outline"
          size="sm"
          aria-pressed={facet.muted}
          // The accessible name starts with the visible word, "Mute" or "Muted" (WCAG 2.5.3
          // label in name; axe label-content-name-mismatch, Phase 3 QA).
          aria-label={`${facet.muted ? "Muted" : "Mute"} ${label}`}
          disabled={disabled}
          onClick={() => onMute(!facet.muted)}
          className={cn(facet.muted && "border-ink-2 bg-plinth text-ink")}
          data-testid="mute-facet"
        >
          {facet.muted ? "Muted" : "Mute"}
        </Button>
        {facet.muted && (
          <span className="text-label text-ink-3" data-testid="muted-note">
            {only ? "Recommendations are wildcards until you unmute it" : "Won't shape recommendations"}
          </span>
        )}
        <div role="radiogroup" aria-label={`Boost ${label}`} className="inline-flex rounded-full ring-1 ring-control-edge">
          {BOOST_LEVELS.map((b) => (
            <button
              key={b}
              type="button"
              role="radio"
              aria-checked={boost === b}
              aria-label={`Boost ${boostLabel(b)}`}
              disabled={disabled}
              onClick={() => boost !== b && onBoost(b)}
              className={cn(
                "min-h-8 min-w-11 rounded-full px-2 text-label font-medium text-ink-2 [@media(pointer:coarse)]:min-h-12",
                boost === b && "bg-verdigris text-plinth",
              )}
            >
              {boostLabel(b)}
            </button>
          ))}
        </div>
        {only && !facet.muted && (
          <span className="text-caption text-ink-3" data-testid="boost-note">
            With one look, a boost trades wildcard slots for pieces from it.
          </span>
        )}
      </div>
    </article>
  );
}
