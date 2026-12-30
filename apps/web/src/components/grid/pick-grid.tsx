"use client";

import { Check } from "lucide-react";
import { useEffect, useId, useRef, useState, type KeyboardEvent } from "react";

import type { SelectedItem, SessionApi, StageProgressData } from "@/lib/api";
import { categoryLabel, objectPx } from "@/lib/media";
import { stageFor } from "@/lib/progress";
import { useBodyFlag } from "@/lib/body-flag";
import { cn } from "@/lib/utils";
import { characterShortcutBlocked } from "@/lib/shortcut-prefs";

import { useOnline } from "../deck/swipe-deck";
import { Kbd } from "../kbd";
import { LiveRegion } from "../live-region";
import { Plinth, SkeletonPlinth } from "../plinth";
import { EmptyState, ErrorPanel, OfflineBanner } from "../states/error-panel";
import { SessionFullPanel } from "../states/session-full";
import { Button } from "../ui/button";
import { MAX_PICKS, usePickGrid } from "./use-pick-grid";

const TILE_OBJECT_CAP_PX = 184;
const COLS = 3;

function isTypingTarget(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  return target.isContentEditable || ["INPUT", "TEXTAREA", "SELECT"].includes(target.tagName);
}

/**
 * "Round 1 of about 3" from the API's grid stage (rounds completed + 1, capped at the target).
 * A one-round stage gets no counter: "Round 1 of about 1" reads as noise (UX2-21).
 */
export function roundLabel(progress: StageProgressData | null): string | null {
  const stage = stageFor(progress, "grid");
  if (!stage || stage.target <= 1) return null;
  return `Round ${stage.completed + 1}${stage.completed < stage.target ? ` of about ${stage.target}` : ""}`;
}

export interface PickGridProps {
  api: SessionApi;
  onStageComplete?: (progress: StageProgressData) => void;
  onProgress?: (progress: StageProgressData | null) => void;
  goneAction?: React.ReactNode;
  exhaustedAction?: React.ReactNode;
  retryDelaysMs?: readonly number[];
}

/**
 * Stage 3: a 3x3 grid; pick up to three favourites, or none (DESIGN.md 9.5). Tiles are toggle
 * buttons in a roving tabindex: arrows move, Space toggles, 1-9 toggle in reading order, Enter
 * continues, 0 is "None of these". Tiles never reorder.
 */
export function PickGrid({ api, onStageComplete, onProgress, goneAction, exhaustedAction, retryDelaysMs }: PickGridProps) {
  const gridHelpId = useId();
  const gridFullId = useId();
  useBodyFlag("bottom-bar");
  const online = useOnline();
  const model = usePickGrid({ api, onStageComplete, retryDelaysMs });
  const { status, items, picked, progress, busy } = model;
  const [cursor, setCursor] = useState({ round: "", index: 0 });
  const [keyboard, setKeyboard] = useState(false);
  const tiles = useRef<(HTMLButtonElement | null)[]>([]);
  const surfaceRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    onProgress?.(progress);
  }, [onProgress, progress]);

  const ready = status === "ready";
  const round = items.map((i) => i.item.id).join("|");
  // The roving tabindex restarts at the first tile on every new round.
  const active = cursor.round === round ? cursor.index : 0;
  const setActive = (index: number) => setCursor({ round, index });
  useEffect(() => {
    if (!ready) return;
    // Focus the first tile (visible ring); number keys work from any tile via the surface.
    (tiles.current[0] ?? surfaceRef.current)?.focus({ preventScroll: true });
  }, [ready, round]);

  const disabled = !online || busy;
  const count = picked.length;

  const onKeyDown = (e: KeyboardEvent<HTMLDivElement>) => {
    if (isTypingTarget(e.target) || e.altKey || e.metaKey || e.ctrlKey || characterShortcutBlocked(e)) return;
    setKeyboard(true);
    if (/^[1-9]$/.test(e.key)) {
      const i = Number(e.key) - 1;
      const it = items[i];
      if (it) {
        e.preventDefault();
        if (!disabled) model.toggle(it.item.id);
      }
      return;
    }
    if (e.key === "0") {
      e.preventDefault();
      if (!disabled) model.submit(true);
      return;
    }
    if (e.key === "Enter" && !(e.target instanceof HTMLButtonElement && !e.target.hasAttribute("data-grid-tile"))) {
      e.preventDefault();
      if (!disabled && count > 0) model.submit(false);
      return;
    }
    const step: Record<string, number> = { ArrowRight: 1, ArrowLeft: -1, ArrowDown: COLS, ArrowUp: -COLS };
    const delta = step[e.key];
    if (delta !== undefined && items.length > 0) {
      e.preventDefault();
      const next = Math.max(0, Math.min(items.length - 1, active + delta));
      setActive(next);
      tiles.current[next]?.focus();
    }
  };

  if (status === "full") return <SessionFullPanel level={1} sessionId={api.sessionId} />;
  if (status === "gone") {
    return (
      <ErrorPanel level={1} title="That session isn't available any more." action={goneAction}>
        Start a new one; it only takes a minute.
      </ErrorPanel>
    );
  }
  if (status === "error") {
    return (
      <ErrorPanel
        level={1}
        title="Couldn't load the next pieces."
        action={
          <Button variant="outline" onClick={model.reload}>
            Try again
          </Button>
        }
      >
        The server didn&apos;t respond. Your progress is saved.
      </ErrorPanel>
    );
  }
  if (status === "exhausted") {
    return (
      <EmptyState level={1} title="There's nothing new to pick from right now." action={exhaustedAction}>
        Your picks are saved, and your recommendations draw on all of them.
      </EmptyState>
    );
  }

  const wildcards = items.some((i) => i.slot === "explore");

  return (
    <div className="flex w-full flex-col items-center">
      {!online && <OfflineBanner />}
      <div
        ref={surfaceRef}
        tabIndex={-1}
        role="group"
        aria-label="Pick up to three you love"
        aria-describedby={gridHelpId}
        onKeyDown={onKeyDown}
        className="flex w-full flex-col items-center outline-none"
        data-testid="pick-grid"
      >
        <p id={gridHelpId} className="sr-only">
          Keys 1 to 9 pick a piece in reading order. Arrow keys move between pieces; Space picks the focused one.
          Enter continues with your picks. 0: none of these.
        </p>
        <h1 className="text-center text-h2 font-medium text-ink">Pick up to three you love. Or none.</h1>
        <p className="mt-1 h-[1.125rem] text-center text-caption text-ink-3" data-testid="grid-round">
          {roundLabel(progress)}
        </p>

        <ul
          className="mt-4 grid w-[min(100%,calc(100dvh-20rem))] grid-cols-3 gap-2 sm:mt-8 sm:w-full sm:max-w-[min(720px,calc(100dvh-23rem))] sm:gap-6"
          aria-label="Nine pieces"
          aria-busy={status === "loading" || undefined}
        >
          {status === "loading"
            ? Array.from({ length: 9 }, (_, i) => (
                <li key={i}>
                  <SkeletonPlinth />
                </li>
              ))
            : items.map((it, i) => (
                <li key={it.item.id}>
                  <GridTile
                    item={it}
                    index={i}
                    selected={picked.includes(it.item.id)}
                    full={count >= MAX_PICKS}
                    fullId={gridFullId}
                    disabled={disabled}
                    showNumber={keyboard}
                    tabIndex={i === active ? 0 : -1}
                    onFocus={() => setActive(i)}
                    onToggle={() => model.toggle(it.item.id)}
                    ref={(el) => {
                      tiles.current[i] = el;
                    }}
                  />
                </li>
              ))}
        </ul>
        {count >= MAX_PICKS && (
          <span id={gridFullId} className="sr-only">
            Up to {MAX_PICKS} picks. Unpick one to change.
          </span>
        )}
        {wildcards && (
          <p className="mt-4 w-full max-w-[720px] text-caption text-ink-3">
            <span className="mr-1.5 rounded-full border border-brass bg-brass-wash px-2 py-0.5 font-medium text-brass">Wildcard</span>
            We added this one to explore beyond what you&apos;ve picked so far.
          </p>
        )}

        <div
          data-bottom-bar
          className={cn(
            "fixed inset-x-0 bottom-0 z-10 grid grid-cols-2 items-center gap-2 bg-wall/95 px-5 pt-3 pb-safe backdrop-blur-sm",
            // Desktop: the action row sticks to the bottom edge so Continue is always reachable (UX2-04).
            "sm:sticky sm:mt-6 sm:flex sm:w-full sm:max-w-[720px] sm:items-center sm:justify-end sm:gap-3 sm:bg-wall/90 sm:px-0 sm:py-3 sm:backdrop-blur",
          )}
        >
          <p className="col-span-2 text-caption text-ink-3 sm:mr-auto sm:text-label sm:text-ink-2" data-testid="grid-count">
            {count === 0 ? `Pick up to ${MAX_PICKS}` : `${count} picked${count >= MAX_PICKS ? ", the most for one round" : ""}`}
          </p>
          <Button variant="outline" className="h-14 sm:h-11" aria-disabled={disabled || undefined} onClick={() => !disabled && model.submit(true)}>
            None of these
            <Kbd>0</Kbd>
          </Button>
          <Button
            className="h-14 sm:h-11"
            disabled={count === 0 || !online}
            aria-disabled={busy || undefined}
            onClick={() => !busy && model.submit(false)}
          >
            {count === 0 ? "Continue" : `Continue with ${count} ${count === 1 ? "pick" : "picks"}`}
            <Kbd>↵</Kbd>
          </Button>
        </div>
      </div>
      <LiveRegion message={model.announcement.message} nonce={model.announcement.nonce} />
    </div>
  );
}

function GridTile({
  item,
  index,
  selected,
  full,
  fullId,
  disabled,
  showNumber,
  tabIndex,
  onFocus,
  onToggle,
  ref,
}: {
  item: SelectedItem;
  index: number;
  selected: boolean;
  full: boolean;
  fullId: string;
  disabled: boolean;
  showNumber: boolean;
  tabIndex: number;
  onFocus: () => void;
  onToggle: () => void;
  ref: React.Ref<HTMLButtonElement>;
}) {
  const wildcard = item.slot === "explore";
  const objectBox = objectPx(item.item, TILE_OBJECT_CAP_PX);
  const unavailable = !selected && full;
  return (
    <div className="flex flex-col">
      <button
        ref={ref}
        type="button"
        data-grid-tile
        data-testid="grid-tile"
        data-item-id={item.item.id}
        aria-pressed={selected}
        aria-label={`${item.item.title}, ${categoryLabel(item.item.category)}${wildcard ? ", wildcard" : ""}`}
        aria-describedby={unavailable ? fullId : undefined}
        aria-disabled={disabled || undefined}
        tabIndex={tabIndex}
        onFocus={onFocus}
        onClick={() => !disabled && onToggle()}
        className={cn(
          "focus-plinth relative block w-full rounded-plinth",
          selected && "ring-2 ring-verdigris ring-inset",
          unavailable && "opacity-70",
          "[@media(hover:hover)]:hover:ring-1 [@media(hover:hover)]:hover:ring-control-edge [@media(hover:hover)]:hover:ring-inset",
        )}
      >
        <Plinth item={item.item} sizes={`(max-width: 640px) 30vw, ${objectBox}px`} maxObjectPx={objectBox} selected={selected}>
          {selected && (
            <span
              aria-hidden="true"
              className="absolute top-1.5 right-1.5 inline-flex size-6 items-center justify-center rounded-full bg-verdigris text-plinth sm:top-2 sm:right-2"
            >
              <Check className="size-4" strokeWidth={2} />
            </span>
          )}
          {showNumber && (
            <span aria-hidden="true" className="absolute top-1.5 left-2 text-caption text-ink-3">
              {index + 1}
            </span>
          )}
          {wildcard && (
            <span
              aria-hidden="true"
              className="absolute bottom-1.5 left-1.5 rounded-full border border-brass bg-brass-wash px-1.5 text-[0.6875rem] leading-4 font-medium text-brass sm:bottom-2 sm:left-2 sm:px-2 sm:text-caption"
            >
              Wildcard
            </span>
          )}
        </Plinth>
      </button>
      {/* One line only, so the 3x3 fits a laptop screen; the category lives in the tile's name. */}
      <p aria-hidden="true" className="mt-2 hidden truncate text-label font-medium text-ink-2 sm:block" title={item.item.title}>
        {item.item.title}
      </p>
    </div>
  );
}
