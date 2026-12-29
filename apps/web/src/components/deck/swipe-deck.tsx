"use client";

import { AnimatePresence } from "framer-motion";
import { ArrowDown, ArrowLeft, ArrowRight, Undo2 } from "lucide-react";
import { useEffect, useRef, useSyncExternalStore, type KeyboardEvent } from "react";

import type { SessionApi, StageProgressData, SwipeVerdict } from "@/lib/api";
import { categoryLabel } from "@/lib/media";
import { countLabel, stageFor } from "@/lib/progress";
import { cn } from "@/lib/utils";

import { Kbd } from "../kbd";
import { LiveRegion } from "../live-region";
import { useMotionPrefs } from "../motion-prefs";
import { Plinth, SkeletonPlinth } from "../plinth";
import { EmptyState, ErrorPanel, OfflineBanner } from "../states/error-panel";
import { Button } from "../ui/button";
import { CARD_OBJECT_MAX_PX, CARD_SIZES, SwipeCard, type ExitCustom } from "./swipe-card";
import { useSwipeDeck } from "./use-swipe-deck";

function subscribeOnline(callback: () => void) {
  window.addEventListener("online", callback);
  window.addEventListener("offline", callback);
  return () => {
    window.removeEventListener("online", callback);
    window.removeEventListener("offline", callback);
  };
}

export function useOnline(): boolean {
  return useSyncExternalStore(
    subscribeOnline,
    () => navigator.onLine,
    () => true,
  );
}

const KEY_VERDICT: Record<string, SwipeVerdict> = {
  ArrowRight: "like",
  ArrowLeft: "dislike",
  ArrowDown: "skip",
};

function isTypingTarget(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  return target.isContentEditable || ["INPUT", "TEXTAREA", "SELECT"].includes(target.tagName);
}

export interface SwipeDeckProps {
  api: SessionApi;
  onStageComplete?: (progress: StageProgressData) => void;
  onProgress?: (progress: StageProgressData | null) => void;
  /** Rendered when the session is gone (expired, unknown, token lost). */
  goneAction?: React.ReactNode;
  /** Rendered when the catalog has nothing left to show. */
  exhaustedAction?: React.ReactNode;
  retryDelaysMs?: readonly number[];
}

/**
 * Stage 1: one object at a time. Buttons are the accessible primary path; keyboard
 * (← → ↓, U) and drag/swipe are enhancements that run the same exit (DESIGN.md 9.3).
 */
export function SwipeDeck({
  api,
  onStageComplete,
  onProgress,
  goneAction,
  exhaustedAction,
  retryDelaysMs,
}: SwipeDeckProps) {
  const { reduced } = useMotionPrefs();
  const online = useOnline();
  const deck = useSwipeDeck({ api, onStageComplete, retryDelaysMs });
  const surfaceRef = useRef<HTMLDivElement>(null);
  const { current, behind, progress, status } = deck;

  useEffect(() => {
    onProgress?.(progress);
  }, [onProgress, progress]);

  // Focus goes to the deck on stage entry so arrow keys work at once.
  const ready = status === "ready";
  useEffect(() => {
    if (ready) surfaceRef.current?.focus({ preventScroll: true });
  }, [ready]);

  const disabled = !online || !current;
  const swipe = stageFor(progress, "swipe");
  const count = countLabel(swipe);

  const onKeyDown = (e: KeyboardEvent<HTMLDivElement>) => {
    if (isTypingTarget(e.target) || e.altKey) return;
    const undoChord = (e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "z";
    if (undoChord || (!e.metaKey && !e.ctrlKey && e.key.toLowerCase() === "u")) {
      e.preventDefault();
      if (deck.canUndo && online) deck.undo();
      return;
    }
    if (e.metaKey || e.ctrlKey) return;
    const verdict = KEY_VERDICT[e.key];
    if (verdict) {
      e.preventDefault();
      if (!disabled) deck.react(verdict);
    }
  };

  const exitCustom: ExitCustom = { verdict: deck.exit?.verdict ?? null, reduced };

  if (status === "gone") {
    return (
      <ErrorPanel title="That session isn't available any more." action={goneAction}>
        Start a new one; it only takes a minute.
      </ErrorPanel>
    );
  }

  if (status === "error") {
    return (
      <ErrorPanel
        title="Couldn't load the next pieces."
        action={
          <Button variant="outline" onClick={() => void deck.reload()}>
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
      <EmptyState title="You've seen every piece we have for now." action={exhaustedAction}>
        Your reactions are saved, and your recommendations draw on all of them.
      </EmptyState>
    );
  }

  return (
    <div className="flex w-full flex-col items-center">
      {!online && <OfflineBanner />}
      <div
        ref={surfaceRef}
        tabIndex={0}
        role="group"
        aria-roledescription="card"
        aria-label={current ? current.item.title : "Loading the next piece"}
        aria-describedby="deck-help"
        onKeyDown={onKeyDown}
        className="deck-surface flex w-full flex-col items-center"
        data-testid="swipe-deck"
      >
        <p id="deck-help" className="sr-only">
          Right arrow: like. Left arrow: not for me. Down arrow: not sure. U: undo.
        </p>
        <h1 className="text-center text-h2 font-medium text-ink">Would you put this in a room?</h1>
        <p className="mt-1 hidden h-[1.125rem] text-center text-caption text-ink-3 sm:block" data-testid="deck-count">
          {count}
        </p>

        <div className="deck-stage relative mt-6 aspect-square w-full max-w-[360px] sm:mt-8" data-testid="deck-stage">
          {/* Only one card peeks: the next one sits behind at 0.96 and doubles as a prefetch. */}
          {behind && (
            <div aria-hidden="true" inert className="absolute inset-0 scale-[0.96]">
              <Plinth item={behind.item} sizes={CARD_SIZES} maxObjectPx={CARD_OBJECT_MAX_PX} decorative />
            </div>
          )}
          <AnimatePresence custom={exitCustom} initial={false}>
            {current ? (
              <SwipeCard
                key={current.item.id}
                item={current}
                reduced={reduced}
                enterFrom={deck.enter?.itemId === current.item.id ? deck.enter.verdict : null}
                onCommit={(verdict) => !disabled && deck.react(verdict)}
                onImageLoad={() => deck.markLoaded(current.item.id)}
              />
            ) : (
              <SkeletonPlinth key="skeleton" className="absolute inset-0" />
            )}
          </AnimatePresence>
        </div>

        {/* Wall label: left-aligned to the plinth edge, two lines at most. */}
        <div className="mt-4 h-[4.25rem] w-full max-w-[360px] text-left">
          {current && (
            <>
              <p className="line-clamp-2 text-label font-medium text-ink" title={current.item.title}>
                {current.item.title}
              </p>
              <p className="mt-0.5 text-caption text-ink-3">{categoryLabel(current.item.category)}</p>
            </>
          )}
        </div>

        {/* Desktop: inline buttons. Mobile: fixed bottom bar, three equal 56px targets. */}
        <div
          className={cn(
            "fixed inset-x-0 bottom-0 z-10 grid grid-cols-3 gap-2 bg-wall/95 px-5 pt-3 pb-safe backdrop-blur-sm",
            "sm:static sm:mt-4 sm:flex sm:justify-center sm:gap-3 sm:bg-transparent sm:p-0 sm:backdrop-blur-none",
          )}
        >
          <Button
            variant="outline"
            className="h-14 sm:h-11"
            disabled={disabled}
            aria-describedby={!online ? "offline-reason" : undefined}
            onClick={() => deck.react("dislike")}
          >
            <ArrowLeft aria-hidden="true" className="sm:hidden" strokeWidth={1.5} />
            <Kbd>←</Kbd>
            Not for me
          </Button>
          <Button
            variant="outline"
            className="h-14 sm:h-11"
            disabled={disabled}
            aria-describedby={!online ? "offline-reason" : undefined}
            onClick={() => deck.react("skip")}
          >
            <ArrowDown aria-hidden="true" className="sm:hidden" strokeWidth={1.5} />
            <Kbd>↓</Kbd>
            Not sure
          </Button>
          <Button
            className="h-14 sm:h-11"
            disabled={disabled}
            aria-describedby={!online ? "offline-reason" : undefined}
            onClick={() => deck.react("like")}
          >
            Like
            <Kbd>→</Kbd>
            <ArrowRight aria-hidden="true" className="sm:hidden" strokeWidth={1.5} />
          </Button>
        </div>
        {!online && (
          <p id="offline-reason" className="sr-only">
            You&apos;re offline. Reactions will resume when you reconnect.
          </p>
        )}

        <Button
          variant="ghost"
          size="sm"
          className="mt-4 mb-28 sm:mb-0"
          disabled={!deck.canUndo || !online}
          onClick={() => deck.undo()}
        >
          <Undo2 aria-hidden="true" strokeWidth={1.5} />
          Undo
          <Kbd>U</Kbd>
        </Button>
      </div>
      <LiveRegion message={deck.announcement.message} nonce={deck.announcement.nonce} />
    </div>
  );
}
