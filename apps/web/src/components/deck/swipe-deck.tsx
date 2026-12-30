"use client";

import { AnimatePresence } from "framer-motion";
import { ArrowDown, ArrowLeft, ArrowRight, Undo2 } from "lucide-react";
import { useEffect, useId, useRef, useSyncExternalStore, type KeyboardEvent } from "react";

import type { SessionApi, StageProgressData, SwipeVerdict } from "@/lib/api";
import { categoryLabel } from "@/lib/media";
import { countLabel, stageFor } from "@/lib/progress";
import { useBodyFlag } from "@/lib/body-flag";
import { cn } from "@/lib/utils";
import { characterShortcutBlocked } from "@/lib/shortcut-prefs";

import { Kbd } from "../kbd";
import { LiveRegion } from "../live-region";
import { useMotionPrefs } from "../motion-prefs";
import { Plinth, SkeletonPlinth } from "../plinth";
import { EmptyState, ErrorPanel, OfflineBanner } from "../states/error-panel";
import { SessionFullPanel } from "../states/session-full";
import { Button } from "../ui/button";
import { SwipeCard, cardObjectPx, cardPlinthClass, cardSizes, type ExitCustom } from "./swipe-card";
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
  const deckHelpId = useId();
  const offlineReasonId = useId();
  useBodyFlag("bottom-bar");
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
    if (isTypingTarget(e.target) || e.altKey || characterShortcutBlocked(e)) return;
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
      <EmptyState level={1} title="You've seen every piece we have for now." action={exhaustedAction}>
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
        aria-describedby={deckHelpId}
        onKeyDown={onKeyDown}
        className="deck-surface flex w-full flex-col items-center"
        data-testid="swipe-deck"
      >
        <p id={deckHelpId} className="sr-only">
          Right arrow: like. Left arrow: not for me. Down arrow: not sure. U: undo.
        </p>
        <h1 className="text-center text-h2 font-medium text-ink">Would you put this in a room?</h1>
        <p className="mt-1 hidden h-[1.125rem] text-center text-caption text-ink-3 sm:block" data-testid="deck-count">
          {count}
        </p>

        <div
          className={cn(
            "deck-stage relative mt-4 aspect-square w-[min(100%,calc(100dvh-22rem))] sm:mt-8 sm:w-full",
            cardPlinthClass(current?.item ?? null),
          )}
          data-testid="deck-stage"
        >
          {/* Only one card peeks: the next one sits behind at 0.96 and doubles as a prefetch. */}
          {behind && (
            <div aria-hidden="true" inert className="absolute inset-0 scale-[0.96]">
              <Plinth item={behind.item} sizes={cardSizes(behind.item)} maxObjectPx={cardObjectPx(behind.item)} decorative />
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
        <div className={cn("mt-3 h-[4.25rem] w-[min(100%,calc(100dvh-22rem))] text-left sm:mt-4 sm:w-full", cardPlinthClass(current?.item ?? null))}>
          {current && (
            <>
              <p className="line-clamp-2 text-label font-medium text-ink" title={current.item.title}>
                {current.item.title}
              </p>
              <p className="mt-0.5 text-caption text-ink-3">{categoryLabel(current.item.category)}</p>
            </>
          )}
        </div>

        {/*
          Desktop: inline buttons, Undo below. Mobile (review UX-12): one fixed bottom bar with
          Undo and the three reactions as labelled 56px targets, so nothing on the deck scrolls.
        */}
        <div
          data-bottom-bar
          className={cn(
            "fixed inset-x-0 bottom-0 z-10 grid grid-cols-[3.5rem_1fr_1fr_1fr] gap-2 bg-wall/95 px-5 pt-3 pb-safe backdrop-blur-sm",
            "sm:static sm:mt-4 sm:flex sm:flex-wrap sm:justify-center sm:gap-3 sm:bg-transparent sm:p-0 sm:backdrop-blur-none",
          )}
        >
          <div className="contents sm:order-last sm:flex sm:basis-full sm:justify-center sm:pt-1">
            <Button
              variant="ghost"
              className="h-14 flex-col gap-0.5 px-0 text-caption sm:h-8 sm:flex-row sm:gap-2 sm:px-3 sm:text-label"
              disabled={!deck.canUndo || !online}
              onClick={() => deck.undo()}
            >
              <Undo2 aria-hidden="true" strokeWidth={1.5} />
              Undo
              <Kbd>U</Kbd>
            </Button>
          </div>
          <Button
            variant="outline"
            className="h-14 flex-col gap-0.5 px-1 sm:h-11 sm:flex-row sm:gap-2 sm:px-4"
            disabled={disabled}
            aria-describedby={!online ? offlineReasonId : undefined}
            onClick={() => deck.react("dislike")}
          >
            <ArrowLeft aria-hidden="true" className="sm:hidden" strokeWidth={1.5} />
            <Kbd>←</Kbd>
            Not for me
          </Button>
          <Button
            variant="outline"
            className="h-14 flex-col gap-0.5 px-1 sm:h-11 sm:flex-row sm:gap-2 sm:px-4"
            disabled={disabled}
            aria-describedby={!online ? offlineReasonId : undefined}
            onClick={() => deck.react("skip")}
          >
            <ArrowDown aria-hidden="true" className="sm:hidden" strokeWidth={1.5} />
            <Kbd>↓</Kbd>
            Not sure
          </Button>
          <Button
            className="h-14 flex-col gap-0.5 px-1 sm:h-11 sm:flex-row sm:gap-2 sm:px-4"
            disabled={disabled}
            aria-describedby={!online ? offlineReasonId : undefined}
            onClick={() => deck.react("like")}
          >
            <ArrowRight aria-hidden="true" className="sm:hidden" strokeWidth={1.5} />
            Like
            <Kbd>→</Kbd>
          </Button>
        </div>
        {!online && (
          <p id={offlineReasonId} className="sr-only">
            You&apos;re offline. Reactions will resume when you reconnect.
          </p>
        )}
      </div>
      <LiveRegion message={deck.announcement.message} nonce={deck.announcement.nonce} />
    </div>
  );
}
