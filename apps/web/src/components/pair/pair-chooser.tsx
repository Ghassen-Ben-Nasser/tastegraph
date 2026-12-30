"use client";

import { AnimatePresence, motion } from "framer-motion";
import { Check, Undo2 } from "lucide-react";
import { useEffect, useId, useRef, type KeyboardEvent } from "react";

import type { PairOutcome, SelectedItem, SessionApi, StageProgressData } from "@/lib/api";
import { categoryLabel, objectPx } from "@/lib/media";
import { countLabel, stageFor } from "@/lib/progress";
import { useBodyFlag } from "@/lib/body-flag";
import { cn } from "@/lib/utils";
import { characterShortcutBlocked } from "@/lib/shortcut-prefs";

import { useOnline } from "../deck/swipe-deck";
import { Kbd } from "../kbd";
import { LiveRegion } from "../live-region";
import { DURATION, EASE_EXIT, EASE_STANDARD, useMotionPrefs } from "../motion-prefs";
import { Plinth, SkeletonPlinth } from "../plinth";
import { EmptyState, ErrorPanel, OfflineBanner } from "../states/error-panel";
import { SessionFullPanel } from "../states/session-full";
import { Button } from "../ui/button";
import { usePairChooser, type Pair } from "./use-pair-chooser";

/** Desktop plinths are up to 400 px wide; the object box inside never upscales its source. */
const PAIR_PLINTH_PX = 400;
const PAIR_OBJECT_CAP_PX = 336;

const KEY_OUTCOME: Record<string, PairOutcome> = {
  ArrowLeft: "left",
  "1": "left",
  ArrowRight: "right",
  "2": "right",
  b: "both",
  n: "neither",
};

function isTypingTarget(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  return target.isContentEditable || ["INPUT", "TEXTAREA", "SELECT"].includes(target.tagName);
}

export interface PairChooserProps {
  api: SessionApi;
  onStageComplete?: (progress: StageProgressData) => void;
  onProgress?: (progress: StageProgressData | null) => void;
  goneAction?: React.ReactNode;
  exhaustedAction?: React.ReactNode;
  retryDelaysMs?: readonly number[];
  holdMs?: number;
}

/**
 * Stage 2: "Which do you prefer?" Two plinths, each one large button, plus "I like both" and
 * "Neither is for me" as equal first-class options (DESIGN.md 9.4). Keys: ← / 1, → / 2, B, N, U.
 * Desktop and tablet show the pair side by side; phones stack it so each object stays large.
 */
export function PairChooser({
  api,
  onStageComplete,
  onProgress,
  goneAction,
  exhaustedAction,
  retryDelaysMs,
  holdMs,
}: PairChooserProps) {
  const pairHelpId = useId();
  useBodyFlag("bottom-bar");
  const { reduced } = useMotionPrefs();
  const online = useOnline();
  const model = usePairChooser({ api, onStageComplete, retryDelaysMs, holdMs });
  const surfaceRef = useRef<HTMLDivElement>(null);
  const { status, pair, progress, choice, busy } = model;

  useEffect(() => {
    onProgress?.(progress);
  }, [onProgress, progress]);

  const ready = status === "ready";
  useEffect(() => {
    if (ready) surfaceRef.current?.focus({ preventScroll: true });
  }, [ready]);

  // The chosen plinth leaves the DOM with its pair; keep focus on the comparison, not <body>.
  const keepFocus = () => {
    const active = document.activeElement;
    if (active === document.body || active === null) surfaceRef.current?.focus({ preventScroll: true });
  };

  const disabled = !online || !pair || busy;
  const count = countLabel(stageFor(progress, "pair"));

  const onKeyDown = (e: KeyboardEvent<HTMLDivElement>) => {
    if (isTypingTarget(e.target) || e.altKey || characterShortcutBlocked(e)) return;
    const key = e.key.length === 1 ? e.key.toLowerCase() : e.key;
    if ((e.metaKey || e.ctrlKey) && key === "z") {
      e.preventDefault();
      if (model.canUndo && online) model.undo();
      return;
    }
    if (e.metaKey || e.ctrlKey) return;
    if (key === "u") {
      e.preventDefault();
      if (model.canUndo && online) model.undo();
      return;
    }
    const outcome = KEY_OUTCOME[key];
    if (outcome) {
      e.preventDefault();
      if (!disabled) model.choose(outcome);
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
        title="Couldn't load the next pair."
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
      <EmptyState level={1} title="There are no more pairs to compare right now." action={exhaustedAction}>
        Your choices are saved, and your recommendations draw on all of them.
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
        aria-label="Compare two pieces"
        aria-describedby={pairHelpId}
        onKeyDown={onKeyDown}
        className="pair-surface flex w-full flex-col items-center outline-none"
        data-testid="pair-chooser"
      >
        <p id={pairHelpId} className="sr-only">
          Left arrow or 1: prefer the first piece. Right arrow or 2: prefer the second. B: I like both. N:
          neither is for me. U: undo.
        </p>
        <h1 className="pair-prompt px-2 text-center text-h2 font-medium text-ink">Which do you prefer?</h1>
        <p className="mt-1 hidden h-[1.125rem] text-center text-caption text-ink-3 sm:block" data-testid="pair-count">
          {count}
        </p>

        <div className="relative mt-4 w-full max-w-[864px] sm:mt-8">
          <AnimatePresence mode="wait" initial={false} onExitComplete={keepFocus}>
            {pair ? (
              <motion.div
                key={`${pair[0].item.id}|${pair[1].item.id}`}
                className="grid grid-cols-2 items-start justify-items-center gap-4 sm:gap-8 lg:gap-16"
                initial={reduced ? false : { opacity: 0 }}
                animate={{ opacity: 1, transition: { duration: reduced ? 0 : DURATION.base, ease: EASE_STANDARD } }}
                exit={{ opacity: 0, transition: { duration: reduced ? 0 : DURATION.base * 0.75, ease: EASE_EXIT } }}
                data-testid="pair"
              >
                <PairSide
                  item={pair[0]}
                  side="left"
                  hint="1"
                  pair={pair}
                  choice={choice}
                  disabled={disabled}
                  onChoose={() => model.choose("left")}
                />
                <PairSide
                  item={pair[1]}
                  side="right"
                  hint="2"
                  pair={pair}
                  choice={choice}
                  disabled={disabled}
                  onChoose={() => model.choose("right")}
                />
              </motion.div>
            ) : (
              <motion.div key="skeleton" className="grid grid-cols-2 justify-items-center gap-4 sm:gap-8 lg:gap-16">
                <SkeletonPlinth className="w-full max-w-[400px]" />
                <SkeletonPlinth className="w-full max-w-[400px]" />
              </motion.div>
            )}
          </AnimatePresence>
        </div>

        <div
          data-bottom-bar
          className={cn(
            "fixed inset-x-0 bottom-0 z-10 grid grid-cols-[3.5rem_1fr_1fr] gap-2 bg-wall/95 px-5 pt-3 pb-safe backdrop-blur-sm",
            "sm:static sm:mt-8 sm:flex sm:flex-wrap sm:justify-center sm:gap-3 sm:bg-transparent sm:p-0 sm:backdrop-blur-none",
          )}
        >
          <div className="contents sm:order-last sm:flex sm:basis-full sm:justify-center sm:pt-1">
            <Button
              variant="ghost"
              className="h-14 flex-col gap-0.5 px-0 text-caption sm:h-8 sm:flex-row sm:gap-2 sm:px-3 sm:text-label"
              disabled={!model.canUndo || !online}
              onClick={model.undo}
            >
              <Undo2 aria-hidden="true" strokeWidth={1.5} />
              Undo
              <Kbd>U</Kbd>
            </Button>
          </div>
          <Button
            variant="outline"
            className={cn("h-14 sm:h-11", choice === "both" && "border-verdigris bg-verdigris-wash text-verdigris-press")}
            aria-disabled={disabled || undefined}
            aria-pressed={choice === "both"}
            onClick={() => !disabled && model.choose("both")}
          >
            I like both
            <Kbd>B</Kbd>
          </Button>
          <Button
            variant="outline"
            className={cn("h-14 sm:h-11", choice === "neither" && "bg-shelf text-ink")}
            aria-disabled={disabled || undefined}
            aria-pressed={choice === "neither"}
            onClick={() => !disabled && model.choose("neither")}
          >
            Neither is for me
            <Kbd>N</Kbd>
          </Button>
        </div>
      </div>
      <LiveRegion message={model.announcement.message} nonce={model.announcement.nonce} />
    </div>
  );
}

function PairSide({
  item,
  side,
  hint,
  choice,
  disabled,
  onChoose,
}: {
  item: SelectedItem;
  side: "left" | "right";
  hint: string;
  pair: Pair;
  choice: PairOutcome | null;
  disabled: boolean;
  onChoose: () => void;
}) {
  const chosen = choice === side || choice === "both";
  const dimmed = choice === "neither" || (choice !== null && !chosen);
  const objectBox = objectPx(item.item, PAIR_OBJECT_CAP_PX);
  return (
    // Side by side at every width (DESIGN.md 9.4, 10): two ~160px plinths on a phone (UX2-15).
    <div className="flex w-full min-w-0 flex-col" style={{ maxWidth: PAIR_PLINTH_PX }}>
      <button
        type="button"
        aria-label={`Prefer: ${item.item.title}`}
        aria-pressed={choice === side}
        aria-disabled={disabled || undefined}
        onClick={() => !disabled && onChoose()}
        data-testid={`pair-${side}`}
        data-item-id={item.item.id}
        className={cn(
          "focus-plinth relative block w-full rounded-plinth transition-opacity duration-(--duration-instant) aria-disabled:cursor-default",
          dimmed && "opacity-60",
          chosen && "ring-2 ring-verdigris ring-inset",
          "[@media(hover:hover)]:hover:ring-1 [@media(hover:hover)]:hover:ring-control-edge [@media(hover:hover)]:hover:ring-inset",
        )}
      >
        <Plinth item={item.item} sizes={`(max-width: 640px) 45vw, ${objectBox}px`} maxObjectPx={objectBox} selected={chosen} priority>
          {chosen && (
            <span
              aria-hidden="true"
              className="absolute top-3 right-3 inline-flex size-6 items-center justify-center rounded-full bg-verdigris text-plinth"
            >
              <Check className="size-4" strokeWidth={2} />
            </span>
          )}
        </Plinth>
      </button>
      <div className="mt-3 flex items-start justify-between gap-3 text-left">
        <div className="min-w-0">
          <p className="line-clamp-1 text-label font-medium text-ink sm:line-clamp-2" title={item.item.title}>
            {item.item.title}
          </p>
          <p className="mt-0.5 truncate text-caption text-ink-3">{categoryLabel(item.item.category)}</p>
        </div>
        <Kbd className="mt-0.5 shrink-0 text-ink-3">{hint}</Kbd>
      </div>
    </div>
  );
}
