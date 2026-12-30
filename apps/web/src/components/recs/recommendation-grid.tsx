"use client";

import { motion } from "framer-motion";
import { RefreshCw } from "lucide-react";
import { useCallback, useEffect, useRef, useState, type KeyboardEvent } from "react";

import { newIdempotencyKey, type FeedVerdict, type Recommendations, type SessionApi } from "@/lib/api";
import { rememberItems } from "@/lib/item-cache";
import { asApiError, terminalStatus, withBusyRetry } from "@/lib/retry";

import { LiveRegion } from "../live-region";
import { DURATION, EASE_STANDARD, useMotionPrefs } from "../motion-prefs";
import { SkeletonPlinth } from "../plinth";
import { EmptyState, ErrorPanel } from "../states/error-panel";
import { SessionFullPanel } from "../states/session-full";
import { Button } from "../ui/button";
import { RecommendationCard } from "./recommendation-card";

export const PAGE_SIZE = 12;
const MAX_N = 100;
/** Reactions after which the list offers a refresh (DESIGN.md 9.7). */
export const REFRESH_AFTER = 3;
const SURPRISE_EXPLORATION = 0.8;

type Load =
  | { state: "loading" }
  | { state: "ready"; recs: Recommendations; version: number }
  | { state: "error"; gone: boolean; full: boolean; rateLimited: boolean };

function errorLoad(error: unknown): Load {
  const terminal = terminalStatus(error);
  return { state: "error", gone: terminal === "gone", full: terminal === "full", rateLimited: asApiError(error).kind === "rate-limited" };
}

/** Columns per breakpoint, for arrow-key movement in the roving tabindex. */
function columns(): number {
  if (typeof window === "undefined") return 4;
  if (window.matchMedia("(min-width: 1024px)").matches) return 4;
  if (window.matchMedia("(min-width: 640px)").matches) return 3;
  return 2;
}

export interface RecommendationGridProps {
  api: SessionApi;
  goneAction?: React.ReactNode;
  /** Called once, after the first page has rendered (the page moves focus to its heading). */
  onReady?: (count: number) => void;
  /** Called after the server accepted a reaction on a card (the page's live count, review N2). */
  onReaction?: (verdict: FeedVerdict) => void;
  /** How a busy wait sleeps before the retry (tests pass an instant one). */
  busyWait?: (ms: number) => Promise<void>;
}

/**
 * Reading recommendations is safe to repeat, so a busy API (429 with `Retry-After`, or 503) is
 * waited out once before the error panel shows (Phase 5 verification P5V-02: the page's first
 * load right after a burst of requests from the same client hit the per-client rate bucket).
 */
const BUSY_RETRIES = 1;

export function RecommendationGrid({ api, goneAction, onReady, onReaction, busyWait }: RecommendationGridProps) {
  const { reduced } = useMotionPrefs();
  const [n, setN] = useState(PAGE_SIZE);
  const [load, setLoad] = useState<Load>({ state: "loading" });
  const [reactions, setReactions] = useState(0);
  const [active, setActive] = useState(0);
  const [announcement, setAnnouncement] = useState({ message: "", nonce: 0 });
  const [busy, setBusy] = useState(false);
  const tiles = useRef<(HTMLElement | null)[]>([]);
  const version = useRef(0);

  const fetchRecs = useCallback(
    async (count: number, announce: boolean) => {
      setBusy(true);
      try {
        const recs = await withBusyRetry(() => api.getRecommendations(count), BUSY_RETRIES, busyWait);
        rememberItems(api.sessionId, recs.items.map((r) => r.item));
        version.current += 1;
        setLoad({ state: "ready", recs, version: version.current });
        setReactions(0);
        if (announce) setAnnouncement((a) => ({ message: "Recommendations updated.", nonce: a.nonce + 1 }));
      } catch (error) {
        setLoad(errorLoad(error));
      } finally {
        setBusy(false);
      }
    },
    [api, busyWait],
  );

  useEffect(() => {
    // Initial load; later loads are triggered by the buttons below.
    let cancelled = false;
    withBusyRetry(() => api.getRecommendations(PAGE_SIZE), BUSY_RETRIES, busyWait)
      .then((recs) => {
        if (cancelled) return;
        rememberItems(api.sessionId, recs.items.map((r) => r.item));
        version.current += 1;
        setLoad({ state: "ready", recs, version: version.current });
        const count = recs.items.length;
        setAnnouncement((a) => ({
          message: count > 0 ? `Recommendations ready, ${count} pieces.` : "No recommendations right now.",
          nonce: a.nonce + 1,
        }));
      })
      .catch((error: unknown) => {
        if (!cancelled) setLoad(errorLoad(error));
      });
    return () => {
      cancelled = true;
    };
  }, [api, busyWait]);

  const readyFired = useRef(false);
  const firstCount = load.state === "ready" && load.version === 1 ? load.recs.items.length : null;
  useEffect(() => {
    if (firstCount === null || readyFired.current) return;
    readyFired.current = true;
    onReady?.(firstCount);
  }, [firstCount, onReady]);

  const showSurprises = async () => {
    setBusy(true);
    try {
      await api.editProfile([{ kind: "set_exploration", value: SURPRISE_EXPLORATION }], newIdempotencyKey());
    } catch {
      // Fall through: the refetch below shows the current list or the error panel.
    }
    await fetchRecs(n, true);
  };

  const onGridKeyDown = (e: KeyboardEvent<HTMLUListElement>) => {
    const target = e.target as HTMLElement;
    if (!target.hasAttribute("data-rec-tile")) return;
    const count = load.state === "ready" ? load.recs.items.length : 0;
    const cols = columns();
    const step: Record<string, number> = { ArrowRight: 1, ArrowLeft: -1, ArrowDown: cols, ArrowUp: -cols };
    const delta = step[e.key];
    if (delta === undefined || count === 0) return;
    e.preventDefault();
    const next = Math.max(0, Math.min(count - 1, active + delta));
    setActive(next);
    tiles.current[next]?.focus();
  };

  if (load.state === "loading") {
    return (
      <ul className="grid grid-cols-2 gap-x-4 gap-y-10 sm:grid-cols-3 sm:gap-x-6 lg:grid-cols-4 lg:gap-x-8" aria-busy="true" aria-label="Loading recommendations">
        {Array.from({ length: 8 }, (_, i) => (
          <li key={i} className="flex flex-col gap-3">
            <SkeletonPlinth />
            <div className="h-4 w-3/4 rounded-control bg-shelf" />
            <div className="h-3 w-1/3 rounded-control bg-shelf" />
          </li>
        ))}
      </ul>
    );
  }

  if (load.state === "error") {
    if (load.full) return <SessionFullPanel sessionId={api.sessionId} />;
    if (load.gone) {
      return (
        <ErrorPanel title="That session isn't available any more." action={goneAction}>
          Start a new one; it only takes a minute.
        </ErrorPanel>
      );
    }
    return (
      <ErrorPanel
        title="Couldn't load your recommendations."
        action={
          <Button variant="outline" onClick={() => void fetchRecs(n, false)} disabled={busy}>
            Try again
          </Button>
        }
      >
        {load.rateLimited
          ? "Too many requests in a short time. Wait a few seconds, then try again. Your progress is saved."
          : "The server didn't respond. Your progress is saved."}
      </ErrorPanel>
    );
  }

  const items = load.recs.items;

  if (items.length === 0) {
    return (
      <EmptyState
        title="You've seen everything that fits your profile right now."
        action={
          <Button onClick={() => void showSurprises()} disabled={busy}>
            Show me surprises
          </Button>
        }
      >
        Try moving the exploration slider toward surprises.
      </EmptyState>
    );
  }

  return (
    <div className="flex flex-col gap-10">
      {/*
        The "new suggestions" nudge floats over the page (fixed, out of flow), so it never pushes
        the grid down under the pointer (UX2-08; DESIGN.md 9.7). The status region is always
        mounted so screen readers hear its content when it appears.
      */}
      <div
        role="status"
        data-testid="refresh-nudge"
        className="pointer-events-none fixed inset-x-0 bottom-6 z-20 mx-auto flex w-fit max-w-[calc(100vw-2rem)] justify-center"
      >
        {reactions >= REFRESH_AFTER && (
          <div className="pointer-events-auto flex flex-wrap items-center gap-3 rounded-full bg-plinth px-4 py-2 text-label shadow-float ring-1 ring-hairline">
            <span>Your list has new suggestions.</span>
            <Button size="sm" variant="outline" onClick={() => void fetchRecs(n, true)} disabled={busy}>
              <RefreshCw aria-hidden="true" strokeWidth={1.5} />
              Refresh list
            </Button>
          </div>
        )}
      </div>
      <motion.ul
        key={load.version}
        initial={load.version > 1 ? { opacity: 0 } : false}
        animate={{ opacity: 1 }}
        transition={{ duration: reduced ? 0 : DURATION.slow, ease: EASE_STANDARD }}
        onKeyDown={onGridKeyDown}
        aria-label="Recommended pieces, in ranked order"
        className="grid grid-cols-2 gap-x-4 gap-y-10 sm:grid-cols-3 sm:gap-x-6 lg:grid-cols-4 lg:gap-x-8"
        data-testid="rec-grid"
      >
        {items.map((rec, i) => (
          <li key={rec.item.id}>
            <RecommendationCard
              rec={rec}
              api={api}
              tabIndex={i === active ? 0 : -1}
              onFocus={() => setActive(i)}
              onFeedback={(verdict) => {
                setReactions((r) => r + 1);
                onReaction?.(verdict);
              }}
              ref={(el) => {
                tiles.current[i] = el;
              }}
            />
          </li>
        ))}
      </motion.ul>
      {items.length >= n && n < MAX_N && (
        <div className="flex justify-center">
          <Button
            variant="outline"
            disabled={busy}
            onClick={() => {
              const next = Math.min(MAX_N, n + PAGE_SIZE);
              setN(next);
              void fetchRecs(next, true);
            }}
          >
            Show {Math.min(PAGE_SIZE, MAX_N - n)} more
          </Button>
        </div>
      )}
      <LiveRegion message={announcement.message} nonce={announcement.nonce} />
    </div>
  );
}
