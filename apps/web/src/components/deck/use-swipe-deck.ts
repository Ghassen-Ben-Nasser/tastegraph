"use client";

import { useCallback, useEffect, useMemo, useReducer, useRef, useState } from "react";
import { toast } from "sonner";

import {
  ApiError,
  newIdempotencyKey,
  type EventAccepted,
  type SelectedItem,
  type Selection,
  type SessionApi,
  type StageProgressData,
  type SwipeVerdict,
} from "@/lib/api";
import { rememberItems } from "@/lib/item-cache";
import { terminalStatus } from "@/lib/retry";
import { warmImage } from "@/lib/media";
import { adjustCompleted, stageComplete, stageFor } from "@/lib/progress";

import { cardSizes } from "./swipe-card";

/** Cards per selection: the current one plus two prefetched (API default for swipe is 3). */
export const SWIPE_K = 3;
/** Automatic retries (same Idempotency-Key) before a reaction is rolled back. */
const RETRY_DELAYS_MS = [400, 1200];
const MAX_DWELL_MS = 3_600_000;

export type DeckStatus = "loading" | "ready" | "error" | "exhausted" | "gone" | "full";

/**
 * One logical reaction. Everything that goes into the request body is fixed here, once, so a
 * retry (automatic or from the toast) resends the identical body under the same
 * Idempotency-Key and gets the server's replay instead of `422 idempotency-key-reused`.
 */
export interface DeckEntry {
  key: string;
  item: SelectedItem;
  verdict: SwipeVerdict;
  dwellMs: number;
  selectionId: string | undefined;
  clientTs: string;
  seq: number | null;
  status: "pending" | "accepted";
}

interface Motion {
  itemId: string;
  verdict: SwipeVerdict;
}

interface DeckState {
  status: DeckStatus;
  queue: SelectedItem[];
  history: DeckEntry[];
  serverProgress: StageProgressData | null;
  /** Reactions shown as counted but not yet confirmed by the server. */
  optimistic: number;
  exit: Motion | null;
  enter: Motion | null;
  selectionByItem: Record<string, string>;
  lastSelectionEmpty: boolean;
}

type Action =
  | { type: "loaded"; selection: Selection }
  | { type: "load-failed"; terminal: "gone" | "full" | null }
  | { type: "loading" }
  | { type: "commit"; entry: DeckEntry }
  | { type: "accepted"; key: string; result: EventAccepted }
  | { type: "rollback"; keys: string[] }
  | { type: "undo-local"; key: string; accepted: boolean }
  | { type: "undo-failed"; entry: DeckEntry }
  | { type: "progress"; progress: StageProgressData }
  | { type: "gone" }
  | { type: "full" };

const initialState: DeckState = {
  status: "loading",
  queue: [],
  history: [],
  serverProgress: null,
  optimistic: 0,
  exit: null,
  enter: null,
  selectionByItem: {},
  lastSelectionEmpty: false,
};

/** Keep the card on screen; refill everything behind it from the newest selection. */
function mergeSelection(state: DeckState, selection: Selection): DeckState {
  const reacted = new Set(state.history.map((e) => e.item.item.id));
  const top = state.queue[0];
  const keep = top ? [top] : [];
  const seen = new Set(keep.map((s) => s.item.id));
  const fresh = selection.items.filter((s) => !reacted.has(s.item.id) && !seen.has(s.item.id));
  const selectionByItem = { ...state.selectionByItem };
  for (const s of selection.items) selectionByItem[s.item.id] = selection.selection_id;
  const queue = [...keep, ...fresh];
  return {
    ...state,
    queue,
    selectionByItem,
    serverProgress: selection.progress,
    lastSelectionEmpty: selection.items.length === 0,
    status: queue.length === 0 && state.optimistic === 0 ? "exhausted" : "ready",
  };
}

function reducer(state: DeckState, action: Action): DeckState {
  switch (action.type) {
    case "loading":
      return { ...state, status: "loading" };
    case "loaded":
      return mergeSelection(state, action.selection);
    case "load-failed":
      return { ...state, status: action.terminal ?? (state.queue.length > 0 ? state.status : "error") };
    case "gone":
      return { ...state, status: "gone" };
    case "full":
      return { ...state, status: "full" };
    case "commit": {
      const queue = state.queue.filter((s) => s.item.id !== action.entry.item.item.id);
      return {
        ...state,
        queue,
        history: [...state.history, action.entry],
        optimistic: state.optimistic + 1,
        exit: { itemId: action.entry.item.item.id, verdict: action.entry.verdict },
        enter: null,
      };
    }
    case "accepted": {
      // An entry missing from history was undone while its request was in flight; its undo is
      // queued, so the count must not include it.
      const undone = !state.history.some((e) => e.key === action.key);
      const history = state.history.map((e) =>
        e.key === action.key ? { ...e, seq: action.result.seq, status: "accepted" as const } : e,
      );
      const next = action.result.next ?? null;
      const base: DeckState = {
        ...state,
        history,
        optimistic: Math.max(0, state.optimistic - 1),
        serverProgress: next ? state.serverProgress : adjustCompleted(state.serverProgress, "swipe", 1),
      };
      if (!next) return base;
      const merged = mergeSelection(base, next);
      return undone ? { ...merged, serverProgress: adjustCompleted(next.progress, "swipe", -1) } : merged;
    }
    case "rollback": {
      const keys = new Set(action.keys);
      const back = state.history.filter((e) => keys.has(e.key));
      if (back.length === 0) return state;
      const backIds = new Set(back.map((e) => e.item.item.id));
      const first = back[0]!;
      return {
        ...state,
        history: state.history.filter((e) => !keys.has(e.key)),
        queue: [...back.map((e) => e.item), ...state.queue.filter((s) => !backIds.has(s.item.id))],
        optimistic: Math.max(0, state.optimistic - back.length),
        enter: { itemId: first.item.item.id, verdict: first.verdict },
        exit: null,
        status: "ready",
      };
    }
    case "undo-local": {
      const entry = state.history.find((e) => e.key === action.key);
      if (!entry) return state;
      return {
        ...state,
        history: state.history.filter((e) => e.key !== action.key),
        queue: [entry.item, ...state.queue.filter((s) => s.item.id !== entry.item.item.id)],
        optimistic: action.accepted ? state.optimistic : Math.max(0, state.optimistic - 1),
        serverProgress: action.accepted ? adjustCompleted(state.serverProgress, "swipe", -1) : state.serverProgress,
        enter: { itemId: entry.item.item.id, verdict: entry.verdict },
        exit: null,
        status: "ready",
      };
    }
    case "undo-failed": {
      const id = action.entry.item.item.id;
      return {
        ...state,
        history: [...state.history, action.entry],
        queue: state.queue.filter((s) => s.item.id !== id),
        serverProgress: adjustCompleted(state.serverProgress, "swipe", 1),
        exit: { itemId: id, verdict: action.entry.verdict },
        enter: null,
      };
    }
    case "progress":
      return { ...state, serverProgress: action.progress };
  }
}

type Job = { kind: "event"; entry: DeckEntry } | { kind: "undo"; entry: DeckEntry };

const sleep = (ms: number) => new Promise<void>((resolve) => setTimeout(resolve, ms));

/** Toast copy per failure kind; only a network failure is described as a dropped connection. */
export function failureCopy(error: ApiError, what: "reaction" | "undo"): string {
  if (error.kind === "rate-limited") return "Too many requests in a short time. Wait a few seconds, then try again.";
  if (error.kind === "conflict") return "This session changed in another tab. Reload to see the latest.";
  const subject = what === "reaction" ? "That reaction didn't save." : "Undo didn't save.";
  if (error.kind === "unsupported") {
    return what === "undo" ? "Undo isn't available on this server yet." : `${subject} The server doesn't support it yet.`;
  }
  if (error.kind === "network") return `${subject} The connection dropped. Try again.`;
  if (error.kind === "server") return `${subject} The server had a problem. Try again.`;
  return `${subject} The server didn't accept it.`;
}

/** Toast ids owned by the deck (dismissed when the deck unmounts, e.g. on route change). */
export const DECK_TOAST_IDS = ["reaction-failed", "undo-failed"] as const;

const VERDICT_WORD: Record<SwipeVerdict, string> = { like: "Liked", dislike: "Not for me", skip: "Not sure" };

export interface UseSwipeDeckOptions {
  api: SessionApi;
  /** Called once when this visit completes the swipe stage (server-confirmed). */
  onStageComplete?: (progress: StageProgressData) => void;
  /** Override for tests. */
  retryDelaysMs?: readonly number[];
}

export function useSwipeDeck({ api, onStageComplete, retryDelaysMs = RETRY_DELAYS_MS }: UseSwipeDeckOptions) {
  const [state, dispatch] = useReducer(reducer, initialState);
  const [announcement, setAnnouncement] = useState({ message: "", nonce: 0 });

  const stateRef = useRef(state);
  useEffect(() => {
    stateRef.current = state;
  });

  const jobs = useRef<Job[]>([]);
  const running = useRef(false);
  const seqByKey = useRef(new Map<string, number>());
  const dwellStart = useRef(new Map<string, number>());
  const loadedAt = useRef(new Map<string, number>());
  const initiallyComplete = useRef<boolean | null>(null);
  const completedFired = useRef(false);
  const mounted = useRef(true);
  const workerRef = useRef<() => Promise<void>>(async () => {});
  const retryRef = useRef<(entry: DeckEntry) => void>(() => {});
  const undoRef = useRef<() => void>(() => {});

  const announce = useCallback((message: string) => {
    setAnnouncement((a) => ({ message, nonce: a.nonce + 1 }));
  }, []);

  const handleGone = useCallback(() => {
    jobs.current = [];
    dispatch({ type: "gone" });
  }, []);

  /** The session hit its event cap: stop sending, never retry (SEC-P2-02). */
  const handleFull = useCallback(() => {
    jobs.current = [];
    dispatch({ type: "full" });
  }, []);

  const load = useCallback(async () => {
    dispatch({ type: "loading" });
    try {
      const selection = await api.getNext("swipe", SWIPE_K);
      if (!mounted.current) return;
      rememberItems(api.sessionId, selection.items.map((s) => s.item));
      dispatch({ type: "loaded", selection });
    } catch (error) {
      if (!mounted.current) return;
      dispatch({ type: "load-failed", terminal: terminalStatus(error) });
    }
  }, [api]);

  useEffect(() => {
    mounted.current = true;
    void load();
    return () => {
      mounted.current = false;
      // A failure toast belongs to this deck; it must not follow the user to the next page.
      for (const id of DECK_TOAST_IDS) toast.dismiss(id);
    };
  }, [load]);

  /** Run one request with automatic retries for transient failures. */
  const withRetry = useCallback(
    async <T,>(fn: () => Promise<T>): Promise<T> => {
      for (let attempt = 0; ; attempt++) {
        try {
          return await fn();
        } catch (error) {
          const delay = retryDelaysMs[attempt];
          if (error instanceof ApiError && error.retryable && delay !== undefined) {
            await sleep(delay);
            continue;
          }
          throw error;
        }
      }
    },
    [retryDelaysMs],
  );

  const runEvent = useCallback(
    async (entry: DeckEntry) => {
      try {
        const result = await withRetry(() =>
          api.postEvent(
            { kind: "swipe", item_id: entry.item.item.id, verdict: entry.verdict, dwell_ms: entry.dwellMs },
            {
              idempotencyKey: entry.key,
              clientTs: entry.clientTs,
              selectionId: entry.selectionId,
              nextMode: "swipe",
              nextK: SWIPE_K,
            },
          ),
        );
        if (!mounted.current) return;
        seqByKey.current.set(entry.key, result.seq);
        if (result.next) rememberItems(api.sessionId, result.next.items.map((s) => s.item));
        dispatch({ type: "accepted", key: entry.key, result });
        if (!result.next && stateRef.current.queue.length < 2) void load();
      } catch (error) {
        if (!mounted.current) return;
        const err = error instanceof ApiError ? error : new ApiError("network", null, null);
        if (err.sessionGone) return handleGone();
        if (err.sessionFull) return handleFull();
        // Roll back this reaction and every later one that has not been sent yet.
        const later = jobs.current.filter((j) => j.kind === "event").map((j) => j.entry.key);
        jobs.current = jobs.current.filter((j) => j.kind !== "event");
        dispatch({ type: "rollback", keys: [entry.key, ...later] });
        announce(`${VERDICT_WORD[entry.verdict]} didn't save. ${entry.item.item.title} is back.`);
        toast(failureCopy(err, "reaction"), {
          id: "reaction-failed",
          action:
            err.kind === "conflict"
              ? { label: "Reload", onClick: () => window.location.reload() }
              : { label: "Try again", onClick: () => retryRef.current(entry) },
        });
      }
    },
    [announce, api, handleFull, handleGone, load, withRetry],
  );

  const runUndo = useCallback(
    async (entry: DeckEntry) => {
      const seq = seqByKey.current.get(entry.key);
      if (seq === undefined) return; // Never accepted; nothing to retract on the server.
      try {
        await withRetry(() => api.editProfile([{ kind: "undo", target_seq: seq }], `undo-${entry.key}`));
        seqByKey.current.delete(entry.key);
        const session = await api.getSession().catch(() => null);
        if (session && mounted.current) dispatch({ type: "progress", progress: session.progress });
      } catch (error) {
        if (!mounted.current) return;
        const err = error instanceof ApiError ? error : new ApiError("network", null, null);
        if (err.sessionGone) return handleGone();
        if (err.sessionFull) return handleFull();
        dispatch({ type: "undo-failed", entry });
        announce(`Undo didn't save. ${entry.item.item.title} stays ${VERDICT_WORD[entry.verdict].toLowerCase()}.`);
        toast(failureCopy(err, "undo"), {
          id: "undo-failed",
          ...(err.retryable || err.kind === "rate-limited"
            ? { action: { label: "Try again", onClick: () => undoRef.current() } }
            : {}),
        });
      }
    },
    [announce, api, handleFull, handleGone, withRetry],
  );

  const inFlight = useRef<Job | null>(null);
  const idle = useRef<Promise<void>>(Promise.resolve());

  useEffect(() => {
    workerRef.current = async () => {
      if (running.current) return;
      running.current = true;
      let done: () => void = () => {};
      idle.current = new Promise<void>((resolve) => (done = resolve));
      try {
        while (jobs.current.length > 0 && mounted.current) {
          const job = jobs.current.shift()!;
          inFlight.current = job;
          if (job.kind === "event") await runEvent(job.entry);
          else await runUndo(job.entry);
          inFlight.current = null;
        }
      } finally {
        running.current = false;
        done();
      }
    };
  }, [runEvent, runUndo]);

  const enqueue = useCallback((job: Job) => {
    jobs.current.push(job);
    void workerRef.current();
  }, []);

  const current = state.queue[0] ?? null;

  // Dwell starts when a card reaches the top, or when its image loads if that is later.
  useEffect(() => {
    if (current && !dwellStart.current.has(current.item.id)) {
      dwellStart.current.set(current.item.id, performance.now());
    }
  }, [current]);

  const markLoaded = useCallback((itemId: string) => {
    if (!loadedAt.current.has(itemId)) loadedAt.current.set(itemId, performance.now());
  }, []);

  const send = useCallback(
    (entry: DeckEntry, s: DeckState) => {
      dispatch({ type: "commit", entry });
      const nextItem = s.queue[1];
      const swipe = stageFor(s.serverProgress, "swipe");
      const count = swipe ? ` ${swipe.completed + s.optimistic + 1} of about ${swipe.target}.` : "";
      announce(`${VERDICT_WORD[entry.verdict]}.${nextItem ? ` Next: ${nextItem.item.title}.` : ""}${count}`);
      enqueue({ kind: "event", entry: { ...entry, seq: null, status: "pending" } });
    },
    [announce, enqueue],
  );

  const commit = useCallback(
    (verdict: SwipeVerdict) => {
      const s = stateRef.current;
      const top = s.queue[0];
      if (!top || s.status === "gone") return;
      const id = top.item.id;
      const start = Math.max(dwellStart.current.get(id) ?? performance.now(), loadedAt.current.get(id) ?? 0);
      const dwellMs = Math.min(MAX_DWELL_MS, Math.max(0, Math.round(performance.now() - start)));
      dwellStart.current.delete(id);
      send(
        {
          key: newIdempotencyKey(),
          item: top,
          verdict,
          dwellMs,
          selectionId: s.selectionByItem[id],
          clientTs: new Date().toISOString(),
          seq: null,
          status: "pending",
        },
        s,
      );
    },
    [send],
  );

  /** "Try again" from the toast: resend the rolled-back reaction exactly as it was first sent. */
  const retry = useCallback(
    (entry: DeckEntry) => {
      const s = stateRef.current;
      // Only while its card is still the one on top (the user may have moved on).
      if (s.status === "gone" || s.queue[0]?.item.id !== entry.item.item.id) return;
      dwellStart.current.delete(entry.item.item.id);
      send(entry, s);
    },
    [send],
  );

  const undo = useCallback(() => {
    const s = stateRef.current;
    const entry = s.history[s.history.length - 1];
    if (!entry) return;
    const queuedIndex = jobs.current.findIndex((j) => j.kind === "event" && j.entry.key === entry.key);
    if (queuedIndex >= 0) {
      // Not sent yet: cancel it locally, no request needed.
      jobs.current.splice(queuedIndex, 1);
      dispatch({ type: "undo-local", key: entry.key, accepted: false });
    } else if (inFlight.current?.kind === "event" && inFlight.current.entry.key === entry.key) {
      // Still being saved: undo once the server has assigned it a seq.
      dispatch({ type: "undo-local", key: entry.key, accepted: true });
      enqueue({ kind: "undo", entry });
    } else {
      dispatch({ type: "undo-local", key: entry.key, accepted: true });
      enqueue({ kind: "undo", entry });
    }
    announce(`Undone. ${entry.item.item.title} is back.`);
  }, [announce, enqueue]);

  useEffect(() => {
    retryRef.current = retry;
    undoRef.current = undo;
  }, [retry, undo]);

  // Warm the cards behind the visible pair (DESIGN.md 7: next 3 candidates), with the card's own
  // srcset and sizes so the later request is a cache hit (UX2-20).
  useEffect(() => {
    for (const s of state.queue.slice(1, 4)) warmImage(s.item, cardSizes(s.item));
  }, [state.queue]);

  const progress = useMemo(
    () => adjustCompleted(state.serverProgress, "swipe", state.optimistic),
    [state.serverProgress, state.optimistic],
  );

  // Fire once when this visit finishes the stage, after the server confirmed every reaction.
  useEffect(() => {
    const server = stageFor(state.serverProgress, "swipe");
    if (!server) return;
    if (initiallyComplete.current === null) {
      initiallyComplete.current = stageComplete(server);
      return;
    }
    if (initiallyComplete.current || completedFired.current) return;
    if (state.optimistic === 0 && stageComplete(server) && state.serverProgress) {
      completedFired.current = true;
      onStageComplete?.(state.serverProgress);
    }
  }, [state.serverProgress, state.optimistic, onStageComplete]);

  return {
    status: state.status,
    current,
    behind: state.queue[1] ?? null,
    queue: state.queue,
    progress,
    canUndo: state.history.length > 0,
    exit: state.exit,
    enter: state.enter,
    announcement,
    react: commit,
    undo,
    reload: load,
    markLoaded,
    /** Resolves when every queued request has finished (tests, navigation). */
    settled: () => idle.current,
  };
}

export type SwipeDeckModel = ReturnType<typeof useSwipeDeck>;
