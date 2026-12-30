"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { toast } from "sonner";

import {
  newIdempotencyKey,
  type PairOutcome,
  type SelectedItem,
  type Selection,
  type SessionApi,
  type StageProgressData,
} from "@/lib/api";
import { rememberItems } from "@/lib/item-cache";
import { adjustCompleted, stageComplete, stageFor } from "@/lib/progress";
import { asApiError, DEFAULT_RETRY_DELAYS_MS, terminalStatus, withRetry } from "@/lib/retry";

import { failureCopy } from "../deck/use-swipe-deck";

/** Pairs per request: the API counts `k` in pairs for `pair` mode (1..3). */
export const PAIR_K = 1;
/** Hold so the person sees what they chose before the next pair (DESIGN.md 8.3). */
export const PAIR_HOLD_MS = 240;
const MAX_DWELL_MS = 3_600_000;

export type PairStatus = "loading" | "ready" | "error" | "exhausted" | "gone" | "full";
export type Pair = readonly [SelectedItem, SelectedItem];

export interface PairEntry {
  key: string;
  pair: Pair;
  outcome: PairOutcome;
  dwellMs: number;
  clientTs: string;
  selectionId: string;
  seq: number | null;
}

export const OUTCOME_WORDS: Record<PairOutcome, string> = {
  left: "Preferred the left piece",
  right: "Preferred the right piece",
  both: "You like both",
  neither: "Neither is for you",
};

function firstPair(selection: Selection): Pair | null {
  const [a, b] = selection.items;
  return a && b ? [a, b] : null;
}

const sleep = (ms: number) => new Promise<void>((r) => setTimeout(r, ms));

export interface UsePairChooserOptions {
  api: SessionApi;
  onStageComplete?: (progress: StageProgressData) => void;
  retryDelaysMs?: readonly number[];
  holdMs?: number;
}

/**
 * Stage 2 state: one pair at a time, chosen by the strategy (max expected information gain for
 * B). Each choice posts a `pair` event and receives the next pair in the same round trip
 * (`next_mode=pair`), so the next question always reflects the latest answer.
 */
export function usePairChooser({
  api,
  onStageComplete,
  retryDelaysMs = DEFAULT_RETRY_DELAYS_MS,
  holdMs = PAIR_HOLD_MS,
}: UsePairChooserOptions) {
  const [status, setStatus] = useState<PairStatus>("loading");
  const [pair, setPair] = useState<Pair | null>(null);
  const [selectionId, setSelectionId] = useState<string>("");
  const [progress, setProgress] = useState<StageProgressData | null>(null);
  const [choice, setChoice] = useState<PairOutcome | null>(null);
  const [history, setHistory] = useState<PairEntry[]>([]);
  const [busy, setBusy] = useState(false);
  const [announcement, setAnnouncement] = useState({ message: "", nonce: 0 });

  const mounted = useRef(true);
  const shownAt = useRef(0);
  const initiallyComplete = useRef<boolean | null>(null);
  const fired = useRef(false);
  const retryRef = useRef<(entry: PairEntry) => void>(() => {});

  const announce = useCallback((message: string) => setAnnouncement((a) => ({ message, nonce: a.nonce + 1 })), []);

  const show = useCallback((selection: Selection) => {
    rememberItems(api.sessionId, selection.items.map((s) => s.item));
    const next = firstPair(selection);
    setProgress(selection.progress);
    setSelectionId(selection.selection_id);
    setPair(next);
    setChoice(null);
    shownAt.current = performance.now();
    setStatus(next ? "ready" : "exhausted");
    if (initiallyComplete.current === null) initiallyComplete.current = stageComplete(stageFor(selection.progress, "pair"));
    return next;
  }, [api.sessionId]);

  const load = useCallback(async () => {
    setStatus("loading");
    try {
      const selection = await api.getNext("pair", PAIR_K);
      if (mounted.current) show(selection);
    } catch (error) {
      if (!mounted.current) return;
      setStatus(terminalStatus(error) ?? "error");
    }
  }, [api, show]);

  useEffect(() => {
    mounted.current = true;
    api
      .getNext("pair", PAIR_K)
      .then((selection) => mounted.current && show(selection))
      .catch((error: unknown) => {
        if (mounted.current) setStatus(terminalStatus(error) ?? "error");
      });
    return () => {
      mounted.current = false;
      toast.dismiss("pair-failed");
    };
  }, [api, show]);

  // Fire once when this visit completes the stage (server-confirmed progress).
  useEffect(() => {
    const stage = stageFor(progress, "pair");
    if (!stage || initiallyComplete.current !== false || fired.current) return;
    if (stageComplete(stage) && progress) {
      fired.current = true;
      onStageComplete?.(progress);
    }
  }, [progress, onStageComplete]);

  const send = useCallback(
    async (entry: PairEntry) => {
      setBusy(true);
      setChoice(entry.outcome);
      const [left, right] = entry.pair;
      try {
        const [result] = await Promise.all([
          withRetry(
            () =>
              api.postEvent(
                { kind: "pair", left_id: left.item.id, right_id: right.item.id, outcome: entry.outcome, dwell_ms: entry.dwellMs },
                { idempotencyKey: entry.key, clientTs: entry.clientTs, selectionId: entry.selectionId, nextMode: "pair", nextK: PAIR_K },
              ),
            retryDelaysMs,
          ),
          sleep(holdMs),
        ]);
        if (!mounted.current) return;
        setHistory((h) => [...h, { ...entry, seq: result.seq }]);
        let shown: Pair | null;
        if (result.next) shown = show(result.next);
        else {
          setProgress((p) => adjustCompleted(p, "pair", 1));
          const selection = await api.getNext("pair", PAIR_K);
          if (!mounted.current) return;
          shown = show(selection);
        }
        const stage = stageFor(result.next?.progress ?? null, "pair");
        const count = stage ? ` ${stage.completed} of about ${stage.target}.` : "";
        announce(
          `${OUTCOME_WORDS[entry.outcome]}.${shown ? ` Next: ${shown[0].item.title}, or ${shown[1].item.title}.` : ""}${count}`,
        );
      } catch (error) {
        if (!mounted.current) return;
        const err = asApiError(error);
        const terminal = terminalStatus(err);
        if (terminal) {
          setStatus(terminal);
          return;
        }
        setChoice(null);
        announce(`That choice didn't save. The same pair is still here.`);
        toast(failureCopy(err, "reaction").replace("That reaction", "That choice"), {
          id: "pair-failed",
          action:
            err.kind === "conflict"
              ? { label: "Reload", onClick: () => window.location.reload() }
              : { label: "Try again", onClick: () => retryRef.current(entry) },
        });
      } finally {
        if (mounted.current) setBusy(false);
      }
    },
    [announce, api, holdMs, retryDelaysMs, show],
  );

  useEffect(() => {
    retryRef.current = (entry) => void send(entry);
  }, [send]);

  const choose = useCallback(
    (outcome: PairOutcome) => {
      if (busy || !pair || status !== "ready") return;
      const dwellMs = Math.min(MAX_DWELL_MS, Math.max(0, Math.round(performance.now() - shownAt.current)));
      void send({
        key: newIdempotencyKey(),
        pair,
        outcome,
        dwellMs,
        clientTs: new Date().toISOString(),
        selectionId,
        seq: null,
      });
    },
    [busy, pair, selectionId, send, status],
  );

  const undo = useCallback(async () => {
    const entry = history[history.length - 1];
    if (!entry || entry.seq === null || busy) return;
    setBusy(true);
    try {
      await withRetry(() => api.editProfile([{ kind: "undo", target_seq: entry.seq! }], `undo-${entry.key}`), retryDelaysMs);
      if (!mounted.current) return;
      setHistory((h) => h.slice(0, -1));
      setPair(entry.pair);
      setChoice(null);
      setStatus("ready");
      shownAt.current = performance.now();
      announce(`Undone. Back to ${entry.pair[0].item.title}, or ${entry.pair[1].item.title}.`);
      const session = await api.getSession().catch(() => null);
      if (session && mounted.current) setProgress(session.progress);
    } catch (error) {
      if (!mounted.current) return;
      const err = asApiError(error);
      const terminal = terminalStatus(err);
      if (terminal) {
        setStatus(terminal);
        return;
      }
      announce("Undo didn't save.");
      toast(failureCopy(err, "undo"), { id: "pair-failed" });
    } finally {
      if (mounted.current) setBusy(false);
    }
  }, [announce, api, busy, history, retryDelaysMs]);

  const last = history[history.length - 1];
  return {
    status,
    pair,
    progress,
    choice,
    busy,
    canUndo: !busy && last !== undefined && last.seq !== null,
    announcement,
    choose,
    undo: () => void undo(),
    reload: () => void load(),
  };
}
