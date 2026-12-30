"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { toast } from "sonner";

import { newIdempotencyKey, type SelectedItem, type Selection, type SessionApi, type StageProgressData } from "@/lib/api";
import { rememberItems } from "@/lib/item-cache";
import { stageComplete, stageFor } from "@/lib/progress";
import { asApiError, DEFAULT_RETRY_DELAYS_MS, terminalStatus, withRetry } from "@/lib/retry";

import { failureCopy } from "../deck/use-swipe-deck";

export const GRID_K = 9;
/**
 * "Pick any you love" (brief, DESIGN.md 9.5, ADR-0004): every tile of the 3x3 grid may be picked
 * (UX4-08; the earlier cap of 3 had no decision record). Grid evidence is normalised per grid
 * (MLR-05), so many picks do not outweigh a few.
 */
export const MAX_PICKS = 9;
const MAX_DWELL_MS = 3_600_000;

export type GridStatus = "loading" | "ready" | "error" | "exhausted" | "gone" | "full";

interface PendingRound {
  key: string;
  clientTs: string;
  shownIds: string[];
  pickedIds: string[];
  dwellMs: number;
  selectionId: string;
}

export interface UsePickGridOptions {
  api: SessionApi;
  onStageComplete?: (progress: StageProgressData) => void;
  retryDelaysMs?: readonly number[];
}

/** Stage 3 state: one 3x3 round at a time; a round is one `grid` event (picks may be empty). */
export function usePickGrid({ api, onStageComplete, retryDelaysMs = DEFAULT_RETRY_DELAYS_MS }: UsePickGridOptions) {
  const [status, setStatus] = useState<GridStatus>("loading");
  const [items, setItems] = useState<SelectedItem[]>([]);
  const [selectionId, setSelectionId] = useState("");
  const [picked, setPicked] = useState<string[]>([]);
  const [progress, setProgress] = useState<StageProgressData | null>(null);
  const [busy, setBusy] = useState(false);
  const [announcement, setAnnouncement] = useState({ message: "", nonce: 0 });
  const mounted = useRef(true);
  const shownAt = useRef(0);
  const initiallyComplete = useRef<boolean | null>(null);
  const fired = useRef(false);
  const retryRef = useRef<(round: PendingRound) => void>(() => {});

  const announce = useCallback((message: string) => setAnnouncement((a) => ({ message, nonce: a.nonce + 1 })), []);

  const show = useCallback(
    (selection: Selection) => {
      rememberItems(api.sessionId, selection.items.map((s) => s.item));
      setItems(selection.items);
      setSelectionId(selection.selection_id);
      setPicked([]);
      setProgress(selection.progress);
      shownAt.current = performance.now();
      setStatus(selection.items.length > 0 ? "ready" : "exhausted");
      if (initiallyComplete.current === null) initiallyComplete.current = stageComplete(stageFor(selection.progress, "grid"));
    },
    [api.sessionId],
  );

  const load = useCallback(async () => {
    setStatus("loading");
    try {
      const selection = await api.getNext("grid", GRID_K);
      if (mounted.current) show(selection);
    } catch (error) {
      if (mounted.current) setStatus(terminalStatus(error) ?? "error");
    }
  }, [api, show]);

  useEffect(() => {
    mounted.current = true;
    api
      .getNext("grid", GRID_K)
      .then((selection) => mounted.current && show(selection))
      .catch((error: unknown) => {
        if (mounted.current) setStatus(terminalStatus(error) ?? "error");
      });
    return () => {
      mounted.current = false;
      toast.dismiss("grid-failed");
    };
  }, [api, show]);

  useEffect(() => {
    const stage = stageFor(progress, "grid");
    if (!stage || initiallyComplete.current !== false || fired.current) return;
    if (stageComplete(stage) && progress) {
      fired.current = true;
      onStageComplete?.(progress);
    }
  }, [progress, onStageComplete]);

  const toggle = useCallback(
    (id: string) => {
      if (busy) return;
      if (picked.includes(id)) {
        setPicked(picked.filter((p) => p !== id));
        announce("Unpicked.");
        return;
      }
      if (picked.length >= MAX_PICKS) {
        announce(`Up to ${MAX_PICKS} picks. Unpick one to change.`);
        return;
      }
      setPicked([...picked, id]);
      announce(`Picked. ${picked.length + 1} picked.`);
    },
    [announce, busy, picked],
  );

  const send = useCallback(
    async (round: PendingRound) => {
      setBusy(true);
      try {
        const result = await withRetry(
          () =>
            api.postEvent(
              { kind: "grid", shown_ids: round.shownIds, picked_ids: round.pickedIds, dwell_ms: round.dwellMs },
              { idempotencyKey: round.key, clientTs: round.clientTs, selectionId: round.selectionId, nextMode: "grid", nextK: GRID_K },
            ),
          retryDelaysMs,
        );
        if (!mounted.current) return;
        const n = round.pickedIds.length;
        announce(n === 0 ? "None of these. Here is a new round." : `Saved ${n} ${n === 1 ? "pick" : "picks"}. Here is a new round.`);
        if (result.next) show(result.next);
        else await load();
      } catch (error) {
        if (!mounted.current) return;
        const err = asApiError(error);
        const terminal = terminalStatus(err);
        if (terminal) return setStatus(terminal);
        announce("Those picks didn't save. Your selection is still here.");
        toast(failureCopy(err, "reaction").replace("That reaction", "Those picks"), {
          id: "grid-failed",
          action:
            err.kind === "conflict"
              ? { label: "Reload", onClick: () => window.location.reload() }
              : { label: "Try again", onClick: () => retryRef.current(round) },
        });
      } finally {
        if (mounted.current) setBusy(false);
      }
    },
    [announce, api, load, retryDelaysMs, show],
  );

  useEffect(() => {
    retryRef.current = (round) => void send(round);
  }, [send]);

  /** Submit this round; `none` sends an empty pick list ("None of these"). */
  const submit = useCallback(
    (none = false) => {
      if (busy || status !== "ready") return;
      const shown = items.map((s) => s.item.id);
      const pickedIds = none ? [] : shown.filter((id) => picked.includes(id));
      void send({
        key: newIdempotencyKey(),
        clientTs: new Date().toISOString(),
        shownIds: shown,
        pickedIds,
        dwellMs: Math.min(MAX_DWELL_MS, Math.max(0, Math.round(performance.now() - shownAt.current))),
        selectionId,
      });
    },
    [busy, items, picked, selectionId, send, status],
  );

  return { status, items, picked, progress, busy, announcement, toggle, submit, reload: () => void load() };
}
