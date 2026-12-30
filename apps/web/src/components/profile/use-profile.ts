"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { toast } from "sonner";

import { ApiError, newIdempotencyKey, type ProfileEdit, type SessionApi, type TasteProfile } from "@/lib/api";
import { asApiError, DEFAULT_RETRY_DELAYS_MS, withBusyRetry, withRetry } from "@/lib/retry";
import { subscribeStrategySwitched } from "@/lib/session-events";

export type ProfileStatus = "loading" | "ready" | "error" | "gone";

export interface AppliedEdit {
  /** Words for the undo button and announcements ("Muted warm wood"). */
  label: string;
  seqs: number[];
}

/**
 * Apply edits to a local copy of the profile so the screen answers within a frame (DESIGN.md
 * 2.4). The server's response replaces it; `undo` has no local model and waits for the server.
 */
export function applyLocal(profile: TasteProfile, edits: readonly ProfileEdit[]): TasteProfile {
  let p = profile;
  for (const edit of edits) {
    switch (edit.kind) {
      case "mute_facet":
      case "unmute_facet": {
        const muted = edit.kind === "mute_facet";
        p = { ...p, facets: p.facets.map((f) => (f.id === edit.facet_id ? { ...f, muted } : f)) };
        break;
      }
      case "boost_facet":
        p = { ...p, facets: p.facets.map((f) => (f.id === edit.facet_id ? { ...f, boost: f.boost * edit.factor } : f)) };
        break;
      case "set_exploration":
        p = { ...p, exploration: edit.value };
        break;
      case "remove_item":
        p = {
          ...p,
          reactions: p.reactions.filter((r) => r.item_id !== edit.item_id),
          removed_item_ids: [...new Set([...p.removed_item_ids, edit.item_id])],
          facets: p.facets.map((f) => ({
            ...f,
            representative_items: f.representative_items.filter((i) => i.id !== edit.item_id),
          })),
        };
        break;
      case "undo":
        break;
    }
  }
  return p;
}

function failureText(error: ApiError, label: string): string {
  if (error.kind === "session-full") return `${label} didn't save. This session has reached its limit; start a new one to keep editing.`;
  if (error.kind === "rate-limited") return "Too many requests in a short time. Wait a few seconds, then try again.";
  if (error.kind === "conflict") return "This session changed in another tab. Reload to see the latest.";
  if (error.kind === "network") return `${label} didn't save. The connection dropped. Try again.`;
  if (error.kind === "validation") return `${label} didn't save. The server didn't accept it.`;
  return `${label} didn't save. The server had a problem. Try again.`;
}

/**
 * Read the profile, waiting out a busy API (429 with `Retry-After`, or 503) instead of showing
 * "the server didn't respond" at once: reading stores nothing, so it is safe to repeat (Phase 3
 * QA: a profile opened right after a burst of reactions hit the per-client rate limit).
 */
export function readProfile(api: Pick<SessionApi, "getProfile">, wait?: (ms: number) => Promise<void>): Promise<TasteProfile> {
  return withBusyRetry(() => api.getProfile(), 2, wait);
}

export interface UseProfileOptions {
  api: SessionApi;
  retryDelaysMs?: readonly number[];
}

/**
 * The editable taste profile. Every edit is a `PATCH .../profile`, optimistic, serialised (one
 * request at a time, so the state version never races itself), rolled back with a toast that
 * says why, and undoable through `undo` events that target the edit's `seq`s.
 */
export function useProfile({ api, retryDelaysMs = DEFAULT_RETRY_DELAYS_MS }: UseProfileOptions) {
  const [status, setStatus] = useState<ProfileStatus>("loading");
  const [profile, setProfile] = useState<TasteProfile | null>(null);
  const [undoStack, setUndoStack] = useState<AppliedEdit[]>([]);
  const [pending, setPending] = useState(0);
  /** Increments after every confirmed change, so recommendations refetch. */
  const [revision, setRevision] = useState(0);
  const [announcement, setAnnouncement] = useState({ message: "", nonce: 0 });
  const confirmed = useRef<TasteProfile | null>(null);
  const chain = useRef<Promise<void>>(Promise.resolve());
  const mounted = useRef(true);
  const undoRef = useRef<(seqs: number[], label: string) => void>(() => {});

  const announce = useCallback((message: string) => setAnnouncement((a) => ({ message, nonce: a.nonce + 1 })), []);

  const load = useCallback(async () => {
    setStatus("loading");
    try {
      const p = await readProfile(api);
      if (!mounted.current) return;
      confirmed.current = p;
      setProfile(p);
      setStatus("ready");
    } catch (error) {
      if (mounted.current) setStatus(error instanceof ApiError && error.sessionGone ? "gone" : "error");
    }
  }, [api]);

  // QA3: a strategy switch (Lab drawer) replaces the facets, the recommendations and the edit
  // history server-side. Refetch the profile quietly, drop the local undo stack (its seqs belong
  // to the old strategy's edits) and bump the revision so the recommendation strip refetches.
  useEffect(
    () =>
      subscribeStrategySwitched(api.sessionId, () => {
        readProfile(api)
          .then((p) => {
            if (!mounted.current) return;
            confirmed.current = p;
            setProfile(p);
            setStatus("ready");
            setUndoStack([]);
            setRevision((r) => r + 1);
          })
          .catch(() => {});
      }),
    [api],
  );

  useEffect(() => {
    mounted.current = true;
    readProfile(api)
      .then((p) => {
        if (!mounted.current) return;
        confirmed.current = p;
        setProfile(p);
        setStatus("ready");
      })
      .catch((error: unknown) => {
        if (mounted.current) setStatus(error instanceof ApiError && error.sessionGone ? "gone" : "error");
      });
    return () => {
      mounted.current = false;
    };
  }, [api]);

  /** Queue one PATCH; `optimistic` applies it locally first. Resolves with the new seqs or null. */
  const patch = useCallback(
    (edits: ProfileEdit[], label: string, { optimistic = true, undoable = true, toastUndo = false } = {}) => {
      const key = newIdempotencyKey();
      if (optimistic) setProfile((p) => (p ? applyLocal(p, edits) : p));
      setPending((n) => n + 1);
      const run = async (): Promise<number[] | null> => {
        try {
          const res = await withRetry(() => api.editProfile(edits, key), retryDelaysMs);
          if (!mounted.current) return null;
          confirmed.current = res.profile;
          // Later optimistic edits still queued are re-applied by their own responses.
          setProfile(res.profile);
          setRevision((r) => r + 1);
          if (undoable) setUndoStack((s) => [...s, { label, seqs: res.seqs }]);
          announce(`${label}. Recommendations updated.`);
          if (toastUndo) {
            toast(`${label}.`, {
              id: `edit-${key}`,
              action: { label: "Undo", onClick: () => undoRef.current(res.seqs, label) },
            });
          }
          return res.seqs;
        } catch (error) {
          if (!mounted.current) return null;
          const err = asApiError(error);
          if (err.sessionGone) {
            setStatus("gone");
            return null;
          }
          setProfile(confirmed.current);
          announce(`${label} didn't save, so it was undone.`);
          toast(failureText(err, label), {
            id: "profile-edit-failed",
            ...(err.kind === "conflict" ? { action: { label: "Reload", onClick: () => window.location.reload() } } : {}),
          });
          return null;
        } finally {
          if (mounted.current) setPending((n) => n - 1);
        }
      };
      const result = chain.current.then(run);
      chain.current = result.then(() => undefined);
      return result;
    },
    [announce, api, retryDelaysMs],
  );

  const undoSeqs = useCallback(
    (seqs: number[], label: string) => {
      setUndoStack((s) => s.filter((e) => e.seqs !== seqs));
      // Retract in reverse order; undo itself is not undoable (redo = make the edit again).
      void patch(
        [...seqs].reverse().map((seq) => ({ kind: "undo" as const, target_seq: seq })),
        `Undid: ${label.charAt(0).toLowerCase()}${label.slice(1)}`,
        { optimistic: false, undoable: false },
      );
    },
    [patch],
  );

  useEffect(() => {
    undoRef.current = undoSeqs;
  }, [undoSeqs]);

  const undoLast = useCallback(() => {
    const last = undoStack[undoStack.length - 1];
    if (last) undoSeqs(last.seqs, last.label);
  }, [undoSeqs, undoStack]);

  return {
    status,
    profile,
    pending: pending > 0,
    revision,
    announcement,
    lastEdit: undoStack[undoStack.length - 1] ?? null,
    patch,
    undoLast,
    undoSeqs,
    reload: () => void load(),
  };
}

export type ProfileModel = ReturnType<typeof useProfile>;
