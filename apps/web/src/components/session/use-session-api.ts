"use client";

import { useMemo, useSyncExternalStore } from "react";

import { createSessionApi, type SessionApi } from "@/lib/api";
import { getSessionToken } from "@/lib/session-store";

const noop = () => () => {};

export type SessionApiState =
  | { status: "resolving"; api: null }
  | { status: "missing"; api: null }
  | { status: "ready"; api: SessionApi };

/**
 * Session id from the URL + resume token from localStorage. On the server (and the first
 * hydration pass) the token is unknown, so the state is "resolving", never "missing".
 */
export function useSessionApi(sessionId: string): SessionApiState {
  const token = useSyncExternalStore(
    noop,
    () => getSessionToken(sessionId),
    () => undefined,
  );
  return useMemo<SessionApiState>(() => {
    if (token === undefined) return { status: "resolving", api: null };
    if (token === null) return { status: "missing", api: null };
    return { status: "ready", api: createSessionApi(sessionId, token) };
  }, [sessionId, token]);
}
