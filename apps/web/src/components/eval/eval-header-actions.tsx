"use client";

import Link from "next/link";
import { useSyncExternalStore } from "react";

import { latestSession } from "@/lib/session-store";
import { TAP_AREA } from "@/lib/utils";

const noop = () => () => {};
const link = `rounded-control text-label font-medium underline-offset-4 hover:underline ${TAP_AREA}`;

/**
 * Evaluation page header: a way back to the person's session (and its Lab) when this browser has
 * one (UX2-23). Nothing on the server render; the token lives in localStorage.
 */
export function EvalHeaderActions() {
  const sessionId = useSyncExternalStore(noop, () => latestSession()?.id ?? null, () => null);
  if (!sessionId) return null;
  return (
    <nav aria-label="Session" className="flex items-center gap-4">
      <Link href={`/s/${sessionId}`} className={`${link} text-lab-accent`} data-testid="eval-back-to-session">
        Back to your session
      </Link>
      <Link href={`/s/${sessionId}/lab`} className={`${link} text-lab-ink-2`}>
        Lab
      </Link>
    </nav>
  );
}
