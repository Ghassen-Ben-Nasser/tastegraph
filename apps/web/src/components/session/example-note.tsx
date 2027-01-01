"use client";

import Link from "next/link";
import { useSyncExternalStore } from "react";

import { isExample } from "@/lib/session-store";
import { cn } from "@/lib/utils";

const noSubscribe = () => () => {};

/** Whether this browser opened `sessionId` from the landing page's example (false on the server). */
export function useIsExample(sessionId: string): boolean {
  return useSyncExternalStore(
    noSubscribe,
    () => isExample(sessionId),
    () => false,
  );
}

/**
 * Shown on a session cloned from the landing page's example, on the profile and the
 * recommendations page (review UX-ER-07). The reactions are a written sample, not a real
 * visitor's (review QA-ER-02).
 */
export function ExampleNote({ sessionId, className }: { sessionId: string; className?: string }) {
  if (!useIsExample(sessionId)) return null;
  return (
    <p className={cn("rounded-control bg-shelf px-4 py-3 text-label text-ink-2", className)} data-testid="example-note">
      This is an example: a sample set of reactions, copied into a session of your own. Change anything; nobody else
      sees it.{" "}
      <Link href="/" className="font-medium text-verdigris underline-offset-4 hover:underline">
        Start your own
      </Link>
    </p>
  );
}
