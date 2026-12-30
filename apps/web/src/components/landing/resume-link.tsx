"use client";

import Link from "next/link";
import { useSyncExternalStore } from "react";

import { latestSession } from "@/lib/session-store";
import { TAP_AREA, cn } from "@/lib/utils";

const noop = () => () => {};

function useLatestSessionId(): string | null {
  return useSyncExternalStore(
    noop,
    () => latestSession()?.id ?? null,
    () => null,
  );
}

/** Offered only when a resume token exists in this browser (DESIGN.md 9.1). */
export function ResumeLink({ className, label = "Resume where you left off" }: { className?: string; label?: string }) {
  const id = useLatestSessionId();
  if (!id) return null;
  return (
    <Link
      href={`/s/${id}`}
      className={cn("rounded-control text-label font-medium whitespace-nowrap text-verdigris underline-offset-4 hover:underline", className)}
    >
      {label}
    </Link>
  );
}

const headerLink = cn(
  "rounded-control text-label font-medium whitespace-nowrap text-ink-2 underline-offset-4 hover:text-ink hover:underline",
  TAP_AREA,
);

/**
 * Landing header actions (DESIGN.md 9.1 "Resume  Lab", UX4-11): Resume and the session's Lab when
 * this browser has a session, and the Evaluation page always (it needs no session).
 */
export function LandingHeaderActions() {
  const id = useLatestSessionId();
  return (
    <nav aria-label="Site" className="flex items-center gap-4" data-testid="landing-header-actions">
      <ResumeLink label="Resume" className={TAP_AREA} />
      {id && (
        <Link href={`/s/${id}/lab`} className={headerLink}>
          Lab
        </Link>
      )}
      <Link href="/evaluation" className={headerLink}>
        Evaluation
      </Link>
    </nav>
  );
}
