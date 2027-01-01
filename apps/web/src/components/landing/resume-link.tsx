"use client";

import Link from "next/link";
import { useSyncExternalStore } from "react";

import { isExample, latestSession } from "@/lib/session-store";
import { TAP_AREA, cn } from "@/lib/utils";

const noop = () => () => {};

function useLatestSessionId(): string | null {
  return useSyncExternalStore(
    noop,
    () => latestSession()?.id ?? null,
    () => null,
  );
}

/**
 * Offered only when a resume token exists in this browser (DESIGN.md 9.1). It opens the visitor's
 * own latest session; with only an example clone stored it says so (`exampleLabel`).
 */
export function ResumeLink({
  className,
  label = "Resume where you left off",
  exampleLabel = "Back to the example",
}: {
  className?: string;
  label?: string;
  exampleLabel?: string;
}) {
  const id = useLatestSessionId();
  if (!id) return null;
  return (
    <Link
      href={`/s/${id}`}
      className={cn("rounded-control text-label font-medium whitespace-nowrap text-verdigris underline-offset-4 hover:underline", className)}
    >
      {isExample(id) ? exampleLabel : label}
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
      <ResumeLink label="Resume" exampleLabel="Example" className={TAP_AREA} />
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
