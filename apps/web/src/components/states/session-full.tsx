"use client";

import Link from "next/link";

import { StartButton } from "../session/start-button";
import { buttonVariants } from "../ui/button";
import { ErrorPanel } from "./error-panel";

export const SESSION_FULL_TITLE = "This session has reached its limit.";

/**
 * Terminal state for a session that hit the server's per-session event cap (SEC-P2-02). Nothing
 * new can be stored, so retrying cannot help: offer a fresh session, and the profile, which still
 * opens because reading it stores nothing.
 */
export function SessionFullPanel({ sessionId }: { sessionId: string }) {
  return (
    <ErrorPanel
      title={SESSION_FULL_TITLE}
      action={
        <div className="flex flex-wrap items-center gap-3">
          <StartButton label="Start a new session" />
          <Link href={`/s/${sessionId}/profile`} className={buttonVariants({ variant: "outline" })} data-testid="session-full-profile">
            See your profile
          </Link>
        </div>
      }
    >
      Start a new one to keep going. Your taste profile from this session still opens.
    </ErrorPanel>
  );
}
