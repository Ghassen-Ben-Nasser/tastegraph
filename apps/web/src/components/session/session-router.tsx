"use client";

import { useRouter } from "next/navigation";
import { useEffect, useState } from "react";

import { ApiError, type StageProgressData } from "@/lib/api";
import { earlyResultsPending } from "@/lib/early-results-store";
import { forgetSession } from "@/lib/session-store";
import { currentMode, stagePath } from "@/lib/stages";

import { SkeletonPlinth } from "../plinth";
import { SiteHeader } from "../site-header";
import { ErrorPanel } from "../states/error-panel";
import { earlyResultsStillDue } from "./journey-view";
import { Button } from "../ui/button";
import { StartButton } from "./start-button";
import { useSessionApi } from "./use-session-api";

/**
 * Where a resume lands: the stage the API says is current, except that an unanswered
 * early-results screen (after stage 1) is shown again first; it lives on /browse (review UX-ER-03).
 */
export function resumePath(sessionId: string, progress: StageProgressData): string {
  if (earlyResultsPending(sessionId) && earlyResultsStillDue(progress)) return stagePath(sessionId, "swipe");
  return stagePath(sessionId, currentMode(progress));
}

/** `/s/{id}`: resume at the stage the API says is current (`progress.current_stage`). */
export function SessionRouter({ sessionId }: { sessionId: string }) {
  const router = useRouter();
  const session = useSessionApi(sessionId);
  const [failure, setFailure] = useState<"gone" | "error" | null>(null);
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    if (session.status !== "ready") return;
    let cancelled = false;
    session.api
      .getSession()
      .then((s) => !cancelled && router.replace(resumePath(sessionId, s.progress)))
      .catch((e: unknown) => {
        if (cancelled) return;
        const gone = e instanceof ApiError && e.sessionGone;
        if (gone) forgetSession(sessionId);
        setFailure(gone ? "gone" : "error");
      });
    return () => {
      cancelled = true;
    };
  }, [attempt, router, session, sessionId]);

  return (
    <>
      <SiteHeader />
      <main className="mx-auto flex w-full max-w-[1280px] flex-1 flex-col items-center px-5 pt-16 pb-24 sm:px-8">
        {session.status === "missing" || failure === "gone" ? (
          <ErrorPanel level={1} title="That session isn't available any more." action={<StartButton />}>
            Start a new one; it only takes a minute.
          </ErrorPanel>
        ) : failure === "error" ? (
          <ErrorPanel
            level={1}
            title="Couldn't open your session."
            action={
              <Button
                variant="outline"
                onClick={() => {
                  setFailure(null);
                  setAttempt((a) => a + 1);
                }}
              >
                Try again
              </Button>
            }
          >
            The server didn&apos;t respond. Your progress is saved.
          </ErrorPanel>
        ) : (
          <div className="flex w-full max-w-[360px] flex-col items-center gap-4" aria-busy="true">
            <p role="status" className="text-label text-ink-3">
              Opening where you left off
            </p>
            <SkeletonPlinth />
          </div>
        )}
      </main>
    </>
  );
}
