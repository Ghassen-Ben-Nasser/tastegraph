"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useCallback, useEffect, useState } from "react";

import type { StageProgressData } from "@/lib/api";
import { forgetSession, touchSession } from "@/lib/session-store";

import { SwipeDeck } from "../deck/swipe-deck";
import { SkeletonPlinth } from "../plinth";
import { SiteHeader } from "../site-header";
import { StageProgress } from "../stage-progress";
import { ErrorPanel } from "../states/error-panel";
import { buttonVariants } from "../ui/button";
import { StartButton } from "./start-button";
import { useSessionApi } from "./use-session-api";

/** Reactions before the header offers "See recommendations". */
export const RECS_LINK_AFTER = 3;

/** Stage 1 page body: resolves the session, then hands the deck its API. */
export function BrowseView({ sessionId }: { sessionId: string }) {
  const router = useRouter();
  const session = useSessionApi(sessionId);
  const [progress, setProgress] = useState<StageProgressData | null>(null);
  const recsHref = `/s/${sessionId}/recommendations`;

  useEffect(() => {
    if (session.status === "ready") touchSession(sessionId);
  }, [session.status, sessionId]);

  const onStageComplete = useCallback(() => {
    // Phase 1 slice: Compare and Pick arrive in Phase 2, so Browse leads to recommendations.
    router.push(recsHref);
  }, [router, recsHref]);

  // Recommendations from 0-2 reactions cannot reflect any taste yet (review UX-10).
  const reacted = progress?.stages.reduce((sum, s) => sum + s.completed, 0) ?? 0;
  const recsLink = reacted >= RECS_LINK_AFTER && (
    <Link href={recsHref} className="rounded-control text-label font-medium text-verdigris underline-offset-4 hover:underline">
      See recommendations
    </Link>
  );

  return (
    <>
      <SiteHeader center={progress ? <StageProgress progress={progress} /> : null} actions={session.status === "ready" && recsLink ? recsLink : null} />
      <main id="main" className="mx-auto flex w-full max-w-[1280px] flex-1 flex-col items-center px-5 pt-6 pb-16 sm:px-8 sm:pt-10 lg:px-16">
        {session.status === "resolving" && (
          <div className="flex w-full max-w-[360px] flex-col items-center gap-4" aria-busy="true">
            <div className="h-7 w-72 rounded-control bg-shelf" />
            <SkeletonPlinth className="mt-8" />
          </div>
        )}
        {session.status === "missing" && (
          <ErrorPanel title="That session isn't available any more." action={<StartButton />}>
            Start a new one; it only takes a minute.
          </ErrorPanel>
        )}
        {session.status === "ready" && (
          <SwipeDeck
            api={session.api}
            onProgress={setProgress}
            onStageComplete={onStageComplete}
            goneAction={<GoneAction sessionId={sessionId} />}
            exhaustedAction={
              <Link href={recsHref} className={buttonVariants()}>
                See recommendations
              </Link>
            }
          />
        )}
      </main>
    </>
  );
}

function GoneAction({ sessionId }: { sessionId: string }) {
  useEffect(() => forgetSession(sessionId), [sessionId]);
  return <StartButton />;
}
