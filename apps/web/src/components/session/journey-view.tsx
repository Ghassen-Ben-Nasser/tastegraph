"use client";

import Link from "next/link";
import { useCallback, useEffect, useState } from "react";

import type { InteractionMode, SessionApi, StageProgressData } from "@/lib/api";
import { forgetSession, touchSession } from "@/lib/session-store";
import { nextMode, stageHrefs, stagePath } from "@/lib/stages";

import { StageInterstitial } from "../journey/stage-interstitial";
import { SkeletonPlinth } from "../plinth";
import { SiteHeader } from "../site-header";
import { StageProgress } from "../stage-progress";
import { ErrorPanel } from "../states/error-panel";
import { buttonVariants } from "../ui/button";
import { SessionNav } from "./session-nav";
import { StartButton } from "./start-button";
import { useSessionApi } from "./use-session-api";

/** Reactions before the header offers "Recommendations" (review UX-10). */
export const RECS_LINK_AFTER = 3;

export interface StageSurfaceProps {
  api: SessionApi;
  onProgress: (progress: StageProgressData | null) => void;
  onStageComplete: (progress: StageProgressData) => void;
  goneAction: React.ReactNode;
  exhaustedAction: React.ReactNode;
}

/**
 * Shared frame for the three onboarding stages: resolves the session, shows the API-driven
 * progress rail, and when this visit completes the stage, swaps the surface for a short
 * interstitial that leads to the next stage (the order comes from `progress.stages`).
 */
export function JourneyView({
  sessionId,
  mode,
  renderSurface,
}: {
  sessionId: string;
  mode: Exclude<InteractionMode, "feed">;
  renderSurface: (props: StageSurfaceProps) => React.ReactNode;
}) {
  const session = useSessionApi(sessionId);
  const [progress, setProgress] = useState<StageProgressData | null>(null);
  const [transition, setTransition] = useState<InteractionMode | null>(null);
  const recsHref = `/s/${sessionId}/recommendations`;

  useEffect(() => {
    if (session.status === "ready") touchSession(sessionId);
  }, [session.status, sessionId]);

  const onStageComplete = useCallback(
    (p: StageProgressData) => {
      setProgress(p);
      setTransition(nextMode(p, mode));
    },
    [mode],
  );

  const reacted = progress?.stages.reduce((sum, s) => sum + s.completed, 0) ?? 0;
  const actions = session.status === "ready" && (
    <SessionNav sessionId={sessionId} showRecommendations={reacted >= RECS_LINK_AFTER} />
  );

  return (
    <>
      <SiteHeader
        center={progress ? <StageProgress progress={progress} hrefs={stageHrefs(sessionId, progress)} /> : null}
        actions={actions || null}
      />
      <main className="mx-auto flex w-full max-w-[1280px] flex-1 flex-col items-center px-5 pt-4 pb-10 sm:px-8 sm:pt-10 sm:pb-16 lg:px-16">
        {session.status === "resolving" && (
          <div className="flex w-full max-w-[360px] flex-col items-center gap-4" aria-busy="true">
            <div className="h-7 w-72 rounded-control bg-shelf" />
            <SkeletonPlinth className="mt-8" />
          </div>
        )}
        {session.status === "missing" && (
          <ErrorPanel level={1} title="That session isn't available any more." action={<StartButton />}>
            Start a new one; it only takes a minute.
          </ErrorPanel>
        )}
        {session.status === "ready" &&
          (transition && transition !== "swipe" ? (
            <StageInterstitial api={session.api} to={transition} href={stagePath(sessionId, transition)} sessionId={sessionId} />
          ) : (
            renderSurface({
              api: session.api,
              onProgress: setProgress,
              onStageComplete,
              goneAction: <GoneAction sessionId={sessionId} />,
              exhaustedAction: (
                <Link href={recsHref} className={buttonVariants()}>
                  See recommendations
                </Link>
              ),
            })
          ))}
      </main>
    </>
  );
}

function GoneAction({ sessionId }: { sessionId: string }) {
  useEffect(() => forgetSession(sessionId), [sessionId]);
  return <StartButton />;
}
