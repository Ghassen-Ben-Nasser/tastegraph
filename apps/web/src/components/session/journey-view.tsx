"use client";

import Link from "next/link";
import { useCallback, useEffect, useState, useSyncExternalStore } from "react";

import type { InteractionMode, SessionApi, StageProgressData } from "@/lib/api";
import { clearEarlyResults, earlyResultsPending, markEarlyResults } from "@/lib/early-results-store";
import { forgetSession, touchSession } from "@/lib/session-store";
import { currentMode, nextMode, stageHrefs, stagePath } from "@/lib/stages";

import { EarlyResults } from "../journey/early-results";
import { StageInterstitial } from "../journey/stage-interstitial";
import { SkeletonPlinth } from "../plinth";
import { SiteHeader } from "../site-header";
import { StageProgress } from "../stage-progress";
import { ErrorPanel } from "../states/error-panel";
import { buttonVariants } from "../ui/button";
import { SessionNav } from "./session-nav";
import { StartButton } from "./start-button";
import { useSessionApi } from "./use-session-api";

const noSubscribe = () => () => {};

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
 * True while the early-results screen is still the right thing to show: stage 2 (pair) is the
 * current stage and nothing has been answered in it yet.
 */
export function earlyResultsStillDue(progress: StageProgressData): boolean {
  if (currentMode(progress) !== "pair") return false;
  return (progress.stages.find((s) => s.mode === "pair")?.completed ?? 0) === 0;
}

/**
 * Shared frame for the three onboarding stages: resolves the session, shows the API-driven
 * progress rail, and when this visit completes the stage, swaps the surface for a short
 * interstitial that leads to the next stage (the order comes from `progress.stages`).
 *
 * The early-results screen after stage 1 has no route of its own, so it is remembered
 * (early-results-store) until the visitor answers it: a reload of /browse, or a resume, shows it
 * again instead of more swipes (review UX-ER-03).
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
  // Stage 1 only: an unanswered early-results screen from an earlier visit is checked against the
  // API before the deck shows (a reload must not serve swipes past the target).
  const pending = useSyncExternalStore(
    noSubscribe,
    () => mode === "swipe" && earlyResultsPending(sessionId),
    () => false,
  );
  const [checked, setChecked] = useState(false);
  const restoring = pending && !checked && transition === null;

  useEffect(() => {
    if (session.status === "ready") touchSession(sessionId);
  }, [session.status, sessionId]);

  useEffect(() => {
    if (session.status !== "ready") return;
    // Any later stage answers the early-results screen by another way.
    if (mode !== "swipe") clearEarlyResults(sessionId);
  }, [mode, session.status, sessionId]);

  useEffect(() => {
    if (session.status !== "ready" || !restoring) return;
    let cancelled = false;
    session.api
      .getSession()
      .then((s) => {
        if (cancelled) return;
        if (earlyResultsStillDue(s.progress)) {
          setProgress(s.progress);
          setTransition("pair");
        } else {
          clearEarlyResults(sessionId);
        }
        setChecked(true);
      })
      .catch(() => !cancelled && setChecked(true));
    return () => {
      cancelled = true;
    };
  }, [restoring, session, sessionId]);

  const onStageComplete = useCallback(
    (p: StageProgressData) => {
      setProgress(p);
      const next = nextMode(p, mode);
      if (next === "pair") markEarlyResults(sessionId);
      setTransition(next);
    },
    [mode, sessionId],
  );
  const early = transition === "pair";

  const reacted = progress?.stages.reduce((sum, s) => sum + s.completed, 0) ?? 0;
  const actions = session.status === "ready" && (
    <SessionNav sessionId={sessionId} showRecommendations={reacted >= RECS_LINK_AFTER} />
  );

  return (
    <>
      <SiteHeader
        center={progress ? <StageProgress progress={progress} hrefs={stageHrefs(sessionId, progress)} paused={early} /> : null}
        actions={actions || null}
      />
      <main className="mx-auto flex w-full max-w-[1280px] flex-1 flex-col items-center px-5 pt-4 pb-10 sm:px-8 sm:pt-10 sm:pb-16 lg:px-16">
        {(session.status === "resolving" || (session.status === "ready" && restoring)) && (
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
          !restoring &&
          (early ? (
            // After stage 1 the payoff comes first: early results, then refine or skip.
            <EarlyResults api={session.api} sessionId={sessionId} />
          ) : transition && transition !== "swipe" ? (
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
