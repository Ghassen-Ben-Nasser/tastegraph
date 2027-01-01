"use client";

import { ArrowRight } from "lucide-react";
import Link from "next/link";
import { useCallback, useEffect, useRef, useState } from "react";

import type { InteractionMode } from "@/lib/api";
import { forgetSession, touchSession } from "@/lib/session-store";
import { currentMode, stagePath } from "@/lib/stages";

import { RecommendationGrid } from "../recs/recommendation-grid";
import { SkeletonPlinth } from "../plinth";
import { SiteHeader } from "../site-header";
import { ErrorPanel } from "../states/error-panel";
import { ExampleNote } from "./example-note";
import { SessionNav } from "./session-nav";
import { StartButton } from "./start-button";
import { useSessionApi } from "./use-session-api";

/** The way back into the onboarding stage that is still open (DESIGN.md 9.7). */
const REFINE: Record<"pair" | "grid", string> = {
  pair: "Refine with quick comparisons",
  grid: "Refine with a quick pick",
};

export function RecommendationsView({ sessionId }: { sessionId: string }) {
  const session = useSessionApi(sessionId);
  const heading = useRef<HTMLHeadingElement>(null);
  const [reactions, setReactions] = useState<number | null>(null);
  const [stage, setStage] = useState<InteractionMode | null>(null);

  useEffect(() => {
    if (session.status === "ready") touchSession(sessionId);
  }, [session.status, sessionId]);

  useEffect(() => {
    if (session.status !== "ready") return;
    let cancelled = false;
    session.api
      .getSession()
      .then((s) => {
        if (cancelled) return;
        setReactions(s.stats.interactions_total);
        setStage(currentMode(s.progress));
      })
      .catch(() => undefined);
    return () => {
      cancelled = true;
    };
  }, [session]);

  // Arriving from the deck (a client-side route change) leaves focus on <body>, so the next Tab
  // would land in the footer. Once the first page has rendered, focus the heading instead.
  const onReady = useCallback(() => heading.current?.focus({ preventScroll: false }), []);
  // Review N2: the count follows the reactions given on this page (a verdict change on a card
  // is one more logged reaction too, as on the server).
  const onReaction = useCallback(() => setReactions((r) => (r === null ? r : r + 1)), []);

  // Once stage 1 is done, /browse only serves extra swipes past the target: the way on is the
  // in-page refine link to the open stage, so the header does not offer "Keep browsing" then
  // (review UX-ER-04).
  const refineOpen = stage === "pair" || stage === "grid";
  const nav = (
    <div className="flex items-center gap-4">
      {!refineOpen && (
        <Link
          href={`/s/${sessionId}/browse`}
          className="hidden rounded-control text-label font-medium text-verdigris underline-offset-4 hover:underline sm:inline"
        >
          Keep browsing
        </Link>
      )}
      <SessionNav sessionId={sessionId} showRecommendations={false} />
    </div>
  );

  return (
    <>
      <SiteHeader actions={session.status === "ready" ? nav : null} />
      <main className="mx-auto w-full max-w-[1280px] flex-1 px-5 pt-6 pb-20 sm:px-8 sm:pt-10 lg:px-16">
        <div className="mb-10 max-w-[66ch] sm:mb-12">
          <h1 ref={heading} tabIndex={-1} className="text-h1 font-medium text-ink focus:outline-none">
            Recommended for you
          </h1>
          <p className="mt-2 text-body text-ink-2">
            {reactions !== null && (
              <span data-testid="recs-basis">
                Based on {reactions} {reactions === 1 ? "reaction" : "reactions"} so far.{" "}
              </span>
            )}
            Keep reacting; every like and pass refines this list.
          </p>
          <ExampleNote sessionId={sessionId} className="mt-4" />
          {refineOpen && (
            // Stages 2 and 3 stay one tap away after "Skip to my recommendations".
            <Link
              href={stagePath(sessionId, stage)}
              className="mt-3 inline-flex min-h-11 items-center gap-1.5 rounded-control text-label font-medium text-verdigris underline-offset-4 hover:underline"
              data-testid="recs-refine"
            >
              {REFINE[stage]}
              <ArrowRight aria-hidden="true" className="size-4" strokeWidth={1.5} />
            </Link>
          )}
        </div>
        {session.status === "resolving" && (
          <div className="grid grid-cols-2 gap-x-4 sm:grid-cols-3 lg:grid-cols-4 lg:gap-x-8" aria-busy="true">
            {Array.from({ length: 4 }, (_, i) => (
              <SkeletonPlinth key={i} />
            ))}
          </div>
        )}
        {session.status === "missing" && (
          <ErrorPanel title="That session isn't available any more." action={<StartButton />}>
            Start a new one; it only takes a minute.
          </ErrorPanel>
        )}
        {session.status === "ready" && (
          <RecommendationGrid
            api={session.api}
            goneAction={<GoneAction sessionId={sessionId} />}
            onReady={onReady}
            onReaction={onReaction}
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
