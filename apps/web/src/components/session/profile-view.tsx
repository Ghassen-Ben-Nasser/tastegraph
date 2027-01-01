"use client";

import { Undo2 } from "lucide-react";
import Link from "next/link";
import { useEffect, useId, useMemo, useRef, useState } from "react";

import { createPublicApi, type CatalogMap, type ItemSummary, type SessionApi } from "@/lib/api";
import { recallItems } from "@/lib/item-cache";
import { keepsOneTaste, singleTasteNote } from "@/lib/strategies";
import { forgetSession, touchSession } from "@/lib/session-store";

import { LiveRegion } from "../live-region";
import { SkeletonPlinth } from "../plinth";
import { ExplorationSlider } from "../profile/exploration-slider";
import { FacetCard, boostFactor } from "../profile/facet-card";
import { RecsStrip } from "../profile/recs-strip";
import { TasteMap } from "../profile/taste-map";
import { useProfile } from "../profile/use-profile";
import { SiteHeader } from "../site-header";
import { EmptyState, ErrorPanel } from "../states/error-panel";
import { Button, buttonVariants } from "../ui/button";
import { ExampleNote, useIsExample } from "./example-note";
import { SessionNav } from "./session-nav";
import { StartButton } from "./start-button";
import { useSessionApi } from "./use-session-api";

const HEDGE =
  "Labels are our best guess at words for what you picked. They don't steer your recommendations. Your picks do.";

let mapCache: Promise<CatalogMap> | null = null;
/** The catalog map is public and cacheable: fetch it once per page load. */
export function loadCatalogMap(): Promise<CatalogMap> {
  mapCache ??= createPublicApi().getCatalogMap().catch((e: unknown) => {
    mapCache = null;
    throw e;
  });
  return mapCache;
}

export function ProfileView({ sessionId }: { sessionId: string }) {
  const session = useSessionApi(sessionId);
  useEffect(() => {
    if (session.status === "ready") touchSession(sessionId);
  }, [session.status, sessionId]);

  return (
    <>
      <SiteHeader actions={session.status === "ready" ? <SessionNav sessionId={sessionId} /> : null} />
      <main className="mx-auto w-full max-w-[1280px] flex-1 px-5 pt-6 pb-20 sm:px-8 sm:pt-10 lg:px-16">
        {session.status === "resolving" && <ProfileSkeleton />}
        {session.status === "missing" && (
          <ErrorPanel level={1} title="That session isn't available any more." action={<StartButton />}>
            Start a new one; it only takes a minute.
          </ErrorPanel>
        )}
        {session.status === "ready" && <ProfileBody api={session.api} sessionId={sessionId} />}
      </main>
    </>
  );
}

function ProfileSkeleton() {
  return (
    <div aria-busy="true" className="flex flex-col gap-8">
      <div className="h-12 w-80 max-w-full rounded-control bg-shelf" />
      <div className="grid gap-8 lg:grid-cols-12">
        <SkeletonPlinth className="lg:col-span-7" />
        <div className="flex flex-col gap-4 lg:col-span-5">
          <div className="h-56 rounded-control bg-shelf" />
          <div className="h-56 rounded-control bg-shelf" />
        </div>
      </div>
    </div>
  );
}

export function ProfileBody({
  api,
  sessionId,
  mapLoader = loadCatalogMap,
  retryDelaysMs,
}: {
  api: SessionApi;
  sessionId: string;
  mapLoader?: () => Promise<CatalogMap>;
  /** Override for tests. */
  retryDelaysMs?: readonly number[];
}) {
  const facetsHeadingId = useId();
  const model = useProfile({ api, ...(retryDelaysMs ? { retryDelaysMs } : {}) });
  const { profile, status } = model;
  const [map, setMap] = useState<CatalogMap | null>(null);
  const [mapFailed, setMapFailed] = useState(false);
  const heading = useRef<HTMLHeadingElement>(null);
  const example = useIsExample(sessionId);

  useEffect(() => {
    let cancelled = false;
    mapLoader()
      .then((m) => !cancelled && setMap(m))
      .catch(() => !cancelled && setMapFailed(true));
    return () => {
      cancelled = true;
    };
  }, [mapLoader]);

  // Route change: focus the page title once the profile is there (DESIGN.md 11).
  const ready = status === "ready";
  useEffect(() => {
    if (ready) heading.current?.focus({ preventScroll: true });
  }, [ready]);

  const known = useMemo(() => {
    const out = new Map<string, ItemSummary>();
    if (!profile) return out;
    for (const it of recallItems(sessionId, profile.reactions.map((r) => r.item_id))) out.set(it.id, it);
    for (const f of profile.facets) for (const it of f.representative_items) out.set(it.id, it);
    return out;
  }, [profile, sessionId]);

  if (status === "gone") {
    return (
      <ErrorPanel level={1} title="That session isn't available any more." action={<GoneAction sessionId={sessionId} />}>
        Start a new one; it only takes a minute.
      </ErrorPanel>
    );
  }
  if (status === "error") {
    return (
      <ErrorPanel
        level={1}
        title="Couldn't load your profile."
        action={
          <Button variant="outline" onClick={model.reload}>
            Try again
          </Button>
        }
      >
        The server didn&apos;t respond. Your reactions are saved.
      </ErrorPanel>
    );
  }
  if (!profile) return <ProfileSkeleton />;

  const recsHref = `/s/${sessionId}/recommendations`;
  if (profile.interaction_count === 0) {
    return (
      <div className="flex flex-col gap-8">
        <ProfileTitle ref={heading} />
        <EmptyState
          title="Your profile fills in as you react to pieces."
          action={
            <Link href={`/s/${sessionId}`} className={buttonVariants()}>
              Start discovering
            </Link>
          }
        >
          Start with a few quick choices.
        </EmptyState>
      </div>
    );
  }

  const facets = [...profile.facets].sort((a, b) => b.weight - a.weight);
  const allMuted = facets.length > 0 && facets.every((f) => f.muted);
  const lastEdit = model.lastEdit;

  return (
    <div className="flex flex-col gap-12 lg:gap-16">
      <div className="flex flex-col gap-4 sm:flex-row sm:items-end sm:justify-between">
        <div className="flex max-w-[66ch] flex-col gap-3">
          <ProfileTitle ref={heading} example={example} />
          <p className="text-body text-ink-2">
            Built from {profile.interaction_count} {profile.interaction_count === 1 ? "reaction" : "reactions"}. Edit
            anything below; recommendations follow.
          </p>
          <ExampleNote sessionId={sessionId} />
        </div>
        <Button
          variant="outline"
          disabled={!lastEdit || model.pending}
          onClick={model.undoLast}
          data-testid="profile-undo"
          className="self-start sm:self-auto"
        >
          <Undo2 aria-hidden="true" strokeWidth={1.5} />
          {lastEdit ? `Undo: ${lastEdit.label.charAt(0).toLowerCase()}${lastEdit.label.slice(1)}` : "Undo last edit"}
        </Button>
      </div>

      <div className="grid grid-cols-[minmax(0,1fr)] gap-10 lg:grid-cols-12 lg:gap-8" data-testid="profile-grid">
        <section aria-labelledby={facetsHeadingId} className="flex min-w-0 flex-col gap-4 lg:order-2 lg:col-span-5">
          <h2 id={facetsHeadingId} className="text-h3 font-semibold text-ink">
            {facets.length === 1 ? "One look so far" : `${facets.length} looks so far`}
          </h2>
          {facets.length === 1 && singleTasteNote(profile.strategy) && (
            <p className="max-w-[60ch] text-caption text-ink-2" data-testid="single-taste-note">
              {singleTasteNote(profile.strategy)}
            </p>
          )}
          {facets.length === 0 ? (
            <EmptyState
              title="Not enough picks to see a pattern yet."
              action={
                <Link href={`/s/${sessionId}`} className={buttonVariants()}>
                  Keep going
                </Link>
              }
            >
              A few more likes will do it.
            </EmptyState>
          ) : (
            <ul
              className="relative -mx-5 flex snap-x snap-mandatory gap-4 overflow-x-auto px-5 pb-2 sm:mx-0 sm:px-0 lg:flex-col lg:overflow-x-visible"
              aria-label="Facets"
            >
              {facets.map((facet, i) => (
                // `relative`: the card's sr-only text is absolutely positioned; without a positioned
                // ancestor inside the carousel it escapes the scroller and widens the page (UX2-01).
                <li key={facet.id} className="relative w-[93%] shrink-0 snap-start sm:w-[22rem] lg:w-auto">
                  <FacetCard
                    facet={facet}
                    index={i}
                    only={facets.length === 1}
                    singleTaste={keepsOneTaste(profile.strategy)}
                    onMute={(muted) =>
                      void model.patch(
                        [{ kind: muted ? "mute_facet" : "unmute_facet", facet_id: facet.id }],
                        `${muted ? "Muted" : "Unmuted"} ${facet.label ?? `look ${i + 1}`}`,
                      )
                    }
                    onBoost={(target) =>
                      void model.patch(
                        [{ kind: "boost_facet", facet_id: facet.id, factor: boostFactor(facet.boost, target) }],
                        target === 1 ? `Removed the boost on ${facet.label ?? `look ${i + 1}`}` : `Boosted ${facet.label ?? `look ${i + 1}`} ×${target}`,
                      )
                    }
                    onRemoveItem={(item) =>
                      void model.patch([{ kind: "remove_item", item_id: item.id }], "Removed from your profile", { toastUndo: true })
                    }
                  />
                </li>
              ))}
            </ul>
          )}
          <p className="max-w-[60ch] text-body text-ink-2" data-testid="hedge">
            {HEDGE}
          </p>
        </section>

        <div className="min-w-0 lg:sticky lg:top-8 lg:order-1 lg:col-span-7 lg:self-start">
          {map ? (
            <TasteMap map={map} reactions={profile.reactions} facets={facets} known={known} />
          ) : mapFailed ? (
            <EmptyState title="The catalog map isn't available right now.">
              Your facets and edits below still work. The map appears once the catalog map is served.
            </EmptyState>
          ) : (
            <SkeletonPlinth />
          )}
        </div>
      </div>

      <section aria-label="Exploration" className="max-w-[720px]">
        <ExplorationSlider
          value={profile.exploration}
          onCommit={(value) => void model.patch([{ kind: "set_exploration", value }], "Changed exploration")}
        />
      </section>

      <RecsStrip api={api} revision={model.revision} allMuted={allMuted} href={recsHref} />
      <LiveRegion message={model.announcement.message} nonce={model.announcement.nonce} />
    </div>
  );
}

function ProfileTitle({ ref, example = false }: { ref: React.Ref<HTMLHeadingElement>; example?: boolean }) {
  return (
    <h1 ref={ref} tabIndex={-1} className="font-serif text-title font-normal text-ink focus:outline-none">
      {/* An example clone is not the visitor's own taste (review UX-ER-07). */}
      {example ? "An example taste profile" : "Your taste, so far"}
    </h1>
  );
}

function GoneAction({ sessionId }: { sessionId: string }) {
  useEffect(() => forgetSession(sessionId), [sessionId]);
  return <StartButton />;
}
