"use client";

import { motion } from "framer-motion";
import { ArrowRight } from "lucide-react";
import Link from "next/link";
import { type CSSProperties, useEffect, useId, useRef, useState } from "react";

import type { EarlyResultsChoice, Facet, Recommendations, ScoredItem, SessionApi } from "@/lib/api";
import { confidenceWords, supportWords } from "@/lib/confidence";
import { clearEarlyResults } from "@/lib/early-results-store";
import { rememberItems } from "@/lib/item-cache";
import { categoryLabel } from "@/lib/media";
import { withBusyRetry } from "@/lib/retry";
import { stagePath } from "@/lib/stages";

import { DURATION, EASE_STANDARD, useMotionPrefs } from "../motion-prefs";
import { Plinth, SkeletonPlinth } from "../plinth";
import { WildcardTag } from "../recs/recommendation-card";
import { WhyPopover } from "../recs/why-popover";
import { Button } from "../ui/button";
import { countsText, exchangeSnapshot, joinWords, patternText, summarise, type LearnedSummary } from "./stage-interstitial";

/** Recommendations on the early-results screen (the profile strip's size). */
export const EARLY_RECS = 6;

/** The heaviest unmuted facet: the "first look" shown after stage 1 (null before one forms). */
export function firstLook(facets: readonly Facet[]): Facet | null {
  return [...facets].filter((f) => !f.muted).sort((a, b) => b.weight - a.weight)[0] ?? null;
}

/**
 * Log the choice; never blocks or fails the navigation (journey events are best effort). The
 * screen is answered, so a reload or resume no longer brings it back (review UX-ER-03).
 */
function logChoice(api: SessionApi, sessionId: string, choice: EarlyResultsChoice) {
  clearEarlyResults(sessionId);
  try {
    void api.logJourney(choice).catch(() => undefined);
  } catch {
    // A synchronous failure (no fetch) must not stop the link either.
  }
}

/**
 * Stage 1 → 2: instead of a plain pause, the payoff so far. The top recommendations from the
 * current state (the same endpoint and "Why this?" as the recommendations page), the first look if
 * one has formed, and two ways on: refine with quick comparisons (stage 2, the usual flow) or skip
 * to the full list. Either choice is logged as a journey event. The root keeps the interstitial's
 * test id and snapshot, so the later interstitials still say what changed since this one.
 */
export function EarlyResults({ api, sessionId }: { api: SessionApi; sessionId: string }) {
  const headingId = useId();
  const recsHeadingId = useId();
  const lookHeadingId = useId();
  const { reduced } = useMotionPrefs();
  const heading = useRef<HTMLHeadingElement>(null);
  const [summary, setSummary] = useState<LearnedSummary | null>(null);
  const [look, setLook] = useState<Facet | null>(null);
  const [profileFailed, setProfileFailed] = useState(false);
  const [recs, setRecs] = useState<Recommendations | null>(null);
  const [recsFailed, setRecsFailed] = useState(false);

  useEffect(() => {
    heading.current?.focus();
  }, []);

  useEffect(() => {
    let cancelled = false;
    withBusyRetry(() => api.getProfile())
      .then((p) => {
        if (cancelled) return;
        const next = summarise(p, sessionId);
        exchangeSnapshot(sessionId, "pair", { reactions: next.reactions, looks: next.looks, facetLabels: next.facetLabels });
        setSummary(next);
        setLook(firstLook(p.facets));
      })
      .catch(() => !cancelled && setProfileFailed(true));
    // The page memoises one recommendation page per state, so these six are the top of the list
    // the recommendations page shows next.
    withBusyRetry(() => api.getRecommendations(EARLY_RECS))
      .then((r) => {
        if (cancelled) return;
        rememberItems(api.sessionId, r.items.map((i) => i.item));
        setRecs(r);
      })
      .catch(() => !cancelled && setRecsFailed(true));
    return () => {
      cancelled = true;
    };
  }, [api, sessionId]);

  const words = summary ? patternText(summary, "pair", null) : null;

  return (
    <motion.section
      aria-labelledby={headingId}
      className="flex w-full max-w-[960px] flex-col gap-8 pt-4 sm:pt-10"
      initial={reduced ? false : { opacity: 0 }}
      animate={{ opacity: 1 }}
      transition={{ duration: reduced ? 0 : DURATION.slow, ease: EASE_STANDARD }}
      data-testid="stage-interstitial"
      data-variant="early-results"
    >
      <div className="flex flex-col gap-3" data-testid="early-results">
        <h1 id={headingId} ref={heading} tabIndex={-1} className="text-h2 font-medium text-ink focus:outline-none">
          Good start. Here&apos;s what we have so far.
        </h1>
        <div className="min-h-[3.25rem] max-w-[66ch] text-body text-ink-2" aria-live="polite">
          {summary && words ? (
            <p data-testid="interstitial-counts">
              {countsText(summary)}
              {/* The look card below names the same labels; say them once (review UX-ER-06). */}
              {words.pattern && !look && (
                <>
                  {" "}
                  {words.pattern} <span className="hedge text-ink">{joinWords(summary.facetLabels)}</span>.
                </>
              )}
            </p>
          ) : profileFailed ? (
            <p>Your reactions are saved.</p>
          ) : (
            <p className="sr-only">Loading what we learned so far</p>
          )}
        </div>
      </div>

      <section aria-labelledby={recsHeadingId} className="flex flex-col gap-4">
        <h2 id={recsHeadingId} className="text-h3 font-semibold text-ink">
          Your first recommendations
        </h2>
        {recsFailed && !recs ? (
          <p className="rounded-control bg-shelf p-5 text-body text-ink-2">Couldn&apos;t load recommendations. Your reactions are saved.</p>
        ) : !recs ? (
          <ul className="grid grid-cols-3 gap-3 sm:grid-cols-6 sm:gap-4" aria-busy="true" aria-label="Loading recommendations">
            {Array.from({ length: EARLY_RECS }, (_, i) => (
              <li key={i}>
                <SkeletonPlinth />
              </li>
            ))}
          </ul>
        ) : recs.items.length === 0 ? (
          <p className="rounded-control bg-shelf p-5 text-body text-ink-2">A few more reactions and recommendations appear here.</p>
        ) : (
          <ul className="grid grid-cols-3 gap-x-3 gap-y-5 sm:grid-cols-6 sm:gap-x-4" aria-label="Top recommendations so far" data-testid="early-recs">
            {recs.items.slice(0, EARLY_RECS).map((rec) => (
              <EarlyRec key={rec.item.id} rec={rec} api={api} />
            ))}
          </ul>
        )}
      </section>

      {look && (
        <section aria-labelledby={lookHeadingId} className="flex flex-col gap-3" data-testid="early-look">
          <h2 id={lookHeadingId} className="text-h3 font-semibold text-ink">
            A first look
          </h2>
          <div className="flex flex-col gap-3 rounded-control bg-shelf p-3 sm:flex-row sm:items-center sm:gap-6 sm:p-4">
            {/* Desktop: columns fit the item count, so a look with 2 pieces keeps its label next to
                them instead of past an empty gap (review NIT-LOOK-CARD). */}
            <ul
              className="grid w-full max-w-[400px] grid-cols-4 gap-2 sm:w-auto sm:grid-cols-[repeat(var(--look-n),94px)]"
              style={{ "--look-n": Math.max(1, Math.min(4, look.representative_items.length)) } as CSSProperties}
              aria-label={`Pieces that represent ${look.label ?? "this look"}`}
            >
              {look.representative_items.slice(0, 4).map((item) => (
                <li key={item.id}>
                  <Plinth item={item} sizes="(max-width: 640px) 22vw, 96px" maxObjectPx={96} />
                </li>
              ))}
            </ul>
            <div className="flex flex-col gap-1">
              <p className="hedge text-facet text-ink">{look.label ?? "A look we can't name yet"}</p>
              <p className="text-label text-ink-2">
                {confidenceWords(look.confidence, look.supporting_interactions)}, {supportWords(look.supporting_interactions)}
              </p>
            </div>
          </div>
        </section>
      )}

      <p className="max-w-[60ch] text-body text-ink-2">
        A few quick side-by-side choices sharpen these. Or go straight to the full list; you can refine later.
      </p>
      {/*
        Phones: both ways on stay pinned to the bottom of the screen while the recommendations and
        the look scroll past (sticky, so it settles in place at the end and never covers the
        footer; review UX-ER-01). From sm up it is an ordinary row.
      */}
      <div
        className="sticky bottom-0 z-10 -mx-5 -mt-4 bg-wall/95 px-5 pt-3 pb-safe backdrop-blur-sm sm:static sm:mx-0 sm:mt-0 sm:bg-transparent sm:p-0 sm:backdrop-blur-none"
        data-testid="early-results-actions"
      >
        <div className="grid grid-cols-1 gap-2 sm:flex sm:flex-row sm:flex-wrap sm:items-center sm:gap-4">
          <Button asChild size="lg">
            <Link href={stagePath(sessionId, "pair")} onClick={() => logChoice(api, sessionId, "refine")} data-testid="interstitial-continue">
              Refine with quick comparisons
            </Link>
          </Button>
          <Button asChild size="lg" variant="outline">
            <Link
              href={`/s/${sessionId}/recommendations`}
              onClick={() => logChoice(api, sessionId, "skip")}
              data-testid="early-results-skip"
            >
              Skip to my recommendations
              <ArrowRight aria-hidden="true" strokeWidth={1.5} />
            </Link>
          </Button>
        </div>
      </div>
    </motion.section>
  );
}

function EarlyRec({ rec, api }: { rec: ScoredItem; api: SessionApi }) {
  const [open, setOpen] = useState(false);
  return (
    <li className="flex min-w-0 flex-col gap-1" data-testid="early-rec">
      <Plinth item={rec.item} sizes="(max-width: 640px) 30vw, 150px" maxObjectPx={150}>
        {rec.slot === "explore" && <WildcardTag />}
      </Plinth>
      <p className="mt-1 line-clamp-1 text-caption text-ink-2" title={rec.item.title}>
        {rec.item.title || categoryLabel(rec.item.category)}
      </p>
      <div className="flex">
        <WhyPopover rec={rec} api={api} open={open} onOpenChange={setOpen} />
      </div>
    </li>
  );
}
