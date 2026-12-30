"use client";

import { motion } from "framer-motion";
import Link from "next/link";
import { useEffect, useId, useRef, useState } from "react";

import type { InteractionMode, ItemSummary, SessionApi, TasteProfile } from "@/lib/api";
import { recallItems } from "@/lib/item-cache";
import { cn } from "@/lib/utils";

import { DURATION, EASE_STANDARD, useMotionPrefs } from "../motion-prefs";
import { Plinth } from "../plinth";
import { Button } from "../ui/button";

const POSITIVE = new Set(["liked", "saved", "pair_won", "grid_picked"]);

/** Copy per transition (DESIGN.md 13). `to` is the stage the person is about to enter. */
const COPY: Record<Exclude<InteractionMode, "swipe">, { title: string; next: string; action: string }> = {
  pair: {
    title: "Good start. Now a few side-by-side choices.",
    next: "Next, two pieces at a time. Choosing between them tells the system which differences matter to you.",
    action: "Start comparing",
  },
  grid: {
    title: "That narrowed it down. Now pick favourites.",
    next: "Next, a grid of nine. Pick up to three you love, or none of them.",
    action: "Start picking",
  },
  feed: {
    title: "Your recommendations are ready.",
    next: "They draw on every reaction so far. Keep reacting there and the list keeps learning.",
    action: "See recommendations",
  },
};

export interface LearnedSummary {
  reactions: number;
  liked: number;
  likedItems: ItemSummary[];
  facetLabels: string[];
}

/** What the system has learned so far, in plain counts and guessed words (never percentages). */
export function summarise(profile: TasteProfile, sessionId: string): LearnedSummary {
  const likedIds = [...new Set(profile.reactions.filter((r) => POSITIVE.has(r.reaction)).map((r) => r.item_id))];
  const fromFacets = profile.facets.flatMap((f) => f.representative_items);
  const known = new Map<string, ItemSummary>();
  for (const it of [...recallItems(sessionId, likedIds), ...fromFacets]) known.set(it.id, it);
  const likedItems = likedIds.map((id) => known.get(id)).filter((i): i is ItemSummary => i !== undefined);
  const facetLabels = facetWords(
    profile.facets
      .filter((f) => !f.muted && f.label)
      .sort((a, b) => b.weight - a.weight)
      .map((f) => f.label!),
  );
  return { reactions: profile.interaction_count, liked: likedIds.length, likedItems, facetLabels };
}

/**
 * Facet labels already join words with " · " ("cabinet · chair"). Split them, drop repeats across
 * facets (heaviest facet first) and keep at most `max` words, so the sentence reads
 * "cabinet, chair and frame" rather than "cabinet · chair, chair and frame" (UX2-11).
 */
export function facetWords(labels: readonly string[], max = 3): string[] {
  const out: string[] = [];
  for (const label of labels) {
    for (const raw of label.split("·")) {
      const word = raw.trim();
      if (word && !out.some((w) => w.toLowerCase() === word.toLowerCase())) out.push(word);
      if (out.length >= max) return out;
    }
  }
  return out;
}

export function joinWords(words: string[]): string {
  if (words.length <= 1) return words[0] ?? "";
  return `${words.slice(0, -1).join(", ")} and ${words[words.length - 1]}`;
}

/**
 * A short designed pause between stages: what the system learned so far (counts from the API,
 * liked thumbnails, the first guessed facet words in italic serif), then one action onward.
 * Focus moves to the heading so the change of context is announced (DESIGN.md 11).
 */
export function StageInterstitial({
  api,
  to,
  href,
  sessionId,
  onContinue,
}: {
  api: SessionApi;
  to: Exclude<InteractionMode, "swipe">;
  href: string;
  sessionId: string;
  onContinue?: () => void;
}) {
  const interstitialHeadingId = useId();
  const { reduced } = useMotionPrefs();
  const [summary, setSummary] = useState<LearnedSummary | null>(null);
  const [failed, setFailed] = useState(false);
  const heading = useRef<HTMLHeadingElement>(null);
  const copy = COPY[to];

  useEffect(() => {
    heading.current?.focus();
  }, []);

  useEffect(() => {
    let cancelled = false;
    api
      .getProfile()
      .then((p) => !cancelled && setSummary(summarise(p, sessionId)))
      .catch(() => !cancelled && setFailed(true));
    return () => {
      cancelled = true;
    };
  }, [api, sessionId]);

  return (
    <motion.section
      aria-labelledby={interstitialHeadingId}
      className="flex w-full max-w-[720px] flex-col gap-8 pt-4 sm:pt-10"
      initial={reduced ? false : { opacity: 0 }}
      animate={{ opacity: 1 }}
      transition={{ duration: reduced ? 0 : DURATION.slow, ease: EASE_STANDARD }}
      data-testid="stage-interstitial"
    >
      <div className="flex flex-col gap-3">
        <h1 id={interstitialHeadingId} ref={heading} tabIndex={-1} className="text-h2 font-medium text-ink focus:outline-none">
          {copy.title}
        </h1>
        <div className="min-h-[3.25rem] text-body text-ink-2" aria-live="polite">
          {summary ? (
            <p>
              So far: {summary.reactions} {summary.reactions === 1 ? "reaction" : "reactions"}, {summary.liked}{" "}
              {summary.liked === 1 ? "piece" : "pieces"} you liked.
              {summary.facetLabels.length > 0 && (
                <>
                  {" "}
                  A first pattern, in our best guess at words:{" "}
                  <span className="hedge text-ink">{joinWords(summary.facetLabels)}</span>.
                </>
              )}
            </p>
          ) : failed ? (
            <p>Your reactions are saved.</p>
          ) : (
            <p className="sr-only">Loading what we learned so far</p>
          )}
        </div>
      </div>

      {summary && summary.likedItems.length > 0 && (
        <ul className="grid grid-cols-4 gap-3 sm:gap-4" aria-label="Pieces you liked so far">
          {summary.likedItems.slice(0, 4).map((item, i) => (
            <li key={item.id} className={cn(i % 2 === 1 && "translate-y-4")}>
              <Plinth item={item} sizes="(max-width: 640px) 22vw, 160px" maxObjectPx={144} />
            </li>
          ))}
        </ul>
      )}

      <p className="max-w-[60ch] text-body text-ink-2">{copy.next}</p>
      <div className="flex flex-wrap items-center gap-6">
        <Button asChild size="lg">
          <Link href={href} onClick={onContinue} data-testid="interstitial-continue">
            {copy.action}
          </Link>
        </Button>
        <Link
          href={`/s/${sessionId}/profile`}
          className="rounded-control text-label font-medium text-ink-2 underline-offset-4 hover:text-ink hover:underline"
        >
          See your profile so far
        </Link>
      </div>
    </motion.section>
  );
}
