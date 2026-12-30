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

/** Reactions that count as "pieces you liked" (UX4-03: pair wins are counted apart). */
const LIKED = new Set(["liked", "saved", "grid_picked"]);
const POSITIVE = new Set([...LIKED, "pair_won"]);

/** Copy per transition (DESIGN.md 13). `to` is the stage the person is about to enter. */
const COPY: Record<Exclude<InteractionMode, "swipe">, { title: string; next: string; action: string }> = {
  pair: {
    title: "Good start. Now a few side-by-side choices.",
    next: "Next, two pieces at a time. Choosing between them tells the system which differences matter to you.",
    action: "Start comparing",
  },
  grid: {
    title: "That narrowed it down. Now pick favourites.",
    next: "Next, a grid of nine. Pick any you love, or none of them.",
    action: "Start picking",
  },
  feed: {
    title: "Your recommendations are ready.",
    next: "They draw on every reaction so far. Keep reacting there and the list keeps learning.",
    action: "See recommendations",
  },
};

type Transition = Exclude<InteractionMode, "swipe">;

/** The stage that just ended, by the interstitial that follows it. */
const FINISHED: Record<Transition, string> = { pair: "Browse", grid: "Compare", feed: "Pick" };
const ORDER: Transition[] = ["pair", "grid", "feed"];

/** What one interstitial showed, kept per session so the next one can say what changed. */
export interface StageSnapshot {
  reactions: number;
  looks: number;
  facetLabels: string[];
}

export interface LearnedSummary {
  reactions: number;
  /** Liked, saved and grid-picked pieces (not pair wins). */
  liked: number;
  /** Side-by-side choices won (`pair_won`), phrased apart from likes. */
  pairWins: number;
  /** Positives, newest first: the evidence the stage that just ended added comes first. */
  likedItems: ItemSummary[];
  facetLabels: string[];
  /** Unmuted facets ("looks"). */
  looks: number;
}

/**
 * What the system has learned so far, in plain counts and guessed words (never percentages).
 * `profile.reactions` is in event order (latest event per item); positives are read newest first
 * so each interstitial leads with what its stage added (UX4-03), not the first Browse likes.
 */
export function summarise(profile: TasteProfile, sessionId: string): LearnedSummary {
  const latest = new Map<string, string>();
  for (const r of [...profile.reactions].reverse()) if (!latest.has(r.item_id)) latest.set(r.item_id, r.reaction);
  const positives = [...latest].filter(([, r]) => POSITIVE.has(r)).map(([id]) => id);
  const fromFacets = profile.facets.flatMap((f) => f.representative_items);
  const known = new Map<string, ItemSummary>();
  for (const it of [...recallItems(sessionId, positives), ...fromFacets]) known.set(it.id, it);
  const likedItems = positives.map((id) => known.get(id)).filter((i): i is ItemSummary => i !== undefined);
  const live = profile.facets.filter((f) => !f.muted);
  const facetLabels = facetWords(
    live
      .filter((f) => f.label)
      .sort((a, b) => b.weight - a.weight)
      .map((f) => f.label!),
  );
  return {
    reactions: profile.interaction_count,
    liked: [...latest.values()].filter((r) => LIKED.has(r)).length,
    pairWins: [...latest.values()].filter((r) => r === "pair_won").length,
    likedItems,
    facetLabels,
    looks: live.length,
  };
}

function snapshotKey(sessionId: string): string {
  return `tastegraph.interstitials.${sessionId}`;
}

function readSnapshots(sessionId: string): Partial<Record<Transition, StageSnapshot>> {
  try {
    const raw = window.sessionStorage.getItem(snapshotKey(sessionId));
    const parsed: unknown = raw ? JSON.parse(raw) : {};
    return typeof parsed === "object" && parsed !== null ? (parsed as Partial<Record<Transition, StageSnapshot>>) : {};
  } catch {
    return {};
  }
}

/**
 * Store this interstitial's snapshot and return the one shown before it (the nearest earlier
 * stage), so a reload of the same interstitial still compares with the stage before.
 */
export function exchangeSnapshot(sessionId: string, to: Transition, now: StageSnapshot): StageSnapshot | null {
  if (typeof window === "undefined") return null;
  const all = readSnapshots(sessionId);
  const earlier = ORDER.slice(0, ORDER.indexOf(to)).reverse();
  const previous = earlier.map((t) => all[t]).find((x): x is StageSnapshot => x !== undefined) ?? null;
  try {
    window.sessionStorage.setItem(snapshotKey(sessionId), JSON.stringify({ ...all, [to]: now }));
  } catch {
    // Storage full or disabled: the next interstitial then shows no change line.
  }
  return previous;
}

const plural = (n: number, one: string, many: string) => `${n} ${n === 1 ? one : many}`;

/** The counts sentence: likes and side-by-side choices apart (UX4-03). */
export function countsText(s: Pick<LearnedSummary, "reactions" | "liked" | "pairWins">): string {
  const parts = [plural(s.liked, "piece you liked", "pieces you liked")];
  if (s.pairWins > 0) parts.push(plural(s.pairWins, "side-by-side choice", "side-by-side choices"));
  return `So far: ${plural(s.reactions, "reaction", "reactions")}, ${joinWords(parts)}.`;
}

/**
 * The pattern sentence. The first interstitial introduces "a first pattern"; later ones say
 * "your pattern so far" and, against the previous interstitial, what the stage changed.
 */
export function patternText(
  s: Pick<LearnedSummary, "reactions" | "facetLabels" | "looks">,
  to: Transition,
  previous: StageSnapshot | null,
): { pattern: string | null; change: string | null } {
  const words = joinWords(s.facetLabels);
  const pattern = s.facetLabels.length === 0 ? null : to === "pair" ? "A first pattern, in our best guess at words:" : "Your pattern so far:";
  if (to === "pair" || previous === null) return { pattern: pattern && words ? pattern : null, change: null };
  const stage = FINISHED[to];
  const added = Math.max(0, s.reactions - previous.reactions);
  const changes: string[] = [];
  const before = joinWords(previous.facetLabels);
  if (words && before && words.toLowerCase() !== before.toLowerCase()) changes.push(`the words moved from “${before}”`);
  if (s.looks !== previous.looks) changes.push(`${plural(s.looks, "look", "looks")} now, ${s.looks > previous.looks ? "up" : "down"} from ${previous.looks}`);
  const change =
    `${stage} added ${plural(added, "reaction", "reactions")}` +
    (changes.length > 0 ? `: ${joinWords(changes)}.` : added > 0 ? "; the pattern's words held." : ".");
  return { pattern, change };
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
  to: Transition;
  href: string;
  sessionId: string;
  onContinue?: () => void;
}) {
  const interstitialHeadingId = useId();
  const { reduced } = useMotionPrefs();
  const [summary, setSummary] = useState<LearnedSummary | null>(null);
  const [previous, setPrevious] = useState<StageSnapshot | null>(null);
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
      .then((p) => {
        if (cancelled) return;
        const next = summarise(p, sessionId);
        setPrevious(exchangeSnapshot(sessionId, to, { reactions: next.reactions, looks: next.looks, facetLabels: next.facetLabels }));
        setSummary(next);
      })
      .catch(() => !cancelled && setFailed(true));
    return () => {
      cancelled = true;
    };
  }, [api, sessionId, to]);
  const words = summary ? patternText(summary, to, previous) : null;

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
          {summary && words ? (
            <>
              <p data-testid="interstitial-counts">
                {countsText(summary)}
                {words.pattern && (
                  <>
                    {" "}
                    {words.pattern} <span className="hedge text-ink">{joinWords(summary.facetLabels)}</span>.
                  </>
                )}
              </p>
              {words.change && (
                <p className="mt-1" data-testid="interstitial-change">
                  {words.change}
                </p>
              )}
            </>
          ) : failed ? (
            <p>Your reactions are saved.</p>
          ) : (
            <p className="sr-only">Loading what we learned so far</p>
          )}
        </div>
      </div>

      {summary && summary.likedItems.length > 0 && (
        <ul className="grid grid-cols-4 gap-3 sm:gap-4" aria-label="Your newest likes, newest first" data-testid="interstitial-items">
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
