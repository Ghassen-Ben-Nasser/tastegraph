"use client";

import { motion } from "framer-motion";
import Link from "next/link";
import { useEffect, useId, useState } from "react";

import type { Recommendations, SessionApi } from "@/lib/api";
import { rememberItems } from "@/lib/item-cache";
import { withBusyRetry } from "@/lib/retry";
import { categoryLabel } from "@/lib/media";

import { DURATION, EASE_STANDARD, useMotionPrefs } from "../motion-prefs";
import { Plinth, SkeletonPlinth } from "../plinth";
import { WildcardTag } from "../recs/recommendation-card";

export const STRIP_SIZE = 6;

/** "Recommendations, updated live": refetches after each confirmed edit and cross-fades (`slow`). */
export function RecsStrip({
  api,
  revision,
  allMuted,
  href,
}: {
  api: SessionApi;
  revision: number;
  allMuted: boolean;
  href: string;
}) {
  const stripHeadingId = useId();
  const { reduced } = useMotionPrefs();
  const [recs, setRecs] = useState<Recommendations | null>(null);
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    let cancelled = false;
    // Waits out a busy API (429 / 503) like the profile read; see `readProfile`.
    withBusyRetry(() => api.getRecommendations(STRIP_SIZE))
      .then((r) => {
        if (cancelled) return;
        rememberItems(api.sessionId, r.items.map((i) => i.item));
        setRecs(r);
        setFailed(false);
      })
      .catch(() => !cancelled && setFailed(true));
    return () => {
      cancelled = true;
    };
  }, [api, revision]);

  return (
    <section aria-labelledby={stripHeadingId} className="flex flex-col gap-4" data-testid="recs-strip">
      <div className="flex items-baseline justify-between gap-4">
        <h2 id={stripHeadingId} className="text-h3 font-semibold text-ink">
          Recommendations, updated live
        </h2>
        <Link href={href} className="rounded-control text-label font-medium text-verdigris underline-offset-4 hover:underline">
          See all
        </Link>
      </div>
      {allMuted && (
        // QA3: muting every facet no longer empties the strip; the strategies fall back to
        // wildcards from the overall model, so say so and keep showing them.
        <p className="rounded-control bg-shelf p-4 text-body text-ink-2" data-testid="all-muted-note">
          Every facet is muted, so these are wildcards from your overall taste. Unmute one to steer them again.
        </p>
      )}
      {failed && !recs ? (
        <p className="rounded-control bg-shelf p-5 text-body text-ink-2">Couldn&apos;t load recommendations. Your edits are saved.</p>
      ) : !recs ? (
        <ul className="grid grid-cols-3 gap-3 sm:grid-cols-6 sm:gap-4" aria-busy="true" aria-label="Loading recommendations">
          {Array.from({ length: STRIP_SIZE }, (_, i) => (
            <li key={i}>
              <SkeletonPlinth />
            </li>
          ))}
        </ul>
      ) : (
        <motion.ul
          key={`${revision}-${recs.state_version}`}
          initial={reduced ? false : { opacity: 0.2 }}
          animate={{ opacity: 1 }}
          transition={{ duration: reduced ? 0 : DURATION.slow, ease: EASE_STANDARD }}
          className="grid grid-cols-3 gap-3 sm:grid-cols-6 sm:gap-4"
          aria-label="Top recommendations"
        >
          {recs.items.slice(0, STRIP_SIZE).map((r) => (
            <li key={r.item.id} className="flex flex-col gap-2">
              <Plinth item={r.item} sizes="(max-width: 640px) 30vw, 160px" maxObjectPx={160}>
                {r.slot === "explore" && <WildcardTag />}
              </Plinth>
              <p className="line-clamp-1 text-caption text-ink-2" title={r.item.title}>
                {r.item.title || categoryLabel(r.item.category)}
              </p>
            </li>
          ))}
        </motion.ul>
      )}
    </section>
  );
}
