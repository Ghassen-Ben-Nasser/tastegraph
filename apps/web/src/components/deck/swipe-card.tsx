"use client";

import { animate, motion, useIsPresent, useMotionValue, useTransform, type PanInfo } from "framer-motion";
import { useRef } from "react";

import type { ItemSummary, SelectedItem, SwipeVerdict } from "@/lib/api";
import { objectPx, widestVariantPx } from "@/lib/media";

import { DURATION, EASE_EXIT, EASE_STANDARD, SNAP_SPRING } from "../motion-prefs";
import { Plinth } from "../plinth";

/** Commit thresholds (DESIGN.md 8.2; tuned in Phase 3 QA on a real phone). */
export const COMMIT_X_FRACTION = 0.3;
export const COMMIT_Y_FRACTION = 0.25;
export const COMMIT_VELOCITY = 500;

/** The widest image variant the pipeline emits today (ADR-0008 T1); the card never upscales it. */
export const CARD_OBJECT_MAX_PX = 256;
export const CARD_SIZES = `${CARD_OBJECT_MAX_PX}px`;
/** With T2 variants (512 / 1024) the desktop card plinth is 480 wide; its object box ~400. */
export const CARD_OBJECT_T2_MAX_PX = 400;

/** Object box for this item's card: grows with the widest source, never upscales it. */
export function cardObjectPx(item: ItemSummary): number {
  return objectPx(item, CARD_OBJECT_T2_MAX_PX);
}

export function cardSizes(item: ItemSummary): string {
  return `${cardObjectPx(item)}px`;
}

/** The card plinth: 360 px for T1 sources, 480 px once larger variants exist (DESIGN.md 7). */
export function cardPlinthClass(item: ItemSummary | null): string {
  return item && widestVariantPx(item) >= 512 ? "max-w-[480px]" : "max-w-[360px]";
}

/**
 * Intent-chip strength in [0, 1] for a drag offset, by the same dominant-axis rule as
 * {@link dragOutcome}: only the chip of the outcome a release would produce is shown.
 */
export function chipStrength(offset: { x: number; y: number }): { like: number; pass: number; skip: number } {
  const horizontal = Math.abs(offset.x) >= Math.abs(offset.y);
  const clamp = (v: number) => Math.max(0, Math.min(1, v));
  return {
    like: horizontal && offset.x > 0 ? clamp(offset.x / 120) : 0,
    pass: horizontal && offset.x < 0 ? clamp(-offset.x / 120) : 0,
    skip: !horizontal && offset.y > 0 ? clamp(offset.y / 100) : 0,
  };
}

/** Decide the outcome of a drag release, or null to snap back. Upward drags always snap back. */
export function dragOutcome(
  offset: { x: number; y: number },
  velocity: { x: number; y: number },
  size: { width: number; height: number },
): SwipeVerdict | null {
  const horizontal = Math.abs(offset.x) >= Math.abs(offset.y);
  if (horizontal) {
    if (offset.x > size.width * COMMIT_X_FRACTION || (velocity.x > COMMIT_VELOCITY && offset.x > 0)) return "like";
    if (offset.x < -size.width * COMMIT_X_FRACTION || (velocity.x < -COMMIT_VELOCITY && offset.x < 0)) return "dislike";
    return null;
  }
  if (offset.y > size.height * COMMIT_Y_FRACTION || (velocity.y > COMMIT_VELOCITY && offset.y > 0)) return "skip";
  return null;
}

export interface ExitCustom {
  verdict: SwipeVerdict | null;
  reduced: boolean;
}

/** Exit flies with the release velocity to ±(viewport + card) or below the viewport. */
export const cardVariants = {
  exit: (custom: ExitCustom) => {
    if (custom.reduced || !custom.verdict) {
      return { opacity: 0, transition: { duration: DURATION.reduced, ease: EASE_EXIT } };
    }
    const vw = typeof window === "undefined" ? 1200 : window.innerWidth;
    const vh = typeof window === "undefined" ? 900 : window.innerHeight;
    const duration = DURATION.slow * 0.75;
    const fade = { duration, times: [0, 0.6, 1], ease: EASE_EXIT };
    if (custom.verdict === "skip") {
      return { y: vh, opacity: [1, 1, 0], transition: { y: { duration, ease: EASE_EXIT }, opacity: fade } };
    }
    const dir = custom.verdict === "like" ? 1 : -1;
    return {
      x: dir * (vw + 480),
      opacity: [1, 1, 0],
      transition: { x: { duration, ease: EASE_EXIT }, opacity: fade },
    };
  },
};

export function SwipeCard({
  item,
  reduced,
  enterFrom,
  onCommit,
  onImageLoad,
}: {
  item: SelectedItem;
  reduced: boolean;
  /** Set when the card comes back (undo, rollback): it flies in from the side it left. */
  enterFrom: SwipeVerdict | null;
  onCommit: (verdict: SwipeVerdict) => void;
  onImageLoad: () => void;
}) {
  const ref = useRef<HTMLDivElement>(null);
  // A card that is flying out stays in the DOM until its exit ends; it is no longer "the" card.
  const present = useIsPresent();
  const x = useMotionValue(0);
  const y = useMotionValue(0);
  const rotate = useTransform(x, (v) => (reduced ? 0 : Math.max(-6, Math.min(6, v / 24))));
  const likeOpacity = useTransform([x, y], ([vx, vy]: number[]) => chipStrength({ x: vx ?? 0, y: vy ?? 0 }).like);
  const passOpacity = useTransform([x, y], ([vx, vy]: number[]) => chipStrength({ x: vx ?? 0, y: vy ?? 0 }).pass);
  const skipOpacity = useTransform([x, y], ([vx, vy]: number[]) => chipStrength({ x: vx ?? 0, y: vy ?? 0 }).skip);

  const initial = (() => {
    if (enterFrom) {
      if (reduced) return { opacity: 0 };
      const vw = typeof window === "undefined" ? 1200 : window.innerWidth;
      if (enterFrom === "skip") return { y: vw, opacity: 0 };
      return { x: (enterFrom === "like" ? 1 : -1) * vw, opacity: 0 };
    }
    return reduced ? { opacity: 0 } : { scale: 0.96 };
  })();

  const handleDragEnd = (_: unknown, info: PanInfo) => {
    const el = ref.current;
    const size = { width: el?.offsetWidth ?? 360, height: el?.offsetHeight ?? 440 };
    const verdict = dragOutcome(info.offset, info.velocity, size);
    if (verdict) {
      onCommit(verdict);
      return;
    }
    if (reduced) {
      x.set(0);
      y.set(0);
    } else {
      animate(x, 0, SNAP_SPRING);
      animate(y, 0, SNAP_SPRING);
    }
  };

  return (
    <motion.div
      ref={ref}
      className="absolute inset-0 cursor-grab touch-none active:cursor-grabbing"
      style={{ x, y, rotate, transformOrigin: "50% 100%" }}
      drag
      dragMomentum={false}
      onDragEnd={handleDragEnd}
      whileDrag={reduced ? undefined : { boxShadow: "var(--shadow-float)" }}
      initial={initial}
      animate={{ x: 0, y: 0, scale: 1, opacity: 1 }}
      transition={reduced ? { duration: DURATION.reduced } : { duration: DURATION.base, ease: EASE_STANDARD }}
      variants={cardVariants}
      exit="exit"
      data-testid={present ? "swipe-card" : "swipe-card-leaving"}
      aria-hidden={present ? undefined : true}
      data-item-id={item.item.id}
    >
      <Plinth item={item.item} sizes={cardSizes(item.item)} maxObjectPx={cardObjectPx(item.item)} priority onLoad={onImageLoad}>
        {/* Intent chips: a wall label at the top edge, never a wash over the photo. */}
        <motion.span
          aria-hidden="true"
          style={{ opacity: likeOpacity }}
          className="pointer-events-none absolute top-3 left-3 rounded-full bg-verdigris-wash px-3 py-1 text-label font-medium text-verdigris-press"
        >
          Like
        </motion.span>
        <motion.span
          aria-hidden="true"
          style={{ opacity: passOpacity }}
          className="pointer-events-none absolute top-3 right-3 rounded-full bg-shelf px-3 py-1 text-label font-medium text-ink-2"
        >
          Not for me
        </motion.span>
        <motion.span
          aria-hidden="true"
          style={{ opacity: skipOpacity }}
          className="pointer-events-none absolute top-3 left-1/2 -translate-x-1/2 rounded-full bg-shelf px-3 py-1 text-label font-medium text-ink-2"
        >
          Not sure
        </motion.span>
      </Plinth>
    </motion.div>
  );
}
