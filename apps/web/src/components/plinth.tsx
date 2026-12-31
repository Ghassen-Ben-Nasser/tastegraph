"use client";

import { ImageOff } from "lucide-react";
import { motion } from "framer-motion";
import { useState } from "react";

import type { ItemSummary } from "@/lib/api";
import { altText, imageSources } from "@/lib/media";
import { cn } from "@/lib/utils";

import { DURATION, EASE_STANDARD, useMotionPrefs } from "./motion-prefs";

export interface PlinthProps {
  item: ItemSummary;
  /** `sizes` for the srcset; the object is inset 8% inside the square plinth. */
  sizes: string;
  className?: string;
  /** Classes for the object (photo) only, e.g. dimming it without dimming overlaid chips. */
  objectClassName?: string;
  /** Selected plinths take the wash; the photo multiplies into it (DESIGN.md 7). */
  selected?: boolean;
  /** Thumbnails inside a white popover sit on `shelf`, multiplied like a selected plinth. */
  onShelf?: boolean;
  priority?: boolean;
  onLoad?: () => void;
  /** Decorative uses (salon hang) hide the image from assistive tech. */
  decorative?: boolean;
  /**
   * Largest CSS size the object may be drawn at (the widest pre-generated variant, DESIGN.md 7
   * T1). On larger plinths the inset grows instead of upscaling a 256 px source.
   */
  maxObjectPx?: number;
  children?: React.ReactNode;
}

/**
 * A white square tile with the object standing on it: the photo's own white background merges
 * into the plinth. LQIP blur-up first, full image fades in over `quick`; instant swap when
 * motion is reduced. Broken images keep the plinth, an "image off" icon and the title; assistive
 * tech hears "Image unavailable: <title>".
 */
export function Plinth({
  item,
  sizes,
  className,
  objectClassName,
  selected = false,
  onShelf = false,
  priority = false,
  onLoad,
  decorative = false,
  maxObjectPx,
  children,
}: PlinthProps) {
  const { reduced } = useMotionPrefs();
  const [loaded, setLoaded] = useState(false);
  const [failed, setFailed] = useState(false);
  const sources = imageSources(item);
  const blur = item.image.blur_data_url ?? null;

  return (
    <div
      className={cn(
        "relative aspect-square w-full overflow-hidden rounded-plinth",
        selected ? "bg-verdigris-wash" : onShelf ? "bg-shelf" : "bg-plinth",
        className,
      )}
      data-testid="plinth"
    >
      <div
        // A dimming class (e.g. a disliked rec) is for the photo; it would push the placeholder's
        // caption below AA contrast, so the placeholder is drawn undimmed.
        className={cn("absolute inset-[8%]", !failed && objectClassName)}
        data-testid="plinth-object"
        style={maxObjectPx ? { inset: `max(8%, calc((100% - ${maxObjectPx}px) / 2))` } : undefined}
      >
        {failed ? (
          // The only visible words are the title, so a wrapping control named "Prefer: <title>"
          // still contains its visible label (WCAG 2.5.3); "Image unavailable" goes into the
          // accessible name (and the hover tooltip) instead. Decorative uses stay hidden.
          <div
            role={decorative ? undefined : "img"}
            aria-label={decorative ? undefined : `Image unavailable: ${item.title}`}
            aria-hidden={decorative || undefined}
            title={decorative ? undefined : "Image unavailable"}
            className="flex h-full flex-col items-center justify-center gap-2 text-center text-ink"
            data-testid="plinth-unavailable"
          >
            <ImageOff aria-hidden="true" className="size-5" strokeWidth={1.5} />
            {!decorative && <span className="line-clamp-2 text-caption">{item.title}</span>}
          </div>
        ) : (
          <>
            {blur && !loaded && (
              // eslint-disable-next-line @next/next/no-img-element -- inline LQIP data URL
              <img
                src={blur}
                alt=""
                aria-hidden="true"
                className="absolute inset-0 h-full w-full scale-105 object-contain blur-[12px]"
              />
            )}
            <motion.picture
              className="absolute inset-0 block"
              initial={false}
              animate={{ opacity: loaded || !blur ? 1 : 0 }}
              transition={{ duration: reduced ? 0 : DURATION.quick, ease: EASE_STANDARD }}
            >
              {sources.avif && <source type="image/avif" srcSet={sources.avif} sizes={sizes} />}
              {sources.webp && <source type="image/webp" srcSet={sources.webp} sizes={sizes} />}
              {/* eslint-disable-next-line @next/next/no-img-element -- pre-generated variants, no runtime optimisation (ADR-0008) */}
              <img
                src={sources.fallback}
                srcSet={sources.jpeg ?? undefined}
                sizes={sizes}
                alt={decorative ? "" : altText(item)}
                aria-hidden={decorative || undefined}
                title={decorative ? undefined : item.title}
                width={item.image.width}
                height={item.image.height}
                draggable={false}
                loading={priority ? "eager" : "lazy"}
                fetchPriority={priority ? "high" : "auto"}
                decoding="async"
                onLoad={() => {
                  setLoaded(true);
                  onLoad?.();
                }}
                onError={() => setFailed(true)}
                className={cn(
                  "h-full w-full object-contain select-none",
                  (selected || onShelf) && "mix-blend-multiply",
                )}
              />
            </motion.picture>
          </>
        )}
      </div>
      {children}
    </div>
  );
}

/** Static skeleton plinth: shelf-toned with a hairline inset, no shimmer (DESIGN.md 12). */
export function SkeletonPlinth({ className }: { className?: string }) {
  return (
    <div
      aria-hidden="true"
      data-testid="skeleton-plinth"
      className={cn("aspect-square w-full rounded-plinth bg-shelf ring-1 ring-hairline ring-inset", className)}
    />
  );
}
