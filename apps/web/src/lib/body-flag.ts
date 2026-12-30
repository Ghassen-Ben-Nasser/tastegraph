"use client";

import { useEffect } from "react";

const counts = new Map<string, number>();

/**
 * Mark `<body>` with `data-{name}` while the calling component is mounted and visible.
 *
 * Next.js 16 (cacheComponents) keeps recently visited routes in the DOM inside a hidden React
 * `<Activity>`, so a CSS `body:has([data-x])` rule would still match a page that is no longer
 * shown. Activity runs effect cleanups when it hides a route, so an effect-driven flag tracks
 * what is actually on screen. Counted, so two flaggers never clear each other.
 */
export function useBodyFlag(name: string, on = true): void {
  useEffect(() => {
    if (!on) return;
    const attr = `data-${name}`;
    counts.set(name, (counts.get(name) ?? 0) + 1);
    document.body.setAttribute(attr, "");
    return () => {
      const n = (counts.get(name) ?? 1) - 1;
      counts.set(name, n);
      if (n <= 0) document.body.removeAttribute(attr);
    };
  }, [name, on]);
}
