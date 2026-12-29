"use client";

import { MotionConfig, useReducedMotion } from "framer-motion";
import { createContext, useContext, type ReactNode } from "react";

/** Motion tokens from DESIGN.md section 8.1, in seconds for Framer Motion. */
export const EASE_STANDARD = [0.2, 0, 0, 1] as const;
export const EASE_EXIT = [0.4, 0, 1, 1] as const;
export const DURATION = { instant: 0.09, quick: 0.16, base: 0.24, slow: 0.4, reduced: 0.12 } as const;
export const SNAP_SPRING = { type: "spring", stiffness: 420, damping: 36, mass: 0.9 } as const;

const ReducedMotionContext = createContext<boolean>(false);

/**
 * Reads `prefers-reduced-motion` once and shares it (DESIGN.md 8.4). Components read
 * `useMotionPrefs()` and pick their designed reduced variant; MotionConfig also makes Framer
 * Motion drop transform animations for any component that does not.
 */
export function MotionPrefs({ children, reduced }: { children: ReactNode; reduced?: boolean }) {
  const system = useReducedMotion() ?? false;
  const value = reduced ?? system;
  return (
    <ReducedMotionContext.Provider value={value}>
      <MotionConfig reducedMotion={value ? "always" : "never"}>{children}</MotionConfig>
    </ReducedMotionContext.Provider>
  );
}

export function useMotionPrefs(): { reduced: boolean } {
  return { reduced: useContext(ReducedMotionContext) };
}
