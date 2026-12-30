import { clsx, type ClassValue } from "clsx";
import { extendTailwindMerge } from "tailwind-merge";

/**
 * tailwind-merge must know the custom type scale (globals.css `--text-*`), otherwise it reads
 * `text-label` as a colour and drops it next to `text-plinth`.
 */
const twMerge = extendTailwindMerge({
  extend: {
    classGroups: {
      "font-size": [
        { text: ["display", "title", "h1", "h2", "facet", "h3", "body", "label", "caption", "lab", "lab-mono"] },
      ],
      rounded: [{ rounded: ["plinth", "control"] }],
      shadow: [{ shadow: ["float"] }],
    },
  },
});

/** Merge class names, letting later Tailwind utilities win over earlier ones. */
export function cn(...inputs: ClassValue[]): string {
  return twMerge(clsx(inputs));
}

/**
 * A 44 px tall tap area around a short text control without changing its layout (QA3-X15): an
 * invisible absolutely positioned ::after extends the hit box 12 px above and below and 4 px to
 * each side. For links and buttons in headers and running text, where a taller box would move
 * the line or the header.
 */
export const TAP_AREA = "relative after:absolute after:-inset-x-1 after:-inset-y-3 after:content-['']";
