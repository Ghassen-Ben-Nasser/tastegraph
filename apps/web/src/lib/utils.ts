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
