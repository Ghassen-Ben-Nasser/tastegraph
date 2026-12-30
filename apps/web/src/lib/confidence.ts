/**
 * Confidence in words (DESIGN.md 9.6): never a percentage. The API's `confidence` (0..1, from
 * posterior variance and support) maps to three steps. The cut points are provisional design
 * values, not measurements; DESIGN.md 17 keeps "thresholds set from eval data" open.
 */
export const CONFIDENCE_CUTS = { fairly: 0.4, confident: 0.7 } as const;

export type ConfidenceStep = 1 | 2 | 3;

/**
 * The words never claim more than the evidence: a facet built from fewer than
 * `SUPPORT_CAPS.fairly` picks stays an "Early guess", and one built from fewer than
 * `SUPPORT_CAPS.confident` picks is at most "Fairly sure", whatever the model's confidence says.
 */
export const SUPPORT_CAPS = { fairly: 3, confident: 8 } as const;

export function confidenceStep(confidence: number, support: number): ConfidenceStep {
  const byConfidence: ConfidenceStep =
    confidence >= CONFIDENCE_CUTS.confident ? 3 : confidence >= CONFIDENCE_CUTS.fairly ? 2 : 1;
  const bySupport: ConfidenceStep = support < SUPPORT_CAPS.fairly ? 1 : support < SUPPORT_CAPS.confident ? 2 : 3;
  return Math.min(byConfidence, bySupport) as ConfidenceStep;
}

const WORDS: Record<ConfidenceStep, string> = { 1: "Early guess", 2: "Fairly sure", 3: "Confident" };

export function confidenceWords(confidence: number, support: number): string {
  return WORDS[confidenceStep(confidence, support)];
}

/** "based on 9 picks" — the supporting count always travels with the words. */
export function supportWords(count: number): string {
  return `based on ${count} ${count === 1 ? "pick" : "picks"}`;
}

/** Exploration value in words, for the slider's `aria-valuetext`. */
export function explorationWords(value: number): string {
  if (value < 0.2) return "close to my picks";
  if (value < 0.45) return "mostly my picks";
  if (value <= 0.55) return "balanced";
  if (value <= 0.8) return "more surprises";
  return "mostly surprises";
}
