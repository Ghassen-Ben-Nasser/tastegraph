import type { InteractionMode, StageProgressData } from "./api";

/** Route segment per journey stage; stage 4 (onboarding done) is the recommendations feed. */
export const STAGE_ROUTE: Record<InteractionMode, string> = {
  swipe: "browse",
  pair: "compare",
  grid: "pick",
  feed: "recommendations",
};

export function stagePath(sessionId: string, mode: InteractionMode): string {
  return `/s/${sessionId}/${STAGE_ROUTE[mode]}`;
}

/**
 * The mode of the current stage, from the API's `progress` (never from UI constants): the stage
 * whose number is `current_stage`, or the feed once onboarding is done.
 */
export function currentMode(progress: StageProgressData): InteractionMode {
  if (progress.current_stage >= 4) return "feed";
  return progress.stages.find((s) => s.stage === progress.current_stage)?.mode ?? "feed";
}

/** The mode that follows `mode` in the API's stage order (the feed after the last stage). */
export function nextMode(progress: StageProgressData, mode: InteractionMode): InteractionMode {
  const ordered = [...progress.stages].sort((a, b) => a.stage - b.stage);
  const i = ordered.findIndex((s) => s.mode === mode);
  if (i < 0) return "feed";
  return ordered[i + 1]?.mode ?? "feed";
}

/** Header links for stages that are done (the rail makes them revisitable). */
export function stageHrefs(sessionId: string, progress: StageProgressData | null): Partial<Record<number, string>> {
  const hrefs: Partial<Record<number, string>> = { 4: `/s/${sessionId}/profile` };
  for (const s of progress?.stages ?? []) hrefs[s.stage] = stagePath(sessionId, s.mode);
  return hrefs;
}
