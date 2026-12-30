import type { InteractionMode, StageProgressData } from "./api";

export const STAGE_LABELS: Record<InteractionMode, string> = {
  swipe: "Browse",
  pair: "Compare",
  grid: "Pick",
  feed: "Recommendations",
};

export type StageInfo = StageProgressData["stages"][number];

export function stageFor(progress: StageProgressData | null, mode: InteractionMode): StageInfo | null {
  return progress?.stages.find((s) => s.mode === mode) ?? null;
}

/** "6 of about 10": "about" because strategies may end a stage early (DESIGN.md 9.2). */
export function countLabel(stage: StageInfo | null): string | null {
  if (!stage) return null;
  if (stage.mode === "grid") {
    // QA3: a one-round stage read "Round 1 of about 1"; say "last round" instead.
    if (stage.target <= 1) return "last round";
    return `Round ${Math.min(stage.completed + 1, stage.target)} of about ${stage.target}`;
  }
  return `${stage.completed} of about ${stage.target}`;
}

export function stageComplete(stage: StageInfo | null): boolean {
  return stage !== null && stage.completed >= stage.target;
}

/** Shift one stage's `completed` by `delta` (optimistic updates), never below 0. */
export function adjustCompleted(
  progress: StageProgressData | null,
  mode: InteractionMode,
  delta: number,
): StageProgressData | null {
  if (!progress || delta === 0) return progress;
  return {
    ...progress,
    stages: progress.stages.map((s) =>
      s.mode === mode ? { ...s, completed: Math.max(0, s.completed + delta) } : s,
    ),
  };
}
