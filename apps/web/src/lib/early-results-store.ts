/**
 * Sessions whose early-results screen (after stage 1) is showing and not yet answered.
 *
 * The screen has no route of its own: it replaces the swipe deck on /browse when stage 1 ends.
 * Without this marker a refresh or a resume lost it for good, and /browse went on serving swipes
 * past the target (review UX-ER-03). It is set when the screen appears and cleared when the visitor
 * picks "Refine" or "Skip", or reaches a later stage by another way.
 */
const KEY = "tastegraph.early-results.v1";
const MAX = 5;

function storage(): Storage | null {
  try {
    return typeof window === "undefined" ? null : window.localStorage;
  } catch {
    return null;
  }
}

function read(): string[] {
  try {
    const parsed: unknown = JSON.parse(storage()?.getItem(KEY) ?? "[]");
    return Array.isArray(parsed) ? parsed.filter((x): x is string => typeof x === "string") : [];
  } catch {
    return [];
  }
}

function write(ids: string[]): void {
  try {
    storage()?.setItem(KEY, JSON.stringify(ids.slice(0, MAX)));
  } catch {
    // Storage full or disabled: the screen still shows this time, it just isn't restored.
  }
}

export function markEarlyResults(sessionId: string): void {
  write([sessionId, ...read().filter((x) => x !== sessionId)]);
}

export function earlyResultsPending(sessionId: string): boolean {
  return read().includes(sessionId);
}

export function clearEarlyResults(sessionId: string): void {
  if (earlyResultsPending(sessionId)) write(read().filter((x) => x !== sessionId));
}
