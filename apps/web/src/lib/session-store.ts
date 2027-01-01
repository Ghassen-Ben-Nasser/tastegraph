/**
 * Anonymous session persistence. The resume token lives in localStorage only (never in the URL);
 * the session id is in the URL, so a refresh or a shared tab resumes the same session.
 */
const KEY = "tastegraph.sessions.v1";
const MAX_SESSIONS = 5;

export interface StoredSession {
  id: string;
  token: string;
  /** ms since epoch; the most recent one is offered as "Resume where you left off". */
  updatedAt: number;
}

function storage(): Storage | null {
  try {
    return typeof window === "undefined" ? null : window.localStorage;
  } catch {
    return null; // Storage disabled (privacy mode, sandboxed iframe).
  }
}

function readAll(): StoredSession[] {
  const raw = storage()?.getItem(KEY);
  if (!raw) return [];
  try {
    const parsed: unknown = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    return parsed.filter(
      (s): s is StoredSession =>
        typeof s === "object" &&
        s !== null &&
        typeof (s as StoredSession).id === "string" &&
        typeof (s as StoredSession).token === "string" &&
        typeof (s as StoredSession).updatedAt === "number",
    );
  } catch {
    return [];
  }
}

/**
 * Above MAX_SESSIONS, drop the oldest example clone first (never the one just saved, at index 0),
 * so opening the example a few times never pushes the visitor's own session out (review UX-ER-02).
 */
function trim(sessions: StoredSession[]): StoredSession[] {
  const kept = [...sessions];
  const examples = new Set(exampleIds());
  while (kept.length > MAX_SESSIONS) {
    let drop = kept.length - 1;
    for (let i = kept.length - 1; i > 0; i--) {
      if (examples.has(kept[i]!.id)) {
        drop = i;
        break;
      }
    }
    kept.splice(drop, 1);
  }
  return kept;
}

function writeAll(sessions: StoredSession[]): void {
  try {
    storage()?.setItem(KEY, JSON.stringify(trim(sessions)));
  } catch {
    // Quota exceeded or storage disabled: the session still works until the tab closes.
  }
}

export function saveSession(id: string, token: string, now: number = Date.now()): void {
  const rest = readAll().filter((s) => s.id !== id);
  writeAll([{ id, token, updatedAt: now }, ...rest]);
}

export function getSessionToken(id: string): string | null {
  return readAll().find((s) => s.id === id)?.token ?? null;
}

export function touchSession(id: string, now: number = Date.now()): void {
  const token = getSessionToken(id);
  if (token) saveSession(id, token, now);
}

/**
 * The session "Resume" opens: the visitor's own most recent one. An example clone is offered only
 * when this browser has no session of its own (review UX-ER-02: peeking at the example must not
 * take over Resume).
 */
export function latestSession(): StoredSession | null {
  const all = readAll().sort((a, b) => b.updatedAt - a.updatedAt);
  const examples = new Set(exampleIds());
  return all.find((s) => !examples.has(s.id)) ?? all[0] ?? null;
}

export function forgetSession(id: string): void {
  writeAll(readAll().filter((s) => s.id !== id));
}

/** Sessions this browser cloned from the example (landing "See an example result"). */
const EXAMPLE_KEY = "tastegraph.examples.v1";

function exampleIds(): string[] {
  try {
    const parsed: unknown = JSON.parse(storage()?.getItem(EXAMPLE_KEY) ?? "[]");
    return Array.isArray(parsed) ? parsed.filter((x): x is string => typeof x === "string") : [];
  } catch {
    return [];
  }
}

export function markExample(id: string): void {
  try {
    storage()?.setItem(EXAMPLE_KEY, JSON.stringify([id, ...exampleIds().filter((x) => x !== id)].slice(0, MAX_SESSIONS)));
  } catch {
    // Storage full or disabled: the example still opens, without its note.
  }
}

export function isExample(id: string): boolean {
  return exampleIds().includes(id);
}
