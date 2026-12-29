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

function writeAll(sessions: StoredSession[]): void {
  try {
    storage()?.setItem(KEY, JSON.stringify(sessions.slice(0, MAX_SESSIONS)));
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

export function latestSession(): StoredSession | null {
  const all = readAll().sort((a, b) => b.updatedAt - a.updatedAt);
  return all[0] ?? null;
}

export function forgetSession(id: string): void {
  writeAll(readAll().filter((s) => s.id !== id));
}
