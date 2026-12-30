import { ApiError } from "./api";

export const DEFAULT_RETRY_DELAYS_MS: readonly number[] = [400, 1200];

const sleep = (ms: number) => new Promise<void>((resolve) => setTimeout(resolve, ms));

/**
 * Run one request, retrying transient failures (network, 5xx, in-flight) after each delay. The
 * caller must keep the request body identical across attempts (same Idempotency-Key and
 * `client_ts`) so a retry after a lost response is an idempotent replay (review C1).
 */
export async function withRetry<T>(fn: () => Promise<T>, delays: readonly number[] = DEFAULT_RETRY_DELAYS_MS): Promise<T> {
  for (let attempt = 0; ; attempt++) {
    try {
      return await fn();
    } catch (error) {
      const delay = delays[attempt];
      if (error instanceof ApiError && error.retryable && delay !== undefined) {
        await sleep(delay);
        continue;
      }
      throw error;
    }
  }
}

/** Any thrown value as an ApiError (non-API errors count as a dropped connection). */
export function asApiError(error: unknown): ApiError {
  return error instanceof ApiError ? error : new ApiError("network", null, null);
}

/**
 * Failures that end the stage for good: the session is gone (expired / unknown) or full (hit the
 * server's event cap, SEC-P2-02). Neither is retried; the view shows a terminal state.
 */
export function terminalStatus(error: unknown): "gone" | "full" | null {
  if (!(error instanceof ApiError)) return null;
  if (error.sessionGone) return "gone";
  if (error.sessionFull) return "full";
  return null;
}

/** Cap on one busy wait, whatever `Retry-After` says. */
export const MAX_BUSY_WAIT_MS = 5000;

/**
 * Milliseconds to wait before retrying a request the API refused because it was busy: 429 from
 * the Lab rate bucket (`POST .../lab`, `PUT .../strategy`: burst 5, then 1/s) or 503 when the
 * Lab worker pool is saturated (review SEC-P2-01). `Retry-After` is honoured (default 1 s,
 * capped at {@link MAX_BUSY_WAIT_MS}). Null for every other failure.
 */
export function busyDelayMs(error: unknown): number | null {
  if (!(error instanceof ApiError)) return null;
  if (error.kind !== "rate-limited" && !(error.kind === "server" && error.status === 503)) return null;
  return Math.min(MAX_BUSY_WAIT_MS, Math.max(0, (error.retryAfter ?? 1) * 1000));
}

/**
 * Run a read-only Lab request, waiting out "busy" refusals (see {@link busyDelayMs}) up to
 * `attempts` extra times. Only for requests that are safe to repeat (the Lab comparison).
 */
export async function withBusyRetry<T>(fn: () => Promise<T>, attempts = 2, wait: (ms: number) => Promise<void> = sleep): Promise<T> {
  for (let attempt = 0; ; attempt++) {
    try {
      return await fn();
    } catch (error) {
      const delay = busyDelayMs(error);
      if (delay === null || attempt >= attempts) throw error;
      await wait(delay);
    }
  }
}

/** Toast copy for a strategy switch that did not save. */
export function switchFailureMessage(error: unknown): string {
  const err = asApiError(error);
  if (err.kind === "network") return "The switch didn't save. The connection dropped. Try again.";
  if (busyDelayMs(err) !== null) {
    const seconds = Math.max(1, Math.round((busyDelayMs(err) ?? 1000) / 1000));
    return `The switch didn't save. The Lab is busy; wait ${seconds} ${seconds === 1 ? "second" : "seconds"} and try again.`;
  }
  if (err.sessionFull) return "The switch didn't save. This session has reached its event limit.";
  return "The switch didn't save. The server didn't accept it.";
}
