import { describe, expect, it, vi } from "vitest";

import { ApiError, toApiError } from "../api";
import { busyDelayMs, MAX_BUSY_WAIT_MS, switchFailureMessage, withBusyRetry } from "../retry";

const response = (status: number, headers: Record<string, string> = {}) => new Response(null, { status, headers });

describe("Lab busy handling (review SEC-P2-01)", () => {
  it("reads Retry-After on 429 and on a shed 503", () => {
    expect(toApiError(response(429, { "Retry-After": "2" }), null).retryAfter).toBe(2);
    const shed = toApiError(response(503, { "Retry-After": "1" }), null);
    expect(shed.kind).toBe("server");
    expect(shed.retryAfter).toBe(1);
    expect(toApiError(response(500), null).retryAfter).toBeNull();
  });

  it("treats only 429 and 503 as busy, honouring and capping Retry-After", () => {
    expect(busyDelayMs(new ApiError("rate-limited", 429, null, 2))).toBe(2000);
    expect(busyDelayMs(new ApiError("rate-limited", 429, null))).toBe(1000);
    expect(busyDelayMs(new ApiError("server", 503, null, 1))).toBe(1000);
    expect(busyDelayMs(new ApiError("server", 503, null, 60))).toBe(MAX_BUSY_WAIT_MS);
    expect(busyDelayMs(new ApiError("server", 500, null))).toBeNull();
    expect(busyDelayMs(new ApiError("validation", 422, null))).toBeNull();
    expect(busyDelayMs(new Error("x"))).toBeNull();
  });

  it("retries a busy comparison after the delay, then gives up", async () => {
    const wait = vi.fn(() => Promise.resolve());
    const fn = vi
      .fn<() => Promise<string>>()
      .mockRejectedValueOnce(new ApiError("rate-limited", 429, null, 1))
      .mockResolvedValueOnce("ok");
    await expect(withBusyRetry(fn, 2, wait)).resolves.toBe("ok");
    expect(fn).toHaveBeenCalledTimes(2);
    expect(wait).toHaveBeenCalledWith(1000);

    const always = vi.fn<() => Promise<string>>().mockRejectedValue(new ApiError("server", 503, null, 1));
    await expect(withBusyRetry(always, 2, wait)).rejects.toBeInstanceOf(ApiError);
    expect(always).toHaveBeenCalledTimes(3);

    const other = vi.fn<() => Promise<string>>().mockRejectedValue(new ApiError("validation", 422, null));
    await expect(withBusyRetry(other, 2, wait)).rejects.toBeInstanceOf(ApiError);
    expect(other).toHaveBeenCalledTimes(1);
  });

  it("explains a busy or full switch instead of a generic refusal", () => {
    expect(switchFailureMessage(new ApiError("rate-limited", 429, null, 2))).toMatch(/busy; wait 2 seconds/);
    expect(switchFailureMessage(new ApiError("server", 503, null, 1))).toMatch(/busy; wait 1 second /);
    expect(switchFailureMessage(new ApiError("session-full", 422, null))).toMatch(/event limit/);
    expect(switchFailureMessage(new ApiError("network", null, null))).toMatch(/connection dropped/);
    expect(switchFailureMessage(new ApiError("validation", 422, null))).toMatch(/didn't accept it/);
  });
});
