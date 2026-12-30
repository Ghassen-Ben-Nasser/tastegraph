import { describe, expect, it } from "vitest";

import { dragOutcome } from "@/components/deck/swipe-card";

import { ApiError, newIdempotencyKey, toApiError } from "../api";
import { mediaUrl, srcSetFor } from "../media";
import { adjustCompleted, countLabel } from "../progress";
import { forgetSession, getSessionToken, latestSession, saveSession } from "../session-store";

describe("session-store", () => {
  it("saves, finds, orders by recency and forgets sessions", () => {
    saveSession("a", "token-a", 1);
    saveSession("b", "token-b", 2);
    expect(getSessionToken("a")).toBe("token-a");
    expect(latestSession()?.id).toBe("b");
    saveSession("a", "token-a", 3);
    expect(latestSession()?.id).toBe("a");
    forgetSession("a");
    expect(getSessionToken("a")).toBeNull();
  });

  it("survives corrupt storage", () => {
    window.localStorage.setItem("tastegraph.sessions.v1", "{not json");
    expect(latestSession()).toBeNull();
    saveSession("c", "t", 1);
    expect(getSessionToken("c")).toBe("t");
  });
});

describe("media", () => {
  it("passes absolute URLs through and prefixes root-relative ones", () => {
    expect(mediaUrl("https://cdn.example/x.webp")).toBe("https://cdn.example/x.webp");
    expect(mediaUrl("/images/x/256.webp", "http://api:8000")).toBe("http://api:8000/images/x/256.webp");
  });

  it("builds a srcset per format, narrowest first", () => {
    const set = srcSetFor(
      [
        { format: "webp", width: 256, height: 256, url: "https://m/b.webp" },
        { format: "avif", width: 160, height: 160, url: "https://m/a.avif" },
        { format: "webp", width: 160, height: 160, url: "https://m/a.webp" },
      ],
      "webp",
    );
    expect(set).toBe("https://m/a.webp 160w, https://m/b.webp 256w");
    expect(srcSetFor([], "avif")).toBeNull();
  });
});

describe("api errors", () => {
  const res = (status: number, headers: Record<string, string> = {}) => new Response(null, { status, headers });

  it("maps statuses and problem types to actionable kinds", () => {
    expect(toApiError(undefined, null).kind).toBe("network");
    expect(toApiError(res(401), null).sessionGone).toBe(true);
    expect(toApiError(res(404), null).sessionGone).toBe(true);
    expect(toApiError(res(409), { type: "urn:tastegraph:problem:idempotency-in-flight", title: "x", status: 409 }).kind).toBe("in-flight");
    expect(toApiError(res(409), { type: "urn:tastegraph:problem:version-conflict", title: "x", status: 409 }).kind).toBe("conflict");
    const limited = toApiError(res(429, { "Retry-After": "7" }), null);
    expect(limited.kind).toBe("rate-limited");
    expect(limited.retryAfter).toBe(7);
    expect(toApiError(res(503), null).retryable).toBe(true);
    expect(new ApiError("validation", 422, null).retryable).toBe(false);
  });

  it("C2: 405 / 501 are 'unsupported' and other 4xx are not retried as server errors", () => {
    for (const status of [405, 501]) {
      const err = toApiError(res(status), null);
      expect(err.kind).toBe("unsupported");
      expect(err.retryable).toBe(false);
    }
    for (const status of [403, 413, 415]) expect(toApiError(res(status), null).retryable).toBe(false);
    for (const status of [500, 502, 503, 504, 408]) expect(toApiError(res(status), null).kind).toBe("server");
  });

  it("creates distinct v4 idempotency keys", () => {
    const a = newIdempotencyKey();
    expect(a).toMatch(/^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/);
    expect(newIdempotencyKey()).not.toBe(a);
  });
});

describe("progress", () => {
  const p = {
    current_stage: 1,
    stages: [
      { stage: 1, mode: "swipe" as const, target: 10, completed: 3 },
      { stage: 2, mode: "pair" as const, target: 12, completed: 0 },
      { stage: 3, mode: "grid" as const, target: 1, completed: 0 },
    ],
  };
  it("labels counts in words and adjusts optimistically without going negative", () => {
    expect(countLabel(p.stages[0]!)).toBe("3 of about 10");
    // QA3: no "Round 1 of about 1".
    expect(countLabel({ mode: "grid", completed: 0, target: 1 } as never)).toBe("last round");
    expect(countLabel({ mode: "grid", completed: 0, target: 3 } as never)).toBe("Round 1 of about 3");
    expect(countLabel({ mode: "grid", completed: 5, target: 3 } as never)).toBe("Round 3 of about 3");
    expect(adjustCompleted(p, "swipe", 2)!.stages[0]!.completed).toBe(5);
    expect(adjustCompleted(p, "swipe", -9)!.stages[0]!.completed).toBe(0);
  });
});

describe("dragOutcome", () => {
  const size = { width: 360, height: 360 };
  const still = { x: 0, y: 0 };
  it("commits past 30% of the width or on a fast flick, snaps back otherwise", () => {
    expect(dragOutcome({ x: 120, y: 5 }, still, size)).toBe("like");
    expect(dragOutcome({ x: -120, y: 0 }, still, size)).toBe("dislike");
    expect(dragOutcome({ x: 40, y: 0 }, { x: 900, y: 0 }, size)).toBe("like");
    expect(dragOutcome({ x: 40, y: 0 }, still, size)).toBeNull();
  });
  it("commits 'not sure' downward past 25% of the height; upward always snaps back", () => {
    expect(dragOutcome({ x: 0, y: 100 }, still, size)).toBe("skip");
    expect(dragOutcome({ x: 0, y: -200 }, { x: 0, y: -900 }, size)).toBeNull();
  });
});

describe("cn", () => {
  it("keeps a custom font size next to a text colour", async () => {
    const { cn } = await import("../utils");
    expect(cn("text-label text-ink", "text-plinth")).toBe("text-label text-plinth");
    expect(cn("text-label", "text-body")).toBe("text-body");
  });
});
