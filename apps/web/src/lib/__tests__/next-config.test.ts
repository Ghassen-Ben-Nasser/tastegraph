import { describe, expect, it } from "vitest";

import nextConfig, { SECURITY_HEADERS } from "../../../next.config";

describe("SEC-08: security headers", () => {
  it("sends nosniff, a referrer policy and anti-framing headers on every route", async () => {
    const rules = await nextConfig.headers!();
    expect(rules).toEqual([{ source: "/(.*)", headers: SECURITY_HEADERS }]);
    const byKey = Object.fromEntries(SECURITY_HEADERS.map((h) => [h.key, h.value]));
    expect(byKey["X-Content-Type-Options"]).toBe("nosniff");
    expect(byKey["X-Frame-Options"]).toBe("DENY");
    expect(byKey["Referrer-Policy"]).toBe("strict-origin-when-cross-origin");
    expect(byKey["Content-Security-Policy"]).toContain("frame-ancestors 'none'");
  });
});
