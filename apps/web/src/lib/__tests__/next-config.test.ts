import { describe, expect, it } from "vitest";

import nextConfig, { SECURITY_HEADERS, buildCsp } from "../../../next.config";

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

  it("SEC-P2-04: the CSP limits scripts, connections and images to this origin, the API and media", () => {
    const csp = buildCsp({ NODE_ENV: "production", NEXT_PUBLIC_API_URL: "https://api.example.test/v1/", NEXT_PUBLIC_MEDIA_URL: "https://cdn.example.test/img" });
    const directive = (name: string) => csp.split("; ").find((d) => d.startsWith(`${name} `)) ?? "";
    expect(directive("default-src")).toBe("default-src 'self'");
    expect(directive("connect-src")).toBe("connect-src 'self' https://api.example.test");
    expect(directive("img-src")).toBe("img-src 'self' data: blob: https://cdn.example.test https://api.example.test");
    expect(directive("script-src")).toBe("script-src 'self' 'unsafe-inline'");
    expect(directive("form-action")).toBe("form-action 'self'");
    expect(directive("frame-ancestors")).toBe("frame-ancestors 'none'");
    expect(directive("object-src")).toBe("object-src 'none'");
  });

  it("SEC-P2-04: media defaults to the API origin; development allows eval and HMR sockets only there", () => {
    const prod = buildCsp({ NODE_ENV: "production", NEXT_PUBLIC_API_URL: "http://localhost:8100" });
    expect(prod).toContain("img-src 'self' data: blob: http://localhost:8100;");
    expect(prod).not.toContain("unsafe-eval");
    expect(prod).not.toContain("ws:");
    const dev = buildCsp({ NODE_ENV: "development" });
    expect(dev).toContain("script-src 'self' 'unsafe-inline' 'unsafe-eval'");
    expect(dev).toContain("connect-src 'self' http://localhost:8000 ws:");
    const byKey = Object.fromEntries(SECURITY_HEADERS.map((h) => [h.key, h.value]));
    expect(byKey["Content-Security-Policy"]).toContain("connect-src 'self'");
  });

  it("DS-P7-10: a Vercel Production or Preview build fails without the API and media origins", () => {
    for (const VERCEL_ENV of ["production", "preview"]) {
      expect(() => buildCsp({ NODE_ENV: "production", VERCEL_ENV })).toThrow(/NEXT_PUBLIC_API_URL, NEXT_PUBLIC_MEDIA_URL/);
      expect(() => buildCsp({ NODE_ENV: "production", VERCEL_ENV, NEXT_PUBLIC_API_URL: "https://api.example.test" })).toThrow(/NEXT_PUBLIC_MEDIA_URL/);
      expect(() => buildCsp({ NODE_ENV: "production", VERCEL_ENV, NEXT_PUBLIC_API_URL: "not a url", NEXT_PUBLIC_MEDIA_URL: "https://m.example.test" })).toThrow(/NEXT_PUBLIC_API_URL/);
      const csp = buildCsp({ NODE_ENV: "production", VERCEL_ENV, NEXT_PUBLIC_API_URL: "https://api.example.test", NEXT_PUBLIC_MEDIA_URL: "https://m.example.test" });
      expect(csp).toContain("connect-src 'self' https://api.example.test");
      expect(csp).not.toContain("localhost");
    }
    // Local and CI builds (no VERCEL_ENV) keep the localhost fallback.
    expect(buildCsp({ NODE_ENV: "production" })).toContain("connect-src 'self' http://localhost:8000");
  });
});
