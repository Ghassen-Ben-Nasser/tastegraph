import path from "node:path";

import type { NextConfig } from "next";

function originOf(url: string | undefined): string | null {
  if (!url) return null;
  try {
    return new URL(url).origin;
  } catch {
    return null;
  }
}

/**
 * Content-Security-Policy built from the build-time env (SEC-P2-04). Scripts, styles and fonts
 * come from this origin only; images and API calls may also go to the API origin and the media
 * origin (NEXT_PUBLIC_MEDIA_URL; set it when images are served from another host, e.g. an S3
 * bucket). Development adds 'unsafe-eval' (React dev tooling) and ws: (HMR).
 *
 * script-src keeps 'unsafe-inline' for Next's inline bootstrap and flight-data scripts. A nonce
 * policy (review SEC-P4-06) needs every page rendered per request, because Next can only stamp a
 * nonce into HTML it renders for that request; every route here is a prerendered static shell
 * (`cacheComponents`), so a nonce would turn all of them dynamic and lose static caching. Decision
 * (Phase 5): keep the static pages and 'unsafe-inline' while the app renders no user- or
 * catalog-supplied HTML (no XSS sink: React escapes every string, no dangerouslySetInnerHTML);
 * revisit with Next's hash-based SRI once it is stable. The resume token in localStorage is the
 * asset this protects.
 */
export function buildCsp(env: Record<string, string | undefined> = process.env): string {
  // Review DS-P7-10: a Vercel build (Production or Preview) without these values would ship a
  // CSP pointing at http://localhost:8000, and every API call and image would be blocked. Fail
  // the build instead. Local and CI builds (no VERCEL_ENV) keep the localhost fallback.
  if (env.VERCEL_ENV === "production" || env.VERCEL_ENV === "preview") {
    const missing = ["NEXT_PUBLIC_API_URL", "NEXT_PUBLIC_MEDIA_URL"].filter((k) => !originOf(env[k]));
    if (missing.length > 0) {
      throw new Error(
        `${missing.join(", ")} must be set to an absolute URL for the Vercel ${env.VERCEL_ENV} environment (docs/DEPLOY.md §4.4)`,
      );
    }
  }
  const api = originOf(env.NEXT_PUBLIC_API_URL) ?? "http://localhost:8000";
  const media = originOf(env.NEXT_PUBLIC_MEDIA_URL) ?? api;
  const dev = env.NODE_ENV === "development";
  const sources = (...xs: string[]) => [...new Set(xs)].join(" ");
  return [
    "default-src 'self'",
    `script-src ${sources("'self'", "'unsafe-inline'", ...(dev ? ["'unsafe-eval'"] : []))}`,
    "style-src 'self' 'unsafe-inline'",
    `img-src ${sources("'self'", "data:", "blob:", media, api)}`,
    `connect-src ${sources("'self'", api, ...(dev ? ["ws:"] : []))}`,
    "font-src 'self'",
    "form-action 'self'",
    "frame-ancestors 'none'",
    "base-uri 'self'",
    "object-src 'none'",
  ].join("; ");
}

/**
 * Browser features the app never uses, switched off for every frame (review SEC-P4-06). The swipe
 * deck needs pointer events only; nothing asks for sensors, media capture or payments.
 */
export const PERMISSIONS_POLICY = [
  "camera=()",
  "microphone=()",
  "geolocation=()",
  "payment=()",
  "usb=()",
  "accelerometer=()",
  "gyroscope=()",
  "magnetometer=()",
  "browsing-topics=()",
].join(", ");

/** Security headers on every route (review SEC-08, SEC-P2-04, SEC-P4-06). */
export const SECURITY_HEADERS = [
  { key: "Content-Security-Policy", value: buildCsp() },
  { key: "Permissions-Policy", value: PERMISSIONS_POLICY },
  { key: "X-Frame-Options", value: "DENY" },
  { key: "X-Content-Type-Options", value: "nosniff" },
  { key: "Referrer-Policy", value: "strict-origin-when-cross-origin" },
];

const nextConfig: NextConfig = {
  async headers() {
    return [{ source: "/(.*)", headers: SECURITY_HEADERS }];
  },
  // Docker: a minimal server.js plus traced node_modules (infra/docker/web/Dockerfile).
  output: "standalone",
  // Trace from the monorepo root so the workspace package is included in the standalone output.
  outputFileTracingRoot: path.join(import.meta.dirname, "../.."),
  // The generated API client ships TypeScript source.
  transpilePackages: ["@tastegraph/api-client"],
  cacheComponents: true,
  // The idle dev badge sits bottom-left, on top of the fixed mobile action bar's Undo.
  devIndicators: false,
  partialPrefetching: true,
  poweredByHeader: false,
  turbopack: {
    root: path.join(import.meta.dirname, "../.."),
    rules: {
      "*.css": {
        loaders: ["@tailwindcss/turbopack"],
        as: "*.css",
      },
    },
  },
};

export default nextConfig;
