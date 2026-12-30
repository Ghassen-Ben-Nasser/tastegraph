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
 * bucket). 'unsafe-inline' keeps Next's inline bootstrap working until the nonce policy (Phase 4).
 * Development adds 'unsafe-eval' (React dev tooling) and ws: (HMR).
 */
export function buildCsp(env: Record<string, string | undefined> = process.env): string {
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

/** Security headers on every route (review SEC-08, SEC-P2-04). */
export const SECURITY_HEADERS = [
  { key: "Content-Security-Policy", value: buildCsp() },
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
