import path from "node:path";

import type { NextConfig } from "next";

/**
 * Baseline security headers (review SEC-08). The CSP sets only the directives that cannot break
 * Next's inline bootstrap scripts; a full script-src policy with nonces is a Phase 4 item.
 */
export const SECURITY_HEADERS = [
  { key: "Content-Security-Policy", value: "frame-ancestors 'none'; base-uri 'self'; object-src 'none'" },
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
