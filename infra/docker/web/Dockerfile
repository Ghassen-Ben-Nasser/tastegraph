# syntax=docker/dockerfile:1
# Tastegraph web: Next.js standalone output, multi-stage, non-root, with a healthcheck.
# Build context is the repo root (see infra/docker-compose.yml).

# Pinned by tag and multi-arch index digest (review SEC-P4-05; `docker buildx imagetools inspect`).
ARG NODE_IMAGE=node:22.20.0-bookworm-slim@sha256:b21fe589dfbe5cc39365d0544b9be3f1f33f55f3c86c87a76ff65a02f8f5848e

# ---- deps: install only the web app and its workspace dependency --------------------------
FROM ${NODE_IMAGE} AS deps
# pnpm version matches package.json "packageManager" (corepack in Node 22.20 cannot run pnpm 12).
# The registry tarball is verified against a pinned SHA-512 before install (review SEC-P4-05).
COPY scripts/ci/install-pnpm.sh /tmp/install-pnpm.sh
RUN bash /tmp/install-pnpm.sh && rm /tmp/install-pnpm.sh && pnpm config set store-dir /pnpm/store
WORKDIR /repo
COPY package.json pnpm-workspace.yaml pnpm-lock.yaml ./
COPY apps/web/package.json apps/web/package.json
COPY packages/api-client/package.json packages/api-client/package.json
RUN --mount=type=cache,id=pnpm-store,target=/pnpm/store \
    pnpm install --frozen-lockfile --filter "@tastegraph/web..."

# ---- build --------------------------------------------------------------------------------
FROM deps AS build
COPY apps/web apps/web
COPY packages/api-client packages/api-client
# NEXT_PUBLIC_* values are inlined into the client bundle at build time.
ARG NEXT_PUBLIC_API_URL=http://localhost:8000
ARG NEXT_PUBLIC_MEDIA_URL=
ARG NEXT_PUBLIC_REPO_URL=
ENV NEXT_PUBLIC_API_URL=$NEXT_PUBLIC_API_URL \
    NEXT_PUBLIC_MEDIA_URL=$NEXT_PUBLIC_MEDIA_URL \
    NEXT_PUBLIC_REPO_URL=$NEXT_PUBLIC_REPO_URL \
    NEXT_TELEMETRY_DISABLED=1
RUN pnpm -C apps/web build

# ---- runtime: only the traced standalone server ------------------------------------------
FROM ${NODE_IMAGE} AS runtime
ENV NODE_ENV=production NEXT_TELEMETRY_DISABLED=1 PORT=3000 HOSTNAME=0.0.0.0
WORKDIR /app
# outputFileTracingRoot is the repo root, so server.js sits under apps/web in the bundle.
COPY --from=build --chown=node:node /repo/apps/web/.next/standalone ./
COPY --from=build --chown=node:node /repo/apps/web/.next/static ./apps/web/.next/static
COPY --from=build --chown=node:node /repo/apps/web/public ./apps/web/public
USER node
EXPOSE 3000
HEALTHCHECK --interval=10s --timeout=3s --start-period=15s --retries=5 \
  CMD ["node", "-e", "fetch('http://127.0.0.1:3000/').then(r => process.exit(r.ok ? 0 : 1)).catch(() => process.exit(1))"]
CMD ["node", "apps/web/server.js"]
