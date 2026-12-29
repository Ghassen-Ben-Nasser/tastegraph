# syntax=docker/dockerfile:1
# TODO Phase 1: production multi-stage build with Next.js standalone output and a pinned base.
# Placeholder that builds the Day 1 web skeleton and runs it as the non-root "node" user.
FROM node:22-slim
RUN corepack enable
WORKDIR /repo
COPY package.json pnpm-workspace.yaml pnpm-lock.yaml ./
COPY apps/web apps/web
COPY packages/api-client packages/api-client
# Inlined into the client bundle at build time (see infra/docker-compose.yml build.args).
ARG NEXT_PUBLIC_API_URL=http://localhost:8000
ENV NEXT_PUBLIC_API_URL=$NEXT_PUBLIC_API_URL
RUN pnpm install --frozen-lockfile \
    && pnpm -C apps/web build \
    && chown -R node:node /repo
USER node
EXPOSE 3000
ENV PORT=3000 HOSTNAME=0.0.0.0
CMD ["pnpm", "-C", "apps/web", "start"]
