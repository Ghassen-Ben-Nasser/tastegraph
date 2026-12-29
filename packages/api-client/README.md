# @tastegraph/api-client

Typed client for the Tastegraph API. `src/schema.d.ts` is **generated** from the FastAPI OpenAPI
schema with `openapi-typescript`; runtime calls use `openapi-fetch`. Never hand-write request or
response types here.

- `make api-client` (or `pnpm -C packages/api-client generate`) — generate from
  `docs/api/openapi.yaml` (override with `OPENAPI_SOURCE=...`).
- `pnpm -C packages/api-client generate:live` — generate from a running API
  (`API_URL`, default `http://localhost:8000`).
