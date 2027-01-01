/**
 * MSW handlers for the `/v1` contract, typed from the generated `paths` (openapi-msw): paths,
 * path params, query params and request bodies are checked against docs/api/openapi.yaml.
 * Behaviour lives in FakeBackend.
 */
import type { paths } from "@tastegraph/api-client";
import { HttpResponse } from "msw";
import { createOpenApiHttp } from "openapi-msw";

import { API_URL } from "@/lib/config";

import { FakeBackend, type FakeReply } from "../fake-backend";

function reply<T>(r: FakeReply<T>) {
  const isError = r.status >= 400;
  return HttpResponse.json(r.body as Record<string, unknown>, {
    status: r.status,
    headers: { ...(isError ? { "Content-Type": "application/problem+json" } : {}), ...r.headers },
  });
}

export function createHandlers(backend: FakeBackend, baseUrl: string = API_URL) {
  const http = createOpenApiHttp<paths>({ baseUrl });

  const record = (method: string, request: Request, body: unknown) => {
    const url = new URL(request.url);
    backend.log.push({
      method,
      path: url.pathname + url.search,
      headers: Object.fromEntries(request.headers.entries()),
      body,
    });
    return backend.takeFailure(method, url.pathname);
  };

  return [
    http.post("/v1/sessions", ({ request, response }) => {
      const failure = record("POST", request, null);
      return response.untyped(reply(failure ?? backend.createSession()));
    }),

    http.post("/v1/sessions/example", async ({ request, response }) => {
      const body = await request.json().catch(() => null);
      const failure = record("POST", request, body);
      return response.untyped(reply(failure ?? backend.createExampleSession(body)));
    }),

    http.post("/v1/sessions/{session_id}/journey", async ({ request, params, response }) => {
      const body = await request.json();
      const failure = record("POST", request, body);
      return response.untyped(reply(failure ?? backend.postJourneyEvent(params.session_id, request.headers.get("Authorization"), body)));
    }),

    http.get("/v1/sessions/{session_id}", ({ request, params, response }) => {
      const failure = record("GET", request, null);
      return response.untyped(reply(failure ?? backend.getSession(params.session_id, request.headers.get("Authorization"))));
    }),

    http.get("/v1/sessions/{session_id}/next", ({ request, params, query, response }) => {
      const failure = record("GET", request, null);
      const mode = query.get("mode") ?? "swipe";
      const k = query.get("k");
      return response.untyped(
        reply(
          failure ??
            backend.getNext(
              params.session_id,
              request.headers.get("Authorization"),
              mode,
              k === null ? undefined : Number(k),
            ),
        ),
      );
    }),

    http.post("/v1/sessions/{session_id}/events", async ({ request, params, query, response }) => {
      const body = await request.json();
      const failure = record("POST", request, body);
      const nextMode = query.get("next_mode");
      const nextK = query.get("next_k");
      const result =
        failure ??
        backend.postEvent(
          params.session_id,
          request.headers.get("Authorization"),
          request.headers.get("Idempotency-Key"),
          body,
          {
            ...(nextMode ? { next_mode: nextMode } : {}),
            ...(nextK ? { next_k: Number(nextK) } : {}),
          },
        );
      if (backend.takeLostResponse("POST", new URL(request.url).pathname)) return HttpResponse.error();
      return response.untyped(reply(result));
    }),

    http.patch("/v1/sessions/{session_id}/profile", async ({ request, params, response }) => {
      const body = await request.json();
      const failure = record("PATCH", request, body);
      return response.untyped(
        reply(
          failure ??
            backend.editProfile(
              params.session_id,
              request.headers.get("Authorization"),
              request.headers.get("Idempotency-Key"),
              body,
            ),
        ),
      );
    }),

    http.get("/v1/sessions/{session_id}/recommendations", ({ request, params, query, response }) => {
      const failure = record("GET", request, null);
      const n = query.get("n");
      const diversity = query.get("diversity");
      return response.untyped(
        reply(
          failure ??
            backend.getRecommendations(
              params.session_id,
              request.headers.get("Authorization"),
              n === null ? undefined : Number(n),
              diversity === null ? undefined : Number(diversity),
            ),
        ),
      );
    }),

    http.get("/v1/sessions/{session_id}/items/{item_id}/explanation", ({ request, params, response }) => {
      const failure = record("GET", request, null);
      return response.untyped(
        reply(failure ?? backend.getExplanation(params.session_id, request.headers.get("Authorization"), params.item_id)),
      );
    }),

    http.get("/v1/sessions/{session_id}/profile", ({ request, params, response }) => {
      const failure = record("GET", request, null);
      return response.untyped(reply(failure ?? backend.getProfile(params.session_id, request.headers.get("Authorization"))));
    }),

    http.get("/v1/sessions/{session_id}/lab", ({ request, params, response }) => {
      const failure = record("GET", request, null);
      return response.untyped(reply(failure ?? backend.getLab(params.session_id, request.headers.get("Authorization"))));
    }),

    http.post("/v1/sessions/{session_id}/lab", async ({ request, params, response }) => {
      const body = await request.json().catch(() => ({}));
      const failure = record("POST", request, body);
      return response.untyped(reply(failure ?? backend.compareStrategies(params.session_id, request.headers.get("Authorization"), body ?? {})));
    }),

    http.put("/v1/sessions/{session_id}/strategy", async ({ request, params, response }) => {
      const body = await request.json();
      const failure = record("PUT", request, body);
      return response.untyped(reply(failure ?? backend.setStrategy(params.session_id, request.headers.get("Authorization"), body)));
    }),

    http.get("/v1/items/{item_id}", ({ request, params, response }) => {
      const failure = record("GET", request, null);
      return response.untyped(reply(failure ?? backend.getItem(params.item_id)));
    }),

    http.get("/v1/eval/report", ({ request, response }) => {
      const failure = record("GET", request, null);
      return response.untyped(reply(failure ?? backend.getEvalReport()));
    }),

    http.get("/v1/catalog/map", ({ request, response }) => {
      const failure = record("GET", request, null);
      return response.untyped(reply(failure ?? backend.getCatalogMap()));
    }),
  ];
}
