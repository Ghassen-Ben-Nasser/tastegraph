/**
 * Standalone mock of the `/v1` API for running the Playwright suite without the Python stack:
 *   node e2e/mock-api.mts            # listens on MOCK_API_PORT (default 8100)
 * Behaviour is the shared, schema-typed FakeBackend used by the unit tests. The real stack is the
 * target of the QA run (`E2E_BASE_URL=http://localhost:3000`, no mock).
 */
import { readFileSync } from "node:fs";
import { createServer, type IncomingMessage, type ServerResponse } from "node:http";

import { FakeBackend, fakeItemSvg, type FakeReply } from "../src/test/fake-backend.ts";

const port = Number(process.env.MOCK_API_PORT ?? 8100);
const origin = `http://localhost:${port}`;
const backend = new FakeBackend({
  mediaBase: origin,
  // 40 per category: `seedTwoTastes` reacts to 12 of three categories and the profile-recs boost
  // test needs more than 12 unreacted pieces of the boosted one left to grow its share into.
  items: Number(process.env.MOCK_ITEMS ?? 240),
  swipeTarget: Number(process.env.MOCK_SWIPE_TARGET ?? 10),
  pairTarget: Number(process.env.MOCK_PAIR_TARGET ?? 12),
  gridTarget: Number(process.env.MOCK_GRID_TARGET ?? 1),
  // Only a real report file (e.g. from `make eval`); without one the page shows "not yet run".
  evalReport: process.env.MOCK_EVAL_REPORT ? JSON.parse(readFileSync(process.env.MOCK_EVAL_REPORT, "utf8")) : null,
});

const CORS = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Methods": "GET,POST,PATCH,PUT,OPTIONS",
  "Access-Control-Allow-Headers": "Authorization,Content-Type,Idempotency-Key,X-Request-ID",
  "Access-Control-Expose-Headers": "Retry-After,Idempotency-Replayed,X-Request-ID",
};

function send(res: ServerResponse, reply: FakeReply<unknown>) {
  res.writeHead(reply.status, {
    ...CORS,
    "Content-Type": reply.status >= 400 ? "application/problem+json" : "application/json",
    ...reply.headers,
  });
  res.end(JSON.stringify(reply.body));
}

async function readJson(req: IncomingMessage): Promise<unknown> {
  const chunks: Buffer[] = [];
  for await (const chunk of req) chunks.push(chunk as Buffer);
  const raw = Buffer.concat(chunks).toString("utf8");
  return raw ? JSON.parse(raw) : {};
}

const server = createServer(async (req, res) => {
  const url = new URL(req.url ?? "/", origin);
  const method = req.method ?? "GET";
  const auth = req.headers.authorization ?? null;
  const key = (req.headers["idempotency-key"] as string | undefined) ?? null;
  const q = url.searchParams;
  try {
    if (method === "OPTIONS") {
      res.writeHead(204, CORS);
      return res.end();
    }
    const media = url.pathname.match(/^\/media\/([A-Za-z0-9_-]+)\.svg$/);
    if (media) {
      res.writeHead(200, { ...CORS, "Content-Type": "image/svg+xml", "Cache-Control": "public, max-age=3600" });
      return res.end(fakeItemSvg(media[1]!));
    }
    if (url.pathname === "/v1/health") return send(res, { status: 200, body: { status: "ok", version: "mock" } });
    if (url.pathname === "/v1/catalog/map") return send(res, backend.getCatalogMap());
    if (url.pathname === "/v1/eval/report") return send(res, backend.getEvalReport());
    const item = url.pathname.match(/^\/v1\/items\/([^/]+)$/);
    if (item && method === "GET") return send(res, backend.getItem(item[1]!));
    if (url.pathname === "/v1/sessions" && method === "POST") return send(res, backend.createSession());
    if (url.pathname === "/v1/sessions/example" && method === "POST") {
      return send(res, backend.createExampleSession((await readJson(req)) as Parameters<FakeBackend["createExampleSession"]>[0]));
    }

    const m = url.pathname.match(/^\/v1\/sessions\/([^/]+)(\/.*)?$/);
    if (m) {
      const id = m[1]!;
      const rest = m[2] ?? "";
      if (rest === "" && method === "GET") return send(res, backend.getSession(id, auth));
      if (rest === "/next" && method === "GET") {
        const mode = (q.get("mode") ?? "swipe") as "swipe" | "pair" | "grid" | "feed";
        return send(res, backend.getNext(id, auth, mode, q.has("k") ? Number(q.get("k")) : undefined));
      }
      if (rest === "/events" && method === "POST") {
        const body = (await readJson(req)) as Parameters<FakeBackend["postEvent"]>[3];
        const nextMode = q.get("next_mode") as "swipe" | "pair" | "grid" | "feed" | null;
        return send(
          res,
          backend.postEvent(id, auth, key, body, {
            ...(nextMode ? { next_mode: nextMode } : {}),
            ...(q.has("next_k") ? { next_k: Number(q.get("next_k")) } : {}),
          }),
        );
      }
      if (rest === "/journey" && method === "POST") {
        const body = (await readJson(req)) as Parameters<FakeBackend["postJourneyEvent"]>[2];
        return send(res, backend.postJourneyEvent(id, auth, body));
      }
      if (rest === "/profile" && method === "PATCH") {
        const body = (await readJson(req)) as Parameters<FakeBackend["editProfile"]>[3];
        return send(res, backend.editProfile(id, auth, key, body));
      }
      if (rest === "/recommendations" && method === "GET") {
        return send(
          res,
          backend.getRecommendations(
            id,
            auth,
            q.has("n") ? Number(q.get("n")) : undefined,
            q.has("diversity") ? Number(q.get("diversity")) : undefined,
          ),
        );
      }
      if (rest === "/profile" && method === "GET") return send(res, backend.getProfile(id, auth));
      if (rest === "/lab" && method === "GET") return send(res, backend.getLab(id, auth));
      if (rest === "/lab" && method === "POST") {
        const body = ((await readJson(req)) ?? {}) as Parameters<FakeBackend["compareStrategies"]>[2];
        return send(res, backend.compareStrategies(id, auth, body));
      }
      if (rest === "/strategy" && method === "PUT") {
        const body = (await readJson(req)) as Parameters<FakeBackend["setStrategy"]>[2];
        return send(res, backend.setStrategy(id, auth, body));
      }
      const explain = rest.match(/^\/items\/([^/]+)\/explanation$/);
      if (explain && method === "GET") return send(res, backend.getExplanation(id, auth, explain[1]!));
    }
    send(res, { status: 404, body: { type: "urn:tastegraph:problem:not-found", title: "Not found", status: 404 } });
  } catch (error) {
    send(res, { status: 500, body: { type: "about:blank", title: String(error), status: 500 } });
  }
});

server.listen(port, () => {
  console.log(`mock API on ${origin}`);
});
