// k6 load test: the realistic Tastegraph journey, one anonymous session per VU iteration.
//
//   create session -> 10 swipes (next_mode=swipe, k=3) -> 12 pairs (next_mode=pair, k=1)
//   -> one 3x3 grid -> recommendations (n=24) -> one "why" explanation -> profile
//   -> catalog map (ETag revalidation after the first fetch) -> one profile edit
//   -> recommendations again (the edit invalidates the memo).
//
// This mirrors what the web client sends (apps/web/src/components/{deck,pair,grid}): every
// evidence event carries an Idempotency-Key and asks for the following selection in the same
// round trip. Think times are drawn per step so the 50 sessions do not move in lockstep.
//
// Usage (see docs/perf.md for the exact run):
//   k6 run -e API=http://localhost:58620 -e VUS=50 -e STEADY=5m scripts/perf/journey.js
//
// Env: API (base URL), VUS (peak concurrent sessions, default 50), RAMP (default 1m),
// STEADY (default 5m), STRATEGY (default: the server's), THINK (mean think time in s between interactions, default 1.0),
// SUMMARY (path of the JSON summary written by handleSummary, default perf-summary.json).
import http from "k6/http";
import { check, fail, sleep } from "k6";
import { Counter, Trend } from "k6/metrics";
import exec from "k6/execution";

const API = __ENV.API || "http://localhost:8000";
const VUS = Number(__ENV.VUS || 50);
const RAMP = __ENV.RAMP || "1m";
const STEADY = __ENV.STEADY || "5m";
const THINK = Number(__ENV.THINK || 1.0);
const SUMMARY = __ENV.SUMMARY || "perf-summary.json";
// Optional strategy for new sessions (rocchio_mmr | bayes_bt | multifacet | hybrid | ...);
// unset = the API's TASTEGRAPH_DEFAULT_STRATEGY.
const STRATEGY = __ENV.STRATEGY || "";

// One Trend per logical endpoint (k6 tags group the URL, but named trends keep the summary
// readable and carry p50/p95/p99).
const ENDPOINTS = [
  "create_session",
  "next_swipe",
  "event_swipe",
  "next_pair",
  "event_pair",
  "next_grid",
  "event_grid",
  "recommendations",
  "explanation",
  "profile_get",
  "catalog_map",
  "profile_patch",
];
const trends = Object.fromEntries(ENDPOINTS.map((e) => [e, new Trend(`ep_${e}`, true)]));
const failures = Object.fromEntries(ENDPOINTS.map((e) => [e, new Counter(`fail_${e}`)]));
const journeys = new Counter("journeys_completed");
const rateLimited = new Counter("http_429");

export const options = {
  scenarios: {
    journey: {
      executor: "ramping-vus",
      startVUs: 0,
      stages: [
        { duration: RAMP, target: VUS },
        { duration: STEADY, target: VUS },
        { duration: "20s", target: 0 },
      ],
      gracefulRampDown: "30s",
      gracefulStop: "30s",
    },
  },
  summaryTrendStats: ["avg", "min", "med", "p(95)", "p(99)", "max", "count"],
  // ADR-0006 budgets: next-item p95 < 120 ms, recommendations p95 < 300 ms (server side).
  thresholds: {
    ep_next_swipe: ["p(95)<120"],
    ep_event_swipe: ["p(95)<120"],
    ep_next_pair: ["p(95)<120"],
    ep_event_pair: ["p(95)<120"],
    ep_next_grid: ["p(95)<120"],
    ep_event_grid: ["p(95)<120"],
    ep_recommendations: ["p(95)<300"],
    http_req_failed: ["rate<0.01"],
  },
};

let idem = 0;
function key() {
  idem += 1;
  return `k6-${exec.vu.idInTest}-${exec.vu.iterationInScenario}-${idem}`;
}

function think(scale = 1) {
  // Exponential-ish think time with a floor, mean ~ THINK * scale seconds.
  sleep(Math.max(0.2, -Math.log(1 - Math.random()) * THINK * scale));
}

function call(name, method, url, body, headers, expected) {
  const params = { headers, tags: { ep: name }, responseCallback: http.expectedStatuses(...expected) };
  const res =
    method === "GET"
      ? http.get(url, params)
      : http.request(method, url, body === null ? null : JSON.stringify(body), params);
  trends[name].add(res.timings.duration);
  if (res.status === 429) rateLimited.add(1);
  const ok = check(res, { [`${name} ${expected.join("/")}`]: (r) => expected.includes(r.status) });
  if (!ok) failures[name].add(1);
  return ok ? res : null;
}

function authHeaders(token, extra = {}) {
  return { Authorization: `Bearer ${token}`, "Content-Type": "application/json", ...extra };
}

let mapEtag = null;

export default function journey() {
  const created = call(
    "create_session",
    "POST",
    `${API}/v1/sessions`,
    STRATEGY ? { strategy: STRATEGY } : {},
    { "Content-Type": "application/json" },
    [201],
  );
  if (!created) return;
  const body = created.json();
  const sid = body.session.id;
  const token = body.resume_token;
  const base = `${API}/v1/sessions/${sid}`;
  const h = () => authHeaders(token, { "Idempotency-Key": key() });

  // --- Stage 1: 10 swipes
  let res = call("next_swipe", "GET", `${base}/next?mode=swipe&k=3`, null, authHeaders(token), [200]);
  if (!res) return;
  let sel = res.json();
  for (let i = 0; i < 10; i += 1) {
    think();
    if (!sel || sel.items.length === 0) break;
    const verdict = Math.random() < 0.45 ? "like" : "dislike";
    res = call(
      "event_swipe",
      "POST",
      `${base}/events?next_mode=swipe&next_k=3`,
      {
        event: { kind: "swipe", item_id: sel.items[0].item.id, verdict, dwell_ms: 1200 },
        selection_id: sel.selection_id,
      },
      h(),
      [201],
    );
    if (!res) return;
    sel = res.json().next;
  }

  // --- Stage 2: 12 pairs
  res = call("next_pair", "GET", `${base}/next?mode=pair&k=1`, null, authHeaders(token), [200]);
  if (!res) return;
  sel = res.json();
  const outcomes = ["left", "right", "left", "right", "both", "neither"];
  for (let i = 0; i < 12; i += 1) {
    think(1.5);
    if (!sel || sel.items.length < 2) break;
    res = call(
      "event_pair",
      "POST",
      `${base}/events?next_mode=pair&next_k=1`,
      {
        event: {
          kind: "pair",
          left_id: sel.items[0].item.id,
          right_id: sel.items[1].item.id,
          outcome: outcomes[Math.floor(Math.random() * outcomes.length)],
        },
        selection_id: sel.selection_id,
      },
      h(),
      [201],
    );
    if (!res) return;
    sel = res.json().next;
  }

  // --- Stage 3: one 3x3 grid
  res = call("next_grid", "GET", `${base}/next?mode=grid&k=9`, null, authHeaders(token), [200]);
  if (!res) return;
  sel = res.json();
  think(3);
  const shown = sel.items.map((s) => s.item.id);
  res = call(
    "event_grid",
    "POST",
    `${base}/events`,
    {
      event: { kind: "grid", shown_ids: shown, picked_ids: [shown[1], shown[5]], dwell_ms: 6400 },
      selection_id: sel.selection_id,
    },
    h(),
    [201],
  );
  if (!res) return;

  // --- Recommendations, why, profile, map, one edit
  think();
  res = call("recommendations", "GET", `${base}/recommendations?n=24`, null, authHeaders(token), [200]);
  if (!res) return;
  const recs = res.json().items;
  think();
  if (recs.length > 0) {
    call(
      "explanation",
      "GET",
      `${base}/items/${recs[0].item.id}/explanation`,
      null,
      authHeaders(token),
      [200],
    );
  }
  think();
  res = call("profile_get", "GET", `${base}/profile`, null, authHeaders(token), [200]);
  if (!res) return;
  const profile = res.json();
  const mapHeaders = mapEtag ? { "If-None-Match": mapEtag } : {};
  const map = call("catalog_map", "GET", `${API}/v1/catalog/map`, null, mapHeaders, [200, 304]);
  if (map && map.status === 200 && map.headers.Etag) mapEtag = map.headers.Etag;
  think(2);
  const edit =
    profile.facets.length > 0
      ? { kind: "boost_facet", facet_id: profile.facets[0].id, factor: 1.5 }
      : { kind: "set_exploration", value: 0.5 };
  res = call(
    "profile_patch",
    "PATCH",
    `${base}/profile`,
    { edits: [edit], expected_state_version: profile.state_version },
    h(),
    [200],
  );
  if (!res) return;
  think();
  if (call("recommendations", "GET", `${base}/recommendations?n=24`, null, authHeaders(token), [200])) {
    journeys.add(1);
  }
  think(2);
}

export function setup() {
  const r = http.get(`${API}/v1/ready`);
  if (r.status !== 200) fail(`API not ready: ${r.status} ${r.body}`);
}

export function handleSummary(data) {
  return { [SUMMARY]: JSON.stringify(data, null, 1), stdout: "\n" };
}
