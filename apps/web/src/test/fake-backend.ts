/**
 * In-memory implementation of the `/v1` contract, for tests only. It is shared by the MSW
 * handlers (vitest) and the standalone mock API (`e2e/mock-api.ts`, Playwright against a
 * frontend-only stack). Every payload is typed by the generated schema, so contract drift breaks
 * `tsc`. It is a stand-in for the real API, not a model of any strategy: the ranking here is a
 * trivial category match.
 *
 * Only type imports from the api-client package, so Node can run this file directly with type
 * stripping (no bundler).
 */
import type { components } from "@tastegraph/api-client";

type S = components["schemas"];

export interface FakeOptions {
  /** Prefix for image URLs (the mock API serves `/media/{id}.svg`). */
  mediaBase?: string;
  items?: number;
  swipeTarget?: number;
  pairTarget?: number;
  gridTarget?: number;
  /** Served by `GET /v1/eval/report`; null (default) answers 404, the "not yet run" state. */
  evalReport?: S["EvalReport"] | null;
  /**
   * Mirrors `TASTEGRAPH_STRICT_SERVED_CHECK` (default true, review SEC-P4-02): a swipe must answer
   * a served swipe card with no live swipe yet, a feed event an item of a served recommendation
   * page or feed selection with no live feed event of the same verdict; else 422 `not-served`.
   * Unit tests that seed reactions on arbitrary ids turn it off (`src/test/msw/server.ts`).
   */
  strictServedCheck?: boolean;
}

/** Real API caps (review SEC-P4-01, openapi `GET .../next`): every k <= 48, a grid k <= 12. */
export const MAX_K = 48;
export const MAX_GRID_K = 12;

export interface FakeReply<T> {
  status: number;
  body: T | S["Problem"];
  headers?: Record<string, string>;
}

interface StoredEvent {
  seq: number;
  kind: S["LogEventKind"];
  payload: Record<string, unknown>;
  undone: boolean;
}

interface FakeSession {
  id: string;
  token: string;
  createdAt: string;
  updatedAt: string;
  stateVersion: number;
  events: StoredEvent[];
  exploration: number;
  strategy: S["StrategyName"];
  lastSelection: S["Selection"] | null;
  latencies: S["LatencySample"][];
  pending: { key: string; selection: S["Selection"] } | null;
  /** The memoised recommendation page (real API: kept until the next event, edit or switch). */
  recsMemo: { key: string; body: S["Recommendations"] } | null;
  idempotency: Map<string, { body: string; status: number; response: unknown }>;
}

const MATERIALS = ["Walnut", "Oak", "Ash", "Rattan", "Lacquered", "Brass", "Linen", "Concrete", "Marble", "Steel"];
const SHAPES = ["low", "round", "slatted", "curved", "tall", "square", "fluted", "folding"];
const CATEGORIES = ["chair", "table", "sofa", "lighting", "storage", "decor"] as const;
const NOUNS: Record<(typeof CATEGORIES)[number], string> = {
  chair: "lounge chair",
  table: "side table",
  sofa: "two-seat sofa",
  lighting: "floor lamp",
  storage: "sideboard",
  decor: "vase",
};

/** 422 `validation` for a k the real API's query bounds reject, else null. */
function badK(mode: S["InteractionMode"], k: number | undefined): FakeReply<never> | null {
  if (k === undefined) return null;
  const max = mode === "grid" ? MAX_GRID_K : MAX_K;
  if (!Number.isInteger(k) || k < 1 || k > max) return problem(422, "validation", "Request validation failed", { detail: `k must be 1..${max} for ${mode}` });
  return null;
}

function problem(status: number, slug: string, title: string, extra: Partial<S["Problem"]> = {}): FakeReply<never> {
  return {
    status,
    body: { type: `urn:tastegraph:problem:${slug}`, title, status, request_id: "fake", ...extra },
  };
}

let uuidCounter = 0;
function fakeUuid(): string {
  uuidCounter += 1;
  const hex = uuidCounter.toString(16).padStart(12, "0");
  return `00000000-0000-4000-8000-${hex}`;
}

/** Words a zero-shot labeller might guess per category (fixture text, not product data). */
const FACET_LABELS: Record<string, string> = {
  chair: "curved wood seating",
  table: "low, round tables",
  sofa: "soft, boxy sofas",
  lighting: "slim metal lamps",
  storage: "warm wood storage",
  decor: "sculptural ceramics",
};

export const STRATEGY_NAMES: S["StrategyName"][] = ["random", "popularity", "rocchio_mmr", "bayes_bt", "multifacet", "hybrid"];

export class FakeBackend {
  readonly items: S["ItemSummary"][];
  readonly swipeTarget: number;
  readonly pairTarget: number;
  readonly gridTarget: number;
  readonly strictServedCheck: boolean;
  evalReport: S["EvalReport"] | null;
  private readonly sessions = new Map<string, FakeSession>();
  private failures: { match: RegExp; status: number; times: number; slug?: string }[] = [];
  private lostResponses: { match: RegExp; times: number }[] = [];
  /** Every request seen, for assertions. */
  readonly log: { method: string; path: string; headers: Record<string, string>; body: unknown }[] = [];
  /** `journey_events` rows (never part of a session's strategy log, as in the real API). */
  readonly journey: { sessionId: string; kind: S["JourneyEventKind"]; payload: Record<string, unknown> }[] = [];

  constructor(options: FakeOptions = {}) {
    const base = (options.mediaBase ?? "http://localhost:8000").replace(/\/+$/, "");
    const count = options.items ?? 60;
    this.swipeTarget = options.swipeTarget ?? 10;
    this.pairTarget = options.pairTarget ?? 12;
    this.gridTarget = options.gridTarget ?? 1;
    this.evalReport = options.evalReport ?? null;
    this.strictServedCheck = options.strictServedCheck ?? true;
    this.items = Array.from({ length: count }, (_, i) => {
      const category = CATEGORIES[i % CATEGORIES.length]!;
      const id = `TG${String(i + 1).padStart(6, "0")}`;
      const title = `${MATERIALS[i % MATERIALS.length]} ${NOUNS[category]}, ${SHAPES[(i * 7) % SHAPES.length]} profile`;
      return {
        id,
        title,
        category,
        image: {
          url: `${base}/media/${id}.svg`,
          width: 256,
          height: 256,
          alt: `${title}, ${category}`,
          blur_data_url: null,
          variants: [],
        },
      };
    });
  }

  /**
   * Make the next `times` requests whose "METHOD path" matches fail with `status`. `slug` sets the
   * problem type (`urn:tastegraph:problem:<slug>`), e.g. "session-event-limit".
   */
  failNext(match: RegExp, status: number, times = 1, slug?: string): void {
    this.failures.push({ match, status, times, ...(slug ? { slug } : {}) });
  }

  /**
   * Process the next matching request normally, then drop its response (the client sees a
   * network error although the server committed it: a timeout or a proxy 502 after the write).
   */
  loseNextResponse(match: RegExp, times = 1): void {
    this.lostResponses.push({ match, times });
  }

  /** True if the response to this (already processed) request must be dropped. */
  takeLostResponse(method: string, path: string): boolean {
    const f = this.lostResponses.find((x) => x.times > 0 && x.match.test(`${method} ${path}`));
    if (!f) return false;
    f.times -= 1;
    this.lostResponses = this.lostResponses.filter((x) => x.times > 0);
    return true;
  }

  /** Returns a failure reply if one is armed for this request. */
  takeFailure(method: string, path: string): FakeReply<never> | null {
    const f = this.failures.find((x) => x.times > 0 && x.match.test(`${method} ${path}`));
    if (!f) return null;
    f.times -= 1;
    this.failures = this.failures.filter((x) => x.times > 0);
    return problem(f.status, f.slug ?? (f.status === 429 ? "rate-limited" : "unavailable"), "Injected failure");
  }

  session(id: string): FakeSession | undefined {
    return this.sessions.get(id);
  }

  // ------------------------------------------------------------------ helpers

  private auth(id: string, authorization: string | null): FakeSession | FakeReply<never> {
    const s = this.sessions.get(id);
    if (!s) return problem(404, "not-found", "Session not found");
    if (authorization !== `Bearer ${s.token}`) return problem(401, "unauthorized", "Invalid session token");
    return s;
  }

  private nextSeq(s: FakeSession): number {
    return s.events.length + 1;
  }

  private append(s: FakeSession, kind: S["LogEventKind"], payload: Record<string, unknown>): StoredEvent {
    const event: StoredEvent = { seq: this.nextSeq(s), kind, payload, undone: false };
    s.events.push(event);
    s.stateVersion += 1;
    s.updatedAt = new Date().toISOString();
    return event;
  }

  private evidence(s: FakeSession): StoredEvent[] {
    const evidenceKinds: S["LogEventKind"][] = ["swipe", "pair", "grid", "feed"];
    return s.events.filter((e) => !e.undone && evidenceKinds.includes(e.kind));
  }

  /** Items with a live (not undone) event of `kind` (and `verdict`, when given). */
  private liveIds(s: FakeSession, kind: "swipe" | "feed", verdict?: string): Set<string> {
    const ids = new Set<string>();
    for (const e of this.evidence(s)) {
      if (e.kind === kind && (verdict === undefined || e.payload.verdict === verdict)) ids.add(e.payload.item_id as string);
    }
    return ids;
  }

  /** Items served in `mode` ("feed" also covers recommendation pages, which are logged as feed). */
  private servedIds(s: FakeSession, mode: S["InteractionMode"]): Set<string> {
    const ids = new Set<string>();
    for (const e of s.events) {
      if (e.kind === "served" && e.payload.mode === mode) for (const id of e.payload.item_ids as string[]) ids.add(id);
    }
    return ids;
  }

  /** Review SEC-P4-02 parity: the real API's swipe / feed served check (422 `not-served`). */
  private checkServed(s: FakeSession, event: S["PostEventRequest"]["event"]): FakeReply<never> | null {
    if (!this.strictServedCheck || (event.kind !== "swipe" && event.kind !== "feed")) return null;
    if (!this.servedIds(s, event.kind).has(event.item_id)) {
      return problem(422, "not-served", "Event does not answer a served selection", {
        detail: `item ${event.item_id} was not served to this session in ${event.kind} mode`,
      });
    }
    const live = event.kind === "swipe" ? this.liveIds(s, "swipe") : this.liveIds(s, "feed", event.verdict);
    if (live.has(event.item_id)) {
      return problem(422, "not-served", "Event does not answer a served selection", {
        detail: `item ${event.item_id} is already answered (undo it first)`,
      });
    }
    return null;
  }

  private reactedIds(s: FakeSession): Set<string> {
    const ids = new Set<string>();
    for (const r of this.reactions(s)) ids.add(r.item_id);
    return ids;
  }

  /** Every item reaction, in log order, from swipes, feed, pairs and grids (removed items dropped). */
  private reactions(s: FakeSession): S["ItemReaction"][] {
    const removed = this.edits(s).removed;
    const out: S["ItemReaction"][] = [];
    for (const e of this.evidence(s)) {
      const p = e.payload;
      if (e.kind === "swipe" || e.kind === "feed") {
        if (p.verdict === "skip") continue;
        out.push({
          item_id: p.item_id as string,
          reaction: p.verdict === "like" ? "liked" : p.verdict === "save" ? "saved" : "disliked",
        });
      } else if (e.kind === "pair") {
        const l = p.left_id as string;
        const r = p.right_id as string;
        const o = p.outcome as string;
        if (o === "left" || o === "right") {
          out.push({ item_id: o === "left" ? l : r, reaction: "pair_won" }, { item_id: o === "left" ? r : l, reaction: "pair_lost" });
        } else if (o === "both") {
          out.push({ item_id: l, reaction: "pair_won" }, { item_id: r, reaction: "pair_won" });
        } else {
          out.push({ item_id: l, reaction: "pair_lost" }, { item_id: r, reaction: "pair_lost" });
        }
      } else if (e.kind === "grid") {
        const picked = new Set(p.picked_ids as string[]);
        for (const id of p.shown_ids as string[]) out.push({ item_id: id, reaction: picked.has(id) ? "grid_picked" : "grid_passed" });
      }
    }
    return out.filter((r) => !removed.has(r.item_id));
  }

  private likedIds(s: FakeSession): string[] {
    const positive = new Set(["liked", "saved", "pair_won", "grid_picked"]);
    return this.reactions(s)
      .filter((r) => positive.has(r.reaction))
      .map((r) => r.item_id);
  }

  /** Profile edits in effect: every edit event that has not been undone, applied in order. */
  private edits(s: FakeSession): { muted: Set<string>; boost: Map<string, number>; removed: Set<string>; exploration: number } {
    const muted = new Set<string>();
    const boost = new Map<string, number>();
    const removed = new Set<string>();
    let exploration = 0.3;
    for (const e of s.events) {
      if (e.undone) continue;
      const p = e.payload;
      if (e.kind === "mute_facet") muted.add(p.facet_id as string);
      if (e.kind === "unmute_facet") muted.delete(p.facet_id as string);
      if (e.kind === "boost_facet") boost.set(p.facet_id as string, (boost.get(p.facet_id as string) ?? 1) * (p.factor as number));
      if (e.kind === "remove_item") removed.add(p.item_id as string);
      if (e.kind === "set_exploration") exploration = p.value as number;
    }
    return { muted, boost, removed, exploration };
  }

  /** Facets: one per category with at least two liked pieces (a stand-in, not a strategy). */
  private facets(s: FakeSession): S["Facet"][] {
    const liked = [...new Set(this.likedIds(s))];
    const byCat = new Map<string, S["ItemSummary"][]>();
    for (const id of liked) {
      const item = this.items.find((i) => i.id === id);
      if (item) byCat.set(item.category, [...(byCat.get(item.category) ?? []), item]);
    }
    const { muted, boost } = this.edits(s);
    const total = liked.length || 1;
    const map = this.getCatalogMap().body as S["CatalogMap"];
    return [...byCat.entries()]
      .filter(([, items]) => items.length >= 2)
      .map(([cat, items]) => {
        const id = `f-${cat}`;
        const idx = items.map((it) => this.items.indexOf(it));
        const cx = idx.reduce((a, i) => a + (map.x[i] ?? 0), 0) / idx.length;
        const cy = idx.reduce((a, i) => a + (map.y[i] ?? 0), 0) / idx.length;
        return {
          id,
          label: FACET_LABELS[cat] ?? cat,
          label_candidates: [{ text: FACET_LABELS[cat] ?? cat, score: 0.5 }],
          weight: items.length / total,
          confidence: Math.min(1, items.length / 8),
          supporting_interactions: items.length,
          representative_items: items.slice(0, 4),
          muted: muted.has(id),
          boost: boost.get(id) ?? 1,
          region: { x: cx, y: cy, radius: 0.35 },
        };
      });
  }

  private record(s: FakeSession, call: S["LatencySample"]["call"], ms: number): void {
    s.latencies = [...s.latencies, { call, strategy: s.strategy, ms, ts: new Date().toISOString() }].slice(-50);
  }

  progress(s: FakeSession): S["StageProgress"] {
    const ev = this.evidence(s);
    const swipe = ev.filter((e) => e.kind === "swipe").length;
    const pair = ev.filter((e) => e.kind === "pair").length;
    const grid = ev.filter((e) => e.kind === "grid").length;
    const current = swipe < this.swipeTarget ? 1 : pair < this.pairTarget ? 2 : grid < this.gridTarget ? 3 : 4;
    return {
      current_stage: current,
      stages: [
        { stage: 1, mode: "swipe", target: this.swipeTarget, completed: swipe },
        { stage: 2, mode: "pair", target: this.pairTarget, completed: pair },
        { stage: 3, mode: "grid", target: this.gridTarget, completed: grid },
      ],
    };
  }

  private sessionView(s: FakeSession): S["Session"] {
    const ev = this.evidence(s);
    const progress = this.progress(s);
    const by = (m: S["InteractionMode"]) => ev.filter((e) => e.kind === m).length;
    const suggested: S["InteractionMode"][] = ["swipe", "pair", "grid", "feed"];
    return {
      id: s.id,
      created_at: s.createdAt,
      updated_at: s.updatedAt,
      strategy: s.strategy,
      embedding: { name: "siglip2-base", model: "fake", model_version: "fake", dim: 768 },
      state_version: s.stateVersion,
      schema_version: 1,
      stats: {
        interactions_total: ev.length,
        by_mode: { swipe: by("swipe"), pair: by("pair"), grid: by("grid"), feed: by("feed") },
        edits_total: s.events.filter((e) => !["swipe", "pair", "grid", "feed", "served"].includes(e.kind)).length,
      },
      suggested_mode: suggested[progress.current_stage - 1] ?? "feed",
      progress,
    };
  }

  private select(s: FakeSession, mode: S["InteractionMode"], k: number): S["Selection"] {
    const key = `${mode}:${k}`;
    if (s.pending?.key === key) return s.pending.selection;
    const reacted = this.reactedIds(s);
    // A skipped card counts as answered too (the real API never serves a live swipe again).
    if (mode === "swipe") for (const id of this.liveIds(s, "swipe")) reacted.add(id);
    const count = mode === "pair" ? 2 * k : k;
    const chosen = this.items.filter((it) => !reacted.has(it.id)).slice(0, count);
    const served = this.append(s, "served", {
      call: "select_next",
      mode,
      item_ids: chosen.map((c) => c.id),
      k,
      diversity: null,
    });
    const selection: S["Selection"] = {
      selection_id: `sel_${s.id.slice(-6)}_${served.seq}`,
      mode,
      k,
      strategy: s.strategy,
      state_version: s.stateVersion,
      items: chosen.map((item, i) => ({
        item,
        slot: mode === "grid" && i === chosen.length - 1 ? "explore" : i === 0 ? "coverage" : "exploit",
        reasoning: "Fake backend: next unseen item in catalog order.",
        score: mode === "pair" ? 0.1 : null,
        facet_id: null,
      })),
      latency_ms: 0.1,
      served_seq: served.seq,
      progress: this.progress(s),
    };
    s.pending = { key, selection };
    s.lastSelection = selection;
    this.record(s, "select_next", 0.1);
    return selection;
  }

  // ------------------------------------------------------------------ endpoints

  createSession(): FakeReply<S["SessionCreated"]> {
    const now = new Date().toISOString();
    const s: FakeSession = {
      id: fakeUuid(),
      token: `tg_rt_fake_${Math.random().toString(36).slice(2)}_${"x".repeat(24)}`,
      createdAt: now,
      updatedAt: now,
      stateVersion: 1,
      events: [],
      exploration: 0.3,
      strategy: "rocchio_mmr",
      lastSelection: null,
      latencies: [],
      pending: null,
      recsMemo: null,
      idempotency: new Map(),
    };
    this.sessions.set(s.id, s);
    return { status: 201, body: { session: this.sessionView(s), resume_token: s.token } };
  }

  /**
   * `POST /v1/sessions/example`: a fresh session per call, filled like the real fixture (served +
   * evidence rows): likes on chairs and lighting, passes on the rest, every stage target met, so
   * the profile has two looks.
   */
  createExampleSession(body: S["CreateExampleSessionRequest"] | null = null): FakeReply<S["SessionCreated"]> {
    const created = this.createSession();
    if (created.status !== 201) return created;
    const s = this.sessions.get((created.body as S["SessionCreated"]).session.id)!;
    const liked = (i: number) => this.items[i]!.category === "chair" || this.items[i]!.category === "lighting";
    const serve = (mode: S["InteractionMode"], ids: string[], k: number) =>
      this.append(s, "served", { call: "select_next", mode, item_ids: ids, k, diversity: null });
    let next = 0;
    const take = () => this.items[next++ % this.items.length]!.id;
    for (let n = 0; n < this.swipeTarget + 8; n++) {
      const i = next;
      const id = take();
      serve("swipe", [id], 1);
      this.append(s, "swipe", { kind: "swipe", item_id: id, verdict: liked(i) ? "like" : "dislike" });
    }
    for (let n = 0; n < this.pairTarget; n++) {
      const left = take();
      const right = take();
      serve("pair", [left, right], 1);
      this.append(s, "pair", { kind: "pair", left_id: left, right_id: right, outcome: "both" });
    }
    for (let n = 0; n < this.gridTarget; n++) {
      const shown = Array.from({ length: 9 }, take);
      serve("grid", shown, 9);
      this.append(s, "grid", { kind: "grid", shown_ids: shown, picked_ids: shown.slice(0, 2) });
    }
    this.journey.push({
      sessionId: s.id,
      kind: "example_session_created",
      payload: { kind: "example_session_created", origin: body?.origin ?? "landing", fixture: "fake", applied: 0, skipped: 0 },
    });
    return { status: 201, body: { session: this.sessionView(s), resume_token: s.token } };
  }

  /** `POST /v1/sessions/{id}/journey`: a funnel row; the session's log and state are untouched. */
  postJourneyEvent(id: string, authorization: string | null, body: S["JourneyEventRequest"]): FakeReply<S["JourneyEventAccepted"]> {
    const s = this.auth(id, authorization);
    if ("status" in s) return s;
    if (body?.event?.kind !== "early_results_choice" || !["refine", "skip"].includes(body.event.choice)) {
      return problem(422, "validation", "Request validation failed");
    }
    this.journey.push({ sessionId: id, kind: body.event.kind, payload: { ...body.event } });
    return { status: 201, body: { event_id: this.journey.length, kind: body.event.kind } };
  }

  getSession(id: string, authorization: string | null): FakeReply<S["Session"]> {
    const s = this.auth(id, authorization);
    if ("status" in s) return s;
    return { status: 200, body: this.sessionView(s) };
  }

  getNext(id: string, authorization: string | null, mode: S["InteractionMode"], k?: number): FakeReply<S["Selection"]> {
    const s = this.auth(id, authorization);
    if ("status" in s) return s;
    const defaults: Record<S["InteractionMode"], number> = { swipe: 3, pair: 1, grid: 9, feed: 12 };
    const bad = badK(mode, k);
    if (bad) return bad;
    return { status: 200, body: this.select(s, mode, k ?? defaults[mode]) };
  }

  postEvent(
    id: string,
    authorization: string | null,
    idempotencyKey: string | null,
    body: S["PostEventRequest"],
    query: { next_mode?: S["InteractionMode"]; next_k?: number },
  ): FakeReply<S["EventAccepted"]> {
    const s = this.auth(id, authorization);
    if ("status" in s) return s;
    if (!idempotencyKey) return problem(400, "missing-idempotency-key", "Missing Idempotency-Key header");
    // Like the real API (ADR-0005 decision 3): the hash covers the whole body, client_ts included.
    const raw = JSON.stringify({ body, q: query });
    const prior = s.idempotency.get(idempotencyKey);
    if (prior) {
      if (prior.body !== raw) return problem(422, "idempotency-key-reused", "Idempotency-Key reused");
      return {
        status: 200,
        body: { ...(prior.response as S["EventAccepted"]), replayed: true },
        headers: { "Idempotency-Replayed": "true" },
      };
    }
    if (query.next_mode) {
      const bad = badK(query.next_mode, query.next_k);
      if (bad) return bad;
    }
    const notServed = this.checkServed(s, body.event);
    if (notServed) return notServed;
    const ev = this.append(s, body.event.kind, body.event as unknown as Record<string, unknown>);
    s.pending = null;
    s.recsMemo = null;
    this.record(s, "update", 0.1);
    const next = query.next_mode ? this.select(s, query.next_mode, query.next_k ?? 3) : null;
    const response: S["EventAccepted"] = {
      event_id: ev.seq,
      seq: ev.seq,
      kind: body.event.kind,
      strategy: s.strategy,
      state_version: s.stateVersion,
      replayed: false,
      latency_ms: 0.1,
      next,
    };
    s.idempotency.set(idempotencyKey, { body: raw, status: 201, response });
    return { status: 201, body: response };
  }

  private profileView(s: FakeSession): S["TasteProfile"] {
    const e = this.edits(s);
    return {
      session_id: s.id,
      strategy: s.strategy,
      state_version: s.stateVersion,
      interaction_count: this.evidence(s).length,
      exploration: e.exploration,
      facets: this.facets(s),
      reactions: this.reactions(s),
      removed_item_ids: [...e.removed],
      label_disclaimer: "Labels are our best guess at words for what you picked.",
    };
  }

  getProfile(id: string, authorization: string | null): FakeReply<S["TasteProfile"]> {
    const s = this.auth(id, authorization);
    if ("status" in s) return s;
    return { status: 200, body: this.profileView(s) };
  }

  editProfile(
    id: string,
    authorization: string | null,
    idempotencyKey: string | null,
    body: S["ProfilePatchRequest"],
  ): FakeReply<S["ProfilePatchResponse"]> {
    const s = this.auth(id, authorization);
    if ("status" in s) return s;
    if (!idempotencyKey) return problem(400, "missing-idempotency-key", "Missing Idempotency-Key header");
    const prior = s.idempotency.get(idempotencyKey);
    const raw = JSON.stringify(body.edits);
    if (prior) {
      if (prior.body !== raw) return problem(422, "idempotency-key-reused", "Idempotency-Key reused");
      return { status: 200, body: { ...(prior.response as S["ProfilePatchResponse"]), replayed: true } };
    }
    const seqs: number[] = [];
    for (const edit of body.edits) {
      if (edit.kind === "undo") {
        const target = s.events.find((e) => e.seq === edit.target_seq);
        if (!target || target.undone || target.kind === "served" || target.kind === "undo") {
          return problem(422, "invalid-undo", "Invalid undo target");
        }
        target.undone = true;
      }
      if ((edit.kind === "mute_facet" || edit.kind === "unmute_facet" || edit.kind === "boost_facet") && !this.facets(s).some((f) => f.id === edit.facet_id)) {
        return problem(422, "unknown-facet", "Unknown facet");
      }
      if (edit.kind === "set_exploration") s.exploration = edit.value;
      seqs.push(this.append(s, edit.kind, edit as unknown as Record<string, unknown>).seq);
    }
    s.pending = null;
    s.recsMemo = null;
    const response: S["ProfilePatchResponse"] = {
      profile: this.profileView(s),
      event_ids: seqs,
      seqs,
      replayed: false,
    };
    s.idempotency.set(idempotencyKey, { body: raw, status: 200, response });
    return { status: 200, body: response };
  }

  getRecommendations(id: string, authorization: string | null, n = 24, diversity = 0.3): FakeReply<S["Recommendations"]> {
    const s = this.auth(id, authorization);
    if ("status" in s) return s;
    // Like the real API: the page is memoised until the next event, edit or switch, so a repeated
    // GET returns the same items and appends no `served` row.
    const memoKey = `${n}:${diversity}`;
    if (s.recsMemo?.key === memoKey) return { status: 200, body: s.recsMemo.body };
    const reacted = this.reactedIds(s);
    const liked = this.likedIds(s);
    const facets = this.facets(s);
    const mutedCats = new Set(facets.filter((f) => f.muted).map((f) => f.id.slice(2)));
    if (facets.length > 0 && facets.every((f) => f.muted)) {
      return { status: 200, body: { strategy: s.strategy, state_version: s.stateVersion, n, diversity, latency_ms: 0.2, items: [] } };
    }
    const likedCats = new Map<string, string[]>();
    for (const lid of liked) {
      const cat = this.items.find((i) => i.id === lid)?.category ?? "";
      likedCats.set(cat, [...(likedCats.get(cat) ?? []), lid]);
    }
    const ranked = this.items
      .filter((i) => !reacted.has(i.id) && !mutedCats.has(i.category))
      .map((item, idx) => ({
        item,
        // A boost multiplies its facet's pull (the fake's stand-in for the strategies' facet weight).
        score: (likedCats.get(item.category)?.length ?? 0) * (facets.find((f) => f.id === `f-${item.category}`)?.boost ?? 1) - idx / 1000,
      }))
      .sort((a, b) => b.score - a.score)
      .slice(0, n);
    this.append(s, "served", { call: "recommend", mode: "feed", item_ids: ranked.map((r) => r.item.id), k: n, diversity });
    this.record(s, "recommend", 0.2);
    const page: S["Recommendations"] = {
      strategy: s.strategy,
      state_version: s.stateVersion,
      n,
      diversity,
      latency_ms: 0.2,
      items: ranked.map((r, i) => ({
        rank: i + 1,
        item: r.item,
        score: r.score,
        slot: i % 6 === 5 ? "explore" : "exploit",
        facet_id: facets.find((f) => f.id === `f-${r.item.category}`)?.id ?? null,
        reasoning: "Fake backend: same category as pieces you liked.",
        because_item_ids: (likedCats.get(r.item.category) ?? []).slice(0, 3),
      })),
    };
    s.recsMemo = { key: memoKey, body: page };
    return { status: 200, body: page };
  }

  getExplanation(id: string, authorization: string | null, itemId: string): FakeReply<S["Explanation"]> {
    const s = this.auth(id, authorization);
    if ("status" in s) return s;
    const item = this.items.find((i) => i.id === itemId);
    if (!item) return problem(404, "not-found", "Item not found");
    const because = this.likedIds(s)
      .map((lid) => this.items.find((i) => i.id === lid))
      .filter((i): i is S["ItemSummary"] => i !== undefined && i.category === item.category)
      .slice(0, 3)
      .map((i) => ({ item: i, similarity: 0.8, reaction: "liked" as const }));
    return {
      status: 200,
      body: {
        item,
        strategy: s.strategy,
        state_version: s.stateVersion,
        score: null,
        facet: (() => {
          const f = this.facets(s).find((x) => x.id === `f-${item.category}`);
          return f ? { id: f.id, label: f.label } : null;
        })(),
        reasoning: because.length > 0 ? `Because you liked these ${because.length} pieces.` : "Close to your overall taste.",
        because,
        embedding: { name: "siglip2-base", model: "fake", model_version: "fake", dim: 768 },
      },
    };
  }

  getLab(id: string, authorization: string | null): FakeReply<S["LabState"]> {
    const s = this.auth(id, authorization);
    if ("status" in s) return s;
    const calls = ["select_next", "update", "recommend"] as const;
    const latency_by_call: Record<string, S["LatencyStat"]> = {};
    for (const c of calls) {
      const ms = s.latencies.filter((l) => l.call === c).map((l) => l.ms);
      latency_by_call[c] = { count: ms.length, p50_ms: ms.length ? ms[Math.floor(ms.length / 2)]! : null, p95_ms: ms.length ? Math.max(...ms) : null };
    }
    const ev = this.evidence(s);
    return {
      status: 200,
      body: {
        session_id: s.id,
        strategy: s.strategy,
        available_strategies: STRATEGY_NAMES.map((name) => ({ name, description: `Fake backend description of ${name}.` })),
        embedding: { name: "siglip2-base", model: "fake", model_version: "fake", dim: 768 },
        state_version: s.stateVersion,
        schema_version: 1,
        state_size_bytes: 1024 + 16 * ev.length,
        state_summary: {
          fake: true,
          evidence_events: ev.length,
          liked_items: this.likedIds(s).length,
          facet_weights: this.facets(s).map((f) => f.weight),
        },
        last_selection: s.lastSelection,
        recent_latencies: s.latencies,
        latency_by_call,
      },
    };
  }

  setStrategy(id: string, authorization: string | null, body: S["SetStrategyRequest"]): FakeReply<S["StrategySwitched"]> {
    const s = this.auth(id, authorization);
    if ("status" in s) return s;
    if (!STRATEGY_NAMES.includes(body.strategy)) return problem(422, "validation", "Unknown strategy");
    const previous = s.strategy;
    s.strategy = body.strategy;
    s.pending = null;
    s.recsMemo = null;
    return { status: 200, body: { session: this.sessionView(s), previous_strategy: previous, replayed_events: previous === body.strategy ? 0 : s.events.length } };
  }

  compareStrategies(id: string, authorization: string | null, body: Partial<S["LabCompareRequest"]> = {}): FakeReply<S["LabComparison"]> {
    const s = this.auth(id, authorization);
    if ("status" in s) return s;
    const n = body.n ?? 12;
    const diversity = body.diversity ?? 0.3;
    const wanted = body.strategies ?? [s.strategy, ...STRATEGY_NAMES.filter((x) => x !== s.strategy)];
    if (wanted.some((x) => !STRATEGY_NAMES.includes(x))) return problem(422, "validation", "Unknown strategy");
    const reacted = this.reactedIds(s);
    const pool = this.items.filter((i) => !reacted.has(i.id));
    const lists = new Map<string, S["ItemSummary"][]>();
    wanted.forEach((name) => {
      // A deterministic, strategy-specific rotation: a fixture, not a model.
      const offset = (STRATEGY_NAMES.indexOf(name) * 3) % Math.max(1, pool.length);
      lists.set(name, [...pool.slice(offset), ...pool.slice(0, offset)].slice(0, n));
    });
    const activeIds = new Set((lists.get(s.strategy) ?? []).map((i) => i.id));
    return {
      status: 200,
      body: {
        session_id: s.id,
        active_strategy: s.strategy,
        event_count: s.events.length,
        n,
        diversity,
        results: wanted.map((name) => {
          const items = lists.get(name) ?? [];
          const active = name === s.strategy;
          return {
            strategy: name,
            active,
            items: items.map((item, i) => ({ rank: i + 1, item, score: 1 - i / 100, slot: "exploit" as const, facet_id: null, reasoning: "Fake backend.", because_item_ids: [] })),
            overlap_with_active: items.length ? items.filter((i) => activeIds.has(i.id)).length / items.length : 0,
            replayed_events: active ? 0 : s.events.length,
            replay_ms: active ? 0 : 0.5,
            recommend_ms: 0.2,
            cached: false,
            state_summary: { fake: true },
          };
        }),
      },
    };
  }

  getItem(itemId: string): FakeReply<S["ItemDetail"]> {
    const item = this.items.find((i) => i.id === itemId);
    if (!item) return problem(404, "not-found", "Item not found");
    return {
      status: 200,
      body: { ...item, source: "abo", license: "CC BY 4.0", attribution: "Amazon Berkeley Objects (ABO) dataset, CC BY 4.0." },
    };
  }

  getEvalReport(): FakeReply<S["EvalReport"]> {
    if (!this.evalReport) return problem(404, "not-found", "No evaluation report");
    return { status: 200, body: this.evalReport };
  }

  getCatalogMap(): FakeReply<S["CatalogMap"]> {
    const base = this.items[0]?.image.url.replace(/\/media\/.*$/, "") ?? "";
    return {
      status: 200,
      body: {
        embedding: { name: "siglip2-base", model: "fake", model_version: "fake", dim: 768 },
        projection_version: "fake",
        item_ids: this.items.map((i) => i.id),
        x: this.items.map((_, i) => Math.cos(i)),
        y: this.items.map((_, i) => Math.sin(i)),
        cluster: this.items.map((_, i) => i % 8),
        category_index: this.items.map((i) => CATEGORIES.indexOf(i.category as (typeof CATEGORIES)[number])),
        categories: [...CATEGORIES],
        // As the real pipeline serves it: index-aligned URLs (no template) plus cluster summaries.
        thumbnail_urls: this.items.map((i) => `${base}/media/${i.id}.svg`),
        clusters: Array.from({ length: Math.min(8, this.items.length) }, (_, c) => {
          const members = this.items.map((_, i) => i).filter((i) => i % 8 === c);
          return {
            id: c,
            size: members.length,
            x: members.reduce((a, i) => a + Math.cos(i), 0) / members.length,
            y: members.reduce((a, i) => a + Math.sin(i), 0) / members.length,
            medoid_item_id: this.items[members[0]!]!.id,
            top_category: this.items[members[0]!]!.category,
          };
        }),
      },
    };
  }
}

/** A simple object silhouette per item, so mock images look like objects on white. */
export function fakeItemSvg(id: string): string {
  const n = Number.parseInt(id.replace(/\D/g, ""), 10) || 1;
  const hue = (n * 47) % 360;
  const fill = `hsl(${hue} 22% ${38 + (n % 4) * 8}%)`;
  const shapes = [
    `<rect x="70" y="60" width="116" height="90" rx="6"/><rect x="78" y="150" width="10" height="60"/><rect x="168" y="150" width="10" height="60"/>`,
    `<ellipse cx="128" cy="100" rx="80" ry="16"/><rect x="122" y="100" width="12" height="100"/><rect x="90" y="196" width="76" height="8" rx="4"/>`,
    `<rect x="40" y="110" width="176" height="60" rx="14"/><rect x="40" y="80" width="176" height="40" rx="12"/><rect x="52" y="170" width="8" height="26"/><rect x="196" y="170" width="8" height="26"/>`,
    `<path d="M108 40h40l20 60H88z"/><rect x="125" y="100" width="6" height="96"/><rect x="104" y="196" width="48" height="8" rx="4"/>`,
    `<rect x="36" y="80" width="184" height="100" rx="4"/><rect x="48" y="180" width="8" height="24"/><rect x="200" y="180" width="8" height="24"/>`,
    `<path d="M128 44c30 0 40 40 30 80s-6 70-30 70-20-30-30-70 0-80 30-80z"/>`,
  ];
  return `<svg xmlns="http://www.w3.org/2000/svg" width="256" height="256" viewBox="0 0 256 256"><rect width="256" height="256" fill="#fff"/><g fill="${fill}">${shapes[(n - 1) % shapes.length]}</g></svg>`;
}
