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
}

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
  pending: { key: string; selection: S["Selection"] } | null;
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

export class FakeBackend {
  readonly items: S["ItemSummary"][];
  readonly swipeTarget: number;
  private readonly sessions = new Map<string, FakeSession>();
  private failures: { match: RegExp; status: number; times: number }[] = [];
  private lostResponses: { match: RegExp; times: number }[] = [];
  /** Every request seen, for assertions. */
  readonly log: { method: string; path: string; headers: Record<string, string>; body: unknown }[] = [];

  constructor(options: FakeOptions = {}) {
    const base = (options.mediaBase ?? "http://localhost:8000").replace(/\/+$/, "");
    const count = options.items ?? 60;
    this.swipeTarget = options.swipeTarget ?? 10;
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

  /** Make the next `times` requests whose "METHOD path" matches fail with `status`. */
  failNext(match: RegExp, status: number, times = 1): void {
    this.failures.push({ match, status, times });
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
    return problem(f.status, f.status === 429 ? "rate-limited" : "unavailable", "Injected failure");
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

  private reactedIds(s: FakeSession): Set<string> {
    const ids = new Set<string>();
    for (const e of this.evidence(s)) if (typeof e.payload.item_id === "string") ids.add(e.payload.item_id);
    return ids;
  }

  private likedIds(s: FakeSession): string[] {
    return this.evidence(s)
      .filter((e) => e.payload.verdict === "like" || e.payload.verdict === "save")
      .map((e) => e.payload.item_id as string);
  }

  progress(s: FakeSession): S["StageProgress"] {
    const ev = this.evidence(s);
    const swipe = ev.filter((e) => e.kind === "swipe").length;
    const pair = ev.filter((e) => e.kind === "pair").length;
    const grid = ev.filter((e) => e.kind === "grid").length;
    const current = swipe < this.swipeTarget ? 1 : pair < 12 ? 2 : grid < 1 ? 3 : 4;
    return {
      current_stage: current,
      stages: [
        { stage: 1, mode: "swipe", target: this.swipeTarget, completed: swipe },
        { stage: 2, mode: "pair", target: 12, completed: pair },
        { stage: 3, mode: "grid", target: 1, completed: grid },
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
      strategy: "rocchio_mmr",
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
      strategy: "rocchio_mmr",
      state_version: s.stateVersion,
      items: chosen.map((item, i) => ({
        item,
        slot: i === 0 ? "coverage" : "exploit",
        reasoning: "Fake backend: next unseen item in catalog order.",
        score: null,
        facet_id: null,
      })),
      latency_ms: 0.1,
      served_seq: served.seq,
      progress: this.progress(s),
    };
    s.pending = { key, selection };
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
      pending: null,
      idempotency: new Map(),
    };
    this.sessions.set(s.id, s);
    return { status: 201, body: { session: this.sessionView(s), resume_token: s.token } };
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
    const ev = this.append(s, body.event.kind, body.event as unknown as Record<string, unknown>);
    s.pending = null;
    const next = query.next_mode ? this.select(s, query.next_mode, query.next_k ?? 3) : null;
    const response: S["EventAccepted"] = {
      event_id: ev.seq,
      seq: ev.seq,
      kind: body.event.kind,
      strategy: "rocchio_mmr",
      state_version: s.stateVersion,
      replayed: false,
      latency_ms: 0.1,
      next,
    };
    s.idempotency.set(idempotencyKey, { body: raw, status: 201, response });
    return { status: 201, body: response };
  }

  private profileView(s: FakeSession): S["TasteProfile"] {
    const reactions: S["ItemReaction"][] = this.evidence(s)
      .filter((e) => typeof e.payload.item_id === "string")
      .map((e) => ({
        item_id: e.payload.item_id as string,
        reaction: e.payload.verdict === "like" ? "liked" : e.payload.verdict === "save" ? "saved" : "disliked",
      }));
    return {
      session_id: s.id,
      strategy: "rocchio_mmr",
      state_version: s.stateVersion,
      interaction_count: this.evidence(s).length,
      exploration: s.exploration,
      facets: [],
      reactions,
      removed_item_ids: [],
      label_disclaimer: "Labels are our best guess at words for what you picked.",
    };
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
      if (edit.kind === "set_exploration") s.exploration = edit.value;
      seqs.push(this.append(s, edit.kind, edit as unknown as Record<string, unknown>).seq);
    }
    s.pending = null;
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
    const reacted = this.reactedIds(s);
    const liked = this.likedIds(s);
    const likedCats = new Map<string, string[]>();
    for (const lid of liked) {
      const cat = this.items.find((i) => i.id === lid)?.category ?? "";
      likedCats.set(cat, [...(likedCats.get(cat) ?? []), lid]);
    }
    const ranked = this.items
      .filter((i) => !reacted.has(i.id))
      .map((item, idx) => ({ item, score: (likedCats.get(item.category)?.length ?? 0) - idx / 1000 }))
      .sort((a, b) => b.score - a.score)
      .slice(0, n);
    this.append(s, "served", { call: "recommend", mode: "feed", item_ids: ranked.map((r) => r.item.id), k: n, diversity });
    return {
      status: 200,
      body: {
        strategy: "rocchio_mmr",
        state_version: s.stateVersion,
        n,
        diversity,
        latency_ms: 0.2,
        items: ranked.map((r, i) => ({
          rank: i + 1,
          item: r.item,
          score: r.score,
          slot: i % 6 === 5 ? "explore" : "exploit",
          facet_id: null,
          reasoning: "Fake backend: same category as pieces you liked.",
          because_item_ids: (likedCats.get(r.item.category) ?? []).slice(0, 3),
        })),
      },
    };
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
        strategy: "rocchio_mmr",
        state_version: s.stateVersion,
        score: null,
        facet: null,
        reasoning: because.length > 0 ? `Because you liked these ${because.length} pieces.` : "Close to your overall taste.",
        because,
        embedding: { name: "siglip2-base", model: "fake", model_version: "fake", dim: 768 },
      },
    };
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
        thumbnail_url_template: `${base}/media/{item_id}.svg`,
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
