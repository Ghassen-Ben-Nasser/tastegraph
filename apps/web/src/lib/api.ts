/**
 * Thin wrapper over the generated client (`@tastegraph/api-client`). Every request and response
 * type comes from `schema.d.ts`, generated from docs/api/openapi.yaml; nothing here re-declares a
 * wire type. The wrapper only adds auth, idempotency keys and one error type for the UI.
 */
import { createTastegraphClient, type components } from "@tastegraph/api-client";

import { API_URL, SERVED_DIVERSITY } from "./config";
import { notifySessionChanged, notifyStrategySwitched } from "./session-events";

export type Schemas = components["schemas"];
export type Session = Schemas["Session"];
export type SessionCreated = Schemas["SessionCreated"];
export type Selection = Schemas["Selection"];
export type SelectedItem = Schemas["SelectedItem"];
export type ItemSummary = Schemas["ItemSummary"];
export type StageProgressData = Schemas["StageProgress"];
export type InteractionMode = Schemas["InteractionMode"];
export type InteractionEvent = Schemas["InteractionEvent"];
export type SwipeEvent = Schemas["SwipeEvent"];
export type FeedEvent = Schemas["FeedEvent"];
export type EventAccepted = Schemas["EventAccepted"];
export type ProfileEdit = Schemas["ProfileEdit"];
export type ProfilePatchResponse = Schemas["ProfilePatchResponse"];
export type Recommendations = Schemas["Recommendations"];
export type ScoredItem = Schemas["ScoredItem"];
export type Explanation = Schemas["Explanation"];
export type CatalogMap = Schemas["CatalogMap"];
export type Problem = Schemas["Problem"];
export type PairEvent = Schemas["PairEvent"];
export type GridEvent = Schemas["GridEvent"];
export type TasteProfile = Schemas["TasteProfile"];
export type Facet = Schemas["Facet"];
export type ItemReaction = Schemas["ItemReaction"];
export type LabState = Schemas["LabState"];
export type StrategyName = Schemas["StrategyName"];
export type StrategySwitched = Schemas["StrategySwitched"];
export type ItemDetail = Schemas["ItemDetail"];
export type EvalReport = Schemas["EvalReport"];
export type PairOutcome = PairEvent["outcome"];
export type LabComparison = Schemas["LabComparison"];
export type StrategyComparison = Schemas["StrategyComparison"];
export type ClusterSummary = Schemas["ClusterSummary"];
export type EarlyResultsChoice = Schemas["EarlyResultsChoice"];
export type JourneyEventAccepted = Schemas["JourneyEventAccepted"];
export type ExampleOrigin = Schemas["ExampleOrigin"];

export type SwipeVerdict = SwipeEvent["verdict"];
export type FeedVerdict = FeedEvent["verdict"];

/** What went wrong, in terms the UI can act on (docs/DESIGN.md section 12). */
export type ApiErrorKind =
  | "network"
  | "unauthorized"
  | "not-found"
  | "conflict"
  | "in-flight"
  | "rate-limited"
  | "validation"
  /** The server does not offer this operation (405 / 501): retrying cannot help. */
  | "unsupported"
  /**
   * The session hit the server's per-session event cap (SEC-04): no further event, selection or
   * recommendation page can be stored for it. Terminal: start a new session (SEC-P2-02).
   */
  | "session-full"
  | "server";

export class ApiError extends Error {
  readonly kind: ApiErrorKind;
  readonly status: number | null;
  readonly problem: Problem | null;
  /** Seconds from `Retry-After` on 429 / 5xx, when the server sent one. */
  readonly retryAfter: number | null;

  constructor(
    kind: ApiErrorKind,
    status: number | null,
    problem: Problem | null,
    retryAfter: number | null = null,
  ) {
    super(problem?.title ?? `API request failed (${status ?? kind})`);
    this.name = "ApiError";
    this.kind = kind;
    this.status = status;
    this.problem = problem;
    this.retryAfter = retryAfter;
  }

  /** Safe to retry with the same Idempotency-Key. */
  get retryable(): boolean {
    return this.kind === "network" || this.kind === "server" || this.kind === "in-flight";
  }

  /** The session reached its event cap: reads like the profile still work, nothing new is stored. */
  get sessionFull(): boolean {
    return this.kind === "session-full";
  }

  /** The session cannot be used any more (expired, unknown or the token was lost). */
  get sessionGone(): boolean {
    return this.kind === "unauthorized" || this.kind === "not-found";
  }
}

function isProblem(value: unknown): value is Problem {
  return (
    typeof value === "object" &&
    value !== null &&
    "status" in value &&
    "title" in value &&
    typeof (value as { title: unknown }).title === "string"
  );
}

export function toApiError(response: Response | undefined, body: unknown): ApiError {
  if (!response) return new ApiError("network", null, null);
  const problem = isProblem(body) ? body : null;
  const status = response.status;
  const type = problem?.type ?? "";
  if (status === 401) return new ApiError("unauthorized", status, problem);
  if (status === 404) return new ApiError("not-found", status, problem);
  if (status === 409) {
    return new ApiError(type.endsWith("idempotency-in-flight") ? "in-flight" : "conflict", status, problem);
  }
  if (status === 429) {
    const header = Number(response.headers.get("Retry-After"));
    return new ApiError("rate-limited", status, problem, Number.isFinite(header) && header > 0 ? header : null);
  }
  if (status === 405 || status === 501) return new ApiError("unsupported", status, problem);
  if (type.endsWith(":session-event-limit")) return new ApiError("session-full", status, problem);
  // "server" (retryable) means 5xx and 408 only; any other 4xx is a request the server refused.
  if (status >= 500 || status === 408) {
    // 503 + Retry-After: the API shed the request (Lab worker pool full, review SEC-P2-01).
    const header = Number(response.headers.get("Retry-After"));
    return new ApiError("server", status, problem, Number.isFinite(header) && header > 0 ? header : null);
  }
  return new ApiError("validation", status, problem);
}

/** UUIDv4 for `Idempotency-Key`; one per logical user action, reused on retries. */
export function newIdempotencyKey(): string {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return crypto.randomUUID();
  }
  // Non-secure contexts (plain-http LAN hosts) lack randomUUID; getRandomValues is still there.
  const bytes = new Uint8Array(16);
  crypto.getRandomValues(bytes);
  bytes[6] = ((bytes[6] ?? 0) & 0x0f) | 0x40;
  bytes[8] = ((bytes[8] ?? 0) & 0x3f) | 0x80;
  const hex = Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
  return `${hex.slice(0, 8)}-${hex.slice(8, 12)}-${hex.slice(12, 16)}-${hex.slice(16, 20)}-${hex.slice(20)}`;
}

type Result<T> = { data?: T; error?: unknown; response: Response };

/** Tell live views (the Lab drawer) that this session's server state moved on. */
function changed<T>(sessionId: string) {
  return (value: T): T => {
    notifySessionChanged(sessionId);
    return value;
  };
}

async function unwrap<T>(call: Promise<Result<T>>): Promise<T> {
  let result: Result<T>;
  try {
    result = await call;
  } catch {
    throw new ApiError("network", null, null);
  }
  if (result.data !== undefined && result.response.ok) return result.data;
  throw toApiError(result.response, result.error);
}

export interface PostEventOptions {
  idempotencyKey: string;
  /**
   * Client time of the interaction, fixed once per logical action. The server hashes the whole
   * body for idempotency (ADR-0005 decision 3), so a retry must resend the identical body:
   * never compute this per attempt.
   */
  clientTs: string;
  selectionId?: string;
  nextMode?: InteractionMode;
  nextK?: number;
}

/** Session-scoped calls. `token` is the `resume_token` returned by `createSession`. */
export function createSessionApi(sessionId: string, token: string, baseUrl: string = API_URL) {
  const client = createTastegraphClient({
    baseUrl,
    headers: { Authorization: `Bearer ${token}` },
  });
  const path = { session_id: sessionId };

  return {
    sessionId,
    getSession: () => unwrap(client.GET("/v1/sessions/{session_id}", { params: { path } })),

    getNext: (mode: InteractionMode, k?: number) =>
      unwrap(
        client.GET("/v1/sessions/{session_id}/next", {
          params: { path, query: k === undefined ? { mode } : { mode, k } },
        }),
      ),

    postEvent: (event: InteractionEvent, options: PostEventOptions) =>
      unwrap(
        client.POST("/v1/sessions/{session_id}/events", {
          params: {
            path,
            header: { "Idempotency-Key": options.idempotencyKey },
            query: {
              ...(options.nextMode ? { next_mode: options.nextMode } : {}),
              ...(options.nextK !== undefined ? { next_k: options.nextK } : {}),
            },
          },
          body: {
            event,
            client_ts: options.clientTs,
            ...(options.selectionId ? { selection_id: options.selectionId } : {}),
          },
        }),
      ).then(changed(sessionId)),

    editProfile: (edits: ProfileEdit[], idempotencyKey: string) =>
      unwrap(
        client.PATCH("/v1/sessions/{session_id}/profile", {
          params: { path, header: { "Idempotency-Key": idempotencyKey } },
          body: { edits },
        }),
      ).then(changed(sessionId)),

    getRecommendations: (n: number, diversity?: number) =>
      unwrap(
        client.GET("/v1/sessions/{session_id}/recommendations", {
          params: { path, query: diversity === undefined ? { n } : { n, diversity } },
        }),
      ),

    getExplanation: (itemId: string) =>
      unwrap(
        client.GET("/v1/sessions/{session_id}/items/{item_id}/explanation", {
          params: { path: { ...path, item_id: itemId } },
        }),
      ),

    getProfile: () => unwrap(client.GET("/v1/sessions/{session_id}/profile", { params: { path } })),

    getLab: () => unwrap(client.GET("/v1/sessions/{session_id}/lab", { params: { path } })),

    /** Funnel event (journey_events): never touches the strategy state or the event log. */
    logJourney: (choice: EarlyResultsChoice, clientTs: string = new Date().toISOString()) =>
      unwrap(
        client.POST("/v1/sessions/{session_id}/journey", {
          params: { path },
          body: { event: { kind: "early_results_choice", choice }, client_ts: clientTs },
        }),
      ),

    setStrategy: (strategy: StrategyName) =>
      unwrap(client.PUT("/v1/sessions/{session_id}/strategy", { params: { path }, body: { strategy } })).then(
        (value) => {
          notifyStrategySwitched(sessionId);
          return changed<typeof value>(sessionId)(value);
        },
      ),

    /** Read-only: every strategy's recommendations for the same event log (Lab side by side). */
    compareStrategies: (n = 12, diversity = SERVED_DIVERSITY, strategies?: StrategyName[]) =>
      unwrap(
        client.POST("/v1/sessions/{session_id}/lab", {
          params: { path },
          body: { n, diversity, ...(strategies ? { strategies } : {}) },
        }),
      ),
  };
}

export type SessionApi = ReturnType<typeof createSessionApi>;

/** Calls that need no session token. */
export function createPublicApi(baseUrl: string = API_URL) {
  const client = createTastegraphClient({ baseUrl });
  return {
    createSession: () => unwrap(client.POST("/v1/sessions", {})),
    /** A fresh session of this visitor's own, pre-filled from the server's example fixture. */
    createExampleSession: (origin: ExampleOrigin = "landing") =>
      unwrap(client.POST("/v1/sessions/example", { body: { origin } })),
    getCatalogMap: () => unwrap(client.GET("/v1/catalog/map", {})),
    getItem: (itemId: string) => unwrap(client.GET("/v1/items/{item_id}", { params: { path: { item_id: itemId } } })),
    // The page's summary view: the same printed numbers, about a third of the gzipped bytes
    // (DOD7-eval-lighthouse; services/api/src/tastegraph_api/eval_summary.py).
    getEvalReport: () => unwrap(client.GET("/v1/eval/report", { params: { query: { view: "summary" } } })),
  };
}

export type PublicApi = ReturnType<typeof createPublicApi>;
