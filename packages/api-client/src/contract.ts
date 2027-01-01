/**
 * Compile-time checks that the generated `schema.d.ts` (from `docs/api/openapi.yaml`) has the
 * shape the web app relies on. `tsc --noEmit` fails if the frozen contract drifts.
 * (`skipLibCheck` skips `.d.ts` files themselves, so the contract is exercised from here.)
 */
import type { components } from "./schema";

type Schemas = components["schemas"];

type Equals<A, B> =
  (<T>() => T extends A ? 1 : 2) extends <T>() => T extends B ? 1 : 2 ? true : false;
type Assert<T extends true> = T;

/** Every `events.kind`; must equal `tastegraph_ml.EVENT_KINDS`. */
export const LOG_EVENT_KINDS = [
  "swipe",
  "pair",
  "grid",
  "feed",
  "remove_item",
  "mute_facet",
  "unmute_facet",
  "boost_facet",
  "set_exploration",
  "undo",
  "served",
] as const satisfies readonly Schemas["LogEventKind"][];

export type ContractChecks = [
  Assert<Equals<(typeof LOG_EVENT_KINDS)[number], Schemas["LogEventKind"]>>,
  Assert<Equals<Schemas["SelectionSlot"], "coverage" | "uncertainty" | "exploit" | "explore">>,
  Assert<Equals<Schemas["InteractionMode"], "swipe" | "pair" | "grid" | "feed">>,
  // journey_events kinds (tastegraph_api.db.models.JOURNEY_KINDS): never in the strategy log.
  Assert<Equals<Schemas["JourneyEventKind"], "early_results_choice" | "example_session_created">>,
  Assert<Equals<Extract<Schemas["JourneyEventKind"], Schemas["LogEventKind"]>, never>>,
  Assert<Equals<Schemas["EmbeddingModelName"], "siglip2-base" | "dinov2-base" | "hybrid">>,
  Assert<Equals<Schemas["ProfileEdit"]["kind"], Exclude<Schemas["LogEventKind"], Schemas["InteractionMode"] | "served">>>,
  Assert<Equals<Schemas["InteractionEvent"]["kind"], Schemas["InteractionMode"]>>,
  Assert<Equals<Schemas["UndoEdit"]["target_seq"], number>>,
  Assert<Equals<Schemas["Selection"]["progress"], Schemas["StageProgress"]>>,
  Assert<Equals<Schemas["Session"]["progress"], Schemas["StageProgress"]>>,
];
