import createClient, { type ClientOptions } from "openapi-fetch";

import type { paths } from "./schema";

export type { components, paths } from "./schema";
export { LOG_EVENT_KINDS } from "./contract";

/** Create a typed client for the Tastegraph `/v1` API. Types come only from `schema.d.ts`. */
export function createTastegraphClient(options: ClientOptions = {}) {
  return createClient<paths>(options);
}
