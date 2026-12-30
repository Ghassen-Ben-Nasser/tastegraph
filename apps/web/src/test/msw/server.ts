import { setupServer } from "msw/node";

import { FakeBackend } from "../fake-backend";
import { createHandlers } from "./handlers";

/** One MSW server for the whole vitest run; each test gets a fresh backend via `resetBackend`. */
// Unit tests seed reactions on arbitrary catalog ids (`seedSwipes`), so the served check that the
// real API (and the Playwright mock API) enforces is off here; `strictServedCheck: true` opts in.
export let backend = new FakeBackend({ strictServedCheck: false });
export const server = setupServer(...createHandlers(backend));

export function resetBackend(options?: ConstructorParameters<typeof FakeBackend>[0]): FakeBackend {
  backend = new FakeBackend({ strictServedCheck: false, ...options });
  server.resetHandlers(...createHandlers(backend));
  return backend;
}
