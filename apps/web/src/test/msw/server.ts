import { setupServer } from "msw/node";

import { FakeBackend } from "../fake-backend";
import { createHandlers } from "./handlers";

/** One MSW server for the whole vitest run; each test gets a fresh backend via `resetBackend`. */
export let backend = new FakeBackend();
export const server = setupServer(...createHandlers(backend));

export function resetBackend(options?: ConstructorParameters<typeof FakeBackend>[0]): FakeBackend {
  backend = new FakeBackend(options);
  server.resetHandlers(...createHandlers(backend));
  return backend;
}
