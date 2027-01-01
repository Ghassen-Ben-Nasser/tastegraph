import { screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";

import Home from "@/app/page";
import { getSessionToken, isExample, latestSession, markExample } from "@/lib/session-store";
import type { FakeBackend } from "@/test/fake-backend";
import { resetBackend } from "@/test/msw/server";
import { renderWithProviders } from "@/test/render";

import { ExampleLink } from "../example-link";

const push = vi.fn();
vi.mock("next/navigation", () => ({ useRouter: () => ({ push }), usePathname: () => "/" }));

let backend: FakeBackend;
beforeEach(() => {
  backend = resetBackend();
  push.mockReset();
});

describe("See an example result", () => {
  it("is a secondary action on the landing page, next to the primary one", () => {
    renderWithProviders(<Home />);
    const links = screen.getByTestId("landing-cta-links");
    expect(links).toContainElement(screen.getByRole("button", { name: "See an example result" }));
    expect(screen.getByRole("button", { name: "Start discovering" })).toBeInTheDocument();
  });

  it("clones a fresh session for this visitor and opens its profile", async () => {
    const user = userEvent.setup();
    const first = renderWithProviders(<ExampleLink />);
    await user.click(screen.getByRole("button", { name: "See an example result" }));
    await waitFor(() => expect(push).toHaveBeenCalledTimes(1));
    // The link stays busy until the route changes (no double clone from a double tap).
    expect(screen.getByRole("button", { name: "Opening the example…" })).toBeDisabled();
    const stored = latestSession();
    expect(stored).not.toBeNull();
    expect(push).toHaveBeenCalledWith(`/s/${stored!.id}/profile`);
    expect(getSessionToken(stored!.id)).toBe(backend.session(stored!.id)!.token);
    expect(isExample(stored!.id)).toBe(true);
    expect(backend.log.find((r) => r.path === "/v1/sessions/example")?.body).toEqual({ origin: "landing" });
    expect(backend.journey).toMatchObject([{ sessionId: stored!.id, kind: "example_session_created", payload: { origin: "landing" } }]);
    // A second visit gets a session of its own, never the same one.
    first.unmount();
    renderWithProviders(<ExampleLink />);
    await user.click(screen.getByRole("button", { name: "See an example result" }));
    await waitFor(() => expect(push).toHaveBeenCalledTimes(2));
    expect(latestSession()!.id).not.toBe(stored!.id);
  });

  it.each([
    [503, "unavailable", "The example isn't available right now. Start your own instead; it takes a minute."],
    [429, "rate-limited", "Too many requests in a short time. Wait a few seconds, then try again."],
    [500, "server", "Couldn't open the example. The server didn't respond. Try again."],
  ])("explains a %s inline and stays on the page", async (status, slug, message) => {
    backend.failNext(/\/v1\/sessions\/example/, status, 1, slug);
    const user = userEvent.setup();
    renderWithProviders(<ExampleLink />);
    await user.click(screen.getByRole("button", { name: "See an example result" }));
    expect(await screen.findByRole("alert")).toHaveTextContent(message);
    expect(push).not.toHaveBeenCalled();
    expect(screen.getByRole("button", { name: "See an example result" })).toBeEnabled();
  });
});

describe("example markers", () => {
  it("remember which sessions this browser cloned from the example", () => {
    expect(isExample("a")).toBe(false);
    markExample("a");
    markExample("b");
    markExample("a");
    expect(isExample("a")).toBe(true);
    expect(isExample("b")).toBe(true);
    expect(JSON.parse(window.localStorage.getItem("tastegraph.examples.v1")!)).toEqual(["a", "b"]);
  });
});

describe("fake backend parity", () => {
  it("gives the example two looks and a finished journey, like the real fixture", () => {
    const created = backend.createExampleSession({ origin: "landing" });
    if (!("session" in created.body)) throw new Error("example");
    const { session, resume_token } = created.body;
    expect(session.progress.current_stage).toBe(4);
    const profile = backend.getProfile(session.id, `Bearer ${resume_token}`).body;
    if (!("facets" in profile)) throw new Error("profile");
    expect(profile.facets.length).toBeGreaterThanOrEqual(2);
  });
});
