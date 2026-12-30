import { act, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { newIdempotencyKey } from "@/lib/api";
import { saveSession } from "@/lib/session-store";
import type { FakeBackend } from "@/test/fake-backend";
import { resetBackend } from "@/test/msw/server";
import { renderWithProviders, sessionFor } from "@/test/render";

import { SessionNav } from "../../session/session-nav";
import { setLabDrawerOpen } from "../lab-drawer";

const nav = vi.hoisted(() => ({ pathname: "/" }));
vi.mock("next/navigation", () => ({ useRouter: () => ({ push: vi.fn() }), usePathname: () => nav.pathname }));

/**
 * UX2-05: Lab is watchable beside the live stage. The header "Lab" and the ` key open a
 * non-modal drawer with the strategy switcher, the last selection's reasoning and latency, which
 * refetches after every accepted event; a "Lab on" pill shows while it is open.
 */
let backend: FakeBackend;
beforeEach(() => {
  backend = resetBackend();
});
afterEach(() => {
  act(() => setLabDrawerOpen(false));
});

const labGets = () => backend.log.filter((r) => r.method === "GET" && /\/lab$/.test(r.path));

function setup() {
  const s = sessionFor(backend);
  saveSession(s.id, s.token);
  nav.pathname = `/s/${s.id}/browse`;
  const user = userEvent.setup();
  renderWithProviders(<SessionNav sessionId={s.id} />);
  return { ...s, user };
}

describe("Lab drawer", () => {
  it("opens from the header button, shows the Lab on pill, and closes again", async () => {
    const { user } = setup();
    const toggle = screen.getByTestId("lab-toggle");
    expect(toggle).toHaveAttribute("aria-expanded", "false");
    expect(screen.queryByTestId("lab-on-pill")).not.toBeInTheDocument();
    await user.click(toggle);
    const drawer = await screen.findByRole("dialog", { name: "Lab" });
    expect(toggle).toHaveAttribute("aria-expanded", "true");
    expect(screen.getByTestId("lab-on-pill")).toHaveTextContent("Lab on");
    expect(await within(drawer).findByTestId("strategy-switcher")).toBeInTheDocument();
    expect(within(drawer).getByTestId("latency-table")).toBeInTheDocument();
    expect(within(drawer).getByRole("link", { name: "Full Lab" })).toHaveAttribute("href", expect.stringMatching(/\/lab$/));
    await user.click(within(drawer).getByRole("button", { name: "Close Lab" }));
    await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());
    expect(screen.queryByTestId("lab-on-pill")).not.toBeInTheDocument();
  });

  it("toggles on the ` key, but not while typing in a field", async () => {
    const { user } = setup();
    const input = document.createElement("input");
    document.body.appendChild(input);
    input.focus();
    await user.keyboard("`");
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    input.blur();
    input.remove();

    await user.keyboard("`");
    expect(await screen.findByRole("dialog", { name: "Lab" })).toBeInTheDocument();
    // Opened by key: focus stays where it was, so the stage's own keys keep working.
    expect(screen.getByRole("dialog")).not.toContainElement(document.activeElement as HTMLElement);
    await user.keyboard("`");
    await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());
  });

  it("refetches the Lab state after each accepted event", async () => {
    const { user, api } = setup();
    await user.click(screen.getByTestId("lab-toggle"));
    const body = await screen.findByTestId("lab-drawer-body");
    const before = labGets().length;
    const version = Number(body.getAttribute("data-state-version"));
    await api.postEvent(
      { kind: "swipe", item_id: backend.items[0]!.id, verdict: "like", dwell_ms: 500 },
      { idempotencyKey: newIdempotencyKey(), clientTs: new Date().toISOString() },
    );
    await waitFor(() => expect(labGets().length).toBe(before + 1));
    await waitFor(() =>
      expect(Number(screen.getByTestId("lab-drawer-body").getAttribute("data-state-version"))).toBeGreaterThan(version),
    );
  });

  it("stays a plain link on the Lab page itself", () => {
    const s = sessionFor(backend);
    saveSession(s.id, s.token);
    nav.pathname = `/s/${s.id}/lab`;
    renderWithProviders(<SessionNav sessionId={s.id} />);
    expect(screen.getByRole("link", { name: "Lab" })).toHaveAttribute("aria-current", "page");
    expect(screen.queryByTestId("lab-toggle")).not.toBeInTheDocument();
  });
});
