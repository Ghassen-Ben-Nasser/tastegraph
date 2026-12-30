import { screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";

import { toApiError } from "@/lib/api";
import type { FakeBackend } from "@/test/fake-backend";
import { resetBackend } from "@/test/msw/server";
import { renderWithProviders, sessionFor } from "@/test/render";
import { seedSwipes } from "@/test/seed";

import { SwipeDeck } from "../deck/swipe-deck";
import { PickGrid } from "../grid/pick-grid";
import { PairChooser } from "../pair/pair-chooser";
import { ProfileBody } from "../session/profile-view";
import { RecommendationGrid } from "../recs/recommendation-grid";
import { SESSION_FULL_TITLE } from "../states/session-full";

vi.mock("next/navigation", () => ({ useRouter: () => ({ push: vi.fn() }), usePathname: () => "/" }));

/**
 * SEC-P2-02: a session that reached the server's event cap answers 422 `session-event-limit` to
 * every call that would store a row. The UI must say so and offer a way forward, never retry.
 */
const LIMIT = "session-event-limit";

let backend: FakeBackend;
beforeEach(() => {
  backend = resetBackend({ swipeTarget: 4 });
});

const requests = (re: RegExp) => backend.log.filter((r) => re.test(`${r.method} ${r.path}`));

async function expectFullPanel(sessionId: string) {
  expect(await screen.findByRole("heading", { name: SESSION_FULL_TITLE })).toBeInTheDocument();
  expect(screen.getByRole("button", { name: "Start a new session" })).toBeInTheDocument();
  expect(screen.getByTestId("session-full-profile")).toHaveAttribute("href", `/s/${sessionId}/profile`);
}

describe("session event cap (SEC-P2-02)", () => {
  it("maps the problem type to a terminal, non-retryable error kind", () => {
    const response = new Response(null, { status: 422 });
    const err = toApiError(response, {
      type: "urn:tastegraph:problem:session-event-limit",
      title: "Session event limit reached",
      status: 422,
    });
    expect(err.kind).toBe("session-full");
    expect(err.sessionFull).toBe(true);
    expect(err.retryable).toBe(false);
    expect(err.sessionGone).toBe(false);
    // Other 422s stay plain validation errors.
    expect(toApiError(response, { type: "urn:tastegraph:problem:validation", title: "x", status: 422 }).kind).toBe("validation");
  });

  it("deck: a capped /next shows the terminal state with a new-session button and the profile link", async () => {
    const { api, id } = sessionFor(backend);
    backend.failNext(/^GET .*\/next$/, 422, 1, LIMIT);
    renderWithProviders(<SwipeDeck api={api} retryDelaysMs={[400]} />);
    await expectFullPanel(id);
    expect(requests(/^GET .*\/next/)).toHaveLength(1);
  });

  it("deck: a capped swipe ends the stage instead of offering 'Try again'", async () => {
    const { api, id } = sessionFor(backend);
    const user = userEvent.setup();
    renderWithProviders(<SwipeDeck api={api} retryDelaysMs={[400]} />);
    await screen.findByTestId("swipe-card");
    backend.failNext(/^POST .*\/events$/, 422, 1, LIMIT);
    await user.keyboard("{ArrowRight}");
    await expectFullPanel(id);
    expect(requests(/^POST .*\/events/)).toHaveLength(1);
    expect(screen.queryByRole("button", { name: "Try again" })).not.toBeInTheDocument();
  });

  it("pair: a capped /next shows the terminal state", async () => {
    const { api, id } = sessionFor(backend);
    backend.failNext(/^GET .*\/next$/, 422, 1, LIMIT);
    renderWithProviders(<PairChooser api={api} retryDelaysMs={[]} holdMs={0} />);
    await expectFullPanel(id);
  });

  it("pair: a capped choice shows the terminal state", async () => {
    const { api, id } = sessionFor(backend);
    const user = userEvent.setup();
    renderWithProviders(<PairChooser api={api} retryDelaysMs={[]} holdMs={0} />);
    await screen.findByTestId("pair");
    backend.failNext(/^POST .*\/events$/, 422, 1, LIMIT);
    await user.click(screen.getByTestId("pair-left"));
    await expectFullPanel(id);
  });

  it("grid: a capped /next and a capped round both show the terminal state", async () => {
    const { api, id } = sessionFor(backend);
    backend.failNext(/^GET .*\/next$/, 422, 1, LIMIT);
    const { unmount } = renderWithProviders(<PickGrid api={api} retryDelaysMs={[]} />);
    await expectFullPanel(id);
    unmount();

    const user = userEvent.setup();
    renderWithProviders(<PickGrid api={api} retryDelaysMs={[]} />);
    await waitFor(() => expect(screen.getAllByTestId("grid-tile")).toHaveLength(9));
    backend.failNext(/^POST .*\/events$/, 422, 1, LIMIT);
    await user.click(screen.getByRole("button", { name: /None of these/ }));
    await expectFullPanel(id);
  });

  it("recommendations: a capped page shows the terminal state, not 'Try again'", async () => {
    const { api, id } = sessionFor(backend);
    backend.failNext(/^GET .*\/recommendations/, 422, 1, LIMIT);
    renderWithProviders(<RecommendationGrid api={api} />);
    await expectFullPanel(id);
    expect(screen.queryByRole("button", { name: "Try again" })).not.toBeInTheDocument();
  });

  it("recommendations: a capped reaction rolls back with a terminal toast and no retry action", async () => {
    const { api } = sessionFor(backend);
    const user = userEvent.setup();
    renderWithProviders(<RecommendationGrid api={api} />);
    await screen.findByTestId("rec-grid");
    backend.failNext(/^POST .*\/events$/, 422, 1, LIMIT);
    const like = screen.getAllByRole("button", { name: "Like" })[0]!;
    await user.click(like);
    expect(await screen.findByText(/This session has reached its limit/)).toBeInTheDocument();
    expect(like).toHaveAttribute("aria-pressed", "false");
    expect(screen.queryByRole("button", { name: "Try again" })).not.toBeInTheDocument();
  });

  it("profile: still opens, and a capped edit says why instead of 'server had a problem'", async () => {
    const { api, id } = sessionFor(backend);
    await seedSwipes(api, [0, 6, 1, 7, 12].map((i) => [backend.items[i]!.id, "like"]));
    const user = userEvent.setup();
    renderWithProviders(<ProfileBody api={api} sessionId={id} mapLoader={() => new Promise(() => {})} retryDelaysMs={[]} />);
    const mute = await screen.findAllByTestId("mute-facet");
    backend.failNext(/^PATCH .*\/profile/, 422, 1, LIMIT);
    await user.click(mute[0]!);
    expect(await screen.findByText(/This session has reached its limit/)).toBeInTheDocument();
  });
});
