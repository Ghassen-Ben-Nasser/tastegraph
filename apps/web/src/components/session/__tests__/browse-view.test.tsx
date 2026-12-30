import { screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";

import { saveSession } from "@/lib/session-store";
import type { FakeBackend } from "@/test/fake-backend";
import { resetBackend } from "@/test/msw/server";
import { renderWithProviders, sessionFor } from "@/test/render";

import { BrowseView } from "../browse-view";
import { RecommendationsView } from "../recommendations-view";

const push = vi.fn();
vi.mock("next/navigation", () => ({ useRouter: () => ({ push }), usePathname: () => "/" }));

let backend: FakeBackend;
beforeEach(() => {
  backend = resetBackend({ swipeTarget: 2 });
  push.mockReset();
});

describe("BrowseView (session persistence)", () => {
  it("resumes from the stored token: same pending card after a remount (refresh)", async () => {
    const { id, token } = sessionFor(backend);
    saveSession(id, token);
    const first = renderWithProviders(<BrowseView sessionId={id} />);
    const card = await screen.findByTestId("swipe-card");
    const shown = card.getAttribute("data-item-id");
    first.unmount();

    renderWithProviders(<BrowseView sessionId={id} />);
    await waitFor(() => expect(screen.getByTestId("swipe-card")).toHaveAttribute("data-item-id", shown!));
    // The pending selection is re-delivered, not re-served.
    const served = backend.session(id)!.events.filter((e) => e.kind === "served");
    expect(served).toHaveLength(1);
  });

  it("shows stage progress from the API in the header", async () => {
    const { id, token } = sessionFor(backend);
    saveSession(id, token);
    renderWithProviders(<BrowseView sessionId={id} />);
    expect(await screen.findByRole("navigation", { name: "Progress" })).toBeInTheDocument();
    expect(screen.getByText("Browse, 0 of about 2")).toBeInTheDocument();
  });

  it("shows what it learned and leads to Compare once the stage target is reached", async () => {
    const { id, token } = sessionFor(backend);
    saveSession(id, token);
    const user = userEvent.setup();
    renderWithProviders(<BrowseView sessionId={id} />);
    await screen.findByTestId("swipe-card");
    await user.keyboard("{ArrowRight}");
    await waitFor(() => expect(screen.getByTestId("swipe-card")).toHaveAttribute("data-item-id", backend.items[1]!.id));
    await user.keyboard("{ArrowLeft}");
    const interstitial = await screen.findByTestId("stage-interstitial");
    expect(screen.getByRole("heading", { name: "Good start. Now a few side-by-side choices." })).toHaveFocus();
    expect(screen.getByRole("link", { name: "Start comparing" })).toHaveAttribute("href", `/s/${id}/compare`);
    // Counts come from the profile endpoint: 2 reactions, 1 liked.
    await waitFor(() => expect(interstitial).toHaveTextContent("So far: 2 reactions, 1 piece you liked."));
  });

  it("says the session is unavailable when this browser has no token for it", async () => {
    renderWithProviders(<BrowseView sessionId="00000000-0000-4000-8000-ffffffffffff" />);
    expect(await screen.findByRole("alert")).toHaveTextContent("That session isn't available any more.");
    expect(screen.getByRole("button", { name: "Start discovering" })).toBeInTheDocument();
  });
});

describe("RecommendationsView", () => {
  it("renders the heading, intro and the grid for a stored session", async () => {
    const { id, token } = sessionFor(backend);
    saveSession(id, token);
    renderWithProviders(<RecommendationsView sessionId={id} />);
    expect(screen.getByRole("heading", { level: 1, name: "Recommended for you" })).toBeInTheDocument();
    expect(await screen.findByTestId("rec-grid")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Keep browsing" })).toHaveAttribute("href", `/s/${id}/browse`);
  });
});
