import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it } from "vitest";

import type { FakeBackend } from "@/test/fake-backend";
import { resetBackend } from "@/test/msw/server";
import { renderWithProviders, sessionFor } from "@/test/render";

import { PAGE_SIZE, REFRESH_AFTER, RecommendationGrid } from "../recommendation-grid";

let backend: FakeBackend;
beforeEach(() => {
  backend = resetBackend();
});

const recRequests = () => backend.log.filter((r) => r.path.includes("/recommendations"));

describe("RecommendationGrid", () => {
  it("shows skeletons, then a ranked grid of the server's order", async () => {
    const { api } = sessionFor(backend);
    renderWithProviders(<RecommendationGrid api={api} />);
    expect(screen.getByLabelText("Loading recommendations")).toBeInTheDocument();
    const grid = await screen.findByTestId("rec-grid");
    const cards = within(grid).getAllByTestId("rec-card");
    expect(cards).toHaveLength(PAGE_SIZE);
    expect(cards[0]).toHaveAccessibleName(backend.items[0]!.title);
    expect(recRequests()[0]!.path).toContain(`n=${PAGE_SIZE}`);
  });

  it(`offers "Refresh list" after ${REFRESH_AFTER} reactions and refetches`, async () => {
    const { api } = sessionFor(backend);
    const user = userEvent.setup();
    renderWithProviders(<RecommendationGrid api={api} />);
    const grid = await screen.findByTestId("rec-grid");
    const likes = within(grid).getAllByRole("button", { name: "Like" });
    for (let i = 0; i < REFRESH_AFTER; i++) await user.click(likes[i]!);
    const refresh = await screen.findByRole("button", { name: /refresh list/i });
    await user.click(refresh);
    await waitFor(() => expect(recRequests()).toHaveLength(2));
    expect(await screen.findByText("Recommendations updated.")).toBeInTheDocument();
    // Reacted items drop out of the refreshed list.
    await waitFor(() =>
      expect(within(screen.getByTestId("rec-grid")).getAllByTestId("rec-card")[0]).not.toHaveAccessibleName(
        backend.items[0]!.title,
      ),
    );
  });

  it("UX2-08: the refresh nudge never shifts the grid (out of flow, always mounted)", async () => {
    const { api } = sessionFor(backend);
    const user = userEvent.setup();
    renderWithProviders(<RecommendationGrid api={api} />);
    const grid = await screen.findByTestId("rec-grid");
    const flowSiblings = () =>
      Array.from(grid.parentElement!.children).filter((el) => !el.classList.contains("fixed") && el !== grid);
    const before = flowSiblings();
    const likes = within(grid).getAllByRole("button", { name: "Like" });
    for (let i = 0; i < REFRESH_AFTER; i++) await user.click(likes[i]!);
    await screen.findByRole("button", { name: /refresh list/i });
    // Nothing new entered the layout flow around the grid, and the nudge itself floats.
    expect(flowSiblings()).toEqual(before);
    expect(screen.getByTestId("refresh-nudge")).toHaveClass("fixed");
    expect(screen.getByTestId("refresh-nudge")).toContainElement(screen.getByRole("button", { name: /refresh list/i }));
  });

  it("'Show 12 more' asks for a longer list", async () => {
    const { api } = sessionFor(backend);
    const user = userEvent.setup();
    renderWithProviders(<RecommendationGrid api={api} />);
    await screen.findByTestId("rec-grid");
    await user.click(screen.getByRole("button", { name: "Show 12 more" }));
    await waitFor(() => expect(within(screen.getByTestId("rec-grid")).getAllByTestId("rec-card")).toHaveLength(24));
    expect(recRequests()[1]!.path).toContain("n=24");
  });

  it("moves focus between tiles with arrow keys (roving tabindex)", async () => {
    const { api } = sessionFor(backend);
    const user = userEvent.setup();
    renderWithProviders(<RecommendationGrid api={api} />);
    const grid = await screen.findByTestId("rec-grid");
    const cards = within(grid).getAllByTestId("rec-card");
    expect(cards[0]).toHaveAttribute("tabindex", "0");
    expect(cards[1]).toHaveAttribute("tabindex", "-1");
    cards[0]!.focus();
    await user.keyboard("{ArrowRight}");
    expect(cards[1]).toHaveFocus();
  });

  it("shows the designed empty state when nothing is left", async () => {
    backend = resetBackend({ items: 0 });
    const { api } = sessionFor(backend);
    renderWithProviders(<RecommendationGrid api={api} />);
    expect(await screen.findByText("You've seen everything that fits your profile right now.")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Show me surprises" })).toBeInTheDocument();
  });

  it("shows an error panel with a retry", async () => {
    backend.failNext(/^GET .*\/recommendations$/, 503, 1);
    const { api } = sessionFor(backend);
    const user = userEvent.setup();
    renderWithProviders(<RecommendationGrid api={api} />);
    expect(await screen.findByRole("alert")).toHaveTextContent("Couldn't load your recommendations.");
    await user.click(screen.getByRole("button", { name: "Try again" }));
    expect(await screen.findByTestId("rec-grid")).toBeInTheDocument();
  });
});
