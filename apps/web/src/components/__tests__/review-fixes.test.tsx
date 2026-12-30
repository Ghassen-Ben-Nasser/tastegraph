/** Regression tests for the Phase 1 review's UX findings (docs/review/phase1-findings.md). */
import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";

import NotFound from "@/app/not-found";
import { categoryLabel, altText } from "@/lib/media";
import { saveSession } from "@/lib/session-store";
import type { FakeBackend } from "@/test/fake-backend";
import { resetBackend } from "@/test/msw/server";
import { renderWithProviders, sessionFor } from "@/test/render";

import { CARD_OBJECT_MAX_PX, CARD_SIZES, chipStrength, dragOutcome } from "../deck/swipe-card";
import { SwipeDeck } from "../deck/swipe-deck";
import { Plinth } from "../plinth";
import { BrowseView, RECS_LINK_AFTER } from "../session/browse-view";
import { RecommendationsView } from "../session/recommendations-view";

const push = vi.fn();
vi.mock("next/navigation", () => ({ useRouter: () => ({ push }), usePathname: () => "/" }));

let backend: FakeBackend;
beforeEach(() => {
  backend = resetBackend({ swipeTarget: 10 });
  push.mockReset();
});

describe("UX-03: the swipe card never upscales its 256 px source", () => {
  it("caps the object box at the widest variant and asks the srcset for that size", async () => {
    expect(CARD_OBJECT_MAX_PX).toBe(256);
    expect(CARD_SIZES).toBe("256px");
    renderWithProviders(<Plinth item={backend.items[0]!} sizes={CARD_SIZES} maxObjectPx={CARD_OBJECT_MAX_PX} />);
    const box = screen.getByTestId("plinth-object");
    // jsdom normalises the calc(); the browser receives max(8%, calc((100% - 256px) / 2)).
    expect(box.style.inset).toBe("max(8%, 50% - 128px)");
  });

  it("is applied by the real deck to the top card and the card behind it", async () => {
    const { api } = sessionFor(backend);
    renderWithProviders(<SwipeDeck api={api} retryDelaysMs={[]} />);
    const card = await screen.findByTestId("swipe-card");
    const top = within(card).getByTestId("plinth-object");
    expect(top.style.inset).toBe("max(8%, 50% - 128px)");
    expect(within(top).getByRole("img")).toHaveAttribute("sizes", "256px");
    const stage = screen.getByTestId("deck-stage");
    const objects = within(stage).getAllByTestId("plinth-object");
    expect(objects.length).toBeGreaterThanOrEqual(2); // top card + the one behind
    for (const obj of objects) expect(obj.style.inset).toBe("max(8%, 50% - 128px)");
  });

  it("keeps the 8% inset where no cap is asked for (grid tiles)", () => {
    renderWithProviders(<Plinth item={backend.items[0]!} sizes="200px" />);
    expect(screen.getByTestId("plinth-object").style.inset).toBe("");
  });
});

describe("UX-05: the deck's focus indicator hugs the plinth", () => {
  it("puts the ring hooks on the surface and the stage, not a rounded outline on the whole group", async () => {
    const { api } = sessionFor(backend);
    renderWithProviders(<SwipeDeck api={api} retryDelaysMs={[]} />);
    const deck = await screen.findByTestId("swipe-deck");
    expect(deck).toHaveClass("deck-surface");
    expect(deck.className).not.toMatch(/outline-offset/);
    expect(screen.getByTestId("deck-stage")).toHaveClass("deck-stage");
  });
});

describe("UX-06: category slugs read as words", () => {
  it("humanises slugs for wall labels and alt text", () => {
    expect(categoryLabel("wall_art")).toBe("Wall art");
    expect(categoryLabel("light_fixture")).toBe("Light fixture");
    expect(categoryLabel("chair")).toBe("Chair");
    const item = { ...backend.items[0]!, category: "wall_art", image: { ...backend.items[0]!.image, alt: "" } };
    expect(altText(item)).toBe("Product photo, wall art");
  });

  it("shows the label, not the slug, under the card", async () => {
    backend.items[0]!.category = "wall_art";
    const { api } = sessionFor(backend);
    renderWithProviders(<SwipeDeck api={api} retryDelaysMs={[]} />);
    expect(await screen.findByText("Wall art")).toBeInTheDocument();
    expect(screen.queryByText("wall_art")).not.toBeInTheDocument();
  });
});

describe("UX-07: intent chips agree with the drag outcome", () => {
  it("shows only the chip of the dominant axis", () => {
    const mostlyRight = { x: 90, y: 20 };
    expect(chipStrength(mostlyRight)).toEqual({ like: 0.75, pass: 0, skip: 0 });
    expect(chipStrength({ x: -60, y: 10 })).toEqual({ like: 0, pass: 0.5, skip: 0 });
    expect(chipStrength({ x: 10, y: 50 })).toEqual({ like: 0, pass: 0, skip: 0.5 });
    expect(chipStrength({ x: 5, y: -80 })).toEqual({ like: 0, pass: 0, skip: 0 }); // upward: none
    // Same rule as the release: a mostly-right drag far enough commits a like.
    expect(dragOutcome({ x: 200, y: 40 }, { x: 0, y: 0 }, { width: 360, height: 360 })).toBe("like");
  });
});

describe("UX-04 / UX-10: recommendations page", () => {
  it("moves focus to the heading once the list has rendered and announces it", async () => {
    const { id, token } = sessionFor(backend);
    saveSession(id, token);
    renderWithProviders(<RecommendationsView sessionId={id} />);
    await screen.findByTestId("rec-grid");
    const heading = screen.getByRole("heading", { level: 1, name: "Recommended for you" });
    await waitFor(() => expect(heading).toHaveFocus());
    await waitFor(() =>
      expect(screen.getAllByRole("status").some((el) => /Recommendations ready, \d+ pieces\./.test(el.textContent ?? ""))).toBe(
        true,
      ),
    );
  });

  it("says how many reactions the list is based on", async () => {
    const { id, token } = sessionFor(backend);
    saveSession(id, token);
    renderWithProviders(<RecommendationsView sessionId={id} />);
    expect(await screen.findByTestId("recs-basis")).toHaveTextContent("Based on 0 reactions so far.");
  });

  it(`hides the header's "Recommendations" link until ${RECS_LINK_AFTER} reactions`, async () => {
    const { id, token } = sessionFor(backend);
    saveSession(id, token);
    const user = userEvent.setup();
    renderWithProviders(<BrowseView sessionId={id} />);
    await screen.findByTestId("swipe-card");
    expect(screen.queryByRole("link", { name: "Recommendations" })).not.toBeInTheDocument();
    for (let i = 0; i < RECS_LINK_AFTER; i++) {
      await waitFor(() => expect(screen.getByTestId("swipe-card")).toHaveAttribute("data-item-id", backend.items[i]!.id));
      await user.keyboard("{ArrowRight}");
    }
    expect(await screen.findByRole("link", { name: "Recommendations" })).toHaveAttribute("href", `/s/${id}/recommendations`);
  });
});

describe("UX-14: unknown routes", () => {
  it("render an on-brand page with the header and a way home", () => {
    renderWithProviders(<NotFound />);
    expect(screen.getByRole("heading", { name: "This page isn't on the wall." })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Back to the start" })).toHaveAttribute("href", "/");
    expect(screen.getByRole("link", { name: "Tastegraph" })).toBeInTheDocument();
  });
});
