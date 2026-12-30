import { screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";

import { saveSession } from "@/lib/session-store";
import type { FakeBackend } from "@/test/fake-backend";
import { resetBackend } from "@/test/msw/server";
import { renderWithProviders, sessionFor } from "@/test/render";
import { seedSwipes } from "@/test/seed";

import { facetWords, joinWords, summarise } from "../../journey/stage-interstitial";
import { CompareView } from "../compare-view";
import { PickView } from "../pick-view";
import { SessionRouter } from "../session-router";

const replace = vi.fn();
vi.mock("next/navigation", () => ({ useRouter: () => ({ push: vi.fn(), replace }), usePathname: () => "/" }));

let backend: FakeBackend;
beforeEach(() => {
  backend = resetBackend({ swipeTarget: 2, pairTarget: 1, gridTarget: 1 });
  replace.mockReset();
});

async function stored(swipes = 0) {
  const s = sessionFor(backend);
  saveSession(s.id, s.token);
  if (swipes > 0) {
    await seedSwipes(
      s.api,
      backend.items.slice(0, swipes).map((i) => [i.id, "like"]),
    );
  }
  return s;
}

describe("SessionRouter", () => {
  it("resumes at the stage the API reports as current", async () => {
    const { id } = await stored(2);
    renderWithProviders(<SessionRouter sessionId={id} />);
    await waitFor(() => expect(replace).toHaveBeenCalledWith(`/s/${id}/compare`));
  });

  it("starts at the swipe deck for a new session", async () => {
    const { id } = await stored();
    renderWithProviders(<SessionRouter sessionId={id} />);
    await waitFor(() => expect(replace).toHaveBeenCalledWith(`/s/${id}/browse`));
  });

  it("explains an unknown session", async () => {
    renderWithProviders(<SessionRouter sessionId="00000000-0000-4000-8000-000000000000" />);
    expect(await screen.findByText("That session isn't available any more.")).toBeInTheDocument();
  });
});

describe("Journey: compare, then pick, then recommendations", () => {
  it("completing the pairs shows what was learned and leads to the grid", async () => {
    const { id } = await stored(2);
    const user = userEvent.setup();
    renderWithProviders(<CompareView sessionId={id} />);
    await screen.findByTestId("pair");
    await user.keyboard("b");
    expect(await screen.findByTestId("stage-interstitial")).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "That narrowed it down. Now pick favourites." })).toHaveFocus();
    expect(screen.getByTestId("interstitial-continue")).toHaveAttribute("href", `/s/${id}/pick`);
    expect(screen.getByRole("link", { name: "See your profile so far" })).toHaveAttribute("href", `/s/${id}/profile`);
  });

  it("completing the grid leads to recommendations", async () => {
    const { id, api } = await stored(2);
    // One pair to finish stage 2.
    const next = await api.getNext("pair", 1);
    await api.postEvent(
      { kind: "pair", left_id: next.items[0]!.item.id, right_id: next.items[1]!.item.id, outcome: "left", dwell_ms: 500 },
      { idempotencyKey: "pair-1", clientTs: new Date().toISOString(), selectionId: next.selection_id },
    );
    const user = userEvent.setup();
    renderWithProviders(<PickView sessionId={id} />);
    await waitFor(() => expect(screen.getAllByTestId("grid-tile")).toHaveLength(9));
    await user.keyboard("1{Enter}");
    expect(await screen.findByRole("heading", { name: "Your recommendations are ready." })).toHaveFocus();
    expect(screen.getByTestId("interstitial-continue")).toHaveAttribute("href", `/s/${id}/recommendations`);
  });

  it("summarises counts and guessed facet words from the profile", async () => {
    const { id, api } = await stored();
    await seedSwipes(api, [
      [backend.items[0]!.id, "like"],
      [backend.items[6]!.id, "like"],
      [backend.items[1]!.id, "dislike"],
    ]);
    const s = summarise(await api.getProfile(), id);
    expect(s).toMatchObject({ reactions: 3, liked: 2, facetLabels: ["curved wood seating"] });
    // UX4-03: newest first, so each interstitial leads with what its stage added.
    expect(s.likedItems.map((i) => i.id)).toEqual([backend.items[6]!.id, backend.items[0]!.id]);
  });

  it("UX2-11: splits ' · ' labels, drops repeats and keeps three words", () => {
    expect(joinWords(facetWords(["cabinet · chair", "chair", "frame"]))).toBe("cabinet, chair and frame");
    expect(joinWords(facetWords(["table", "rug · wall art", "planter"]))).toBe("table, rug and wall art");
    expect(joinWords(facetWords(["chair"]))).toBe("chair");
    expect(facetWords([])).toEqual([]);
  });
});
