import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";

import type { FakeBackend } from "@/test/fake-backend";
import { resetBackend } from "@/test/msw/server";
import { renderWithProviders, sessionFor } from "@/test/render";

import { PickGrid, roundLabel } from "../pick-grid";

let backend: FakeBackend;
beforeEach(() => {
  backend = resetBackend({ swipeTarget: 0, pairTarget: 0, gridTarget: 2 });
});

const gridEvents = () => backend.log.filter((r) => r.method === "POST" && r.path.includes("/events"));
const tiles = () => screen.getAllByTestId("grid-tile");

async function setup(props: Partial<Parameters<typeof PickGrid>[0]> = {}) {
  const { api } = sessionFor(backend);
  const user = userEvent.setup();
  renderWithProviders(<PickGrid api={api} retryDelaysMs={[]} {...props} />);
  await waitFor(() => expect(tiles()).toHaveLength(9));
  return { user };
}

describe("PickGrid", () => {
  it("shows nine toggle tiles, marks the wildcard, and focuses the first tile", async () => {
    await setup();
    expect(screen.getByRole("heading", { name: "Pick any you love. Or none." })).toBeInTheDocument();
    expect(tiles()[0]).toHaveFocus();
    expect(tiles().every((t) => t.getAttribute("aria-pressed") === "false")).toBe(true);
    // The fake backend serves the last slot as "explore".
    expect(tiles()[8]).toHaveAccessibleName(`${backend.items[8]!.title}, Sofa, wildcard`);
    expect(screen.getByText(/We added this one to explore/)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /^Continue/ })).toBeDisabled();
    expect(screen.getByTestId("grid-round")).toHaveTextContent("Round 1 of about 2");
  });

  it("keys 1 to 9 toggle in reading order; UX4-08: any number can be picked, no cap at three", async () => {
    const { user } = await setup();
    await user.keyboard("1");
    expect(tiles()[0]).toHaveAttribute("aria-pressed", "true");
    await user.keyboard("1");
    expect(tiles()[0]).toHaveAttribute("aria-pressed", "false");
    expect(screen.getByTestId("grid-count")).toHaveTextContent("Pick any you love");
    await user.keyboard("259");
    expect(screen.getByTestId("grid-count")).toHaveTextContent("3 picked");
    await user.keyboard("4");
    expect(tiles()[3]).toHaveAttribute("aria-pressed", "true");
    expect(document.body.textContent).not.toContain("Unpick one to change.");
    await user.keyboard("13678");
    expect(tiles().filter((t) => t.getAttribute("aria-pressed") === "true")).toHaveLength(9);
    expect(screen.getByRole("button", { name: /Continue with 9 picks/ })).toBeEnabled();
  });

  it("Enter posts the round with shown and picked ids and loads the next round", async () => {
    const { user } = await setup();
    const shown = backend.items.slice(0, 9).map((i) => i.id);
    await user.keyboard("13");
    expect(screen.getByRole("button", { name: /Continue with 2 picks/ })).toBeEnabled();
    await user.keyboard("{Enter}");
    await waitFor(() => expect(gridEvents()).toHaveLength(1));
    const event = (gridEvents()[0]!.body as { event: Record<string, unknown> }).event;
    expect(event).toMatchObject({ kind: "grid", shown_ids: shown, picked_ids: [shown[0], shown[2]] });
    expect(gridEvents()[0]!.path).toContain("next_mode=grid");
    await waitFor(() => expect(tiles()[0]).toHaveAttribute("data-item-id", backend.items[9]!.id));
    expect(tiles()[0]).toHaveFocus();
  });

  it("0 and 'None of these' send an empty pick list; the stage completes once", async () => {
    const onStageComplete = vi.fn();
    const { user } = await setup({ onStageComplete });
    await user.keyboard("0");
    await waitFor(() => expect(gridEvents()).toHaveLength(1));
    expect((gridEvents()[0]!.body as { event: { picked_ids: string[] } }).event.picked_ids).toEqual([]);
    await waitFor(() => expect(tiles()[0]).toHaveAttribute("data-item-id", backend.items[9]!.id));
    await user.click(screen.getByRole("button", { name: /None of these/ }));
    await waitFor(() => expect(onStageComplete).toHaveBeenCalledTimes(1));
  });

  it("arrow keys move focus across the 3x3 grid and Space toggles", async () => {
    const { user } = await setup();
    await user.keyboard("{ArrowRight}{ArrowDown}");
    expect(tiles()[4]).toHaveFocus();
    await user.keyboard(" ");
    expect(tiles()[4]).toHaveAttribute("aria-pressed", "true");
  });

  it("a failed save keeps the picks and retries with the identical body", async () => {
    const { user } = await setup();
    backend.failNext(/^POST .*\/events$/, 503);
    await user.keyboard("2{Enter}");
    const toastText = await screen.findByText("Those picks didn't save. The server had a problem. Try again.");
    expect(tiles()[1]).toHaveAttribute("aria-pressed", "true");
    await user.click(within(toastText.closest("li") ?? document.body).getByRole("button", { name: "Try again" }));
    await waitFor(() => expect(gridEvents()).toHaveLength(2));
    expect(gridEvents()[1]!.body).toEqual(gridEvents()[0]!.body);
    expect(gridEvents()[1]!.headers["idempotency-key"]).toBe(gridEvents()[0]!.headers["idempotency-key"]);
  });
});

describe("roundLabel", () => {
  it("counts rounds from the server's grid stage", () => {
    const progress = {
      current_stage: 3,
      stages: [
        { stage: 1, mode: "swipe" as const, target: 10, completed: 10 },
        { stage: 2, mode: "pair" as const, target: 12, completed: 12 },
        { stage: 3, mode: "grid" as const, target: 3, completed: 1 },
      ],
    };
    expect(roundLabel(progress)).toBe("Round 2 of about 3");
    expect(roundLabel(null)).toBeNull();
  });
  it("shows no counter for a one-round stage (UX2-21)", () => {
    const progress = {
      current_stage: 3,
      stages: [{ stage: 3, mode: "grid" as const, target: 1, completed: 0 }],
    };
    expect(roundLabel(progress)).toBeNull();
  });
});
