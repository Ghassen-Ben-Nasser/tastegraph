import { act, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";

import type { FakeBackend } from "@/test/fake-backend";
import { resetBackend } from "@/test/msw/server";
import { renderWithProviders, sessionFor } from "@/test/render";

import { PairChooser } from "../pair-chooser";

let backend: FakeBackend;
beforeEach(() => {
  backend = resetBackend({ swipeTarget: 0, pairTarget: 3 });
});

const pairEvents = () => backend.log.filter((r) => r.method === "POST" && r.path.includes("/events"));
const leftId = () => screen.getByTestId("pair-left").getAttribute("data-item-id");

async function setup(props: Partial<Parameters<typeof PairChooser>[0]> = {}) {
  const { api, id } = sessionFor(backend);
  const user = userEvent.setup();
  renderWithProviders(<PairChooser api={api} holdMs={0} retryDelaysMs={[]} {...props} />);
  await screen.findByTestId("pair");
  return { api, id, user };
}

describe("PairChooser", () => {
  it("shows two pieces with first-class 'both' and 'neither' and takes focus on entry", async () => {
    await setup();
    expect(screen.getByRole("heading", { name: "Which do you prefer?" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: `Prefer: ${backend.items[0]!.title}` })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: `Prefer: ${backend.items[1]!.title}` })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /I like both/ })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Neither is for me/ })).toBeInTheDocument();
    expect(screen.getByTestId("pair-chooser")).toHaveFocus();
    expect(screen.getByTestId("pair-count")).toHaveTextContent("0 of about 3");
  });

  it.each([
    ["{ArrowLeft}", "left"],
    ["1", "left"],
    ["{ArrowRight}", "right"],
    ["2", "right"],
    ["b", "both"],
    ["n", "neither"],
  ])("key %s posts a pair event with outcome %s for the served left/right order", async (key, outcome) => {
    const { user } = await setup();
    await user.keyboard(key);
    await waitFor(() => expect(pairEvents()).toHaveLength(1));
    const body = pairEvents()[0]!.body as { event: Record<string, unknown> };
    expect(body.event).toMatchObject({ kind: "pair", left_id: backend.items[0]!.id, right_id: backend.items[1]!.id, outcome });
    expect(pairEvents()[0]!.path).toContain("next_mode=pair");
    // The next pair comes back in the same round trip.
    await waitFor(() => expect(leftId()).toBe(backend.items[2]!.id));
  });

  it("clicking a plinth prefers it and the progress count follows the server", async () => {
    const { user } = await setup();
    await user.click(screen.getByTestId("pair-right"));
    await waitFor(() => expect(leftId()).toBe(backend.items[2]!.id));
    expect(screen.getByTestId("pair-count")).toHaveTextContent("1 of about 3");
  });

  it("undo retracts the last choice by seq and brings the same pair back", async () => {
    const { user, id } = await setup();
    await user.keyboard("{ArrowLeft}");
    await waitFor(() => expect(leftId()).toBe(backend.items[2]!.id));
    await user.keyboard("u");
    await waitFor(() => expect(leftId()).toBe(backend.items[0]!.id));
    const patch = backend.log.find((r) => r.method === "PATCH");
    const pairSeq = backend.session(id)!.events.find((e) => e.kind === "pair")!.seq;
    expect(patch?.body).toEqual({ edits: [{ kind: "undo", target_seq: pairSeq }] });
    await waitFor(() => expect(screen.getByTestId("pair-count")).toHaveTextContent("0 of about 3"));
  });

  it("a failed choice keeps the pair, says so, and 'Try again' resends the identical body", async () => {
    const { user } = await setup();
    backend.failNext(/^POST .*\/events$/, 503);
    await user.keyboard("{ArrowRight}");
    const toastText = await screen.findByText("That choice didn't save. The server had a problem. Try again.");
    expect(leftId()).toBe(backend.items[0]!.id);
    await user.click(within(toastText.closest("li") ?? document.body).getByRole("button", { name: "Try again" }));
    await waitFor(() => expect(leftId()).toBe(backend.items[2]!.id));
    const [first, second] = pairEvents();
    expect(second!.body).toEqual(first!.body);
    expect(second!.headers["idempotency-key"]).toBe(first!.headers["idempotency-key"]);
  });

  it("calls onStageComplete once when this visit reaches the stage target", async () => {
    const onStageComplete = vi.fn();
    const { user } = await setup({ onStageComplete });
    for (let i = 0; i < 3; i++) {
      await waitFor(() => expect(leftId()).toBe(backend.items[2 * i]!.id));
      await user.keyboard("{ArrowLeft}");
    }
    await waitFor(() => expect(onStageComplete).toHaveBeenCalledTimes(1));
    expect(onStageComplete.mock.calls[0]![0].stages[1].completed).toBe(3);
  });

  it("marks the chosen side and announces the choice and the next pair", async () => {
    const { user } = await setup({ holdMs: 30 });
    await user.keyboard("{ArrowLeft}");
    expect(screen.getByTestId("pair-left")).toHaveAttribute("aria-pressed", "true");
    await waitFor(() => expect(screen.getByRole("status", { hidden: true, name: "" })).toBeTruthy());
    await waitFor(() =>
      expect(document.body.textContent).toContain(`Preferred the left piece. Next: ${backend.items[2]!.title}`),
    );
  });

  it("shows the session-gone state on 401", async () => {
    const { api } = sessionFor(backend);
    backend.failNext(/^GET .*\/next$/, 401);
    renderWithProviders(<PairChooser api={api} goneAction={<button type="button">Start again</button>} />);
    expect(await screen.findByText("That session isn't available any more.")).toBeInTheDocument();
  });

  it("shows a retryable error when the pair cannot load", async () => {
    const { api } = sessionFor(backend);
    backend.failNext(/^GET .*\/next$/, 503);
    const user = userEvent.setup();
    renderWithProviders(<PairChooser api={api} />);
    expect(await screen.findByText("Couldn't load the next pair.")).toBeInTheDocument();
    await act(() => user.click(screen.getByRole("button", { name: "Try again" })));
    expect(await screen.findByTestId("pair")).toBeInTheDocument();
  });

  it("UX2-22: focus shows on the prompt, never as one ring around both plinths; 'both' marks each plinth", async () => {
    const { user } = await setup({ holdMs: 5_000 });
    const chooser = screen.getByTestId("pair-chooser");
    expect(chooser).toHaveFocus();
    // The deck's focus style rings the whole stage; the pair must not use it.
    expect(chooser).not.toHaveClass("deck-surface");
    expect(chooser.querySelector(".deck-stage")).toBeNull();
    expect(chooser).toHaveClass("pair-surface");
    expect(screen.getByRole("heading", { name: "Which do you prefer?" })).toHaveClass("pair-prompt");
    await user.keyboard("b");
    for (const side of ["pair-left", "pair-right"]) {
      const plinth = within(screen.getByTestId(side)).getByTestId("plinth");
      expect(screen.getByTestId(side)).toHaveClass("ring-2", "ring-verdigris");
      expect(plinth).toHaveClass("bg-verdigris-wash");
    }
  });

  it("UX2-22: 'neither' dims both plinths during the hold", async () => {
    const { user } = await setup({ holdMs: 5_000 });
    await user.keyboard("n");
    expect(screen.getByTestId("pair-left")).toHaveClass("opacity-60");
    expect(screen.getByTestId("pair-right")).toHaveClass("opacity-60");
  });

  it("UX2-15: the two pieces sit side by side at every width", async () => {
    await setup();
    const pair = screen.getByTestId("pair");
    expect(pair).toHaveClass("grid", "grid-cols-2");
    expect(pair).not.toHaveClass("flex-col");
  });
});
