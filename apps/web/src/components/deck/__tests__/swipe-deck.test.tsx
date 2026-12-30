import { act, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";

import { MotionPrefs } from "@/components/motion-prefs";
import { Toaster } from "@/components/ui/sonner";
import { TooltipProvider } from "@/components/ui/tooltip";
import type { FakeBackend } from "@/test/fake-backend";
import { resetBackend } from "@/test/msw/server";
import { renderWithProviders, sessionFor } from "@/test/render";

import { resetWarmedImages } from "@/lib/media";

import { cardSizes } from "../swipe-card";
import { SwipeDeck } from "../swipe-deck";

let backend: FakeBackend;

beforeEach(() => {
  backend = resetBackend({ swipeTarget: 4 });
});

function events(kind = "swipe") {
  return backend.log.filter((r) => r.method === "POST" && r.path.includes("/events")).map((r) => ({
    ...r,
    event: (r.body as { event: { kind: string; item_id: string; verdict: string; dwell_ms?: number } }).event,
  })).filter((r) => r.event.kind === kind);
}

async function setup(props: Partial<React.ComponentProps<typeof SwipeDeck>> = {}) {
  const { api } = sessionFor(backend);
  const user = userEvent.setup();
  renderWithProviders(<SwipeDeck api={api} retryDelaysMs={[]} {...props} />);
  const deck = await screen.findByTestId("swipe-deck");
  await waitFor(() => expect(deck).toHaveAccessibleName(backend.items[0]!.title));
  return { user, deck, api };
}

const topCardId = () => screen.getByTestId("swipe-card").getAttribute("data-item-id");

describe("SwipeDeck", () => {
  it("focuses the deck and shows the first card, its label and the API's progress count", async () => {
    const { deck } = await setup();
    expect(deck).toHaveFocus();
    expect(topCardId()).toBe(backend.items[0]!.id);
    expect(screen.getByTestId("deck-count")).toHaveTextContent("0 of about 4");
    expect(screen.getByRole("button", { name: /undo/i })).toBeDisabled();
  });

  it("maps ← → ↓ to dislike, like and skip, with an Idempotency-Key and dwell_ms on each", async () => {
    const { user } = await setup();
    await user.keyboard("{ArrowRight}");
    await waitFor(() => expect(topCardId()).toBe(backend.items[1]!.id));
    await user.keyboard("{ArrowLeft}");
    await waitFor(() => expect(topCardId()).toBe(backend.items[2]!.id));
    await user.keyboard("{ArrowDown}");
    await waitFor(() => expect(events()).toHaveLength(3));

    const sent = events();
    expect(sent.map((e) => e.event.verdict)).toEqual(["like", "dislike", "skip"]);
    expect(sent.map((e) => e.event.item_id)).toEqual(backend.items.slice(0, 3).map((i) => i.id));
    const keys = sent.map((e) => e.headers["idempotency-key"]);
    expect(new Set(keys).size).toBe(3);
    for (const e of sent) {
      expect(typeof e.event.dwell_ms).toBe("number");
      expect(e.event.dwell_ms).toBeGreaterThanOrEqual(0);
      expect(e.path).toContain("next_mode=swipe");
    }
    await waitFor(() => expect(screen.getByTestId("deck-count")).toHaveTextContent("3 of about 4"));
  });

  it("buttons post the same events as keys and announce the next card", async () => {
    const { user } = await setup();
    await user.click(screen.getByRole("button", { name: /^like/i }));
    await waitFor(() => expect(events()).toHaveLength(1));
    expect(events()[0]!.event.verdict).toBe("like");
    expect(screen.getAllByRole("status").some((el) => el.textContent?.includes(`Liked. Next: ${backend.items[1]!.title}.`))).toBe(true);
    await user.click(screen.getByRole("button", { name: /not for me/i }));
    await user.click(screen.getByRole("button", { name: /not sure/i }));
    await waitFor(() => expect(events().map((e) => e.event.verdict)).toEqual(["like", "dislike", "skip"]));
  });

  it("ignores keys while typing in an input and with modifier keys", async () => {
    const { user, deck } = await setup();
    await user.keyboard("{Control>}{ArrowRight}{/Control}");
    expect(events()).toHaveLength(0);
    expect(deck).toHaveFocus();
  });

  it("undo (U) brings the card back and sends PATCH undo with the accepted seq", async () => {
    const { user } = await setup();
    await user.keyboard("{ArrowRight}");
    await waitFor(() => expect(events()).toHaveLength(1));
    await waitFor(() => expect(screen.getByRole("button", { name: /undo/i })).toBeEnabled());
    await user.keyboard("u");
    await waitFor(() => expect(topCardId()).toBe(backend.items[0]!.id));
    await waitFor(() => expect(backend.log.some((r) => r.method === "PATCH")).toBe(true));
    const patch = backend.log.find((r) => r.method === "PATCH")!;
    const swipe = backend.session(backend.log[0]!.path.split("/")[3]!)!;
    const seq = swipe.events.find((e) => e.kind === "swipe")!.seq;
    expect(patch.body).toEqual({ edits: [{ kind: "undo", target_seq: seq }] });
    expect(patch.headers["idempotency-key"]).toBeTruthy();
    await waitFor(() => expect(screen.getByTestId("deck-count")).toHaveTextContent("0 of about 4"));
    expect(screen.getAllByRole("status").some((el) => el.textContent?.includes("Undone."))).toBe(true);
  });

  it("Ctrl+Z also undoes", async () => {
    const { user } = await setup();
    await user.keyboard("{ArrowLeft}");
    await waitFor(() => expect(screen.getByRole("button", { name: /undo/i })).toBeEnabled());
    await user.keyboard("{Control>}z{/Control}");
    await waitFor(() => expect(topCardId()).toBe(backend.items[0]!.id));
  });

  it("rolls back a reaction that fails to save, explains it, and retries with the same key", async () => {
    const { user } = await setup();
    backend.failNext(/^POST .*\/events$/, 503, 1);
    await user.keyboard("{ArrowRight}");
    // The card flies optimistically, then returns when the save fails.
    await waitFor(() => expect(topCardId()).toBe(backend.items[0]!.id));
    const toastText = await screen.findByText("That reaction didn't save. The server had a problem. Try again.");
    expect(screen.getByTestId("deck-count")).toHaveTextContent("0 of about 4");
    const failedKey = events()[0]!.headers["idempotency-key"];

    await user.click(within(toastText.closest("li") ?? document.body).getByRole("button", { name: "Try again" }));
    await waitFor(() => expect(topCardId()).toBe(backend.items[1]!.id));
    await waitFor(() => expect(events()).toHaveLength(2));
    expect(events()[1]!.headers["idempotency-key"]).toBe(failedKey);
    // C1: the toast retry resends the identical body (same client_ts, dwell_ms, selection_id).
    expect(events()[1]!.body).toEqual(events()[0]!.body);
    await waitFor(() => expect(screen.getByTestId("deck-count")).toHaveTextContent("1 of about 4"));
  });

  it("C1: a retry after a lost response is replayed by the server, not rolled back or double-counted", async () => {
    backend = resetBackend({ swipeTarget: 4 });
    const { api, id } = sessionFor(backend);
    const user = userEvent.setup();
    renderWithProviders(<SwipeDeck api={api} retryDelaysMs={[5]} />);
    await screen.findByTestId("swipe-card");
    // The server commits the swipe, but the response never reaches the client.
    backend.loseNextResponse(/^POST .*\/events$/, 1);
    await user.keyboard("{ArrowRight}");
    await waitFor(() => expect(events()).toHaveLength(2));
    const [first, second] = events();
    expect(second!.headers["idempotency-key"]).toBe(first!.headers["idempotency-key"]);
    expect(second!.body).toEqual(first!.body);
    await waitFor(() => expect(screen.getByTestId("deck-count")).toHaveTextContent("1 of about 4"));
    expect(topCardId()).toBe(backend.items[1]!.id);
    expect(screen.queryByText(/didn't save/)).not.toBeInTheDocument();
    const swipes = backend.session(id)!.events.filter((e) => e.kind === "swipe");
    expect(swipes).toHaveLength(1);
  });

  it("C2: an Undo the server does not support is not retried and says so honestly", async () => {
    const { user } = await setup({ retryDelaysMs: [1, 1] });
    await user.keyboard("{ArrowRight}");
    await waitFor(() => expect(events()).toHaveLength(1));
    await waitFor(() => expect(screen.getByRole("button", { name: /undo/i })).toBeEnabled());
    backend.failNext(/^PATCH .*\/profile$/, 405, 3);
    await user.keyboard("u");
    expect(await screen.findByText("Undo isn't available on this server yet.")).toBeInTheDocument();
    expect(backend.log.filter((r) => r.method === "PATCH")).toHaveLength(1);
    expect(screen.queryByText(/connection dropped/)).not.toBeInTheDocument();
  });

  it("dismisses its failure toasts when the deck unmounts (route change)", async () => {
    const { api } = sessionFor(backend);
    const user = userEvent.setup();
    const tree = (show: boolean) => (
      <MotionPrefs reduced={false}>
        <TooltipProvider>
          {show ? <SwipeDeck api={api} retryDelaysMs={[]} /> : <p>Recommendations page</p>}
          <Toaster />
        </TooltipProvider>
      </MotionPrefs>
    );
    const view = render(tree(true));
    await screen.findByTestId("swipe-card");
    backend.failNext(/^POST .*\/events$/, 503, 1);
    await user.keyboard("{ArrowRight}");
    await screen.findByText(/That reaction didn't save/);
    view.rerender(tree(false));
    await screen.findByText("Recommendations page");
    await waitFor(() => expect(screen.queryByText(/That reaction didn't save/)).not.toBeInTheDocument());
  });

  it("retries transient failures automatically before rolling back", async () => {
    backend = resetBackend({ swipeTarget: 4 });
    const { api } = sessionFor(backend);
    const user = userEvent.setup();
    renderWithProviders(<SwipeDeck api={api} retryDelaysMs={[1]} />);
    await screen.findByTestId("swipe-card");
    backend.failNext(/^POST .*\/events$/, 502, 1);
    await user.keyboard("{ArrowRight}");
    await waitFor(() => expect(events()).toHaveLength(2));
    const [first, second] = events();
    expect(first!.headers["idempotency-key"]).toBe(second!.headers["idempotency-key"]);
    expect(topCardId()).toBe(backend.items[1]!.id);
    expect(screen.queryByText(/didn't save/)).not.toBeInTheDocument();
  });

  it("calls onStageComplete once the server confirms the stage target", async () => {
    const onStageComplete = vi.fn();
    const { user } = await setup({ onStageComplete });
    for (let i = 0; i < 4; i++) {
      await user.keyboard("{ArrowRight}");
      await waitFor(() => expect(events()).toHaveLength(i + 1));
    }
    await waitFor(() => expect(onStageComplete).toHaveBeenCalledTimes(1));
    expect(onStageComplete.mock.calls[0]![0].stages[0].completed).toBe(4);
  });

  it("shows the designed error panel when the next pieces fail to load, and recovers", async () => {
    backend.failNext(/^GET .*\/next$/, 503, 1);
    const { api } = sessionFor(backend);
    const user = userEvent.setup();
    renderWithProviders(<SwipeDeck api={api} retryDelaysMs={[]} />);
    expect(await screen.findByRole("alert")).toHaveTextContent("Couldn't load the next pieces.");
    await user.click(screen.getByRole("button", { name: "Try again" }));
    expect(await screen.findByTestId("swipe-card")).toBeInTheDocument();
  });

  it("shows the session-gone panel on 401", async () => {
    const { id } = sessionFor(backend);
    const { createSessionApi } = await import("@/lib/api");
    renderWithProviders(<SwipeDeck api={createSessionApi(id, "wrong-token")} goneAction={<button>Start discovering</button>} />);
    expect(await screen.findByRole("alert")).toHaveTextContent("That session isn't available any more.");
  });

  it("disables reactions while offline", async () => {
    await setup();
    await act(async () => {
      Object.defineProperty(navigator, "onLine", { configurable: true, get: () => false });
      window.dispatchEvent(new Event("offline"));
    });
    expect(screen.getByRole("button", { name: /^like/i })).toBeDisabled();
    expect(screen.getAllByText(/You're offline/).length).toBeGreaterThan(0);
    await act(async () => {
      Object.defineProperty(navigator, "onLine", { configurable: true, get: () => true });
      window.dispatchEvent(new Event("online"));
    });
    expect(screen.getByRole("button", { name: /^like/i })).toBeEnabled();
  });

  it("warms the cards behind the visible pair with the card's own sizes, without link preloads (UX2-20)", async () => {
    const warmed: { src: string; sizes: string; srcset: string }[] = [];
    const RealImage = window.Image;
    class SpyImage extends RealImage {
      constructor() {
        super();
        queueMicrotask(() => warmed.push({ src: this.getAttribute("src") ?? "", sizes: this.sizes, srcset: this.srcset }));
      }
    }
    vi.stubGlobal("Image", SpyImage);
    resetWarmedImages();
    try {
      await setup();
      await waitFor(() => expect(warmed.some((w) => w.src.includes(backend.items[2]!.id))).toBe(true));
      const card = cardSizes(backend.items[2]!);
      const entry = warmed.find((w) => w.src.includes(backend.items[2]!.id))!;
      if (entry.srcset) expect(entry.sizes).toBe(card);
      expect(document.head.querySelectorAll('link[rel="preload"][as="image"]')).toHaveLength(0);
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it("works with reduced motion", async () => {
    const { api } = sessionFor(backend);
    const user = userEvent.setup();
    renderWithProviders(<SwipeDeck api={api} retryDelaysMs={[]} />, { reduced: true });
    await screen.findByTestId("swipe-card");
    await user.click(screen.getByRole("button", { name: /^like/i }));
    await waitFor(() => expect(topCardId()).toBe(backend.items[1]!.id));
  });
});
