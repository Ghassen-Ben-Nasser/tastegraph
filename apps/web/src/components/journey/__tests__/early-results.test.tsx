import { fireEvent, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";

import { newIdempotencyKey, type Facet } from "@/lib/api";
import type { FakeBackend } from "@/test/fake-backend";
import { resetBackend } from "@/test/msw/server";
import { renderWithProviders, sessionFor } from "@/test/render";

import { EARLY_RECS, EarlyResults, firstLook } from "../early-results";

vi.mock("next/navigation", () => ({ useRouter: () => ({ push: vi.fn() }), usePathname: () => "/" }));

let backend: FakeBackend;
beforeEach(() => {
  backend = resetBackend({ swipeTarget: 10 });
});

/** A session with stage 1 done: likes on the fake catalog's chairs (one look), passes elsewhere. */
async function afterStageOne() {
  const s = sessionFor(backend);
  for (let i = 0; i < 12; i++) {
    const item = backend.items[i]!;
    backend.postEvent(
      s.id,
      `Bearer ${s.token}`,
      newIdempotencyKey(),
      { event: { kind: "swipe", item_id: item.id, verdict: item.category === "chair" ? "like" : "dislike" } },
      {},
    );
  }
  return s;
}

/** Next's Link navigates on click; jsdom cannot, so the default action is stopped. */
function clickLink(link: HTMLElement) {
  link.addEventListener("click", (e) => e.preventDefault(), { once: true });
  fireEvent.click(link);
}

describe("EarlyResults (after stage 1)", () => {
  it("shows the top six recommendations with Why this?, the first look and both ways on", async () => {
    const s = await afterStageOne();
    renderWithProviders(<EarlyResults api={s.api} sessionId={s.id} />);
    const heading = screen.getByRole("heading", { level: 1, name: "Good start. Here's what we have so far." });
    expect(heading).toHaveFocus();
    const recs = await screen.findAllByTestId("early-rec");
    expect(recs).toHaveLength(EARLY_RECS);
    // The same endpoint as the recommendations page: one call, six asked for.
    expect(backend.log.filter((r) => r.path.startsWith(`/v1/sessions/${s.id}/recommendations`)).map((r) => r.path)).toEqual([
      `/v1/sessions/${s.id}/recommendations?n=${EARLY_RECS}`,
    ]);
    expect(screen.getAllByRole("button", { name: "Why this?" })).toHaveLength(EARLY_RECS);
    const look = await screen.findByTestId("early-look");
    expect(within(look).getByRole("heading", { level: 2, name: "A first look" })).toBeInTheDocument();
    expect(within(look).getAllByTestId("plinth").length).toBeGreaterThan(0);
    await waitFor(() => expect(screen.getByTestId("interstitial-counts")).toHaveTextContent("So far: 12 reactions"));
    expect(screen.getByRole("link", { name: "Refine with quick comparisons" })).toHaveAttribute("href", `/s/${s.id}/compare`);
    expect(screen.getByRole("link", { name: "Skip to my recommendations" })).toHaveAttribute("href", `/s/${s.id}/recommendations`);
  });

  it("opens the existing Why this? popover on a recommendation", async () => {
    const s = await afterStageOne();
    const user = userEvent.setup();
    renderWithProviders(<EarlyResults api={s.api} sessionId={s.id} />);
    await screen.findAllByTestId("early-rec");
    await user.click(screen.getAllByRole("button", { name: "Why this?" })[0]!);
    expect(await screen.findByRole("dialog")).toHaveTextContent(/Because you liked|Why this piece/);
  });

  it.each([
    ["Skip to my recommendations", "skip"],
    ["Refine with quick comparisons", "refine"],
  ] as const)("logs %s as a journey event, outside the strategy log", async (name, choice) => {
    const s = await afterStageOne();
    renderWithProviders(<EarlyResults api={s.api} sessionId={s.id} />);
    await screen.findAllByTestId("early-rec");
    const before = backend.session(s.id)!.events.length;
    clickLink(screen.getByRole("link", { name }));
    await waitFor(() => expect(backend.journey).toHaveLength(1));
    expect(backend.journey[0]).toMatchObject({ sessionId: s.id, kind: "early_results_choice", payload: { choice } });
    const posted = backend.log.find((r) => r.path === `/v1/sessions/${s.id}/journey`);
    expect(posted?.body).toMatchObject({ event: { kind: "early_results_choice", choice } });
    expect(backend.session(s.id)!.events.length).toBe(before);
  });

  it("still offers both actions when the recommendations or the journey log fail", async () => {
    const s = await afterStageOne();
    backend.failNext(/recommendations/, 500, 5);
    backend.failNext(/journey/, 500, 5);
    renderWithProviders(<EarlyResults api={s.api} sessionId={s.id} />);
    expect(await screen.findByText("Couldn't load recommendations. Your reactions are saved.")).toBeInTheDocument();
    const skip = screen.getByRole("link", { name: "Skip to my recommendations" });
    expect(() => clickLink(skip)).not.toThrow();
    expect(screen.getByRole("link", { name: "Refine with quick comparisons" })).toBeInTheDocument();
  });

  it("leaves the first look out until one has formed", async () => {
    const s = sessionFor(backend);
    renderWithProviders(<EarlyResults api={s.api} sessionId={s.id} />);
    await waitFor(() => expect(screen.getByTestId("interstitial-counts")).toBeInTheDocument());
    expect(screen.queryByTestId("early-look")).not.toBeInTheDocument();
  });
});

describe("firstLook", () => {
  const facet = (id: string, weight: number, muted = false) => ({ id, weight, muted }) as Facet;
  it("is the heaviest facet that is not muted", () => {
    expect(firstLook([facet("a", 0.2), facet("b", 0.7, true), facet("c", 0.5)])?.id).toBe("c");
    expect(firstLook([facet("b", 0.7, true)])).toBeNull();
    expect(firstLook([])).toBeNull();
  });
});
