import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";

import type { ScoredItem } from "@/lib/api";
import { rememberItems } from "@/lib/item-cache";
import type { FakeBackend } from "@/test/fake-backend";
import { resetBackend } from "@/test/msw/server";
import { renderWithProviders, sessionFor } from "@/test/render";

import { RecommendationCard } from "../recommendation-card";

let backend: FakeBackend;
beforeEach(() => {
  backend = resetBackend();
});

function rec(overrides: Partial<ScoredItem> = {}): ScoredItem {
  return {
    rank: 1,
    item: backend.items[6]!,
    score: 0.9,
    slot: "exploit",
    facet_id: null,
    reasoning: "Close to pieces you liked.",
    because_item_ids: [backend.items[0]!.id],
    ...overrides,
  };
}

const feedEvents = () =>
  backend.log
    .filter((r) => r.method === "POST" && r.path.includes("/events"))
    .map((r) => ({ headers: r.headers, event: (r.body as { event: Record<string, unknown> }).event }));

describe("RecommendationCard", () => {
  it("shows the plinth, a two-line wall label and the category", () => {
    const { api } = sessionFor(backend);
    renderWithProviders(<RecommendationCard rec={rec()} api={api} />);
    const card = screen.getByRole("article", { name: backend.items[6]!.title });
    expect(within(card).getByRole("img", { name: backend.items[6]!.image.alt })).toBeInTheDocument();
    expect(within(card).getByText(backend.items[6]!.title)).toHaveClass("line-clamp-2");
    expect(within(card).getByText("Chair")).toBeInTheDocument();
  });

  it("posts a feed event per action and acknowledges it", async () => {
    const { api } = sessionFor(backend);
    const onFeedback = vi.fn();
    const user = userEvent.setup();
    renderWithProviders(<RecommendationCard rec={rec()} api={api} onFeedback={onFeedback} />);
    await user.click(screen.getByRole("button", { name: "Like" }));
    expect(screen.getByRole("button", { name: "Like" })).toHaveAttribute("aria-pressed", "true");
    expect(screen.getByText("Liked")).toBeInTheDocument();
    await waitFor(() => expect(onFeedback).toHaveBeenCalledWith("like"));
    expect(feedEvents()[0]!.event).toEqual({ kind: "feed", item_id: backend.items[6]!.id, verdict: "like" });
    expect(feedEvents()[0]!.headers["idempotency-key"]).toBeTruthy();

    await user.click(screen.getByRole("button", { name: "Save" }));
    await waitFor(() => expect(feedEvents()).toHaveLength(2));
    expect(feedEvents()[1]!.event.verdict).toBe("save");
    expect(screen.getByText("Saved")).toBeInTheDocument();
  });

  it("supports Y / X / S shortcuts on the focused tile", async () => {
    const { api } = sessionFor(backend);
    const user = userEvent.setup();
    renderWithProviders(<RecommendationCard rec={rec()} api={api} />);
    screen.getByRole("article").focus();
    await user.keyboard("x");
    await waitFor(() => expect(feedEvents()).toHaveLength(1));
    expect(feedEvents()[0]!.event.verdict).toBe("dislike");
  });

  it("rolls back when the feedback fails and retries from the toast", async () => {
    const { api } = sessionFor(backend);
    const user = userEvent.setup();
    renderWithProviders(<RecommendationCard rec={rec()} api={api} />);
    backend.failNext(/^POST .*\/events$/, 503, 1);
    await user.click(screen.getByRole("button", { name: "Like" }));
    await screen.findByText("That reaction didn't save. The connection dropped. Try again.");
    expect(screen.getByRole("button", { name: "Like" })).toHaveAttribute("aria-pressed", "false");
    await user.click(screen.getByRole("button", { name: "Try again" }));
    await waitFor(() => expect(screen.getByRole("button", { name: "Like" })).toHaveAttribute("aria-pressed", "true"));
    await waitFor(() => expect(feedEvents()).toHaveLength(2));
    expect(feedEvents()[0]!.headers["idempotency-key"]).toBe(feedEvents()[1]!.headers["idempotency-key"]);
  });

  it("marks exploration slots with the wildcard tag and in the accessible name", () => {
    const { api } = sessionFor(backend);
    renderWithProviders(<RecommendationCard rec={rec({ slot: "explore" })} api={api} />);
    expect(screen.getByText("Wildcard")).toBeInTheDocument();
    expect(screen.getByRole("article")).toHaveAccessibleName(`${backend.items[6]!.title}, wildcard`);
  });

  it("'Why this?' shows the nearest liked pieces from the explanation endpoint", async () => {
    const { id, token, api } = sessionFor(backend);
    // Like a chair (same category as items[6]) so the fake explanation has a neighbour.
    backend.postEvent(id, `Bearer ${token}`, "k1", { event: { kind: "swipe", item_id: backend.items[0]!.id, verdict: "like" } }, {});
    const user = userEvent.setup();
    renderWithProviders(<RecommendationCard rec={rec()} api={api} />);
    await user.click(screen.getByRole("button", { name: "Why this?" }));
    expect(await screen.findByText("Because you liked this piece")).toBeInTheDocument();
    const list = screen.getByRole("list", { name: "Pieces you liked" });
    expect(within(list).getByRole("img", { name: backend.items[0]!.image.alt })).toBeInTheDocument();
  });

  it("falls back to because_item_ids from seen items when the explanation is unavailable", async () => {
    const { id, api } = sessionFor(backend);
    rememberItems(id, [backend.items[0]!]);
    backend.failNext(/^GET .*\/explanation$/, 404, 1);
    const user = userEvent.setup();
    renderWithProviders(<RecommendationCard rec={rec()} api={api} />);
    await user.click(screen.getByRole("button", { name: "Why this?" }));
    expect(await screen.findByText("Because you liked this piece")).toBeInTheDocument();
  });

  it("shows the strategy's reason when no neighbours are known", async () => {
    const { api } = sessionFor(backend);
    backend.failNext(/^GET .*\/explanation$/, 503, 1);
    const user = userEvent.setup();
    renderWithProviders(<RecommendationCard rec={rec({ because_item_ids: [] })} api={api} />);
    await user.click(screen.getByRole("button", { name: "Why this?" }));
    expect(await screen.findByText("Close to pieces you liked.")).toBeInTheDocument();
    expect(screen.getByText("Why this piece")).toBeInTheDocument();
  });

  it("UX-11: feedback actions are labelled in text (not icon-only) and 'Why this?' sits in the wall label", () => {
    const { api } = sessionFor(backend);
    renderWithProviders(<RecommendationCard rec={rec()} api={api} />);
    const group = screen.getByRole("group", { name: `Feedback on ${backend.items[6]!.title}` });
    const buttons = within(group).getAllByRole("button");
    expect(buttons.map((b) => b.textContent)).toEqual(["Like", "Pass", "Save"]);
    // Each accessible name starts with the visible text (WCAG 2.5.3 label in name).
    expect(buttons.map((b) => b.getAttribute("aria-label") ?? b.textContent)).toEqual(["Like", "Pass: not for me", "Save"]);
    const why = screen.getByRole("button", { name: /Why this/ });
    expect(group).not.toContainElement(why);
    expect(why.parentElement?.parentElement).toHaveTextContent(backend.items[6]!.title);
  });

  it("UX2-12: action labels never ellipsize", () => {
    const { api } = sessionFor(backend);
    renderWithProviders(<RecommendationCard rec={rec()} api={api} />);
    const group = screen.getByRole("group", { name: `Feedback on ${backend.items[6]!.title}` });
    for (const label of within(group).getAllByText(/^(Like|Pass|Save)$/)) expect(label).not.toHaveClass("truncate");
  });

  it("UX2-09: 'Not for me' dims the photo only, never the verdict chip", async () => {
    const { api } = sessionFor(backend);
    const user = userEvent.setup();
    renderWithProviders(<RecommendationCard rec={rec()} api={api} />);
    await user.click(screen.getByRole("button", { name: /not for me/i }));
    const chip = await screen.findByTestId("verdict-chip");
    expect(chip).toHaveTextContent("Not for me");
    for (let el: HTMLElement | null = chip; el; el = el.parentElement) expect(el).not.toHaveClass("opacity-60");
    expect(screen.getByTestId("plinth-object")).toHaveClass("opacity-60");
  });
});
