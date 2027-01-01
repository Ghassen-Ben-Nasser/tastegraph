import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";

import { newIdempotencyKey, type StageProgressData } from "@/lib/api";
import { clearEarlyResults, earlyResultsPending, markEarlyResults } from "@/lib/early-results-store";
import { latestSession, markExample, saveSession } from "@/lib/session-store";
import type { FakeBackend } from "@/test/fake-backend";
import { resetBackend } from "@/test/msw/server";
import { renderWithProviders, sessionFor } from "@/test/render";

import { LandingHeaderActions, ResumeLink } from "../../landing/resume-link";
import { EarlyResults } from "../../journey/early-results";
import { StageProgress } from "../../stage-progress";
import { BrowseView } from "../browse-view";
import { earlyResultsStillDue } from "../journey-view";
import { ProfileView } from "../profile-view";
import { RecommendationsView } from "../recommendations-view";
import { resumePath } from "../session-router";

const push = vi.fn();
vi.mock("next/navigation", () => ({ useRouter: () => ({ push, replace: push }), usePathname: () => "/" }));

let backend: FakeBackend;
beforeEach(() => {
  backend = resetBackend({ swipeTarget: 2 });
  push.mockReset();
});

/** A stored session with stage 1 (two swipes) done: one like on a chair, one pass. */
function afterStageOne() {
  const s = sessionFor(backend);
  saveSession(s.id, s.token);
  backend.items.slice(0, 2).forEach((item, i) =>
    backend.postEvent(
      s.id,
      `Bearer ${s.token}`,
      newIdempotencyKey(),
      { event: { kind: "swipe", item_id: item.id, verdict: i === 0 ? "like" : "dislike" } },
      {},
    ),
  );
  return s;
}

/** Next's Link navigates on click; jsdom cannot, so the default action is stopped. */
function clickLink(link: HTMLElement) {
  link.addEventListener("click", (e) => e.preventDefault(), { once: true });
  fireEvent.click(link);
}

const progress = (current: number, pairDone = 0): StageProgressData => ({
  current_stage: current,
  stages: [
    { stage: 1, mode: "swipe", target: 10, completed: 10 },
    { stage: 2, mode: "pair", target: 12, completed: pairDone },
    { stage: 3, mode: "grid", target: 1, completed: 0 },
  ],
});

describe("early results survive a reload and a resume (review UX-ER-03)", () => {
  it("is remembered when stage 1 ends in this visit", async () => {
    const { id, token } = sessionFor(backend);
    saveSession(id, token);
    const user = userEvent.setup();
    renderWithProviders(<BrowseView sessionId={id} />);
    await screen.findByTestId("swipe-card");
    await user.keyboard("{ArrowRight}");
    await waitFor(() => expect(screen.getByTestId("swipe-card")).toHaveAttribute("data-item-id", backend.items[1]!.id));
    await user.keyboard("{ArrowLeft}");
    await screen.findByTestId("early-results");
    expect(earlyResultsPending(id)).toBe(true);
  });

  it("shows again on /browse after a reload instead of another swipe", async () => {
    const s = afterStageOne();
    markEarlyResults(s.id);
    renderWithProviders(<BrowseView sessionId={s.id} />);
    expect(await screen.findByTestId("early-results")).toBeInTheDocument();
    expect(screen.queryByTestId("swipe-card")).not.toBeInTheDocument();
    // Nothing was served for stage 1 beyond its target.
    expect(backend.log.some((r) => r.path.includes("/next"))).toBe(false);
  });

  it("is forgotten once answered: the next /browse visit is the deck again", async () => {
    const s = afterStageOne();
    markEarlyResults(s.id);
    const first = renderWithProviders(<BrowseView sessionId={s.id} />);
    await screen.findByTestId("early-results");
    clickLink(screen.getByRole("link", { name: "Skip to my recommendations" }));
    expect(earlyResultsPending(s.id)).toBe(false);
    first.unmount();
    renderWithProviders(<BrowseView sessionId={s.id} />);
    expect(await screen.findByTestId("swipe-card")).toBeInTheDocument();
  });

  it("is dropped when stage 2 has been answered some other way", async () => {
    const s = afterStageOne();
    markEarlyResults(s.id);
    const sel = await s.api.getNext("pair", 1);
    const [a, b] = sel.items;
    await s.api.postEvent(
      { kind: "pair", left_id: a!.item.id, right_id: b!.item.id, outcome: "left" },
      { idempotencyKey: newIdempotencyKey(), clientTs: new Date().toISOString() },
    );
    expect((await s.api.getSession()).progress.stages.find((x) => x.mode === "pair")!.completed).toBe(1);
    renderWithProviders(<BrowseView sessionId={s.id} />);
    expect(await screen.findByTestId("swipe-card")).toBeInTheDocument();
    expect(earlyResultsPending(s.id)).toBe(false);
  });

  it("decides when the screen is still due from the API's progress", () => {
    expect(earlyResultsStillDue(progress(2))).toBe(true);
    expect(earlyResultsStillDue(progress(2, 1))).toBe(false);
    expect(earlyResultsStillDue(progress(3))).toBe(false);
    expect(earlyResultsStillDue(progress(1))).toBe(false);
  });

  it("resumes on /browse (the early results) while they are unanswered, else at the current stage", () => {
    expect(resumePath("x", progress(2))).toBe("/s/x/compare");
    markEarlyResults("x");
    expect(resumePath("x", progress(2))).toBe("/s/x/browse");
    expect(resumePath("x", progress(2, 3))).toBe("/s/x/compare");
    clearEarlyResults("x");
    expect(resumePath("x", progress(2))).toBe("/s/x/compare");
  });
});

describe("early results layout", () => {
  it("says the look's labels once: no pattern sentence above the look card (review UX-ER-06)", async () => {
    backend = resetBackend({ swipeTarget: 10 });
    const s = sessionFor(backend);
    for (let i = 0; i < 12; i++) {
      const item = backend.items[i]!;
      backend.postEvent(s.id, `Bearer ${s.token}`, newIdempotencyKey(), { event: { kind: "swipe", item_id: item.id, verdict: item.category === "chair" ? "like" : "dislike" } }, {});
    }
    renderWithProviders(<EarlyResults api={s.api} sessionId={s.id} />);
    await screen.findByTestId("early-look");
    await waitFor(() => expect(screen.getByTestId("interstitial-counts")).toHaveTextContent("So far: 12 reactions"));
    expect(screen.getByTestId("interstitial-counts")).not.toHaveTextContent(/pattern/i);
  });

  it("keeps both actions in one pinned block on small screens (review UX-ER-01)", async () => {
    const s = afterStageOne();
    renderWithProviders(<EarlyResults api={s.api} sessionId={s.id} />);
    const bar = screen.getByTestId("early-results-actions");
    expect(bar.className).toMatch(/(^| )sticky( |$)/);
    expect(bar.className).toContain("bottom-0");
    expect(bar.className).toContain("sm:static");
    expect(within(bar).getByRole("link", { name: "Refine with quick comparisons" })).toBeInTheDocument();
    expect(within(bar).getByRole("link", { name: "Skip to my recommendations" })).toBeInTheDocument();
  });
});

describe("stage progress while the visitor chooses (review UX-ER-05)", () => {
  it("shows Browse done and no stage as current", () => {
    render(<StageProgress progress={progress(2)} paused />);
    expect(document.querySelector("[aria-current]")).toBeNull();
    expect(screen.getByText("Browse, done")).toBeInTheDocument();
    expect(screen.queryByText(/Compare, 0 of about 12/)).not.toBeInTheDocument();
  });

  it("is paused on the early-results screen", async () => {
    const s = afterStageOne();
    markEarlyResults(s.id);
    renderWithProviders(<BrowseView sessionId={s.id} />);
    await screen.findByTestId("early-results");
    expect(await screen.findByText("Browse, done")).toBeInTheDocument();
    expect(screen.getByRole("navigation", { name: "Progress" }).querySelector("[aria-current]")).toBeNull();
  });
});

describe("recommendations after skipping ahead (review UX-ER-04)", () => {
  it("drops the header's Keep browsing while a later stage is open", async () => {
    const s = afterStageOne();
    renderWithProviders(<RecommendationsView sessionId={s.id} />);
    await screen.findByTestId("recs-refine");
    expect(screen.queryByRole("link", { name: "Keep browsing" })).not.toBeInTheDocument();
  });
});

describe("example sessions (reviews UX-ER-02, UX-ER-07, QA-ER-02)", () => {
  function example() {
    const created = backend.createExampleSession({ origin: "landing" });
    if (!("session" in created.body)) throw new Error("example");
    markExample(created.body.session.id);
    saveSession(created.body.session.id, created.body.resume_token, Date.now() + 1000);
    return created.body.session.id;
  }

  it("never takes Resume over from the visitor's own session", () => {
    const own = sessionFor(backend);
    saveSession(own.id, own.token, Date.now());
    const ex = example();
    expect(latestSession()?.id).toBe(own.id);
    render(<ResumeLink />);
    expect(screen.getByRole("link", { name: "Resume where you left off" })).toHaveAttribute("href", `/s/${own.id}`);
    expect(ex).not.toBe(own.id);
  });

  it("offers the way back to the example when it is the only session here", () => {
    const ex = example();
    render(<LandingHeaderActions />);
    expect(screen.getByRole("link", { name: "Example" })).toHaveAttribute("href", `/s/${ex}`);
  });

  it("says plainly that the reactions are a sample, on the profile and the recommendations", async () => {
    const ex = example();
    const profile = renderWithProviders(<ProfileView sessionId={ex} />);
    expect(await screen.findByRole("heading", { level: 1, name: "An example taste profile" }, { timeout: 4000 })).toBeInTheDocument();
    expect(screen.getByTestId("example-note")).toHaveTextContent("This is an example: a sample set of reactions, copied into a session of your own.");
    expect(screen.getByTestId("example-note")).not.toHaveTextContent("one visitor");
    profile.unmount();
    renderWithProviders(<RecommendationsView sessionId={ex} />);
    expect(await screen.findByTestId("example-note")).toHaveTextContent("This is an example");
  });

  it("keeps the usual title and no note on the visitor's own session", async () => {
    const own = afterStageOne();
    renderWithProviders(<ProfileView sessionId={own.id} />);
    expect(await screen.findByRole("heading", { level: 1, name: "Your taste, so far" }, { timeout: 4000 })).toBeInTheDocument();
    expect(screen.queryByTestId("example-note")).not.toBeInTheDocument();
  });
});
