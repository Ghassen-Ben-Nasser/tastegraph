import { render, screen, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import type { StageProgressData } from "@/lib/api";

import { StageProgress } from "../stage-progress";

const progress = (current: number, swipe: [number, number], pair: [number, number] = [0, 12]): StageProgressData => ({
  current_stage: current,
  stages: [
    { stage: 1, mode: "swipe", target: swipe[1], completed: swipe[0] },
    { stage: 2, mode: "pair", target: pair[1], completed: pair[0] },
    { stage: 3, mode: "grid", target: 1, completed: 0 },
  ],
});

describe("StageProgress", () => {
  it("renders the four named segments as a progress navigation", () => {
    render(<StageProgress progress={progress(1, [3, 10])} />);
    const nav = screen.getByRole("navigation", { name: "Progress" });
    const list = within(nav).getAllByRole("list")[0]!;
    const items = within(list).getAllByRole("listitem").map((li) => li.textContent);
    expect(items).toEqual(["1Browse", "2Compare", "3Pick", "Profile"]);
  });

  it("marks the current stage with aria-current=step and uses the API's counts, not constants", () => {
    render(<StageProgress progress={progress(1, [6, 14])} />);
    const current = screen.getAllByText("Browse")[0]!.closest("[aria-current]");
    expect(current).toHaveAttribute("aria-current", "step");
    // Mobile summary uses the API target (14), not the default 10.
    expect(screen.getByText("Browse, 6 of about 14")).toBeInTheDocument();
  });

  it("marks done stages with a check and an accessible 'done', and links them only when a route exists", () => {
    const { rerender } = render(<StageProgress progress={progress(2, [10, 10], [3, 12])} />);
    expect(screen.getByText(", done")).toBeInTheDocument();
    expect(screen.queryByRole("link")).not.toBeInTheDocument();
    expect(screen.getByText("Compare, 3 of about 12")).toBeInTheDocument();

    rerender(<StageProgress progress={progress(2, [10, 10], [3, 12])} hrefs={{ 1: "/s/x/browse" }} />);
    expect(screen.getByRole("link", { name: /browse/i })).toHaveAttribute("href", "/s/x/browse");
  });

  it("shows Profile as current once onboarding is done", () => {
    render(<StageProgress progress={progress(4, [10, 10], [12, 12])} />);
    expect(screen.getAllByText("Profile")[0]!.closest("[aria-current]")).toHaveAttribute("aria-current", "step");
  });
});
