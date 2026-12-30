import { screen, waitFor, within } from "@testing-library/react";
import { beforeEach, describe, expect, it } from "vitest";

import type { Facet, ItemSummary, SessionApi, TasteProfile } from "@/lib/api";
import { rememberItems } from "@/lib/item-cache";
import { renderWithProviders } from "@/test/render";

import { countsText, exchangeSnapshot, patternText, StageInterstitial, summarise } from "../stage-interstitial";

/**
 * UX4-03 (docs/review/findings.md #13, also QA3-X12): every interstitial showed the same four
 * oldest Browse likes and "a first pattern", and counted pair wins as "pieces you liked".
 */
const SID = "00000000-0000-4000-8000-0000000000aa";

const item = (id: string): ItemSummary => ({
  id,
  title: `Piece ${id}`,
  category: "chair",
  image: { url: `/images/${id}.jpg`, width: 10, height: 10, alt: `Piece ${id}`, variants: [] },
});

const facet = (id: string, label: string, weight: number, over: Partial<Facet> = {}): Facet => ({
  id,
  label,
  label_candidates: [],
  weight,
  confidence: 0.5,
  supporting_interactions: 10,
  representative_items: [],
  muted: false,
  boost: 1,
  region: null,
  ...over,
});

type Reaction = TasteProfile["reactions"][number]["reaction"];
const profile = (reactions: [string, Reaction][], facets: Facet[], interaction_count = reactions.length): TasteProfile => ({
  session_id: SID,
  strategy: "bayes_bt",
  state_version: interaction_count,
  interaction_count,
  exploration: 0.3,
  facets,
  reactions: reactions.map(([item_id, reaction]) => ({ item_id, reaction })),
  removed_item_ids: [],
  label_disclaimer: "Labels are our best guess at words for what you picked.",
});

const browse: [string, Reaction][] = [
  ["a", "liked"],
  ["b", "disliked"],
  ["c", "liked"],
  ["d", "liked"],
  ["e", "liked"],
  ["f", "liked"],
];
const compare: [string, Reaction][] = [
  ["p1", "pair_won"],
  ["p2", "pair_lost"],
  ["p3", "pair_won"],
  ["p4", "pair_lost"],
];

beforeEach(() => {
  window.sessionStorage.clear();
  rememberItems(SID, ["a", "c", "d", "e", "f", "p1", "p3", "g1"].map(item));
});

describe("UX4-03: summarise", () => {
  it("reads positives newest first and counts pair wins apart from likes", () => {
    const s = summarise(profile([...browse, ...compare, ["g1", "grid_picked"]], [facet("f0", "chair", 1)]), SID);
    expect(s.likedItems.map((i) => i.id).slice(0, 4)).toEqual(["g1", "p3", "p1", "f"]);
    expect(s.liked).toBe(6); // a c d e f liked + g1 grid-picked; pair wins are not likes
    expect(s.pairWins).toBe(2);
    expect(countsText(s)).toBe("So far: 11 reactions, 6 pieces you liked and 2 side-by-side choices.");
  });

  it("keeps the old sentence when there are no pair wins", () => {
    expect(countsText({ reactions: 2, liked: 1, pairWins: 0 })).toBe("So far: 2 reactions, 1 piece you liked.");
  });

  it("a reaction changed later counts once, by its latest value", () => {
    const s = summarise(profile([["a", "liked"], ["a", "disliked"]], []), SID);
    expect(s.liked).toBe(0);
    expect(s.likedItems).toEqual([]);
  });
});

describe("UX4-03: pattern and per-stage change", () => {
  it("says 'a first pattern' only on the first interstitial", () => {
    const s = { reactions: 10, facetLabels: ["chair"], looks: 1 };
    expect(patternText(s, "pair", null).pattern).toBe("A first pattern, in our best guess at words:");
    expect(patternText(s, "grid", null).pattern).toBe("Your pattern so far:");
    expect(patternText(s, "feed", { reactions: 9, looks: 1, facetLabels: ["chair"] }).pattern).toBe("Your pattern so far:");
  });

  it("names what the stage changed against the previous interstitial", () => {
    const prev = { reactions: 10, looks: 1, facetLabels: ["chair"] };
    expect(patternText({ reactions: 22, facetLabels: ["lamp", "chair"], looks: 2 }, "grid", prev).change).toBe(
      "Compare added 12 reactions: the words moved from “chair” and 2 looks now, up from 1.",
    );
    expect(patternText({ reactions: 23, facetLabels: ["chair"], looks: 1 }, "feed", prev).change).toBe("Pick added 13 reactions; the pattern's words held.");
  });

  it("compares with the nearest earlier interstitial, also after a reload", () => {
    expect(exchangeSnapshot(SID, "pair", { reactions: 10, looks: 1, facetLabels: ["chair"] })).toBeNull();
    expect(exchangeSnapshot(SID, "grid", { reactions: 22, looks: 2, facetLabels: ["lamp"] })).toEqual({ reactions: 10, looks: 1, facetLabels: ["chair"] });
    // Reloading the grid interstitial still compares with Browse's, not with itself.
    expect(exchangeSnapshot(SID, "grid", { reactions: 22, looks: 2, facetLabels: ["lamp"] })?.reactions).toBe(10);
    expect(exchangeSnapshot(SID, "feed", { reactions: 23, looks: 2, facetLabels: ["lamp"] })?.reactions).toBe(22);
  });
});

describe("UX4-03: two interstitials of one session look different", () => {
  const api = (p: TasteProfile) => ({ getProfile: () => Promise.resolve(p) }) as unknown as SessionApi;
  const shownIds = () =>
    within(screen.getByTestId("interstitial-items"))
      .getAllByRole("img")
      .map((img) => img.getAttribute("alt"));

  it("leads with the newest evidence and states the change", async () => {
    const first = renderWithProviders(
      <StageInterstitial api={api(profile(browse, [facet("f0", "chair", 1)]))} to="pair" href="/x" sessionId={SID} />,
    );
    await waitFor(() => expect(screen.getByTestId("interstitial-counts")).toHaveTextContent("A first pattern, in our best guess at words: chair."));
    const before = shownIds();
    expect(before[0]).toBe("Piece f");
    expect(screen.queryByTestId("interstitial-change")).not.toBeInTheDocument();
    first.unmount();

    renderWithProviders(
      <StageInterstitial
        api={api(profile([...browse, ...compare], [facet("f0", "chair", 0.6), facet("f1", "lamp", 0.4)]))}
        to="grid"
        href="/y"
        sessionId={SID}
      />,
    );
    await waitFor(() => expect(screen.getByTestId("interstitial-change")).toBeInTheDocument());
    expect(screen.getByTestId("interstitial-counts")).toHaveTextContent(
      "So far: 10 reactions, 5 pieces you liked and 2 side-by-side choices. Your pattern so far: chair and lamp.",
    );
    expect(screen.getByTestId("interstitial-counts")).not.toHaveTextContent("A first pattern");
    expect(screen.getByTestId("interstitial-change")).toHaveTextContent("Compare added 4 reactions: the words moved from “chair” and 2 looks now, up from 1.");
    const after = shownIds();
    expect(after.slice(0, 2)).toEqual(["Piece p3", "Piece p1"]);
    expect(after).not.toEqual(before);
  });
});
