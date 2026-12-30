import type { StrategyName } from "./api";

export interface StrategyMeta {
  id: StrategyName;
  /** UI name, as in DESIGN.md 4.3. */
  name: string;
  /** Short name for segmented controls. */
  short: string;
  /** Plain-language explainer for the Lab (what it does, what it is good and bad at). */
  explainer: string;
  baseline: boolean;
  /** Chart series colours (DESIGN.md 4.3): light for static/Gallery, dark for the Lab. */
  light: string;
  dark: string;
  dash: string | null;
  marker: "circle" | "square" | "triangle" | "diamond" | null;
}

/** Fixed order: colour follows the strategy, never its rank (DESIGN.md 4.3). */
export const STRATEGIES: readonly StrategyMeta[] = [
  {
    id: "random",
    name: "Random",
    short: "Random",
    explainer:
      "Shows unseen pieces in random order and recommends at random. It learns nothing, so it is the floor every other strategy has to beat.",
    baseline: true,
    light: "#5c6663",
    dark: "#a5b2ae",
    dash: "2 4",
    marker: null,
  },
  {
    id: "popularity",
    name: "Popularity",
    short: "Popularity",
    explainer:
      "The catalog has no sales data, so this proxy ranks pieces by how typical they are of large clusters, then nudges toward the average of your likes. A fair, cheap baseline.",
    baseline: true,
    light: "#5c6663",
    dark: "#a5b2ae",
    dash: "6 4",
    marker: null,
  },
  {
    id: "rocchio_mmr",
    name: "A: Rocchio + MMR",
    short: "A",
    explainer:
      "Keeps one taste vector: moves toward what you like and away from what you pass on, then re-ranks for variety so the list is not ten near-copies. Fast and transparent, but it averages a two-sided taste into one middle point.",
    baseline: false,
    light: "#2f78cf",
    dark: "#5b9be6",
    dash: null,
    marker: "circle",
  },
  {
    id: "bayes_bt",
    name: "B: Bayesian pairwise",
    short: "B",
    explainer:
      "Treats taste as a probability over directions in image space and updates it from every choice, pairs included. It picks the next pair that it expects to teach it the most, and samples recommendations from what it believes, so it explores where it is unsure.",
    baseline: false,
    light: "#c9601f",
    dark: "#e07b39",
    dash: null,
    marker: "square",
  },
  {
    id: "multifacet",
    name: "C: Multi-facet",
    short: "C",
    explainer:
      "Assumes a person can like several unrelated looks. It groups your likes into a few facets, adds a new one only when the evidence asks for it, and fills recommendation slots from each facet plus a wildcard.",
    baseline: false,
    light: "#7a63d9",
    dark: "#a08bef",
    dash: null,
    marker: "triangle",
  },
  {
    id: "hybrid",
    name: "Hybrid",
    short: "Hybrid",
    explainer:
      "Groups your likes into C's facets and gives each facet its share of recommendation slots, then orders each facet's pieces by B's posterior blended half and half with the facet's own; the pairs come from B. In the evaluation B ranks better than Hybrid on both headline user groups, so B is the default and Hybrid is offered here to compare.",
    baseline: false,
    light: "#0e8f78",
    dark: "#2fb39a",
    dash: null,
    marker: "diamond",
  },
];

const BY_ID = new Map(STRATEGIES.map((s) => [s.id, s]));

export function strategyMeta(id: string): StrategyMeta {
  return (
    BY_ID.get(id as StrategyName) ?? {
      id: id as StrategyName,
      name: id,
      short: id,
      explainer: "",
      baseline: false,
      light: "#5c6663",
      dark: "#a5b2ae",
      dash: null,
      marker: null,
    }
  );
}

export function strategyOrder(id: string): number {
  const i = STRATEGIES.findIndex((s) => s.id === id);
  return i < 0 ? STRATEGIES.length : i;
}
