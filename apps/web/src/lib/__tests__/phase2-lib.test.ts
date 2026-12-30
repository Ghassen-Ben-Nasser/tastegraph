import { describe, expect, it } from "vitest";

import type { ItemSummary, StageProgressData } from "../api";
import { confidenceStep, confidenceWords, explorationWords, supportWords } from "../confidence";
import { mapThumbnailUrl, objectPx, resetWarmedImages, warmImage, widestVariantPx } from "../media";
import { currentMode, nextMode, stageHrefs, stagePath } from "../stages";
import { strategyMeta, strategyOrder, STRATEGIES } from "../strategies";

const progress = (current: number, done: [number, number, number] = [0, 0, 0]): StageProgressData => ({
  current_stage: current,
  stages: [
    { stage: 1, mode: "swipe", target: 10, completed: done[0] },
    { stage: 2, mode: "pair", target: 12, completed: done[1] },
    { stage: 3, mode: "grid", target: 1, completed: done[2] },
  ],
});

describe("stages", () => {
  it("routes each mode and follows the API's current stage", () => {
    expect(stagePath("s1", "pair")).toBe("/s/s1/compare");
    expect(stagePath("s1", "feed")).toBe("/s/s1/recommendations");
    expect(currentMode(progress(1))).toBe("swipe");
    expect(currentMode(progress(3))).toBe("grid");
    expect(currentMode(progress(4))).toBe("feed");
  });

  it("finds the next stage in the API's order, then the feed", () => {
    expect(nextMode(progress(1), "swipe")).toBe("pair");
    expect(nextMode(progress(2), "grid")).toBe("feed");
    expect(nextMode(progress(2), "feed")).toBe("feed");
    expect(stageHrefs("s1", progress(2))).toEqual({ 1: "/s/s1/browse", 2: "/s/s1/compare", 3: "/s/s1/pick", 4: "/s/s1/profile" });
  });
});

describe("confidence copy", () => {
  it("speaks in steps and counts, never percentages", () => {
    expect(confidenceStep(0.1, 20)).toBe(1);
    expect(confidenceStep(0.5, 20)).toBe(2);
    expect(confidenceStep(0.9, 20)).toBe(3);
    expect(confidenceWords(0.9, 20)).not.toMatch(/%/);
    expect(supportWords(1)).toBe("based on 1 interaction");
    expect(supportWords(4)).toBe("based on 4 interactions");
    expect(explorationWords(0)).toBe("close to my picks");
    expect(explorationWords(0.5)).toBe("balanced");
    expect(explorationWords(1)).toBe("mostly surprises");
  });
});

describe("confidence is capped by evidence (UX2-10)", () => {
  it("never says more than an early guess on one or two picks", () => {
    expect(confidenceWords(0.9, 1)).toBe("Early guess");
    expect(confidenceStep(0.9, 2)).toBe(1);
  });
  it("tops out at fairly sure below eight picks", () => {
    expect(confidenceStep(0.9, 3)).toBe(2);
    expect(confidenceStep(0.9, 7)).toBe(2);
    expect(confidenceWords(0.9, 8)).toBe("Confident");
    expect(confidenceStep(0.2, 30)).toBe(1);
  });
});

describe("strategies", () => {
  it("keeps a fixed order and colours per strategy (DESIGN.md 4.3)", () => {
    expect(STRATEGIES.map((s) => s.id)).toEqual(["random", "popularity", "rocchio_mmr", "bayes_bt", "multifacet", "hybrid"]);
    expect(strategyMeta("rocchio_mmr").light.toLowerCase()).toBe("#2f78cf");
    expect(strategyMeta("hybrid").marker).toBe("diamond");
    expect(strategyMeta("random").marker).toBeNull();
    expect(strategyOrder("unknown")).toBeGreaterThan(strategyOrder("hybrid"));
    expect(strategyMeta("unknown").name).toBe("unknown");
  });
});

describe("media", () => {
  const item = (variants: number[]): ItemSummary => ({
    id: "i",
    title: "t",
    category: "chair",
    image: {
      url: "/i/256.webp",
      width: 256,
      height: 256,
      alt: "",
      variants: variants.map((w) => ({ format: "webp" as const, url: `/i/${w}.webp`, width: w, height: w })),
    },
  });

  it("never draws an object larger than its widest variant", () => {
    expect(widestVariantPx(item([]))).toBe(256);
    expect(widestVariantPx(item([512, 1024]))).toBe(1024);
    expect(objectPx(item([]), 400)).toBe(256);
    expect(objectPx(item([512]), 400)).toBe(400);
  });

  it("UX2-20: warms a card with the identical srcset and sizes the <picture> uses, once", () => {
    resetWarmedImages();
    const withAvif: ItemSummary = {
      ...item([256]),
      id: "w",
      image: {
        ...item([256]).image,
        url: "/w/256.jpg",
        variants: [
          { format: "avif", url: "/w/256.avif", width: 256, height: 256 },
          { format: "webp", url: "/w/256.webp", width: 256, height: 256 },
        ],
      },
    };
    const img = warmImage(withAvif, "360px")!;
    expect(img.sizes).toBe("360px");
    expect(img.srcset).toMatch(/\/w\/256\.avif 256w$/);
    expect(img.getAttribute("src")).toMatch(/\/w\/256\.jpg$/);
    expect(warmImage(withAvif, "360px")).toBeNull();
  });

  it("reads map thumbnails from index-aligned URLs, else the template", () => {
    const base = { item_ids: ["a", "b"] };
    expect(mapThumbnailUrl({ ...base, thumbnail_urls: ["/x/a", "/x/b"] }, 1)).toBe("/x/b");
    expect(mapThumbnailUrl({ ...base, thumbnail_url_template: "/t/{item_id}.webp" }, 0)).toBe("/t/a.webp");
    expect(mapThumbnailUrl(base, 0)).toBeNull();
  });
});
