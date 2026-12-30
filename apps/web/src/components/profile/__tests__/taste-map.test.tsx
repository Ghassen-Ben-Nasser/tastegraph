import { fireEvent, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it } from "vitest";

import type { CatalogMap, Facet, ItemSummary } from "@/lib/api";
import type { FakeBackend } from "@/test/fake-backend";
import { resetBackend } from "@/test/msw/server";
import { renderWithProviders } from "@/test/render";

import {
  baseProject,
  clampView,
  clusterTint,
  facetRegion,
  IDENTITY,
  mapBounds,
  MAX_SCALE,
  nearestFacet,
  reactionsByItem,
  REGION_RADIUS_CAP,
  zoomAt,
} from "../map-geometry";
import { TasteMap } from "../taste-map";

let backend: FakeBackend;
let map: CatalogMap;
beforeEach(() => {
  backend = resetBackend();
  map = backend.getCatalogMap().body as CatalogMap;
});

function facet(id: string, x: number, y: number, extra: Partial<Facet> = {}): Facet {
  return {
    id,
    label: `look ${id}`,
    label_candidates: [],
    weight: 0.5,
    confidence: 0.5,
    supporting_interactions: 2,
    representative_items: [],
    muted: false,
    boost: 1,
    region: { x, y, radius: 0.3 },
    ...extra,
  };
}

function setup() {
  const it = backend.items;
  const known = new Map<string, ItemSummary>([
    [it[0]!.id, it[0]!],
    [it[1]!.id, it[1]!],
  ]);
  const user = userEvent.setup();
  renderWithProviders(
    <TasteMap
      map={map}
      reactions={[
        { item_id: it[0]!.id, reaction: "liked" },
        { item_id: it[1]!.id, reaction: "disliked" },
      ]}
      facets={[facet("a", Math.cos(0), Math.sin(0))]}
      known={known}
    />,
  );
  return { user, surface: screen.getByTestId("map-surface") };
}

describe("TasteMap", () => {
  it("describes the map for screen readers and labels facet regions in the hedge style", () => {
    setup();
    expect(screen.getByLabelText(`Catalog map with ${map.item_ids.length} pieces; 1 you liked and 1 you passed on are marked`)).toBeInTheDocument();
    expect(screen.getByText("look a")).toHaveClass("hedge");
  });

  it("zoom buttons and keys change the scale; 0 resets", async () => {
    const { user, surface } = setup();
    expect(surface).toHaveAttribute("data-scale", "1.00");
    await user.click(screen.getByRole("button", { name: "Zoom in" }));
    const zoomed = Number(surface.getAttribute("data-scale"));
    expect(zoomed).toBeGreaterThan(1);
    surface.focus();
    await user.keyboard("+");
    expect(Number(surface.getAttribute("data-scale"))).toBeGreaterThan(zoomed);
    await user.keyboard("-");
    expect(Number(surface.getAttribute("data-scale"))).toBeCloseTo(zoomed, 2);
    await user.keyboard("0");
    expect(surface).toHaveAttribute("data-scale", "1.00");
    await user.click(screen.getByRole("button", { name: "Zoom out" }));
    expect(surface).toHaveAttribute("data-scale", "1.00");
  });

  it("the wheel zooms the map", () => {
    const { surface } = setup();
    const canvas = surface.querySelector("canvas")!;
    fireEvent.wheel(canvas, { deltaY: -200, clientX: 10, clientY: 10 });
    expect(Number(surface.getAttribute("data-scale"))).toBeGreaterThan(1);
  });

  it("list view lists every reacted piece with its reaction and nearest region", async () => {
    const { user } = setup();
    await user.click(screen.getByTestId("map-list-toggle"));
    const table = screen.getByTestId("map-list");
    const rows = within(table).getAllByRole("row").slice(1);
    expect(rows).toHaveLength(2);
    expect(rows[0]).toHaveTextContent(backend.items[0]!.title);
    expect(rows[0]).toHaveTextContent("Liked");
    expect(rows[1]).toHaveTextContent("Not for me");
    expect(rows[0]).toHaveTextContent("look a");
  });

  it("hovering near a point shows its thumbnail from the map's thumbnail URLs", () => {
    const { surface } = setup();
    const canvas = surface.querySelector("canvas")!;
    // Point 0 sits at (cos 0, sin 0) = (1, 0): project it to screen space.
    const size = 480;
    const p = baseProject(mapBounds(map), size);
    fireEvent.pointerMove(canvas, { clientX: p.x(1), clientY: p.y(0), pointerType: "mouse" });
    const tip = screen.getByTestId("map-hover");
    expect(tip).toHaveTextContent(backend.items[0]!.title);
    expect(tip.querySelector("img")?.getAttribute("src")).toContain(backend.items[0]!.id);
  });
});

describe("map geometry", () => {
  it("bounds pad the data and fall back for empty maps", () => {
    const b = mapBounds({ x: [0, 10], y: [0, 10] }, 0.1);
    expect(b).toEqual({ minX: -1, minY: -1, maxX: 11, maxY: 11 });
    expect(mapBounds({ x: [], y: [] })).toEqual({ minX: -1, minY: -1, maxX: 1, maxY: 1 });
  });

  it("projects y up and keeps the aspect ratio", () => {
    const p = baseProject({ minX: 0, minY: 0, maxX: 2, maxY: 1 }, 100);
    expect(p.x(0)).toBe(0);
    expect(p.x(2)).toBe(100);
    expect(p.y(0)).toBe(75);
    expect(p.y(1)).toBe(25);
  });

  it("zoom keeps the anchor point fixed and clamps the scale", () => {
    const v = zoomAt(IDENTITY, 2, 50, 50, 100);
    expect(v.scale).toBe(2);
    expect(50 * v.scale + v.tx).toBe(50);
    expect(zoomAt(IDENTITY, 1000, 0, 0, 100).scale).toBe(MAX_SCALE);
    expect(clampView({ scale: 0.1, tx: 999, ty: -999 }, 100)).toEqual({ scale: 1, tx: 25, ty: -25 });
  });

  it("positive reactions win over negative ones for the same item", () => {
    const m = reactionsByItem([
      { item_id: "a", reaction: "pair_lost" },
      { item_id: "a", reaction: "grid_picked" },
      { item_id: "b", reaction: "disliked" },
    ]);
    expect(m.get("a")).toBe("positive");
    expect(m.get("b")).toBe("negative");
  });

  it("nearest facet ignores facets without a region; tints cycle", () => {
    const f = [facet("a", 0, 0), facet("b", 5, 5), { ...facet("c", 1, 1), region: undefined }];
    expect(nearestFacet(f, 4, 4)?.id).toBe("b");
    expect(clusterTint(-1)).toMatch(/^#/);
    expect(clusterTint(9)).toBe(clusterTint(1));
  });
});

describe("facetRegion (UX2-16)", () => {
  const small: Pick<CatalogMap, "x" | "y"> = { x: [0, 1, 0, 10], y: [0, 0, 1, 10] };
  const ids = new Map([
    ["a", 0],
    ["b", 1],
    ["c", 2],
    ["far", 3],
  ]);
  const bounds = { minX: 0, minY: 0, maxX: 10, maxY: 10 };
  const items = (...xs: string[]) => xs.map((id) => ({ id }) as ItemSummary);

  it("centres on the facet's own pieces and reaches the farthest one", () => {
    const r = facetRegion({ region: { x: 9, y: 9, radius: 5 }, representative_items: items("a", "b", "c") }, small, ids, bounds)!;
    expect(r.x).toBeCloseTo(1 / 3);
    expect(r.y).toBeCloseTo(1 / 3);
    expect(r.radius).toBeGreaterThanOrEqual(Math.hypot(1 - 1 / 3, 1 / 3));
    expect(r.radius).toBeLessThanOrEqual(10 * REGION_RADIUS_CAP);
  });

  it("never lets a loose facet (or a huge API radius) cover the map", () => {
    const spread = facetRegion({ region: null, representative_items: items("a", "far") }, small, ids, bounds)!;
    expect(spread.radius).toBe(10 * REGION_RADIUS_CAP);
    const fromApi = facetRegion({ region: { x: 5, y: 5, radius: 4 }, representative_items: [] }, small, ids, bounds)!;
    expect(fromApi).toEqual({ x: 5, y: 5, radius: 10 * REGION_RADIUS_CAP });
    expect(facetRegion({ region: null, representative_items: [] }, small, ids, bounds)).toBeNull();
  });
});
