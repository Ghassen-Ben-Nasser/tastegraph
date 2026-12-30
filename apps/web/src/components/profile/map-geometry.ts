import type { CatalogMap, Facet, ItemReaction } from "@/lib/api";

/** Data-space bounds of the catalog map, padded so edge points are not clipped. */
export interface Bounds {
  minX: number;
  minY: number;
  maxX: number;
  maxY: number;
}

export function mapBounds(map: Pick<CatalogMap, "x" | "y">, pad = 0.04): Bounds {
  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  for (let i = 0; i < map.x.length; i++) {
    const x = map.x[i]!;
    const y = map.y[i]!;
    if (!Number.isFinite(x) || !Number.isFinite(y)) continue;
    if (x < minX) minX = x;
    if (x > maxX) maxX = x;
    if (y < minY) minY = y;
    if (y > maxY) maxY = y;
  }
  if (!Number.isFinite(minX)) return { minX: -1, minY: -1, maxX: 1, maxY: 1 };
  const w = maxX - minX || 1;
  const h = maxY - minY || 1;
  return { minX: minX - w * pad, minY: minY - h * pad, maxX: maxX + w * pad, maxY: maxY + h * pad };
}

/** Pan / zoom state: screen = (base(p) * scale) + (tx, ty), in CSS px. */
export interface View {
  scale: number;
  tx: number;
  ty: number;
}

export const IDENTITY: View = { scale: 1, tx: 0, ty: 0 };
export const MIN_SCALE = 1;
export const MAX_SCALE = 12;

/** Fit data into a square of `size` CSS px (aspect kept, y up). */
export function baseProject(b: Bounds, size: number) {
  const span = Math.max(b.maxX - b.minX, b.maxY - b.minY);
  const ox = (span - (b.maxX - b.minX)) / 2;
  const oy = (span - (b.maxY - b.minY)) / 2;
  return {
    x: (x: number) => ((x - b.minX + ox) / span) * size,
    y: (y: number) => size - ((y - b.minY + oy) / span) * size,
    r: (r: number) => (r / span) * size,
  };
}

export function clampView(v: View, size: number): View {
  const scale = Math.max(MIN_SCALE, Math.min(MAX_SCALE, v.scale));
  // Keep at least a quarter of the map on screen.
  const min = size * 0.75 - size * scale;
  const max = size * 0.25;
  return { scale, tx: Math.max(min, Math.min(max, v.tx)), ty: Math.max(min, Math.min(max, v.ty)) };
}

/** Zoom by `factor` keeping the screen point (cx, cy) fixed. */
export function zoomAt(v: View, factor: number, cx: number, cy: number, size: number): View {
  const scale = Math.max(MIN_SCALE, Math.min(MAX_SCALE, v.scale * factor));
  const k = scale / v.scale;
  return clampView({ scale, tx: cx - (cx - v.tx) * k, ty: cy - (cy - v.ty) * k }, size);
}

export type ReactionKind = "positive" | "negative";

export function reactionKind(r: ItemReaction["reaction"]): ReactionKind {
  return r === "liked" || r === "saved" || r === "pair_won" || r === "grid_picked" ? "positive" : "negative";
}

/** The latest reaction per item wins (a like after a pass reads as a like). */
export function reactionsByItem(reactions: readonly ItemReaction[]): Map<string, ReactionKind> {
  const out = new Map<string, ReactionKind>();
  for (const r of reactions) out.set(r.item_id, reactionKind(r.reaction));
  return out;
}

/** Nearest facet region to a map point (by distance to its centre, in data units). */
export function nearestFacet(facets: readonly Facet[], x: number, y: number): Facet | null {
  let best: Facet | null = null;
  let bestD = Infinity;
  for (const f of facets) {
    if (!f.region) continue;
    const d = Math.hypot(f.region.x - x, f.region.y - y);
    if (d < bestD) {
      bestD = d;
      best = f;
    }
  }
  return best;
}

/**
 * Muted cluster tints for the catalog context dots. Clusters are told apart by tone only as
 * texture; meaning is carried by the overlays (likes in ink, facet regions with labels), so the
 * palette stays calm and does not compete with the person's own marks (DESIGN.md 9.6).
 */
export const CLUSTER_TINTS = ["#a9b8b2", "#b9ae9c", "#a4b0c0", "#b6a7b6", "#adbc9f", "#bfb59a", "#9fb4b9", "#bba69f"] as const;

export function clusterTint(cluster: number): string {
  if (cluster < 0) return "#c3c8c4";
  return CLUSTER_TINTS[cluster % CLUSTER_TINTS.length]!;
}

/** Largest region radius, as a share of the map's extent (UX2-16). */
export const REGION_RADIUS_CAP = 0.1;

/**
 * Where a facet's region is drawn: around its own member pieces on the map. The centre is their
 * centroid and the radius reaches the farthest member plus a small pad, so a facet's circle
 * matches where its pieces actually sit; it is capped at `REGION_RADIUS_CAP` of the map extent so
 * one loose facet never covers the map (UX2-16). With no member on the map, the API's region is
 * used, with the same cap. Null when there is neither.
 */
export function facetRegion(
  facet: Pick<Facet, "region" | "representative_items">,
  map: Pick<CatalogMap, "x" | "y">,
  indexById: ReadonlyMap<string, number>,
  bounds: Bounds,
): { x: number; y: number; radius: number } | null {
  const extent = Math.max(bounds.maxX - bounds.minX, bounds.maxY - bounds.minY);
  const cap = extent * REGION_RADIUS_CAP;
  const pad = extent * 0.015;
  const points: { x: number; y: number }[] = [];
  for (const item of facet.representative_items) {
    const i = indexById.get(item.id);
    if (i === undefined) continue;
    const x = map.x[i];
    const y = map.y[i];
    if (x !== undefined && y !== undefined && Number.isFinite(x) && Number.isFinite(y)) points.push({ x, y });
  }
  if (points.length === 0) {
    return facet.region ? { ...facet.region, radius: Math.min(facet.region.radius, cap) } : null;
  }
  const cx = points.reduce((s, p) => s + p.x, 0) / points.length;
  const cy = points.reduce((s, p) => s + p.y, 0) / points.length;
  const far = Math.max(...points.map((p) => Math.hypot(p.x - cx, p.y - cy)));
  return { x: cx, y: cy, radius: Math.min(far + pad, cap) };
}
