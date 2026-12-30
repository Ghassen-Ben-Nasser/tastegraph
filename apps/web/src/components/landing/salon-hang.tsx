"use client";

import { useEffect, useState } from "react";

import { createPublicApi, type CatalogMap, type ItemSummary, type PublicApi } from "@/lib/api";
import { mapThumbnailUrl } from "@/lib/media";
import { cn } from "@/lib/utils";

import { Plinth } from "../plinth";

/**
 * Hang positions in container units: left and width as % of width, top as % of height. The
 * container is 1.1:1, so a square plinth w% wide is w*1.1% of the height tall. Three sizes,
 * asymmetric, nothing overlapping (DESIGN.md 9.1).
 */
const HANG = [
  { left: 0, top: 8, width: 36 },
  { left: 42, top: 0, width: 20 },
  { left: 68, top: 6, width: 30 },
  { left: 42, top: 26, width: 20 },
  { left: 74, top: 42, width: 22 },
  { left: 6, top: 52, width: 22 },
  { left: 34, top: 52, width: 34 },
] as const;
const CONTAINER_HEIGHT_UNITS = 91;
export const SALON_SIZE = HANG.length;

/**
 * One item per k-medoids cluster, so the hang is diverse by construction: each cluster's medoid
 * when the map lists clusters (largest first), else the first point seen of each cluster.
 */
export function pickSalonItems(map: CatalogMap, count: number = SALON_SIZE): ItemSummary[] {
  const indexOf = new Map(map.item_ids.map((id, i) => [id, i]));
  const candidates: number[] = [];
  if (map.clusters && map.clusters.length > 0) {
    for (const c of [...map.clusters].sort((a, b) => b.size - a.size)) {
      const i = c.medoid_item_id ? indexOf.get(c.medoid_item_id) : undefined;
      if (i !== undefined) candidates.push(i);
    }
  }
  if (candidates.length < count) {
    const seen = new Set(candidates.map((i) => map.cluster[i]));
    for (let i = 0; i < map.item_ids.length; i++) {
      const cluster = map.cluster[i] ?? -1;
      if (cluster < 0 || seen.has(cluster)) continue;
      seen.add(cluster);
      candidates.push(i);
    }
  }
  const picked: ItemSummary[] = [];
  for (const i of candidates) {
    if (picked.length >= count) break;
    const id = map.item_ids[i];
    const url = mapThumbnailUrl(map, i);
    if (id === undefined || !url) continue;
    picked.push({
      id,
      title: "",
      category: map.categories[map.category_index[i] ?? 0] ?? "",
      image: { url, width: 256, height: 256, alt: "", variants: [] },
    });
  }
  return picked;
}

/**
 * The landing hero's hang. It renders only once it has real pieces to show: while the map is
 * loading, when the API has no catalog map, or when it cannot be templated into thumbnails,
 * it renders nothing (empty white frames read as a broken page), and the hero text takes the
 * full width (`data-salon` drives that layout in app/page.tsx).
 */
export function SalonHang({ api, className }: { api?: PublicApi; className?: string }) {
  const [items, setItems] = useState<ItemSummary[]>([]);

  useEffect(() => {
    let cancelled = false;
    (api ?? createPublicApi())
      .getCatalogMap()
      .then((map) => !cancelled && setItems(pickSalonItems(map)))
      .catch(() => {
        // No map endpoint / no catalog yet: nothing to hang.
      });
    return () => {
      cancelled = true;
    };
  }, [api]);

  if (items.length < SALON_SIZE) return null;

  const slot = (i: number) => <Plinth item={items[i]!} sizes="(max-width: 1024px) 45vw, 240px" decorative />;

  return (
    <div role="img" aria-label="A selection of pieces from the catalog" className={className} data-salon>
      {/* Desktop: the salon hang */}
      <div aria-hidden="true" className="relative hidden aspect-[1.1/1] w-full lg:block">
        {HANG.map((pos, i) => (
          <div
            key={i}
            className="absolute"
            style={{
              left: `${pos.left}%`,
              top: `${(pos.top / CONTAINER_HEIGHT_UNITS) * 100}%`,
              width: `${pos.width}%`,
            }}
          >
            {slot(i)}
          </div>
        ))}
      </div>
      {/* Mobile and tablet: four pieces, two offset columns */}
      <div aria-hidden="true" className="grid grid-cols-2 gap-4 lg:hidden">
        {[0, 1, 2, 3].map((i) => (
          <div key={i} className={cn(i % 2 === 1 && "translate-y-12")}>
            {slot(i)}
          </div>
        ))}
      </div>
    </div>
  );
}
