"use client";

import { Minus, Plus, RotateCcw } from "lucide-react";
import { useCallback, useEffect, useId, useMemo, useRef, useState, type KeyboardEvent, type PointerEvent } from "react";

import type { CatalogMap, Facet, ItemReaction, ItemSummary } from "@/lib/api";
import { categoryLabel, mapThumbnailUrl, mediaUrl } from "@/lib/media";
import { cn } from "@/lib/utils";

import { useMotionPrefs } from "../motion-prefs";
import { Button } from "../ui/button";
import {
  IDENTITY,
  baseProject,
  clampView,
  clusterTint,
  mapBounds,
  facetRegion,
  nearestFacet,
  reactionsByItem,
  zoomAt,
  type ReactionKind,
  type View,
} from "./map-geometry";

const INK = "#1c2422";
const PLINTH = "#ffffff";
const EDGE = "#7a8380";
const VERDIGRIS = "#2b675d";
const PAN_STEP = 48;
const ZOOM_STEP = 1.4;
/** One orchestrated moment: facet regions settle in over 600 ms on first view (DESIGN.md 8). */
const SETTLE_MS = 600;

export interface TasteMapProps {
  map: CatalogMap;
  reactions: readonly ItemReaction[];
  facets: readonly Facet[];
  /** Items known by id (names for hover and list view). */
  known: ReadonlyMap<string, ItemSummary>;
  className?: string;
}

interface Hover {
  index: number;
  sx: number;
  sy: number;
}

const REACTION_WORDS: Record<ReactionKind, string> = { positive: "You liked this", negative: "Not for you" };

/**
 * The catalog's UMAP map on a plinth (Canvas 2D). Catalog items are small context dots tinted by
 * cluster; the person's likes are ink dots with a plinth ring, passes are control-edge rings;
 * facets are soft verdigris regions labelled at their centre in italic serif (guessed words).
 * Wheel or pinch to zoom, drag to pan, +/- and arrows when focused, 0 resets; a list view gives
 * the same data as a table (DESIGN.md 9.6).
 */
export function TasteMap({ map, reactions, facets, known, className }: TasteMapProps) {
  const mapHelpId = useId();
  const { reduced } = useMotionPrefs();
  const wrapRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [size, setSize] = useState(480);
  const [view, setView] = useState<View>(IDENTITY);
  const [hover, setHover] = useState<Hover | null>(null);
  const [listView, setListView] = useState(false);
  const [settle, setSettle] = useState(reduced ? 1 : 0);
  const pointers = useRef(new Map<number, { x: number; y: number }>());
  const drag = useRef<{ x: number; y: number; view: View; pinch: number | null } | null>(null);

  const bounds = useMemo(() => mapBounds(map), [map]);
  const indexById = useMemo(() => new Map(map.item_ids.map((id, i) => [id, i])), [map]);
  const byItem = useMemo(() => reactionsByItem(reactions), [reactions]);
  const marks = useMemo(
    () =>
      [...byItem.entries()]
        .map(([id, kind]) => ({ id, kind, index: indexById.get(id) }))
        .filter((m): m is { id: string; kind: ReactionKind; index: number } => m.index !== undefined),
    [byItem, indexById],
  );
  // Regions are drawn around each facet's own pieces, capped in size (UX2-16).
  const regions = useMemo(
    () =>
      facets.flatMap((f) => {
        const region = facetRegion(f, map, indexById, bounds);
        return region ? [{ facet: f, region }] : [];
      }),
    [bounds, facets, indexById, map],
  );

  // Square, responsive: the map follows its container's width.
  useEffect(() => {
    const el = wrapRef.current;
    if (!el) return;
    const measure = () => {
      const w = el.clientWidth;
      if (w > 0) setSize(w);
    };
    measure();
    const ro = new ResizeObserver(measure);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  useEffect(() => {
    if (reduced) return;
    let raf = 0;
    const start = performance.now();
    const tick = (now: number) => {
      const t = Math.min(1, (now - start) / SETTLE_MS);
      setSettle(1 - (1 - t) ** 3);
      if (t < 1) raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [reduced]);

  const project = useMemo(() => baseProject(bounds, size), [bounds, size]);
  const toScreen = useCallback(
    (i: number) => ({ x: project.x(map.x[i]!) * view.scale + view.tx, y: project.y(map.y[i]!) * view.scale + view.ty }),
    [map, project, view],
  );

  // Draw. Context dots first, then regions, then the person's marks on top.
  useEffect(() => {
    const canvas = canvasRef.current;
    const ctx = canvas?.getContext("2d");
    if (!canvas || !ctx) return;
    const t0 = performance.now();
    const dpr = typeof window === "undefined" ? 1 : Math.min(2, window.devicePixelRatio || 1);
    canvas.width = Math.round(size * dpr);
    canvas.height = Math.round(size * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, size, size);
    const dot = Math.max(1.5, Math.min(3, 1.5 * Math.sqrt(view.scale)));
    let lastTint = "";
    for (let i = 0; i < map.x.length; i++) {
      const sx = project.x(map.x[i]!) * view.scale + view.tx;
      const sy = project.y(map.y[i]!) * view.scale + view.ty;
      if (sx < -4 || sy < -4 || sx > size + 4 || sy > size + 4) continue;
      const tint = clusterTint(map.cluster[i] ?? -1);
      if (tint !== lastTint) {
        ctx.fillStyle = tint;
        lastTint = tint;
      }
      ctx.fillRect(sx - dot / 2, sy - dot / 2, dot, dot);
    }
    for (const { facet: f, region: r } of regions) {
      const cx = project.x(r.x) * view.scale + view.tx;
      const cy = project.y(r.y) * view.scale + view.ty;
      const rad = Math.max(10, project.r(r.radius) * view.scale);
      ctx.globalAlpha = settle * (f.muted ? 0.4 : 1);
      ctx.beginPath();
      ctx.arc(cx, cy, rad, 0, Math.PI * 2);
      ctx.fillStyle = "rgba(43, 103, 93, 0.12)";
      ctx.fill();
      ctx.lineWidth = 1.5;
      ctx.strokeStyle = VERDIGRIS;
      if (f.muted) ctx.setLineDash([4, 4]);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.globalAlpha = 1;
    }
    for (const m of marks) {
      const sx = project.x(map.x[m.index]!) * view.scale + view.tx;
      const sy = project.y(map.y[m.index]!) * view.scale + view.ty;
      ctx.beginPath();
      ctx.arc(sx, sy, 4, 0, Math.PI * 2);
      if (m.kind === "positive") {
        ctx.fillStyle = INK;
        ctx.fill();
        ctx.lineWidth = 2;
        ctx.strokeStyle = PLINTH;
        ctx.stroke();
      } else {
        ctx.lineWidth = 1.5;
        ctx.strokeStyle = EDGE;
        ctx.stroke();
      }
    }
    if (hover) {
      ctx.beginPath();
      ctx.arc(hover.sx, hover.sy, 7, 0, Math.PI * 2);
      ctx.lineWidth = 2;
      ctx.strokeStyle = VERDIGRIS;
      ctx.stroke();
    }
    // Frame cost at catalog size, read by the e2e perf check (Canvas 2D vs WebGL, DESIGN.md 17).
    if (wrapRef.current) wrapRef.current.dataset.drawMs = String(Math.round((performance.now() - t0) * 10) / 10);
  }, [hover, map, marks, project, regions, settle, size, view]);

  /** Nearest point under the pointer: the person's marks win within 12 px, else catalog within 8. */
  const pick = useCallback(
    (px: number, py: number): Hover | null => {
      let best: Hover | null = null;
      let bestD = 12;
      for (const m of marks) {
        const s = toScreen(m.index);
        const d = Math.hypot(s.x - px, s.y - py);
        if (d < bestD) {
          bestD = d;
          best = { index: m.index, sx: s.x, sy: s.y };
        }
      }
      if (best) return best;
      bestD = 8;
      for (let i = 0; i < map.x.length; i++) {
        const s = toScreen(i);
        const d = Math.abs(s.x - px) + Math.abs(s.y - py);
        if (d < bestD) {
          bestD = d;
          best = { index: i, sx: s.x, sy: s.y };
        }
      }
      return best;
    },
    [map, marks, toScreen],
  );

  // Wheel zoom needs a non-passive listener to keep the page from scrolling.
  useEffect(() => {
    const el = canvasRef.current;
    if (!el) return;
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      const rect = el.getBoundingClientRect();
      const factor = Math.exp(-e.deltaY * 0.0015);
      setView((v) => zoomAt(v, factor, e.clientX - rect.left, e.clientY - rect.top, size));
    };
    el.addEventListener("wheel", onWheel, { passive: false });
    return () => el.removeEventListener("wheel", onWheel);
  }, [size]);

  const local = (e: PointerEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    return { x: e.clientX - rect.left, y: e.clientY - rect.top };
  };

  const onPointerDown = (e: PointerEvent<HTMLCanvasElement>) => {
    e.currentTarget.setPointerCapture?.(e.pointerId);
    const p = local(e);
    pointers.current.set(e.pointerId, p);
    const pts = [...pointers.current.values()];
    const pinch = pts.length === 2 ? Math.hypot(pts[0]!.x - pts[1]!.x, pts[0]!.y - pts[1]!.y) : null;
    drag.current = { x: p.x, y: p.y, view, pinch };
  };

  const onPointerMove = (e: PointerEvent<HTMLCanvasElement>) => {
    const p = local(e);
    if (pointers.current.has(e.pointerId)) pointers.current.set(e.pointerId, p);
    const d = drag.current;
    if (d && pointers.current.size === 2 && d.pinch) {
      const pts = [...pointers.current.values()];
      const dist = Math.hypot(pts[0]!.x - pts[1]!.x, pts[0]!.y - pts[1]!.y);
      const cx = (pts[0]!.x + pts[1]!.x) / 2;
      const cy = (pts[0]!.y + pts[1]!.y) / 2;
      setView(zoomAt(d.view, dist / d.pinch, cx, cy, size));
      return;
    }
    if (d && pointers.current.size === 1) {
      setHover(null);
      setView(clampView({ ...d.view, tx: d.view.tx + p.x - d.x, ty: d.view.ty + p.y - d.y }, size));
      return;
    }
    if (e.pointerType !== "touch") setHover(pick(p.x, p.y));
  };

  const onPointerUp = (e: PointerEvent<HTMLCanvasElement>) => {
    const d = drag.current;
    const p = local(e);
    pointers.current.delete(e.pointerId);
    if (pointers.current.size === 0) drag.current = null;
    // A tap (no movement) shows the nearest point, which is how touch gets the thumbnail.
    if (d && Math.hypot(p.x - d.x, p.y - d.y) < 4) setHover(pick(p.x, p.y));
  };

  const onKeyDown = (e: KeyboardEvent<HTMLDivElement>) => {
    if (e.target !== e.currentTarget) return;
    const pan: Record<string, [number, number]> = {
      ArrowLeft: [PAN_STEP, 0],
      ArrowRight: [-PAN_STEP, 0],
      ArrowUp: [0, PAN_STEP],
      ArrowDown: [0, -PAN_STEP],
    };
    const delta = pan[e.key];
    if (delta) {
      e.preventDefault();
      setView((v) => clampView({ ...v, tx: v.tx + delta[0], ty: v.ty + delta[1] }, size));
    } else if (e.key === "+" || e.key === "=") {
      e.preventDefault();
      setView((v) => zoomAt(v, ZOOM_STEP, size / 2, size / 2, size));
    } else if (e.key === "-" || e.key === "_") {
      e.preventDefault();
      setView((v) => zoomAt(v, 1 / ZOOM_STEP, size / 2, size / 2, size));
    } else if (e.key === "0") {
      e.preventDefault();
      setView(IDENTITY);
    } else if (e.key === "Escape") {
      setHover(null);
    }
  };

  const hoverId = hover ? map.item_ids[hover.index] : undefined;
  const hoverItem = hoverId ? known.get(hoverId) : undefined;
  const hoverKind = hoverId ? byItem.get(hoverId) : undefined;
  const thumb = hover ? (hoverItem?.image.url ?? mapThumbnailUrl(map, hover.index)) : null;
  const hoverCategory = hover ? map.categories[map.category_index[hover.index] ?? 0] ?? "" : "";

  const liked = marks.filter((m) => m.kind === "positive").length;
  const passed = marks.length - liked;

  return (
    <div className={cn("flex flex-col gap-3", className)} data-testid="taste-map">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <h2 className="text-h3 font-semibold text-ink">Your taste on the catalog map</h2>
        <div className="flex items-center gap-1" role="group" aria-label="Map view">
          <Button
            variant="ghost"
            size="sm"
            aria-pressed={listView}
            onClick={() => setListView((v) => !v)}
            data-testid="map-list-toggle"
          >
            {listView ? "Map view" : "List view"}
          </Button>
        </div>
      </div>

      {listView ? (
        <MapList marks={marks} map={map} facets={facets} known={known} />
      ) : (
        <div className="relative">
          <div
            ref={wrapRef}
            tabIndex={0}
            role="group"
            aria-roledescription="map"
            aria-label={`Catalog map with ${map.item_ids.length} pieces; ${liked} you liked and ${passed} you passed on are marked`}
            aria-describedby={mapHelpId}
            onKeyDown={onKeyDown}
            className="focus-plinth relative aspect-square w-full touch-none overflow-hidden rounded-plinth bg-plinth"
            data-testid="map-surface"
            data-scale={view.scale.toFixed(2)}
          >
            <p id={mapHelpId} className="sr-only">
              Arrow keys pan, plus and minus zoom, 0 resets. The list view has the same pieces as a table.
            </p>
            <canvas
              ref={canvasRef}
              className="absolute inset-0 h-full w-full cursor-grab active:cursor-grabbing"
              style={{ width: size, height: size }}
              aria-hidden="true"
              onPointerDown={onPointerDown}
              onPointerMove={onPointerMove}
              onPointerUp={onPointerUp}
              onPointerCancel={onPointerUp}
              onPointerLeave={(e) => e.pointerType !== "touch" && !drag.current && setHover(null)}
            />
            {/* Facet labels: HTML over the canvas, so they stay crisp and selectable. */}
            <div aria-hidden="true" className="pointer-events-none absolute inset-0" style={{ opacity: settle }}>
              {regions.map(({ facet: f, region: r }) => {
                const x = project.x(r.x) * view.scale + view.tx;
                const y = project.y(r.y) * view.scale + view.ty;
                if (x < 0 || y < 0 || x > size || y > size) return null;
                return (
                  <span
                    key={f.id}
                    className={cn(
                      "hedge absolute max-w-[10rem] -translate-x-1/2 -translate-y-1/2 rounded-full bg-plinth/85 px-2 text-center text-label text-verdigris-press",
                      f.muted && "text-ink-3 line-through decoration-1",
                    )}
                    // Keep the label inside the map: centre at least ~5rem from the left/right edge.
                    style={{ left: Math.min(Math.max(x, 80), size - 80), top: Math.min(Math.max(y, 14), size - 14) }}
                  >
                    {f.label ?? "Unnamed look"}
                  </span>
                );
              })}
            </div>
            {hover && hoverId && (
              <div
                role="status"
                className="pointer-events-none absolute z-10 flex w-44 flex-col gap-2 rounded-control bg-plinth p-2 shadow-float"
                style={{
                  left: Math.min(size - 184, Math.max(4, hover.sx + 12)),
                  top: Math.min(size - 220, Math.max(4, hover.sy + 12)),
                }}
                data-testid="map-hover"
              >
                {thumb && (
                  <div className="aspect-square w-full bg-shelf p-[8%]">
                    {/* eslint-disable-next-line @next/next/no-img-element -- pre-generated thumbnail */}
                    <img src={mediaUrl(thumb)} alt="" className="h-full w-full object-contain mix-blend-multiply" />
                  </div>
                )}
                <p className="line-clamp-2 text-caption font-medium text-ink">
                  {hoverItem?.title ?? categoryLabel(hoverCategory)}
                </p>
                <p className="text-caption text-ink-3">{hoverKind ? REACTION_WORDS[hoverKind] : "From the catalog"}</p>
              </div>
            )}
          </div>
          <div className="absolute right-3 bottom-3 flex flex-col gap-1">
            <Button variant="secondary" size="icon-sm" aria-label="Zoom in" onClick={() => setView((v) => zoomAt(v, ZOOM_STEP, size / 2, size / 2, size))}>
              <Plus aria-hidden="true" strokeWidth={1.5} />
            </Button>
            <Button variant="secondary" size="icon-sm" aria-label="Zoom out" onClick={() => setView((v) => zoomAt(v, 1 / ZOOM_STEP, size / 2, size / 2, size))}>
              <Minus aria-hidden="true" strokeWidth={1.5} />
            </Button>
            <Button variant="secondary" size="icon-sm" aria-label="Reset view" onClick={() => setView(IDENTITY)}>
              <RotateCcw aria-hidden="true" strokeWidth={1.5} />
            </Button>
          </div>
        </div>
      )}

      <ul className="flex flex-wrap gap-x-6 gap-y-1 text-caption text-ink-3" aria-label="Legend">
        <li className="inline-flex items-center gap-2">
          <span aria-hidden="true" className="inline-block size-2.5 rounded-full bg-ink ring-2 ring-plinth" />
          Liked
        </li>
        <li className="inline-flex items-center gap-2">
          <span aria-hidden="true" className="inline-block size-2.5 rounded-full ring-[1.5px] ring-control-edge" />
          Not for me
        </li>
        <li className="inline-flex items-center gap-2">
          <span aria-hidden="true" className="inline-block size-3 rounded-full border-[1.5px] border-verdigris bg-verdigris/10" />
          Your taste regions (labels are guesses)
        </li>
        <li className="inline-flex items-center gap-2">
          <span aria-hidden="true" className="inline-flex gap-0.5">
            <span className="inline-block size-1 bg-[#a9b8b2]" />
            <span className="inline-block size-1 bg-[#b9ae9c]" />
            <span className="inline-block size-1 bg-[#a4b0c0]" />
          </span>
          Catalog, tinted by visual cluster
        </li>
      </ul>
    </div>
  );
}

function MapList({
  marks,
  map,
  facets,
  known,
}: {
  marks: { id: string; kind: ReactionKind; index: number }[];
  map: CatalogMap;
  facets: readonly Facet[];
  known: ReadonlyMap<string, ItemSummary>;
}) {
  if (marks.length === 0) {
    return <p className="rounded-plinth bg-plinth p-6 text-body text-ink-2">No reactions on the map yet.</p>;
  }
  return (
    // A scroll box must be reachable by keyboard (axe scrollable-region-focusable, Phase 3 QA).
    <div
      role="region"
      aria-label="Pieces you reacted to"
      tabIndex={0}
      className="focus-plinth max-h-[32rem] overflow-auto rounded-plinth bg-plinth"
      data-testid="map-list-scroll"
    >
      <table className="w-full text-left text-label" data-testid="map-list">
        <caption className="sr-only">Pieces you reacted to, with the nearest taste region</caption>
        <thead className="sticky top-0 bg-plinth text-ink-3">
          <tr>
            <th scope="col" className="px-4 py-2 font-medium">
              Piece
            </th>
            <th scope="col" className="px-4 py-2 font-medium">
              Your reaction
            </th>
            <th scope="col" className="px-4 py-2 font-medium">
              Nearest region
            </th>
          </tr>
        </thead>
        <tbody>
          {marks.map((m) => {
            const item = known.get(m.id);
            const facet = nearestFacet(facets, map.x[m.index]!, map.y[m.index]!);
            return (
              <tr key={m.id} className="border-t border-hairline">
                <td className="px-4 py-2 text-ink">
                  {item?.title ?? categoryLabel(map.categories[map.category_index[m.index] ?? 0] ?? "")}
                </td>
                <td className="px-4 py-2 text-ink-2">{m.kind === "positive" ? "Liked" : "Not for me"}</td>
                <td className="px-4 py-2 text-ink-2">
                  {facet ? <span className="hedge">{facet.label ?? "Unnamed look"}</span> : "None yet"}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
