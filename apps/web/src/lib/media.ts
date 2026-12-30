import type { ItemSummary, Schemas } from "./api";
import { MEDIA_URL } from "./config";

type ImageVariant = Schemas["ImageVariant"];

/** Resolve an API image URL: absolute URLs pass through, root-relative ones get the media base. */
export function mediaUrl(url: string, base: string = MEDIA_URL): string {
  if (/^(https?:)?\/\//i.test(url) || url.startsWith("data:") || url.startsWith("blob:")) return url;
  return `${base}${url.startsWith("/") ? "" : "/"}${url}`;
}

/** `srcset` for one format, widest last; null when the API sent no variants of that format. */
export function srcSetFor(variants: readonly ImageVariant[], format: ImageVariant["format"]): string | null {
  const own = variants.filter((v) => v.format === format).sort((a, b) => a.width - b.width);
  if (own.length === 0) return null;
  return own.map((v) => `${mediaUrl(v.url)} ${v.width}w`).join(", ");
}

export interface ImageSources {
  avif: string | null;
  webp: string | null;
  jpeg: string | null;
  fallback: string;
}

export function imageSources(item: ItemSummary): ImageSources {
  const variants = item.image.variants ?? [];
  return {
    avif: srcSetFor(variants, "avif"),
    webp: srcSetFor(variants, "webp"),
    jpeg: srcSetFor(variants, "jpeg"),
    fallback: mediaUrl(item.image.url),
  };
}

/** Display words for a category slug: `wall_art` -> `Wall art` (wall labels, alt text). */
export function categoryLabel(slug: string): string {
  const words = slug.replace(/[_-]+/g, " ").replace(/\s+/g, " ").trim().toLowerCase();
  return words ? words.charAt(0).toUpperCase() + words.slice(1) : "";
}

/** Alt text per DESIGN.md section 7: the API's alt, else "Product photo, {category}". */
export function altText(item: ItemSummary): string {
  const alt = item.image.alt?.trim();
  return alt ? alt : `Product photo, ${categoryLabel(item.category).toLowerCase()}`;
}

/** The ABO small set is 256 px (ADR-0008 T1); larger variants come from the originals (T2). */
export const BASE_IMAGE_PX = 256;

/**
 * The widest source the API offers for this item, in px. A plinth never draws the object larger
 * than this in CSS px, so a 256 px source is never upscaled (review UX-03); when the pipeline
 * adds 512 / 1024 variants, the object may grow with them.
 */
export function widestVariantPx(item: ItemSummary): number {
  const widths = (item.image.variants ?? []).map((v) => Math.max(v.width, v.height));
  const own = Math.max(item.image.width, item.image.height);
  const widest = Math.max(0, ...widths);
  return widest > 0 ? widest : own > 0 ? own : BASE_IMAGE_PX;
}

/** CSS px for an object box: the design's cap, never above the widest source. */
export function objectPx(item: ItemSummary, designCap: number): number {
  return Math.min(designCap, widestVariantPx(item));
}

/**
 * Thumbnail URL of the catalog-map point at `index`: the index-aligned `thumbnail_urls` (Phase 2;
 * the pipeline's keys are content-addressed) or else `thumbnail_url_template`. Null when neither.
 */
export function mapThumbnailUrl(
  map: { item_ids: readonly string[]; thumbnail_urls?: readonly string[]; thumbnail_url_template?: string },
  index: number,
): string | null {
  const direct = map.thumbnail_urls?.[index];
  if (direct) return direct;
  const id = map.item_ids[index];
  return id !== undefined && map.thumbnail_url_template ? map.thumbnail_url_template.replace("{item_id}", id) : null;
}

const warmed = new Set<string>();
const WARM_MEMORY = 500;

/**
 * Warm the HTTP cache for an image a `<Plinth>` will draw later, with the identical srcset and
 * `sizes`, so the browser picks the same candidate it will request then (the `<picture>` prefers
 * AVIF, then WebP, then JPEG). A plain `Image` rather than `<link rel="preload">`: preloads that
 * are not used within a few seconds are flagged by the browser as wasted (UX2-20), and cards 2-4
 * are only shown after the next swipes. Returns the warming image, or null when skipped.
 */
export function warmImage(item: ItemSummary, sizes: string): HTMLImageElement | null {
  if (typeof window === "undefined" || typeof Image === "undefined") return null;
  const src = imageSources(item);
  const srcSet = src.avif ?? src.webp ?? src.jpeg;
  const key = `${srcSet ?? src.fallback}|${sizes}`;
  if (warmed.has(key)) return null;
  if (warmed.size >= WARM_MEMORY) warmed.clear();
  warmed.add(key);
  const img = new Image();
  img.decoding = "async";
  img.fetchPriority = "low";
  // `sizes` before `srcset`, so the candidate is chosen once, with the final sizes.
  if (srcSet) {
    img.sizes = sizes;
    img.srcset = srcSet;
  }
  img.src = src.fallback;
  return img;
}

/** Tests only: forget which images were warmed. */
export function resetWarmedImages(): void {
  warmed.clear();
}
