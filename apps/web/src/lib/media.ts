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
