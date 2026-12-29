/**
 * Items the person has already seen in this session, kept in sessionStorage so the
 * recommendations page can show thumbnails for `because_item_ids` without another request.
 */
import type { ItemSummary } from "./api";

const MAX_ITEMS = 200;

function key(sessionId: string): string {
  return `tastegraph.items.${sessionId}`;
}

function read(sessionId: string): Record<string, ItemSummary> {
  try {
    const raw = window.sessionStorage.getItem(key(sessionId));
    const parsed: unknown = raw ? JSON.parse(raw) : {};
    return typeof parsed === "object" && parsed !== null ? (parsed as Record<string, ItemSummary>) : {};
  } catch {
    return {};
  }
}

export function rememberItems(sessionId: string, items: readonly ItemSummary[]): void {
  if (typeof window === "undefined" || items.length === 0) return;
  const all = read(sessionId);
  for (const item of items) all[item.id] = item;
  const entries = Object.entries(all);
  const trimmed = entries.length > MAX_ITEMS ? Object.fromEntries(entries.slice(-MAX_ITEMS)) : all;
  try {
    window.sessionStorage.setItem(key(sessionId), JSON.stringify(trimmed));
  } catch {
    // Storage full or disabled; thumbnails then come from the explanation endpoint only.
  }
}

export function recallItems(sessionId: string, ids: readonly string[]): ItemSummary[] {
  if (typeof window === "undefined") return [];
  const all = read(sessionId);
  return ids.map((id) => all[id]).filter((item): item is ItemSummary => item !== undefined);
}
