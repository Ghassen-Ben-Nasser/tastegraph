"use client";

import { useSyncExternalStore } from "react";

/**
 * Single-character shortcuts (letters, digits, symbols) can be turned off in the shortcut sheet
 * (DESIGN.md 11; WCAG 2.1.4 Character Key Shortcuts). Arrows, Enter, Space, Escape and chords
 * with Ctrl/Cmd are not character keys and always work. Stored per browser.
 */
const KEY = "tastegraph:character-shortcuts";
const listeners = new Set<() => void>();
let memory = true;

export function characterShortcutsOn(): boolean {
  try {
    return window.localStorage.getItem(KEY) !== "off";
  } catch {
    return memory;
  }
}

export function setCharacterShortcuts(on: boolean): void {
  memory = on;
  try {
    if (on) window.localStorage.removeItem(KEY);
    else window.localStorage.setItem(KEY, "off");
  } catch {
    // Storage blocked: the in-memory flag still applies to this page.
  }
  for (const l of [...listeners]) l();
}

function subscribe(listener: () => void) {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

export function useCharacterShortcuts(): boolean {
  return useSyncExternalStore(subscribe, characterShortcutsOn, () => true);
}

/** A printable single-character key without Ctrl/Cmd/Alt (Space excluded: it activates buttons). */
export function isCharacterKey(e: { key: string; ctrlKey?: boolean; metaKey?: boolean; altKey?: boolean }): boolean {
  return e.key.length === 1 && e.key !== " " && !e.ctrlKey && !e.metaKey && !e.altKey;
}

/** True when this key press is a character shortcut and the person turned those off. */
export function characterShortcutBlocked(e: { key: string; ctrlKey?: boolean; metaKey?: boolean; altKey?: boolean }): boolean {
  return isCharacterKey(e) && !characterShortcutsOn();
}
