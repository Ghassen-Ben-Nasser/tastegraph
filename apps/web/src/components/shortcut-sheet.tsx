"use client";

import { X } from "lucide-react";
import { Dialog as DialogPrimitive } from "radix-ui";
import { useEffect, useId, useSyncExternalStore } from "react";

import { setCharacterShortcuts, useCharacterShortcuts } from "@/lib/shortcut-prefs";

/** The DESIGN.md 11 keyboard map, as shown in the sheet. */
export const SHORTCUTS: { context: string; rows: [keys: string, action: string][] }[] = [
  {
    context: "Anywhere",
    rows: [
      ["?", "Open this sheet"],
      ["`", "Open or close the Lab drawer"],
      ["Esc", "Close a popover, sheet, drawer or dialog"],
    ],
  },
  {
    context: "Swipe",
    rows: [
      ["→", "Like"],
      ["←", "Not for me"],
      ["↓", "Not sure"],
      ["U or Ctrl/⌘+Z", "Undo the last reaction"],
    ],
  },
  {
    context: "Pairs",
    rows: [
      ["1 or ←", "Prefer the left piece"],
      ["2 or →", "Prefer the right piece"],
      ["B", "I like both"],
      ["N", "Neither is for me"],
      ["U or Ctrl/⌘+Z", "Undo"],
    ],
  },
  {
    context: "Grid",
    rows: [
      ["1–9", "Pick or unpick a piece, in reading order"],
      ["Arrows, Space", "Move between pieces, pick the focused one"],
      ["Enter", "Continue with your picks"],
      ["0", "None of these"],
    ],
  },
  {
    context: "Recommendations",
    rows: [
      ["Arrows", "Move between pieces"],
      ["Y / X / S", "Like / Not for me / Save the focused piece"],
      ["W", "Why this piece"],
    ],
  },
  {
    context: "Taste map (focused)",
    rows: [["Arrows / + / − / 0", "Pan / zoom in / zoom out / reset"]],
  },
];

const listeners = new Set<() => void>();
let open = false;
export function setShortcutSheetOpen(next: boolean): void {
  open = next;
  for (const l of [...listeners]) l();
}
function useOpen(): boolean {
  return useSyncExternalStore(
    (l) => {
      listeners.add(l);
      return () => listeners.delete(l);
    },
    () => open,
    () => false,
  );
}

function isTyping(target: EventTarget | null): boolean {
  return target instanceof HTMLElement && (target.isContentEditable || ["INPUT", "TEXTAREA", "SELECT"].includes(target.tagName));
}

/**
 * Keyboard shortcuts sheet (DESIGN.md 11), opened by `?` anywhere or the footer link. It also
 * holds the switch that turns single-character shortcuts off (WCAG 2.1.4); `?` itself always
 * opens the sheet, so the switch can be turned back on from the keyboard.
 */
export function ShortcutSheet() {
  const isOpen = useOpen();
  const characterKeys = useCharacterShortcuts();
  const switchId = useId();

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== "?" || e.ctrlKey || e.metaKey || e.altKey || isTyping(e.target)) return;
      e.preventDefault();
      setShortcutSheetOpen(true);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  return (
    <DialogPrimitive.Root open={isOpen} onOpenChange={setShortcutSheetOpen}>
      <DialogPrimitive.Portal>
        <DialogPrimitive.Overlay className="fixed inset-0 z-40 bg-scrim/40" />
        <DialogPrimitive.Content
          aria-describedby={undefined}
          data-testid="shortcut-sheet"
          className="fixed top-1/2 left-1/2 z-50 flex max-h-[85dvh] w-[min(36rem,calc(100vw-2rem))] -translate-x-1/2 -translate-y-1/2 flex-col gap-4 overflow-y-auto rounded-control bg-plinth p-6 text-ink shadow-float"
        >
          <div className="flex items-center justify-between gap-4">
            <DialogPrimitive.Title className="text-h3 font-semibold">Keyboard shortcuts</DialogPrimitive.Title>
            <DialogPrimitive.Close aria-label="Close" className="inline-flex size-9 items-center justify-center rounded-control text-ink-2 hover:text-ink">
              <X aria-hidden="true" className="size-4" strokeWidth={1.5} />
            </DialogPrimitive.Close>
          </div>
          <label htmlFor={switchId} className="flex items-start gap-3 rounded-control bg-shelf p-3 text-label">
            <input
              id={switchId}
              type="checkbox"
              role="switch"
              checked={characterKeys}
              onChange={(e) => setCharacterShortcuts(e.target.checked)}
              className="mt-0.5 size-4 accent-verdigris"
              data-testid="character-shortcuts-switch"
            />
            <span>
              Single-key shortcuts (letters, numbers, symbols)
              <span className="block text-caption text-ink-3">
                Turn off if they clash with your assistive technology. Arrows, Enter and Space keep working.
              </span>
            </span>
          </label>
          {SHORTCUTS.map((group) => (
            <table key={group.context} className="w-full text-left text-label">
              <caption className="pb-1 text-left text-label font-semibold text-ink">{group.context}</caption>
              <tbody>
                {group.rows.map(([keys, action]) => (
                  <tr key={keys + action} className="border-t border-hairline">
                    <th scope="row" className="w-40 py-1.5 pr-3 font-mono text-caption font-medium text-ink-2">
                      {keys}
                    </th>
                    <td className="py-1.5 text-ink-2">{action}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          ))}
        </DialogPrimitive.Content>
      </DialogPrimitive.Portal>
    </DialogPrimitive.Root>
  );
}

/** Footer entry point for people who do not know about `?`. */
export function ShortcutSheetButton({ className }: { className?: string }) {
  return (
    <button type="button" className={className} onClick={() => setShortcutSheetOpen(true)}>
      Keyboard shortcuts
    </button>
  );
}
