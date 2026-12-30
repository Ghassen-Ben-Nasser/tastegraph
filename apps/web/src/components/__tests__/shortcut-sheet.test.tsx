import { act, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { characterShortcutBlocked, setCharacterShortcuts } from "@/lib/shortcut-prefs";
import { saveSession } from "@/lib/session-store";
import type { FakeBackend } from "@/test/fake-backend";
import { resetBackend } from "@/test/msw/server";
import { renderWithProviders, sessionFor } from "@/test/render";

import { SwipeDeck } from "../deck/swipe-deck";
import { EvalHeaderActions } from "../eval/eval-header-actions";
import { ShortcutSheet, ShortcutSheetButton, setShortcutSheetOpen } from "../shortcut-sheet";

vi.mock("next/navigation", () => ({ useRouter: () => ({ push: vi.fn() }), usePathname: () => "/" }));

/** UX2-23: a `?` shortcut sheet (DESIGN.md 11) with the WCAG 2.1.4 single-key switch. */
let backend: FakeBackend;
beforeEach(() => {
  backend = resetBackend({ swipeTarget: 4 });
});
afterEach(() => {
  act(() => {
    setShortcutSheetOpen(false);
    setCharacterShortcuts(true);
  });
});

describe("Shortcut sheet", () => {
  it("opens on ? and from the footer button, and lists the keyboard map", async () => {
    const user = userEvent.setup();
    renderWithProviders(
      <>
        <ShortcutSheet />
        <ShortcutSheetButton />
      </>,
    );
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    await user.keyboard("?");
    const sheet = await screen.findByRole("dialog", { name: "Keyboard shortcuts" });
    expect(sheet).toHaveTextContent("I like both");
    expect(sheet).toHaveTextContent("Open or close the Lab drawer");
    await user.keyboard("{Escape}");
    await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());
    await user.click(screen.getByRole("button", { name: "Keyboard shortcuts" }));
    expect(await screen.findByRole("dialog", { name: "Keyboard shortcuts" })).toBeInTheDocument();
  });

  it("the switch turns single-key shortcuts off; arrows keep working", async () => {
    const user = userEvent.setup();
    const { api } = sessionFor(backend);
    renderWithProviders(
      <>
        <ShortcutSheet />
        <SwipeDeck api={api} retryDelaysMs={[]} />
      </>,
    );
    await screen.findByTestId("swipe-card");
    act(() => setShortcutSheetOpen(true));
    await user.click(await screen.findByTestId("character-shortcuts-switch"));
    expect(screen.getByTestId("character-shortcuts-switch")).not.toBeChecked();
    expect(characterShortcutBlocked({ key: "b" })).toBe(true);
    expect(characterShortcutBlocked({ key: "ArrowLeft" })).toBe(false);
    expect(characterShortcutBlocked({ key: "z", metaKey: true })).toBe(false);
    await user.keyboard("{Escape}");
    await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());

    // Like one with the arrow (still on), then "u" (off) must not undo it.
    const deck = screen.getByTestId("swipe-deck");
    deck.focus();
    await user.keyboard("{ArrowRight}");
    await waitFor(() => expect(backend.log.filter((r) => r.method === "POST" && r.path.includes("/events"))).toHaveLength(1));
    await user.keyboard("u");
    await new Promise((r) => setTimeout(r, 50));
    expect(backend.log.filter((r) => r.method === "PATCH")).toHaveLength(0);
  });
});

describe("Evaluation header (UX2-23)", () => {
  it("links back to the stored session and its Lab", () => {
    const s = sessionFor(backend);
    saveSession(s.id, s.token);
    renderWithProviders(<EvalHeaderActions />);
    expect(screen.getByTestId("eval-back-to-session")).toHaveAttribute("href", `/s/${s.id}`);
    expect(screen.getByRole("link", { name: "Lab" })).toHaveAttribute("href", `/s/${s.id}/lab`);
  });

  it("shows nothing without a stored session", () => {
    renderWithProviders(<EvalHeaderActions />);
    expect(screen.queryByTestId("eval-back-to-session")).not.toBeInTheDocument();
  });
});
