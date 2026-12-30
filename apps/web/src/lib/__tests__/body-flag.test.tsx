import { readFileSync, readdirSync } from "node:fs";
import path from "node:path";

import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";

import { SkipLink } from "@/components/skip-link";

import { useBodyFlag } from "../body-flag";

function Flagger({ name }: { name: string }) {
  useBodyFlag(name);
  return null;
}

describe("useBodyFlag", () => {
  it("marks body while mounted, counted across instances", () => {
    const a = render(<Flagger name="lab-page" />);
    const b = render(<Flagger name="lab-page" />);
    expect(document.body).toHaveAttribute("data-lab-page");
    a.unmount();
    expect(document.body).toHaveAttribute("data-lab-page");
    b.unmount();
    expect(document.body).not.toHaveAttribute("data-lab-page");
  });
});

describe("SkipLink", () => {
  it("focuses the visible main, not a hidden route's copy", async () => {
    render(
      <>
        <SkipLink />
        <main style={{ display: "none" }} data-testid="hidden" />
        <main data-testid="shown" />
      </>,
    );
    // jsdom has no layout: give the visible main a client rect.
    const shown = screen.getByTestId("shown");
    shown.getClientRects = () => [{}] as unknown as DOMRectList;
    screen.getByTestId("hidden").getClientRects = () => [] as unknown as DOMRectList;
    shown.scrollIntoView = () => undefined;
    await userEvent.setup().click(screen.getByRole("link", { name: "Skip to content" }));
    expect(shown).toHaveFocus();
  });

  it("UX2-19: no route renders its own id=\"main\" (the root layout owns the only one)", () => {
    const root = path.resolve(__dirname, "../..");
    const offenders: string[] = [];
    const walk = (dir: string) => {
      for (const entry of readdirSync(dir, { withFileTypes: true })) {
        const full = path.join(dir, entry.name);
        if (entry.isDirectory()) {
          if (entry.name !== "__tests__" && entry.name !== "test") walk(full);
        } else if (/\.tsx$/.test(entry.name) && /<main[^>]*\sid="main"/.test(readFileSync(full, "utf8"))) {
          offenders.push(path.relative(root, full));
        }
      }
    };
    walk(root);
    expect(offenders).toEqual([]);
    expect(readFileSync(path.join(root, "app/layout.tsx"), "utf8")).toMatch(/<div id="main"/);
  });
});
