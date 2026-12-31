/** The broken-image placeholder keeps a wrapping control's visible label inside its name. */
import { fireEvent, screen } from "@testing-library/react";
import { beforeEach, describe, expect, it } from "vitest";

import type { FakeBackend } from "@/test/fake-backend";
import { resetBackend } from "@/test/msw/server";
import { renderWithProviders } from "@/test/render";

import { Plinth } from "../plinth";

let backend: FakeBackend;
beforeEach(() => {
  backend = resetBackend({ swipeTarget: 10 });
});

function breakImage(container: HTMLElement) {
  const img = container.querySelector("picture img");
  expect(img).not.toBeNull();
  fireEvent.error(img!);
}

describe("Plinth when the image fails to load", () => {
  it("names the placeholder 'Image unavailable: <title>' and shows only the title as text", () => {
    const item = backend.items[0]!;
    const { container } = renderWithProviders(
      <button type="button" aria-label={`Prefer: ${item.title}`}>
        <Plinth item={item} sizes="200px" objectClassName="opacity-60" />
      </button>,
    );
    breakImage(container);
    const placeholder = screen.getByTestId("plinth-unavailable");
    expect(placeholder).toHaveAttribute("role", "img");
    expect(placeholder).toHaveAttribute("aria-label", `Image unavailable: ${item.title}`);
    // Visible text is the title alone, which "Prefer: <title>" contains (label-content-name-mismatch).
    expect(placeholder.textContent).toBe(item.title);
    expect(screen.getByRole("button", { name: `Prefer: ${item.title}` })).toBeInTheDocument();
    // The photo's dimming class is not applied to the placeholder (AA contrast).
    expect(screen.getByTestId("plinth-object")).not.toHaveClass("opacity-60");
  });

  it("stays hidden from assistive tech and wordless when decorative", () => {
    const item = backend.items[0]!;
    const { container } = renderWithProviders(<Plinth item={item} sizes="200px" decorative />);
    breakImage(container);
    const placeholder = screen.getByTestId("plinth-unavailable");
    expect(placeholder).toHaveAttribute("aria-hidden", "true");
    expect(placeholder).not.toHaveAttribute("role");
    expect(placeholder.textContent).toBe("");
  });
});
