import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { SummaryTable } from "../state-summary";

/**
 * Second fixer pass (clean-clone gate, UX2-01 / UX2-14 on a 412 px phone): a 7-character score
 * deep inside the strategy diagnostics ("0.07534" in a nested facet table) widened the Lab page
 * by 3 px in 2 of 6 seeded sessions. Numbers may now break anywhere, so they never set a
 * min-content width wider than their column. jsdom has no layout, so this pins the class; the
 * Playwright UX2-01 check on the real stack is the behavioural test.
 */
describe("Lab diagnostics table", () => {
  it("lets every number wrap instead of widening the page", () => {
    render(<SummaryTable data={{ facets: [{ weight: 0.07534, scores: [0.12345, 0.5] }], evidence: 12 }} />);
    for (const text of ["0.07534", "12"]) {
      expect(screen.getByText(text)).toHaveClass("wrap-anywhere");
    }
    for (const el of screen.getAllByText(/^0\.(1235|5)$/)) {
      expect(el).toHaveClass("wrap-anywhere");
    }
  });
});
