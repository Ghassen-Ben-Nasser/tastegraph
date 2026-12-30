import { screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import type { PublicApi } from "@/lib/api";
import { resetBackend } from "@/test/msw/server";
import { renderWithProviders } from "@/test/render";

import { EvalView } from "../eval/eval-view";
import { LabView } from "../lab/lab-view";

vi.mock("next/navigation", () => ({ useRouter: () => ({ push: vi.fn() }), usePathname: () => "/" }));

/**
 * Lighthouse (docs/perf.md) measured CLS 0.145 on /evaluation and /s/:id/lab: both pages fetch
 * their data on the client and grow to several screens, which pushed the site footer down from
 * the bottom of the first viewport. Their <main> now reserves one viewport (min-h-dvh) from the
 * first render, so the footer starts below the fold and never shifts inside it.
 */
describe("layout-shift guard", () => {
  it("Evaluation reserves a full viewport while the report is loading", () => {
    resetBackend();
    const pending = { getEvalReport: () => new Promise(() => undefined) } as unknown as PublicApi;
    renderWithProviders(<EvalView api={pending} />);
    const main = screen.getByRole("main");
    expect(main.querySelector("[aria-busy='true']")).not.toBeNull();
    expect(main.className.split(/\s+/)).toContain("min-h-dvh");
  });

  it("Lab reserves a full viewport before the session has loaded", () => {
    resetBackend();
    renderWithProviders(<LabView sessionId="00000000-0000-4000-8000-000000000000" />);
    expect(screen.getByRole("main").className.split(/\s+/)).toContain("min-h-dvh");
  });
});
