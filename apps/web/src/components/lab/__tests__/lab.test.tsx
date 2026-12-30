import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";

import type { FakeBackend } from "@/test/fake-backend";
import { resetBackend } from "@/test/msw/server";
import { renderWithProviders, sessionFor } from "@/test/render";
import { seedSwipes } from "@/test/seed";

import { formatNumber, fromLabComparison, humanKey, summariseValue } from "../lab-data";
import { LabBody } from "../lab-view";
import { StrategySwitcher } from "../strategy-switcher";

vi.mock("next/navigation", () => ({ useRouter: () => ({ push: vi.fn() }), usePathname: () => "/" }));

let backend: FakeBackend;
beforeEach(() => {
  backend = resetBackend();
});

async function setup(timeout = 1000) {
  const { api, id } = sessionFor(backend);
  await seedSwipes(api, [
    [backend.items[0]!.id, "like"],
    [backend.items[6]!.id, "like"],
    [backend.items[1]!.id, "dislike"],
  ]);
  const user = userEvent.setup();
  renderWithProviders(<LabBody api={api} sessionId={id} />);
  await screen.findByTestId("strategy-switcher", {}, { timeout });
  return { api, id, user };
}

describe("Lab", () => {
  it("P5V-02: a 429 on the drawer's first reads is waited out and the body still shows", async () => {
    const { api, id } = sessionFor(backend);
    backend.failNext(/^GET .*\/lab$/, 429, 1);
    backend.failNext(/^GET .*\/recommendations/, 429, 1);
    const waits: number[] = [];
    const wait = (ms: number) => {
      waits.push(ms);
      return Promise.resolve();
    };
    renderWithProviders(<LabBody api={api} sessionId={id} busyWait={wait} />);
    expect(await screen.findByTestId("strategy-switcher")).toBeInTheDocument();
    expect(waits).toEqual([1000, 1000]);
    await waitFor(() => expect(screen.getAllByTestId("comparison")).toHaveLength(6));
  });

  it("focuses the title and explains the active strategy in plain language", async () => {
    await setup();
    expect(screen.getByRole("heading", { name: "Lab" })).toHaveFocus();
    expect(screen.getByRole("radio", { name: "A: Rocchio + MMR" })).toHaveAttribute("aria-checked", "true");
    expect(screen.getByTestId("active-explainer").textContent?.length).toBeGreaterThan(40);
    expect(screen.getByTestId("raw-state")).toHaveTextContent('"evidence_events": 3');
  });

  it("shows every strategy's list for the same events, the active one first, with overlap", async () => {
    await setup();
    const columns = await waitFor(() => {
      const c = screen.getAllByTestId("comparison");
      expect(c).toHaveLength(6);
      return c;
    });
    expect(columns[0]).toHaveAttribute("data-strategy", "rocchio_mmr");
    expect(within(columns[0]!).getByText("active")).toBeInTheDocument();
    expect(within(columns[0]!).getByTestId("comparison-stats")).not.toHaveTextContent("overlap");
    expect(within(columns[1]!).getByTestId("comparison-stats")).toHaveTextContent(/overlap \d+%/);
    const post = backend.log.find((r) => r.method === "POST" && r.path.endsWith("/lab"));
    expect(post?.body).toMatchObject({ n: 8, diversity: 0.3 });
  });

  it("switching asks first, then PUTs the strategy and reports the replay", async () => {
    const { id, user } = await setup();
    await user.click(screen.getByRole("radio", { name: "B: Bayesian pairwise" }));
    const dialog = screen.getByRole("alertdialog");
    expect(dialog).toHaveTextContent(
      // COR-06: A and B share their facet, so edits carry over (the old copy said they did not).
      "Switch to B: Bayesian pairwise? Your reactions are kept and replayed into the new model. Facet edits (boost, mute) carry over: B: Bayesian pairwise uses the same facets as A: Rocchio + MMR.",
    );
    expect(within(dialog).getByRole("button", { name: "Switch" })).toHaveFocus();
    await user.click(within(dialog).getByRole("button", { name: "Switch" }));
    await waitFor(() => expect(backend.log.some((r) => r.method === "PUT")).toBe(true));
    expect(backend.log.find((r) => r.method === "PUT")?.body).toEqual({ strategy: "bayes_bt" });
    await waitFor(() => expect(screen.getByRole("radio", { name: "B: Bayesian pairwise" })).toHaveAttribute("aria-checked", "true"));
    expect(await screen.findByText(/^Switched to B: Bayesian pairwise\. Replayed \d+ logged events \(reactions, edits and served pages\)\.$/)).toBeInTheDocument();
    expect(backend.session(id)!.strategy).toBe("bayes_bt");
  });

  it("waits out a busy Lab (429 / 503) and still shows the comparison (SEC-P2-01)", async () => {
    backend.failNext(/^POST .*\/lab$/, 503, 1);
    await setup(4000);
    await waitFor(() => expect(screen.getAllByTestId("comparison")).toHaveLength(6), { timeout: 4000 });
    expect(backend.log.filter((r) => r.method === "POST" && r.path.endsWith("/lab"))).toHaveLength(2);
  });

  it("names the busy Lab when a switch is rate-limited", async () => {
    const { user } = await setup();
    backend.failNext(/^PUT .*\/strategy$/, 429, 1);
    await user.click(screen.getByRole("radio", { name: "B: Bayesian pairwise" }));
    await user.click(within(screen.getByRole("alertdialog")).getByRole("button", { name: "Switch" }));
    expect(await screen.findByText(/The Lab is busy; wait 1 second and try again\./)).toBeInTheDocument();
  });

  it("cancel leaves the strategy alone", async () => {
    const { user } = await setup();
    await user.click(screen.getByRole("radio", { name: "C: Multi-facet" }));
    await user.click(screen.getByRole("button", { name: "Cancel" }));
    expect(screen.queryByRole("alertdialog")).not.toBeInTheDocument();
    expect(backend.log.some((r) => r.method === "PUT")).toBe(false);
  });
});

describe("StrategySwitcher", () => {
  it("moves between strategies with arrow keys (roving focus)", async () => {
    const user = userEvent.setup();
    const onSwitch = vi.fn();
    renderWithProviders(<StrategySwitcher active="rocchio_mmr" available={["rocchio_mmr", "bayes_bt", "multifacet"]} onSwitch={onSwitch} />);
    screen.getByRole("radio", { name: "A: Rocchio + MMR" }).focus();
    await user.keyboard("{ArrowRight}");
    expect(screen.getByRole("radio", { name: "B: Bayesian pairwise" })).toHaveFocus();
    expect(onSwitch).not.toHaveBeenCalled();
  });
});

describe("lab data helpers", () => {
  it("orders comparisons active first, then by the fixed strategy order", () => {
    const result = (strategy: string, active = false) => ({
      strategy: strategy as never,
      active,
      items: [],
      overlap_with_active: 0.5,
      replayed_events: 2,
      replay_ms: 1,
      recommend_ms: 2,
      cached: false,
      state_summary: {},
    });
    const out = fromLabComparison({
      session_id: "s",
      active_strategy: "multifacet",
      event_count: 2,
      n: 12,
      diversity: 0.3,
      results: [result("hybrid"), result("random"), result("multifacet", true)],
    });
    expect(out.map((c) => c.strategy)).toEqual(["multifacet", "random", "hybrid"]);
    expect(out[0]!.overlap).toBeNull();
    expect(out[1]!.overlap).toBe(0.5);
  });

  it("formats keys, numbers and long vectors for humans", () => {
    expect(humanKey("posterior_trace")).toBe("Posterior trace");
    expect(formatNumber(1234.5)).toMatch(/1,23[45]/);
    expect(formatNumber(0.12345)).toBe("0.1235");
    const summary = summariseValue(Array.from({ length: 64 }, (_, i) => i / 64));
    expect(JSON.stringify(summary).length).toBeLessThan(200);
  });
});
