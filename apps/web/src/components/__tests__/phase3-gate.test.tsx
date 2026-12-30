import { render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";

import type { CatalogMap, Facet, LabState } from "@/lib/api";
import type { FakeBackend } from "@/test/fake-backend";
import { resetBackend } from "@/test/msw/server";
import { renderWithProviders, sessionFor } from "@/test/render";
import { seedSwipes } from "@/test/seed";

import { LatencyPanel } from "../lab/latency-panel";
import { FacetCard } from "../profile/facet-card";
import { RecsStrip } from "../profile/recs-strip";
import { ProfileBody } from "../session/profile-view";

vi.mock("next/navigation", () => ({ useRouter: () => ({ push: vi.fn() }), usePathname: () => "/" }));

/** Regressions for the Phase 3 exploratory-QA findings fixed at the gate (phase3-findings.md). */
let backend: FakeBackend;
beforeEach(() => {
  backend = resetBackend({ swipeTarget: 4 });
});

describe("QA3: a Lab strategy switch refreshes the profile page", () => {
  it("refetches the profile and the recommendation strip after a switch", async () => {
    const { api, id } = sessionFor(backend);
    await seedSwipes(api, [
      [backend.items[0]!.id, "like"],
      [backend.items[1]!.id, "like"],
      [backend.items[2]!.id, "like"],
    ]);
    const profile = vi.spyOn(api, "getProfile");
    const recs = vi.spyOn(api, "getRecommendations");
    renderWithProviders(
      <ProfileBody api={api} sessionId={id} mapLoader={() => Promise.resolve(backend.getCatalogMap().body as CatalogMap)} retryDelaysMs={[]} />,
    );
    await screen.findByRole("heading", { level: 1, name: "Your taste, so far" }, { timeout: 4000 });
    await waitFor(() => expect(recs).toHaveBeenCalled());
    const before = { profile: profile.mock.calls.length, recs: recs.mock.calls.length };
    await api.setStrategy("bayes_bt");
    await waitFor(() => expect(profile.mock.calls.length).toBeGreaterThan(before.profile));
    await waitFor(() => expect(recs.mock.calls.length).toBeGreaterThan(before.recs));
  });
});

const facet = (over: Partial<Facet> = {}): Facet => ({
  id: "f0",
  label: "warm walnut",
  label_candidates: [],
  weight: 1,
  confidence: 0.6,
  supporting_interactions: 12,
  representative_items: [],
  muted: false,
  boost: 1,
  region: { x: 0, y: 0, radius: 0.2 },
  ...over,
});

describe("QA3: a lone facet", () => {
  const noop = () => {};
  it("does not claim to hold most of the likes, and explains its boost", () => {
    render(<FacetCard facet={facet()} index={0} only onMute={noop} onBoost={noop} onRemoveItem={noop} />);
    expect(screen.getByTestId("facet-share")).toHaveTextContent("Your only look so far");
    expect(screen.queryByText(/Holds most of your likes/)).not.toBeInTheDocument();
    expect(screen.getByTestId("boost-note")).toHaveTextContent("a boost trades wildcard slots for pieces from it");
  });

  it("keeps the share bar when there are several facets", () => {
    render(<FacetCard facet={facet({ weight: 0.7 })} index={0} onMute={noop} onBoost={noop} onRemoveItem={noop} />);
    expect(screen.getByTestId("facet-share")).toHaveTextContent("Holds most of your likes");
    expect(screen.queryByTestId("boost-note")).not.toBeInTheDocument();
  });
});

describe("QA3: muting every facet does not empty the strip", () => {
  it("shows the wildcards with a note", async () => {
    const { api } = sessionFor(backend);
    await seedSwipes(api, [
      [backend.items[0]!.id, "like"],
      [backend.items[1]!.id, "like"],
    ]);
    renderWithProviders(<RecsStrip api={api} revision={0} allMuted href="/x" />);
    expect(screen.getByTestId("all-muted-note")).toHaveTextContent("these are wildcards from your overall taste");
    expect(await screen.findByRole("list", { name: "Top recommendations" })).toBeInTheDocument();
  });
});

describe("QA3: the Lab latency curve follows the active strategy", () => {
  it("draws no samples of an earlier strategy next to n = 0", () => {
    const lab = {
      strategy: "bayes_bt",
      latency_by_call: {},
      recent_latencies: [
        { call: "recommend", strategy: "hybrid", ms: 5, ts: "2026-12-30T00:00:00Z" },
        { call: "recommend", strategy: "hybrid", ms: 6, ts: "2026-12-30T00:00:01Z" },
      ],
    } as unknown as LabState;
    render(<LatencyPanel lab={lab} />);
    expect(screen.queryAllByRole("img", { name: /recent samples$/ })).toHaveLength(0);
    expect(screen.getAllByText("no samples").length).toBe(3);
  });
});

describe("QA3 / P3-INT-07: the Hybrid explainer says what v2 does", () => {
  it("makes no 'strongest' claim and names the blend and the evaluation result", async () => {
    const { strategyMeta } = await import("@/lib/strategies");
    const text = strategyMeta("hybrid").explainer;
    expect(text).not.toMatch(/strongest/i);
    expect(text).toContain("blended half and half");
    expect(text).toContain("Hybrid is the default by the rule fixed before the Phase 5 evaluation");
    expect(text).not.toContain("B is the default");
  });
});
