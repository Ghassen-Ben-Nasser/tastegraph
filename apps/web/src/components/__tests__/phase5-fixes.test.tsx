import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";

import type { Facet, ItemSummary, LabState, Selection } from "@/lib/api";
import { saveSession } from "@/lib/session-store";
import type { FakeBackend } from "@/test/fake-backend";
import { resetBackend } from "@/test/msw/server";
import { renderWithProviders, sessionFor } from "@/test/render";
import { seedSwipes } from "@/test/seed";

import nextConfig, { SECURITY_HEADERS } from "../../../next.config";
import { LandingHeaderActions } from "../landing/resume-link";
import { LastSelection, reasoningText, scoreCaption } from "../lab/last-selection";
import { LatencyPanel } from "../lab/latency-panel";
import { LabBody } from "../lab/lab-view";
import { facetEditsNote } from "../lab/strategy-switcher";
import { FacetCard } from "../profile/facet-card";
import { RecommendationCard } from "../recs/recommendation-card";
import { SessionNav } from "../session/session-nav";
import { SiteFooter } from "../site-footer";

vi.mock("next/navigation", () => ({ useRouter: () => ({ push: vi.fn() }), usePathname: () => "/" }));

/** Phase 5 regressions for the web-owned findings in docs/review/findings.md. */
let backend: FakeBackend;
beforeEach(() => {
  backend = resetBackend();
  window.localStorage.clear();
});

describe("COR-03 (web): the Lab compares after the active page is served", () => {
  it("does not send the compare request until GET /recommendations has answered", async () => {
    const { api, id } = sessionFor(backend);
    await seedSwipes(api, [[backend.items[0]!.id, "like"]]);
    let release!: () => void;
    const gate = new Promise<void>((r) => (release = r));
    const realRecs = api.getRecommendations.bind(api);
    vi.spyOn(api, "getRecommendations").mockImplementation(async (n, d) => {
      await gate;
      return realRecs(n, d);
    });
    const compare = vi.spyOn(api, "compareStrategies");
    renderWithProviders(<LabBody api={api} sessionId={id} />);
    await waitFor(() => expect(api.getRecommendations).toHaveBeenCalled());
    await new Promise((r) => setTimeout(r, 50));
    expect(compare).not.toHaveBeenCalled();
    release();
    await waitFor(() => expect(compare).toHaveBeenCalled());
    await screen.findByTestId("strategy-switcher");
  });
});

describe("COR-06: the switch dialog says when facet edits carry over", () => {
  it("names shared facets and says when edits have no effect", () => {
    expect(facetEditsNote("rocchio_mmr", "bayes_bt")).toBe(
      "Facet edits (boost, mute) carry over: B: Bayesian pairwise uses the same facets as A: Rocchio + MMR.",
    );
    expect(facetEditsNote("multifacet", "hybrid")).toContain("carry over: Hybrid uses the same facets as C: Multi-facet");
    expect(facetEditsNote("bayes_bt", "multifacet")).toContain("are kept, but they only take effect in a model with the same facets");
    expect(facetEditsNote("hybrid", "random")).toContain("here they have no effect");
    for (const [a, b] of [["rocchio_mmr", "bayes_bt"], ["multifacet", "hybrid"]] as const) {
      expect(facetEditsNote(a, b)).not.toContain("do not carry over");
    }
  });
});

const item = (id: string): ItemSummary => ({
  id,
  title: `Piece ${id}`,
  category: "chair",
  image: { url: `/images/${id}.jpg`, width: 10, height: 10, alt: `Piece ${id}`, variants: [] },
});
const facet = (over: Partial<Facet> = {}): Facet => ({
  id: "f0",
  label: "warm walnut",
  label_candidates: [],
  weight: 1,
  confidence: 0.6,
  supporting_interactions: 23,
  representative_items: ["a", "b", "c", "d"].map(item),
  muted: false,
  boost: 1,
  region: null,
  ...over,
});
const noop = () => {};

describe("UX4-07: on touch the remove control sits under the thumbnail, never over it", () => {
  it("is an in-flow, full-width, 44 px row on coarse pointers, with a visible word", () => {
    render(<FacetCard facet={facet()} index={0} onMute={noop} onBoost={noop} onRemoveItem={noop} />);
    const buttons = screen.getAllByTestId("remove-item");
    expect(buttons).toHaveLength(4);
    for (const b of buttons) {
      const coarse = b.className.split(/\s+/).filter((c) => c.startsWith("[@media(pointer:coarse)]:"));
      // Not absolutely positioned over the plinth on touch; a 44 px (h-11) target across the column.
      expect(coarse).toEqual(expect.arrayContaining(["[@media(pointer:coarse)]:static", "[@media(pointer:coarse)]:h-11", "[@media(pointer:coarse)]:w-full"]));
      expect(coarse.some((c) => /size-(8|6)$/.test(c))).toBe(false);
      // It follows the plinth in the flow, so it cannot cover it.
      expect(b.previousElementSibling?.getAttribute("data-testid")).toBe("plinth");
      expect(within(b).getByText("Remove")).toHaveClass("[@media(pointer:coarse)]:inline");
      expect(b).toHaveAccessibleName(/^Remove from profile: Piece /);
    }
  });
});

describe("UX4-05: support counts are interactions, not picks", () => {
  it("reads 'based on 23 interactions'", () => {
    render(<FacetCard facet={facet()} index={0} onMute={noop} onBoost={noop} onRemoveItem={noop} />);
    expect(screen.getByTestId("facet-confidence")).toHaveTextContent("based on 23 interactions");
    expect(screen.getByTestId("facet-confidence")).not.toHaveTextContent("picks");
  });
});

describe("UX4-09: Lab 'Why these items'", () => {
  const selection = (mode: Selection["mode"], strategy: Selection["strategy"]): Selection => ({
    selection_id: "s",
    mode,
    k: 2,
    strategy,
    state_version: 3,
    latency_ms: 4,
    served_seq: 1,
    progress: { stage: 3, mode, completed: 0, target: 1, stage_complete: false } as unknown as Selection["progress"],
    items: [
      { item: item("a"), slot: "explore", reasoning: "explore: most uncertain under the posterior", score: 0.42, facet_id: null },
      { item: item("b"), slot: "exploit", reasoning: "Exploit: Thompson draw (tau=1.00); posterior P(like) 0.61", score: 0.61, facet_id: "f0" },
    ] as unknown as Selection["items"],
  });

  it("does not repeat the slot word", () => {
    render(<LastSelection selection={selection("grid", "bayes_bt")} />);
    const rows = within(screen.getByTestId("lab-reasoning")).getAllByRole("listitem");
    expect(rows[0]).toHaveTextContent("explore: most uncertain under the posterior");
    expect(rows[0]).not.toHaveTextContent("explore: explore:");
    expect(rows[1]).toHaveTextContent("exploit, facet f0: Thompson draw");
    expect(reasoningText("explore", "exploration of a new area")).toBe("exploration of a new area");
  });

  it("captions the score by mode: information gain for B's pairs, P(like) for its grids", () => {
    render(<LastSelection selection={selection("grid", "bayes_bt")} />);
    expect(screen.getByTestId("lab-score-caption")).toHaveTextContent("posterior P(like) (B)");
    expect(scoreCaption("bayes_bt", "pair")).toBe("expected information gain of the pair (B)");
    expect(scoreCaption("bayes_bt", "swipe")).toBe("posterior P(like) (B)");
    expect(scoreCaption("multifacet", "pair")).toBe("expected information gain of the pair (C)");
    expect(scoreCaption("random", "grid")).toBe("the strategy's own selection score");
  });
});

describe("UX4-12: the latency table fits the 440 px drawer", () => {
  it("uses fixed columns, unbroken numbers and 2 significant digits", () => {
    const lab = {
      strategy: "bayes_bt",
      latency_by_call: { select_next: { p50_ms: 13.71, p95_ms: 197.4, count: 12 }, update: { p50_ms: 0.3045, p95_ms: 0.6561, count: 30 } },
      recent_latencies: [],
    } as unknown as LabState;
    render(<LatencyPanel lab={lab} />);
    const table = screen.getByTestId("latency-table");
    expect(table).toHaveClass("table-fixed");
    expect(table.querySelectorAll("col")).toHaveLength(5);
    const p50 = screen.getAllByTestId("latency-p50");
    expect(p50.map((c) => c.textContent)).toEqual(["14", "0.3", "–"]);
    for (const c of p50) expect(c).toHaveClass("whitespace-nowrap");
    expect(within(table).getByRole("columnheader", { name: "p95 ms" })).toBeInTheDocument();
  });
});

describe("UX4-11: landing header offers Lab and Evaluation", () => {
  it("always links the Evaluation page; Resume and Lab appear with a stored session", async () => {
    const first = render(<LandingHeaderActions />);
    expect(screen.getByRole("link", { name: "Evaluation" })).toHaveAttribute("href", "/evaluation");
    expect(screen.queryByRole("link", { name: "Lab" })).not.toBeInTheDocument();
    first.unmount();
    const { id, token } = sessionFor(backend);
    saveSession(id, token);
    render(<LandingHeaderActions />);
    expect(await screen.findByRole("link", { name: "Lab" })).toHaveAttribute("href", `/s/${id}/lab`);
    expect(screen.getByRole("link", { name: "Resume" })).toHaveClass("whitespace-nowrap");
    // QA3-X15: 44 px tap areas (an invisible ::after 12 px above and below) without moving the header.
    for (const l of screen.getAllByRole("link")) expect(l).toHaveClass("after:-inset-y-3", "relative");
  });
});

describe("SEC-P4-06: Permissions-Policy", () => {
  it("switches off camera, microphone, geolocation and the other unused features on every route", async () => {
    const rules = await nextConfig.headers!();
    expect(rules[0]!.headers).toBe(SECURITY_HEADERS);
    const policy = SECURITY_HEADERS.find((h) => h.key === "Permissions-Policy")?.value ?? "";
    for (const f of ["camera=()", "microphone=()", "geolocation=()", "payment=()", "browsing-topics=()"]) expect(policy).toContain(f);
  });
});

describe("QA3-X13: 'Why this?' opens above the card's actions", () => {
  it("places the popover on the top side of its trigger", async () => {
    const { api } = sessionFor(backend);
    const user = userEvent.setup();
    renderWithProviders(
      <RecommendationCard
        rec={{ rank: 1, item: backend.items[6]!, score: 0.9, slot: "exploit", facet_id: null, reasoning: "Close to pieces you liked.", because_item_ids: [] }}
        api={api}
      />,
    );
    await user.click(screen.getByRole("button", { name: "Why this?" }));
    const dialog = await screen.findByRole("dialog");
    expect(dialog.closest("[data-side]") ?? dialog).toHaveAttribute("data-side", "top");
  });
});

describe("QA3-X15: 44 px tap targets on touch", () => {
  it("header, footer and 'Why this?' controls get a 44 px hit area", () => {
    const { id, api } = sessionFor(backend);
    renderWithProviders(
      <>
        <SessionNav sessionId={id} />
        <SiteFooter />
        <RecommendationCard
          rec={{ rank: 1, item: backend.items[6]!, score: 0.9, slot: "exploit", facet_id: null, reasoning: "r", because_item_ids: [] }}
          api={api}
        />
      </>,
    );
    const nav = screen.getByRole("navigation", { name: "Session" });
    for (const el of [...within(nav).getAllByRole("link"), within(nav).getByRole("button", { name: "Lab" })]) {
      expect(el).toHaveClass("relative", "after:absolute", "after:-inset-y-3");
    }
    const footer = screen.getByRole("contentinfo");
    for (const el of [...within(footer).getAllByRole("link"), within(footer).getByRole("button", { name: "Keyboard shortcuts" })]) {
      expect(el).toHaveClass("after:-inset-y-3");
    }
    expect(screen.getByRole("button", { name: "Why this?" })).toHaveClass("[@media(pointer:coarse)]:min-h-11");
  });
});
