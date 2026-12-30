import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";

import NotFound from "@/app/not-found";
import { ApiError, type CatalogMap, type Facet, type ItemSummary, type TasteProfile } from "@/lib/api";
import type { FakeBackend } from "@/test/fake-backend";
import { resetBackend } from "@/test/msw/server";
import { renderWithProviders, sessionFor } from "@/test/render";
import { seedSwipes } from "@/test/seed";

import { PairChooser } from "../pair/pair-chooser";
import { FacetCard } from "../profile/facet-card";
import { readProfile } from "../profile/use-profile";
import { ProfileBody } from "../session/profile-view";
import { PickGrid } from "../grid/pick-grid";
import { SwipeDeck } from "../deck/swipe-deck";
import { TasteMap } from "../profile/taste-map";
import { EmptyState, ErrorPanel } from "../states/error-panel";
import { SessionFullPanel } from "../states/session-full";

vi.mock("next/navigation", () => ({ useRouter: () => ({ push: vi.fn() }), usePathname: () => "/" }));

/**
 * Regressions for bugs the Phase 3 end-to-end suite found in the real browser
 * (docs/qa/phase3/e2e/README.md). Each was reproduced by a Playwright spec on the composed stack.
 */
let backend: FakeBackend;
beforeEach(() => {
  backend = resetBackend({ swipeTarget: 4 });
});

const h1s = () => screen.queryAllByRole("heading", { level: 1 });

describe("QA3-01: a panel that replaces the whole screen is the screen's <h1>", () => {
  it("ErrorPanel and EmptyState default to <h2> inside a page and take level 1 when they are the page", () => {
    const { unmount } = render(
      <>
        <ErrorPanel title="Inner error" />
        <EmptyState title="Inner empty" />
      </>,
    );
    expect(screen.getByRole("heading", { level: 2, name: "Inner error" })).toBeInTheDocument();
    expect(screen.getByRole("heading", { level: 2, name: "Inner empty" })).toBeInTheDocument();
    expect(h1s()).toHaveLength(0);
    unmount();
    render(
      <>
        <ErrorPanel level={1} title="Page error" />
        <EmptyState level={1} title="Page empty" />
      </>,
    );
    expect(screen.getByRole("heading", { level: 1, name: "Page error" })).toBeInTheDocument();
    expect(screen.getByRole("heading", { level: 1, name: "Page empty" })).toBeInTheDocument();
  });

  it("the 404 page has exactly one <h1>", () => {
    renderWithProviders(<NotFound />);
    expect(h1s()).toHaveLength(1);
    expect(h1s()[0]).toHaveTextContent("This page isn't on the wall.");
  });

  it("Stage 1, 2 and 3 load failures name the screen with an <h1>", async () => {
    backend.failNext(/^GET .*\/next$/, 503, 3);
    const { api } = sessionFor(backend);
    const { unmount } = renderWithProviders(<SwipeDeck api={api} retryDelaysMs={[]} />);
    expect(await screen.findByRole("heading", { level: 1, name: "Couldn't load the next pieces." })).toBeInTheDocument();
    unmount();
    const second = renderWithProviders(<PairChooser api={api} retryDelaysMs={[]} />);
    expect(await screen.findByRole("heading", { level: 1, name: "Couldn't load the next pair." })).toBeInTheDocument();
    second.unmount();
    renderWithProviders(<PickGrid api={api} retryDelaysMs={[]} />);
    expect(await screen.findByRole("heading", { level: 1, name: /^Couldn't load/ })).toBeInTheDocument();
  });

  it("the session-full panel is an <h1> on a stage and an <h2> inside a page", () => {
    const { unmount } = renderWithProviders(<SessionFullPanel level={1} sessionId="s1" />);
    expect(h1s()).toHaveLength(1);
    unmount();
    renderWithProviders(<SessionFullPanel sessionId="s1" />);
    expect(h1s()).toHaveLength(0);
    expect(screen.getAllByRole("heading", { level: 2 })).toHaveLength(1);
  });
});

describe("QA3-02: the taste map's list view scrolls by keyboard", () => {
  it("the scroll box is a named, focusable region (axe scrollable-region-focusable)", async () => {
    const map = backend.getCatalogMap().body as CatalogMap;
    const it0 = backend.items[0]!;
    const known = new Map<string, ItemSummary>([[it0.id, it0]]);
    const user = userEvent.setup();
    renderWithProviders(<TasteMap map={map} reactions={[{ item_id: it0.id, reaction: "liked" }]} facets={[]} known={known} />);
    await user.click(screen.getByTestId("map-list-toggle"));
    const region = screen.getByRole("region", { name: "Pieces you reacted to" });
    expect(region).toHaveAttribute("tabindex", "0");
    expect(region).toContainElement(screen.getByTestId("map-list"));
    region.focus();
    expect(region).toHaveFocus();
  });
});

describe("QA3-03: the Mute toggle's accessible name contains its visible text", () => {
  const facet: Facet = {
    id: "f1",
    label: "warm oak",
    label_candidates: [],
    weight: 0.6,
    confidence: 0.7,
    supporting_interactions: 9,
    representative_items: [],
    muted: false,
    boost: 1,
    region: { x: 0, y: 0, radius: 0.2 },
  };
  const noop = () => undefined;

  it.each([
    [false, "Mute"],
    [true, "Muted"],
  ])("muted=%s shows %s and is named with it (WCAG 2.5.3, axe label-content-name-mismatch)", (muted, word) => {
    render(<FacetCard facet={{ ...facet, muted }} index={0} onMute={noop} onBoost={noop} onRemoveItem={noop} />);
    const toggle = screen.getByTestId("mute-facet");
    expect(toggle).toHaveTextContent(new RegExp(`^${word}$`));
    expect(toggle).toHaveAccessibleName(`${word} warm oak`);
    expect(toggle).toHaveAttribute("aria-pressed", String(muted));
  });
});

describe("QA3-04: the profile waits out a busy API instead of failing at once", () => {
  it("readProfile retries a 429 after Retry-After and a 503, then gives up on the third refusal", async () => {
    const waits: number[] = [];
    const wait = (ms: number) => {
      waits.push(ms);
      return Promise.resolve();
    };
    const profile = { facets: [] } as unknown as TasteProfile;
    const getProfile = vi
      .fn<() => Promise<TasteProfile>>()
      .mockRejectedValueOnce(new ApiError("rate-limited", 429, null, 2))
      .mockRejectedValueOnce(new ApiError("server", 503, null, null))
      .mockResolvedValueOnce(profile);
    await expect(readProfile({ getProfile }, wait)).resolves.toBe(profile);
    expect(waits).toEqual([2000, 1000]);

    const refused = vi.fn<() => Promise<TasteProfile>>().mockRejectedValue(new ApiError("rate-limited", 429, null, 1));
    await expect(readProfile({ getProfile: refused }, wait)).rejects.toMatchObject({ kind: "rate-limited" });
    expect(refused).toHaveBeenCalledTimes(3);
  });

  it("a validation or gone error is not retried", async () => {
    const gone = vi.fn<() => Promise<TasteProfile>>().mockRejectedValue(new ApiError("not-found", 404, null, null));
    await expect(readProfile({ getProfile: gone }, () => Promise.resolve())).rejects.toMatchObject({ kind: "not-found" });
    expect(gone).toHaveBeenCalledTimes(1);
  });

  it("the profile page opens after one rate-limited read (no error panel)", async () => {
    const { api, id } = sessionFor(backend);
    await seedSwipes(api, [
      [backend.items[0]!.id, "like"],
      [backend.items[1]!.id, "like"],
    ]);
    backend.failNext(/^GET .*\/profile$/, 429, 1);
    renderWithProviders(
      <ProfileBody api={api} sessionId={id} mapLoader={() => Promise.resolve(backend.getCatalogMap().body as CatalogMap)} retryDelaysMs={[]} />,
    );
    expect(await screen.findByRole("heading", { level: 1, name: "Your taste, so far" }, { timeout: 4000 })).toBeInTheDocument();
    expect(screen.queryByText("Couldn't load your profile.")).not.toBeInTheDocument();
  });
});
