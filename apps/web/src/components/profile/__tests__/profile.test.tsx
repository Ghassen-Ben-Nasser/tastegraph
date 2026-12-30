import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it } from "vitest";

import type { CatalogMap } from "@/lib/api";
import type { FakeBackend } from "@/test/fake-backend";
import { resetBackend } from "@/test/msw/server";
import { renderWithProviders, sessionFor } from "@/test/render";
import { seedSwipes } from "@/test/seed";

import { ProfileBody } from "../../session/profile-view";
import { applyLocal } from "../use-profile";
import { boostFactor, nearestBoost } from "../facet-card";

let backend: FakeBackend;
beforeEach(() => {
  backend = resetBackend();
});

const patches = () => backend.log.filter((r) => r.method === "PATCH");
const mapLoader = () => Promise.resolve(backend.getCatalogMap().body as CatalogMap);

/** Two chairs (0, 6) and two tables (1, 7) liked, one sofa passed: two facets. */
async function setup() {
  const { api, id } = sessionFor(backend);
  const it = backend.items;
  await seedSwipes(api, [
    [it[0]!.id, "like"],
    [it[6]!.id, "like"],
    [it[1]!.id, "like"],
    [it[7]!.id, "like"],
    [it[12]!.id, "like"],
    [it[2]!.id, "dislike"],
  ]);
  const user = userEvent.setup();
  renderWithProviders(<ProfileBody api={api} sessionId={id} mapLoader={mapLoader} retryDelaysMs={[]} />);
  await waitFor(() => expect(screen.getAllByTestId("facet-card")).toHaveLength(2));
  return { api, id, user };
}

const card = (label: string) => screen.getAllByTestId("facet-card").find((c) => c.textContent?.includes(label))!;

describe("Taste profile", () => {
  it("titles the page, focuses it, and shows hedged facets with confidence in words", async () => {
    await setup();
    expect(screen.getByRole("heading", { name: "Your taste, so far" })).toHaveFocus();
    expect(screen.getByText(/Built from 6 reactions/)).toBeInTheDocument();
    const chairs = card("curved wood seating");
    expect(within(chairs).getByTestId("facet-confidence")).toHaveTextContent(/based on 3 interactions/);
    expect(within(chairs).getAllByTestId("remove-item")).toHaveLength(3);
    expect(screen.getByTestId("hedge")).toBeInTheDocument();
  });

  it("mutes a facet optimistically, sends one PATCH, and undo restores it", async () => {
    const { user } = await setup();
    const mute = within(card("curved wood seating")).getByTestId("mute-facet");
    await user.click(mute);
    expect(mute).toHaveAttribute("aria-pressed", "true");
    await waitFor(() => expect(patches()).toHaveLength(1));
    expect(patches()[0]!.body).toEqual({ edits: [{ kind: "mute_facet", facet_id: "f-chair" }] });
    expect(within(card("curved wood seating")).getByTestId("muted-note")).toBeInTheDocument();

    const undo = screen.getByTestId("profile-undo");
    await waitFor(() => expect(undo).toHaveAccessibleName(/Undo: muted curved wood seating/));
    await user.click(undo);
    await waitFor(() => expect(within(card("curved wood seating")).getByTestId("mute-facet")).toHaveAttribute("aria-pressed", "false"));
    expect(patches()[1]!.body).toMatchObject({ edits: [{ kind: "undo" }] });
  });

  it("rolls a failed mute back and says so", async () => {
    const { user } = await setup();
    backend.failNext(/^PATCH /, 503);
    const mute = within(card("low, round tables")).getByTestId("mute-facet");
    await user.click(mute);
    await waitFor(() => expect(patches()).toHaveLength(1));
    await waitFor(() => expect(within(card("low, round tables")).getByTestId("mute-facet")).toHaveAttribute("aria-pressed", "false"));
    expect((await screen.findAllByText(/didn't save/)).length).toBeGreaterThan(0);
  });

  it("boosts with a factor relative to the current boost", async () => {
    const { user } = await setup();
    const group = within(card("curved wood seating")).getByRole("radiogroup");
    await user.click(within(group).getByRole("radio", { name: "Boost ×2" }));
    await waitFor(() => expect(patches()).toHaveLength(1));
    expect(patches()[0]!.body).toEqual({ edits: [{ kind: "boost_facet", facet_id: "f-chair", factor: 2 }] });
    await waitFor(() => expect(within(group).getByRole("radio", { name: "Boost ×2" })).toHaveAttribute("aria-checked", "true"));
    await user.click(within(group).getByRole("radio", { name: "Boost ×1.5" }));
    await waitFor(() => expect(patches()).toHaveLength(2));
    expect(patches()[1]!.body).toEqual({ edits: [{ kind: "boost_facet", facet_id: "f-chair", factor: 0.75 }] });
  });

  it("removes a piece from the profile with an undo in the toast", async () => {
    const { user } = await setup();
    const chairs = card("curved wood seating");
    await user.click(within(chairs).getAllByTestId("remove-item")[0]!);
    await waitFor(() => expect(patches()).toHaveLength(1));
    expect(patches()[0]!.body).toEqual({ edits: [{ kind: "remove_item", item_id: backend.items[0]!.id }] });
    await waitFor(() => expect(within(card("curved wood seating")).getAllByTestId("remove-item")).toHaveLength(2));
    const toastText = await screen.findByText("Removed from your profile.");
    await user.click(within(toastText.closest("li") ?? document.body).getByRole("button", { name: "Undo" }));
    await waitFor(() => expect(within(card("curved wood seating")).getAllByTestId("remove-item")).toHaveLength(3));
  });

  it("shows the empty state before any reaction", async () => {
    const { api, id } = sessionFor(backend);
    renderWithProviders(<ProfileBody api={api} sessionId={id} mapLoader={mapLoader} />);
    expect(await screen.findByText("Your profile fills in as you react to pieces.")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Start discovering" })).toHaveAttribute("href", `/s/${id}`);
  });

  it("says when there are reactions but no pattern yet", async () => {
    const { api, id } = sessionFor(backend);
    await seedSwipes(api, [[backend.items[0]!.id, "like"]]);
    renderWithProviders(<ProfileBody api={api} sessionId={id} mapLoader={mapLoader} />);
    expect(await screen.findByText("Not enough picks to see a pattern yet.")).toBeInTheDocument();
  });
});

describe("profile helpers", () => {
  it("boost factors move between the three levels", () => {
    expect(boostFactor(1, 2)).toBe(2);
    expect(boostFactor(2, 1)).toBe(0.5);
    expect(nearestBoost(1.7)).toBe(1.5);
    expect(nearestBoost(3)).toBe(2);
  });

  it("applyLocal applies mute, boost, remove and exploration without touching the input", () => {
    const profile = {
      session_id: "s",
      strategy: "rocchio_mmr" as const,
      state_version: 1,
      interaction_count: 2,
      exploration: 0.3,
      facets: [
        {
          id: "f1",
          label: "x",
          label_candidates: [],
          weight: 1,
          confidence: 0.5,
          supporting_interactions: 2,
          representative_items: [backend.items[0]!, backend.items[1]!],
          muted: false,
          boost: 1,
        },
      ],
      reactions: [
        { item_id: backend.items[0]!.id, reaction: "liked" as const },
        { item_id: backend.items[1]!.id, reaction: "liked" as const },
      ],
      removed_item_ids: [],
      label_disclaimer: "",
    };
    const next = applyLocal(profile, [
      { kind: "mute_facet", facet_id: "f1" },
      { kind: "boost_facet", facet_id: "f1", factor: 1.5 },
      { kind: "remove_item", item_id: backend.items[0]!.id },
      { kind: "set_exploration", value: 0.6 },
    ]);
    expect(next.facets[0]).toMatchObject({ muted: true, boost: 1.5 });
    expect(next.facets[0]!.representative_items.map((i) => i.id)).toEqual([backend.items[1]!.id]);
    expect(next.reactions).toHaveLength(1);
    expect(next.exploration).toBe(0.6);
    expect(profile.facets[0]!.muted).toBe(false);
  });
});

describe("UX4-04: a single-taste model says it averages separate looks", () => {
  it("shows the note for B's single facet and not for a multi-facet model", async () => {
    const { strategyMeta, singleTasteNote } = await import("@/lib/strategies");
    expect(singleTasteNote("bayes_bt")).toMatch(new RegExp(`^${strategyMeta("bayes_bt").name} keeps one overall taste`));
    expect(singleTasteNote("rocchio_mmr")).not.toBeNull();
    expect(singleTasteNote("multifacet")).toBeNull();
    expect(singleTasteNote("hybrid")).toBeNull();
  });

  it("renders the note on the profile of a one-facet B session", async () => {
    const { api, id } = sessionFor(backend);
    const it = backend.items;
    await seedSwipes(api, [
      [it[0]!.id, "like"],
      [it[6]!.id, "like"],
    ]);
    await api.setStrategy("bayes_bt");
    renderWithProviders(<ProfileBody api={api} sessionId={id} mapLoader={mapLoader} retryDelaysMs={[]} />);
    await waitFor(() => expect(screen.getAllByTestId("facet-card")).toHaveLength(1));
    expect(screen.getByTestId("single-taste-note")).toHaveTextContent("keeps one overall taste");
  });

  it("does not render it for a multi-facet session", async () => {
    const { api, id } = sessionFor(backend);
    const it = backend.items;
    await seedSwipes(api, [
      [it[0]!.id, "like"],
      [it[6]!.id, "like"],
    ]);
    await api.setStrategy("multifacet");
    renderWithProviders(<ProfileBody api={api} sessionId={id} mapLoader={mapLoader} retryDelaysMs={[]} />);
    await waitFor(() => expect(screen.getAllByTestId("facet-card")).toHaveLength(1));
    expect(screen.queryByTestId("single-taste-note")).toBeNull();
  });
});
