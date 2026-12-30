import { expect, test, type APIRequestContext, type Page } from "@playwright/test";

import { adopt, apiGet, apiSetStrategy, seedTwoTastes, tid, type Seeded } from "./support";

/**
 * Phase 3: an edit on the profile changes the recommendations the way it says it will, on the
 * real API. The test reads which facet each recommendation came from (`facet_id`), so it does not
 * depend on which items a strategy picks, only on the documented meaning of mute and boost.
 */
interface Facet {
  id: string;
  muted: boolean;
  boost: number;
}
interface Profile {
  facets: Facet[];
  strategy?: string;
}
interface Recs {
  items: { item: { id: string }; facet_id: string | null }[];
}

const N = 24;

const recs = (request: APIRequestContext, s: Seeded) => apiGet<Recs>(request, s, `/recommendations?n=${N}`);

function share(r: Recs, facet: string): number {
  return r.items.filter((x) => x.facet_id === facet).length / Math.max(1, r.items.length);
}

/**
 * A session whose profile has at least two facets that each lead some recommendations. The
 * served default may be a single-facet strategy (B); then the session switches to the
 * multi-facet one (C), which the profile's facet edits are designed around. The likes come from
 * two separate categories (see `seedTwoTastes`), so the test does not hinge on what any strategy
 * happens to pick.
 */
async function multiFacetSession(request: APIRequestContext): Promise<{ s: Seeded; before: Recs }> {
  let before: Recs | null = null;
  const s = await seedTwoTastes(request, async (candidate) => {
    for (const strategy of [null, "multifacet"]) {
      if (strategy) await apiSetStrategy(request, candidate, strategy);
      const profile = await apiGet<Profile>(request, candidate, "/profile");
      const r = await recs(request, candidate);
      const leading = new Set(r.items.map((x) => x.facet_id).filter((f): f is string => !!f));
      if (profile.facets.length >= 2 && leading.size >= 2) {
        before = r;
        return true;
      }
    }
    return false;
  });
  return { s, before: before! };
}

async function openProfile(page: Page, s: Seeded) {
  await adopt(page, s);
  await page.goto(`/s/${s.id}/profile`);
  await expect(page.getByRole("heading", { level: 1, name: "Your taste, so far" })).toBeVisible();
  await expect(tid(page, "facet-card").first()).toBeVisible();
}

const RECS = /\/v1\/sessions\/[^/]+\/recommendations\?/;

/**
 * The strip's first recommendations request sent after the edit was confirmed. Requests are
 * numbered as they start, so the strip's initial load (which can still be in flight when the edit
 * is made) is never mistaken for the refetch.
 */
function stripRefetch(page: Page) {
  let order = 0;
  let confirmedAt = Number.POSITIVE_INFINITY;
  const started = new Map<object, number>();
  page.on("request", (r) => started.set(r, ++order));
  page.on("response", (r) => {
    if (r.request().method() === "PATCH" && r.url().endsWith("/profile") && r.ok()) confirmedAt = Math.min(confirmedAt, ++order);
  });
  return page.waitForResponse(
    (r) => r.request().method() === "GET" && RECS.test(r.url()) && r.ok() && (started.get(r.request()) ?? 0) > confirmedAt,
    { timeout: 20_000 },
  );
}

test("muting a facet removes its pieces from the recommendations", async ({ page, request }) => {
  const { s, before } = await multiFacetSession(request);
  // The facet that leads the most recommendations is the one whose absence is easiest to see.
  const counts = new Map<string, number>();
  for (const x of before.items) if (x.facet_id) counts.set(x.facet_id, (counts.get(x.facet_id) ?? 0) + 1);
  const [target] = [...counts.entries()].sort((a, b) => b[1] - a[1])[0]!;
  expect(share(before, target)).toBeGreaterThan(0);

  await openProfile(page, s);
  const card = page.locator(`[data-testid="facet-card"][data-facet-id="${target}"]`).filter({ visible: true });
  await expect(card).toBeVisible();
  const patched = page.waitForResponse((r) => r.request().method() === "PATCH" && r.url().endsWith("/profile"));
  const refetched = stripRefetch(page);
  await card.getByTestId("mute-facet").click();
  expect((await patched).status()).toBe(200);
  await expect(card.getByTestId("mute-facet")).toHaveAttribute("aria-pressed", "true");
  await expect(card.getByTestId("muted-note")).toHaveText("Won't shape recommendations");

  // The live strip refetched after the edit and holds nothing from the muted facet.
  const strip = (await (await refetched).json()) as Recs;
  expect(strip.items.length).toBeGreaterThan(0);
  expect(strip.items.filter((x) => x.facet_id === target)).toEqual([]);
  // So does the full list the recommendations page shows.
  const after = await recs(request, s);
  expect(after.items.length).toBeGreaterThan(0);
  expect(after.items.filter((x) => x.facet_id === target)).toEqual([]);

  // The recommendations page renders that list: none of the muted facet's earlier pieces show.
  const mutedIds = new Set(before.items.filter((x) => x.facet_id === target).map((x) => x.item.id));
  const listed = page.waitForResponse((r) => r.request().method() === "GET" && RECS.test(r.url()) && r.ok());
  await page.getByRole("navigation", { name: "Session" }).filter({ visible: true }).getByRole("link", { name: "Recommendations" }).click();
  const shown = (await (await listed).json()) as Recs;
  await expect(tid(page, "rec-card").first()).toBeVisible();
  expect(shown.items.filter((x) => mutedIds.has(x.item.id) && x.facet_id === target)).toEqual([]);
  expect(await tid(page, "rec-card").count()).toBe(shown.items.length);

  // Unmuting brings the facet back.
  const restored = await (async () => {
    await page.goBack();
    const again = page.locator(`[data-testid="facet-card"][data-facet-id="${target}"]`).filter({ visible: true });
    const patch = page.waitForResponse((r) => r.request().method() === "PATCH" && r.url().endsWith("/profile"));
    await again.getByTestId("mute-facet").click();
    expect((await patch).status()).toBe(200);
    return recs(request, s);
  })();
  expect(share(restored, target)).toBeGreaterThan(0);
});

test("boosting a facet gives it a larger share of the recommendations", async ({ page, request }) => {
  const { s, before } = await multiFacetSession(request);
  // Boost the facet with the smallest non-zero share, so there is room to grow.
  const counts = new Map<string, number>();
  for (const x of before.items) if (x.facet_id) counts.set(x.facet_id, (counts.get(x.facet_id) ?? 0) + 1);
  const [target] = [...counts.entries()].sort((a, b) => a[1] - b[1])[0]!;
  const was = share(before, target);
  expect(was).toBeLessThan(1);

  await openProfile(page, s);
  const card = page.locator(`[data-testid="facet-card"][data-facet-id="${target}"]`).filter({ visible: true });
  await expect(card).toBeVisible();
  const patched = page.waitForResponse((r) => r.request().method() === "PATCH" && r.url().endsWith("/profile"));
  await card.getByRole("radio", { name: "Boost ×2" }).click();
  expect((await patched).status()).toBe(200);
  await expect(card.getByRole("radio", { name: "Boost ×2" })).toHaveAttribute("aria-checked", "true");

  const after = await recs(request, s);
  expect(share(after, target)).toBeGreaterThan(was);
  // The boost persists across a reload.
  await page.reload();
  await expect(
    page.locator(`[data-testid="facet-card"][data-facet-id="${target}"]`).filter({ visible: true }).getByRole("radio", { name: "Boost ×2" }),
  ).toHaveAttribute("aria-checked", "true");
});
