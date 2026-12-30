import path from "node:path";
import { fileURLToPath } from "node:url";

import { expect, test, type Locator, type Page } from "@playwright/test";

import { adopt, seedOneShortOf, seedSession, startFromLanding, tid } from "./support";

/**
 * Phase 3: visual regression of the key screens (viewport only, so the baselines stay small).
 * Product photos, titles and model numbers depend on the catalog and the served strategy, so
 * everything that shows them is masked: what is compared is the frame around them (type, colour,
 * spacing, controls, progress line). Baselines live in `e2e/__screenshots__/`; refresh them on
 * purpose with `pnpm -C apps/web e2e visual.spec.ts --update-snapshots`.
 */
test.describe.configure({ mode: "serial" });

const SHOT = {
  animations: "disabled",
  caret: "hide",
  maxDiffPixelRatio: 0.01,
  scale: "css",
  stylePath: path.join(path.dirname(fileURLToPath(import.meta.url)), "visual.css"),
} as const;

/** Every image and wall label (title + category) on the page, plus the given dynamic regions. */
function masks(page: Page, ...ids: string[]): Locator[] {
  return [page.locator("img, picture"), page.locator("main p[title], main p[title] + p"), ...ids.map((id) => tid(page, id))];
}

async function settle(page: Page) {
  await page.waitForLoadState("networkidle").catch(() => undefined);
  await page.evaluate(() => document.fonts.ready);
  // Nothing in the frame should be mid-transition (entrance motion, cross-fades).
  await page.waitForTimeout(700);
}

test("landing", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByRole("heading", { level: 1, name: "Taste, without the adjectives." })).toBeVisible();
  await settle(page);
  await expect(page).toHaveScreenshot("landing.png", { ...SHOT, mask: masks(page) });
});

test("stage 1: the swipe deck", async ({ page }) => {
  await startFromLanding(page);
  await expect(tid(page, "swipe-card")).toBeVisible();
  await settle(page);
  // The card's width follows the photo's resolution (360 or 480 px; pinned in visual.css):
  // mask the whole stage.
  await expect(page).toHaveScreenshot("swipe.png", { ...SHOT, mask: masks(page, "deck-stage") });
});

test("stage 2: a pair", async ({ page, request }) => {
  const s = await seedOneShortOf(request, "pair");
  await adopt(page, s);
  await page.goto(`/s/${s.id}/compare`);
  await expect(tid(page, "pair")).toBeVisible();
  await settle(page);
  await expect(page).toHaveScreenshot("pair.png", { ...SHOT, mask: masks(page, "pair-left", "pair-right") });
});

test("stage 3: the grid", async ({ page, request }) => {
  const s = await seedOneShortOf(request, "grid");
  await adopt(page, s);
  await page.goto(`/s/${s.id}/pick`);
  await expect(tid(page, "grid-tile")).toHaveCount(9);
  await settle(page);
  await expect(page).toHaveScreenshot("grid.png", { ...SHOT, mask: masks(page, "grid-tile") });
});

test("recommendations", async ({ page, request }) => {
  const s = await seedSession(request, { grid: true });
  await adopt(page, s);
  await page.goto(`/s/${s.id}/recommendations`);
  await expect(tid(page, "rec-card").nth(3)).toBeVisible();
  await settle(page);
  await expect(page).toHaveScreenshot("recommendations.png", { ...SHOT, mask: masks(page, "rec-card") });
});

test("session gone", async ({ page }) => {
  await page.goto("/s/00000000-0000-4000-8000-000000000000/browse");
  await expect(page.getByText("That session isn't available any more.")).toBeVisible({ timeout: 15_000 });
  await settle(page);
  await expect(page).toHaveScreenshot("session-gone.png", SHOT);
});

test("not found", async ({ page }) => {
  await page.goto("/no-such-page");
  await expect(page.getByRole("heading", { level: 1 })).toBeVisible();
  await settle(page);
  await expect(page).toHaveScreenshot("not-found.png", SHOT);
});
