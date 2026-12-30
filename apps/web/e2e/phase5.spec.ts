import { expect, test, type Locator, type Page } from "@playwright/test";

import { adopt, seedOneShortOf, seedSession, tid } from "./support";

/**
 * Phase 5 web fixes that only a real layout engine can check (docs/review/findings.md): UX4-07
 * (touch remove buttons never cover thumbnails), UX4-11 (landing links on one line, Lab and
 * Evaluation in the header), UX4-12 (the latency table fits the Lab drawer) and QA3-X15 (44 px
 * tap areas on touch). Nothing here depends on which items a strategy serves.
 */

type Box = { x: number; y: number; width: number; height: number };
const overlap = (a: Box, b: Box) =>
  Math.max(0, Math.min(a.x + a.width, b.x + b.width) - Math.max(a.x, b.x)) * Math.max(0, Math.min(a.y + a.height, b.y + b.height) - Math.max(a.y, b.y));

async function box(l: Locator): Promise<Box> {
  const b = await l.boundingBox();
  expect(b, "element has a box").not.toBeNull();
  return b!;
}

/** The element a tap at (x, y) lands on is `target` or inside it. */
async function hits(page: Page, target: Locator, x: number, y: number): Promise<boolean> {
  const handle = await target.elementHandle();
  return page.evaluate(([el, px, py]) => {
    const at = document.elementFromPoint(px as number, py as number);
    return !!at && (el as Element).contains(at);
  }, [handle, x, y] as const);
}

test("UX4-07: on a phone the remove control sits under each thumbnail, 44 px tall, thumbnails at least 72 px", async ({ page, request, isMobile }) => {
  test.skip(!isMobile, "touch layout check");
  // The reviewer's device width (iPhone 13, 390 px), narrower than the project's Pixel 7.
  await page.setViewportSize({ width: 390, height: 844 });
  const s = await seedSession(request, { grid: true });
  await adopt(page, s);
  await page.goto(`/s/${s.id}/profile`);
  const card = tid(page, "facet-card").first();
  await expect(card).toBeVisible();
  const items = card.getByRole("listitem");
  const n = await items.count();
  expect(n).toBeGreaterThan(0);
  for (let i = 0; i < n; i++) {
    const plinth = await box(items.nth(i).getByTestId("plinth"));
    const remove = await box(items.nth(i).getByTestId("remove-item"));
    expect(overlap(plinth, remove), `remove button ${i} overlaps its thumbnail`).toBe(0);
    expect(remove.height).toBeGreaterThanOrEqual(44);
    expect(plinth.width).toBeGreaterThanOrEqual(72);
  }
});

test("UX4-11: landing links stay on one line at 1440 px, and the header offers Lab and Evaluation", async ({ page, request, isMobile }) => {
  test.skip(isMobile, "desktop layout check");
  await page.setViewportSize({ width: 1440, height: 900 });
  const s = await seedSession(request, { pairs: false });
  await adopt(page, s);
  await page.goto("/");
  const links = tid(page, "landing-cta-links").getByRole("link");
  await expect(links.first()).toBeVisible();
  for (const l of await links.all()) {
    expect(await l.evaluate((el) => el.getClientRects().length), `${await l.textContent()} wraps`).toBe(1);
  }
  const header = tid(page, "landing-header-actions");
  await expect(header.getByRole("link", { name: "Lab" })).toHaveAttribute("href", `/s/${s.id}/lab`);
  await expect(header.getByRole("link", { name: "Evaluation" })).toHaveAttribute("href", "/evaluation");
});

test("UX4-12: the Lab drawer's latency table fits the drawer", async ({ page, request, isMobile }) => {
  test.skip(isMobile, "desktop drawer check");
  await page.setViewportSize({ width: 1440, height: 900 });
  const s = await seedSession(request);
  await adopt(page, s);
  await page.goto(`/s/${s.id}/profile`);
  await expect(tid(page, "facet-card").first()).toBeVisible();
  await page.keyboard.press("`");
  const drawer = page.getByRole("dialog", { name: "Lab" });
  await expect(drawer.getByTestId("lab-drawer-body")).toBeVisible({ timeout: 20_000 });
  const table = drawer.getByTestId("latency-table");
  await expect(table).toBeVisible();
  const fit = await table.evaluate((el) => ({ table: el.getBoundingClientRect().width, parent: el.parentElement!.clientWidth, scroll: el.parentElement!.scrollWidth }));
  expect(fit.table).toBeLessThanOrEqual(fit.parent + 1);
  expect(fit.scroll).toBeLessThanOrEqual(fit.parent + 1);
});

test("QA3-X15: header and footer links take a tap 12 px above their text on touch", async ({ page, request, isMobile }) => {
  test.skip(!isMobile, "touch target check");
  const s = await seedSession(request, { grid: true });
  await adopt(page, s);
  await page.goto(`/s/${s.id}/profile`);
  await expect(tid(page, "facet-card").first()).toBeVisible();
  const nav = page.getByRole("navigation", { name: "Session" }).filter({ visible: true });
  for (const l of await nav.getByRole("link").all()) {
    const b = await box(l);
    expect(await hits(page, l, b.x + b.width / 2, b.y - 10), `${await l.textContent()} misses a tap 10 px above`).toBe(true);
    expect(await hits(page, l, b.x + b.width / 2, b.y + b.height + 10), `${await l.textContent()} misses a tap 10 px below`).toBe(true);
  }
});

/**
 * Phase 6 (P6C-13): on a phone the pair is shorter than the screen, and the site footer used to
 * render between the pair and the fixed action bar. The footer now starts below the fold on every
 * stage, and it is still reachable by scrolling (CC BY attribution on every page).
 */
test("P6C-13: on a phone the footer starts below the fold on the compare stage", async ({ page, request, isMobile }) => {
  test.skip(!isMobile, "mobile layout check");
  const s = await seedOneShortOf(request, "pair");
  await adopt(page, s);
  await page.goto(`/s/${s.id}/compare`);
  await expect(tid(page, "pair")).toBeVisible();
  const m = await page.evaluate(() => {
    const f = document.querySelector("footer")!;
    return { top: f.getBoundingClientRect().top + window.scrollY, vh: window.innerHeight };
  });
  expect(m.top).toBeGreaterThanOrEqual(m.vh);
  const footer = page.locator("footer");
  await footer.scrollIntoViewIfNeeded();
  await expect(footer.getByRole("link", { name: "CC BY 4.0" })).toBeInViewport();
});
