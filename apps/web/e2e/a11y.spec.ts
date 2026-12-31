import { expect, test, type Page, type Route } from "@playwright/test";

import { adopt, attrNow, EVENTS, expectNoSeriousAxe, seedOneShortOf, seedSession, startFromLanding, tid } from "./support";

/**
 * Phase 3: axe (WCAG 2.2 A/AA tags) on every page and every state a person can reach, desktop and
 * mobile. Serious and critical violations fail. The full journey spec covers the main path; this
 * one adds the states it does not reach: each interstitial, overlays, list views, terminal and
 * error states.
 */
const heading = (page: Page, name: string | RegExp) => page.getByRole("heading", { level: 1, name });

test("landing, start, Stage 1, shortcut sheet and the Stage 1 interstitial", async ({ page, request, isMobile }, info) => {
  await page.goto("/");
  await expect(heading(page, "Taste, without the adjectives.")).toBeVisible();
  await expectNoSeriousAxe(page, info, "landing");

  const s = await seedOneShortOf(request, "swipe");
  await adopt(page, s);
  await page.goto("/");
  await expect(page.getByRole("link", { name: "Resume where you left off" }).first()).toBeVisible();
  await expectNoSeriousAxe(page, info, "landing-with-resume");

  await page.goto(`/s/${s.id}/browse`);
  await expect(tid(page, "swipe-card")).toBeVisible();
  await expectNoSeriousAxe(page, info, "swipe");
  if (!isMobile) {
    await page.keyboard.press("Shift+Slash");
    await expect(tid(page, "shortcut-sheet")).toBeVisible();
    await expectNoSeriousAxe(page, info, "shortcut-sheet");
    await page.keyboard.press("Escape");
  }
  await page.getByRole("button", { name: /^like/i }).click();
  await expect(tid(page, "stage-interstitial")).toBeVisible({ timeout: 20_000 });
  await expectNoSeriousAxe(page, info, "interstitial-1");
});

test("Stage 2 and its interstitial", async ({ page, request }, info) => {
  const s = await seedOneShortOf(request, "pair");
  await adopt(page, s);
  await page.goto(`/s/${s.id}/compare`);
  await expect(tid(page, "pair")).toBeVisible();
  await expectNoSeriousAxe(page, info, "pair");
  await tid(page, "pair-left").click();
  await expect(tid(page, "stage-interstitial")).toBeVisible({ timeout: 20_000 });
  await expectNoSeriousAxe(page, info, "interstitial-2");
});

test("Stage 3 with picks, and its interstitial", async ({ page, request }, info) => {
  const s = await seedOneShortOf(request, "grid");
  await adopt(page, s);
  await page.goto(`/s/${s.id}/pick`);
  await expect(tid(page, "grid-tile")).toHaveCount(9);
  await expectNoSeriousAxe(page, info, "grid");
  await tid(page, "grid-tile").nth(0).click();
  await tid(page, "grid-tile").nth(4).click();
  await expect(tid(page, "grid-tile").nth(4)).toHaveAttribute("aria-pressed", "true");
  await expectNoSeriousAxe(page, info, "grid-picked");
  await page.getByRole("button", { name: /Continue with 2 picks/ }).click();
  await expect(tid(page, "stage-interstitial")).toBeVisible({ timeout: 20_000 });
  await expectNoSeriousAxe(page, info, "interstitial-3");
});

test("broken images: the 'Image unavailable' placeholder on pairs, the grid and reacted recommendations", async ({ page, request }, info) => {
  // Every image request fails (the inline LQIP data URLs never reach the network), so each
  // plinth falls back to its placeholder inside the labelled pair buttons, grid tiles and cards.
  await page.route("**/*", (route) =>
    route.request().resourceType() === "image" ? route.fulfill({ status: 404, body: "" }) : route.fallback(),
  );
  const pair = await seedOneShortOf(request, "pair");
  await adopt(page, pair);
  await page.goto(`/s/${pair.id}/compare`);
  await expect(tid(page, "pair").getByTestId("plinth-unavailable")).toHaveCount(2);
  await expectNoSeriousAxe(page, info, "pair-broken-images");

  const s = await seedSession(request, { grid: true });
  await adopt(page, s);
  await page.goto(`/s/${s.id}/recommendations`);
  const cards = tid(page, "rec-card");
  await expect(cards.nth(3).getByTestId("plinth-unavailable")).toBeVisible();
  await cards.nth(0).getByRole("button", { name: "Like" }).click();
  await cards.nth(2).getByRole("button", { name: /not for me/i }).click();
  await expect(cards.nth(2).getByTestId("verdict-chip")).toHaveText(/Not for me/);
  await expectNoSeriousAxe(page, info, "recommendations-broken-images");
});

test("recommendations: list, reacted cards, refresh nudge, why popover", async ({ page, request }, info) => {
  const s = await seedSession(request, { grid: true });
  await adopt(page, s);
  await page.goto(`/s/${s.id}/recommendations`);
  const cards = tid(page, "rec-card");
  await expect(cards.nth(3)).toBeVisible();
  await expectNoSeriousAxe(page, info, "recommendations");
  await cards.nth(0).getByRole("button", { name: "Like" }).click();
  await cards.nth(1).getByRole("button", { name: "Save" }).click();
  await cards.nth(2).getByRole("button", { name: /not for me/i }).click();
  await expect(page.getByRole("button", { name: /Refresh list/ })).toBeVisible();
  await expectNoSeriousAxe(page, info, "recommendations-reacted");
  await cards.nth(3).getByRole("button", { name: /Why this/ }).click();
  await expect(page.getByRole("dialog")).toBeVisible();
  await expectNoSeriousAxe(page, info, "why-popover");
});

test("profile: map, list view, muted and boosted facets", async ({ page, request }, info) => {
  const s = await seedSession(request);
  await adopt(page, s);
  await page.goto(`/s/${s.id}/profile`);
  await expect(tid(page, "facet-card").first()).toBeVisible();
  await expect(tid(page, "map-surface")).toBeVisible();
  await expectNoSeriousAxe(page, info, "profile");
  await tid(page, "map-list-toggle").click();
  await expect(tid(page, "map-list")).toBeVisible();
  await expectNoSeriousAxe(page, info, "profile-map-list");
  const facet = tid(page, "facet-card").first();
  const patched = page.waitForResponse((r) => r.request().method() === "PATCH" && r.url().endsWith("/profile"));
  await facet.getByTestId("mute-facet").click();
  expect((await patched).status()).toBe(200);
  await expect(facet.getByTestId("muted-note")).toBeVisible();
  await expectNoSeriousAxe(page, info, "profile-muted");
});

test("Lab page and Lab drawer", async ({ page, request, isMobile }, info) => {
  const s = await seedSession(request);
  await adopt(page, s);
  await page.goto(`/s/${s.id}/lab`);
  await expect(tid(page, "comparison").first()).toBeVisible({ timeout: 20_000 });
  await expectNoSeriousAxe(page, info, "lab");
  const switcher = tid(page, "strategy-switcher");
  const current = await switcher.locator('[aria-checked="true"]').getAttribute("data-strategy");
  await switcher.locator(`[data-strategy="${current === "random" ? "popularity" : "random"}"]`).click();
  await expect(page.getByRole("alertdialog")).toBeVisible();
  await expectNoSeriousAxe(page, info, "lab-switch-confirm");
  await page.getByRole("alertdialog").getByRole("button", { name: "Cancel" }).click();

  await page.goto(`/s/${s.id}/compare`);
  await expect(tid(page, "pair").or(tid(page, "stage-interstitial")).first()).toBeVisible();
  if (isMobile) await tid(page, "lab-toggle").click();
  else await page.keyboard.press("`");
  await expect(page.getByRole("dialog", { name: "Lab" })).toBeVisible();
  await expect(tid(page, "lab-drawer-body")).toBeVisible({ timeout: 20_000 });
  await expectNoSeriousAxe(page, info, "lab-drawer");
});

test("evaluation, with every disclosure open", async ({ page }, info) => {
  await page.goto("/evaluation");
  await expect(heading(page, "Evaluation")).toBeVisible();
  await expect(tid(page, "eval-empty").or(tid(page, "eval-report"))).toBeVisible();
  await expectNoSeriousAxe(page, info, "evaluation");
  const summaries = page.locator("details:not([open]) > summary").filter({ visible: true });
  for (let i = (await summaries.count()) - 1; i >= 0; i--) await summaries.nth(i).click();
  await expectNoSeriousAxe(page, info, "evaluation-expanded");
});

test("terminal and error states: 404, a session that is gone, a server that does not answer", async ({ page, request }, info) => {
  await page.goto("/no-such-page");
  await expect(page.getByRole("heading", { level: 1 })).toBeVisible();
  await expectNoSeriousAxe(page, info, "not-found");

  await page.goto("/s/00000000-0000-4000-8000-000000000000/browse");
  await expect(page.getByText("That session isn't available any more.")).toBeVisible({ timeout: 15_000 });
  await expectNoSeriousAxe(page, info, "session-gone");

  const s = await seedSession(request, { pairs: false });
  await adopt(page, s);
  const unavailable = (route: Route) =>
    route.fulfill({
      status: 503,
      contentType: "application/problem+json",
      headers: { "Access-Control-Allow-Origin": route.request().headers()["origin"] ?? "*" },
      body: JSON.stringify({ type: "about:blank", title: "Service Unavailable", status: 503 }),
    });
  await page.route(/\/v1\/sessions\/[^/]+\/next\?/, unavailable);
  await page.goto(`/s/${s.id}/browse`);
  await expect(page.getByText("Couldn't load the next pieces.")).toBeVisible({ timeout: 15_000 });
  await expectNoSeriousAxe(page, info, "selection-error");
  await page.unroute(/\/v1\/sessions\/[^/]+\/next\?/);

  await page.route(/\/v1\/sessions\/[^/]+\/recommendations\?/, unavailable);
  await page.goto(`/s/${s.id}/recommendations`);
  await expect(page.getByRole("button", { name: "Try again" }).first()).toBeVisible({ timeout: 15_000 });
  await expectNoSeriousAxe(page, info, "recommendations-error");
});

test("toasts: a rolled-back reaction and the offline banner", async ({ page, context }, info) => {
  await startFromLanding(page);
  await expect(tid(page, "swipe-card")).toBeVisible();
  await page.route(EVENTS, (route) =>
    route.request().method() === "POST" ? route.abort("internetdisconnected") : route.fallback(),
  );
  const before = await attrNow(page, "swipe-card", "data-item-id");
  await page.getByRole("button", { name: /^like/i }).click();
  await expect(page.locator("[data-sonner-toast]").first()).toBeVisible({ timeout: 10_000 });
  await expect.poll(() => attrNow(page, "swipe-card", "data-item-id")).toBe(before);
  await expectNoSeriousAxe(page, info, "toast");
  await page.unroute(EVENTS);
  await context.setOffline(true);
  await expect(page.getByRole("status").filter({ hasText: "You're offline." })).toBeVisible();
  await expectNoSeriousAxe(page, info, "offline");
  await context.setOffline(false);
});
