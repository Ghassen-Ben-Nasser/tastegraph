import { expect, test } from "@playwright/test";

import { adopt, apiGet, isEventPost, seedSession, switchTo, tid } from "./support";

/**
 * Phase 3: Lab strategy switch round-trip on the real API. Switch away from the served strategy,
 * check the session, the comparison and a reload agree, then switch back and check the same.
 * Which strategy is served by default is not assumed.
 */
test("switch strategy and back: the session, a reload and the comparisons agree", async ({ page, request }) => {
  test.setTimeout(120_000);
  const s = await seedSession(request);
  await adopt(page, s);
  await page.goto(`/s/${s.id}/lab`);
  await expect(page.getByRole("heading", { level: 1, name: "Lab" })).toBeFocused();
  await expect(tid(page, "comparison").first()).toBeVisible({ timeout: 20_000 });

  const original = await tid(page, "strategy-switcher").locator('[aria-checked="true"]').getAttribute("data-strategy");
  expect(original).toBeTruthy();
  const served = await apiGet<{ strategy: string }>(request, s, "");
  expect(served.strategy).toBe(original);
  const other = original === "rocchio_mmr" ? "bayes_bt" : "rocchio_mmr";

  // Away ...
  const away = await switchTo(page, other);
  expect(away.previous_strategy).toBe(original);
  expect(away.replayed_events).toBeGreaterThan(0);
  expect((await apiGet<{ strategy: string }>(request, s, "")).strategy).toBe(other);
  await page.reload();
  await expect(tid(page, "strategy-switcher").locator('[aria-checked="true"]')).toHaveAttribute("data-strategy", other);
  await expect(tid(page, "comparison").first()).toBeVisible({ timeout: 20_000 });

  // ... and back. (That the rebuilt state equals the stored one bit for bit is pinned by the API
  // suite, `assert_state_is_replay`; the page itself appends served rows, so the picks are not
  // compared here.)
  const back = await switchTo(page, original!);
  expect(back.previous_strategy).toBe(other);
  expect((await apiGet<{ strategy: string }>(request, s, "")).strategy).toBe(original);
  await page.reload();
  await expect(tid(page, "strategy-switcher").locator('[aria-checked="true"]')).toHaveAttribute("data-strategy", original!);
});

test("Cancel keeps the current strategy and sends nothing", async ({ page, request }) => {
  const s = await seedSession(request, { pairs: false });
  await adopt(page, s);
  await page.goto(`/s/${s.id}/lab`);
  const switcher = tid(page, "strategy-switcher");
  await expect(switcher).toBeVisible();
  const current = await switcher.locator('[aria-checked="true"]').getAttribute("data-strategy");
  const other = current === "random" ? "popularity" : "random";
  let puts = 0;
  page.on("request", (r) => r.method() === "PUT" && r.url().endsWith("/strategy") && puts++);
  await switcher.locator(`[data-strategy="${other}"]`).click();
  await page.getByRole("alertdialog").getByRole("button", { name: "Cancel" }).click();
  await expect(page.getByRole("alertdialog")).toHaveCount(0);
  await page.waitForTimeout(300);
  expect(puts).toBe(0);
  await expect(switcher.locator(`[data-strategy="${current}"]`)).toHaveAttribute("aria-checked", "true");
});

test("a switch from the Lab drawer applies to the live stage", async ({ page, request, isMobile }) => {
  const s = await seedSession(request, { pairs: false });
  await adopt(page, s);
  await page.goto(`/s/${s.id}/browse`);
  await expect(tid(page, "swipe-card")).toBeVisible();
  if (isMobile) await tid(page, "lab-toggle").click();
  else await page.keyboard.press("`");
  const drawer = page.getByRole("dialog", { name: "Lab" });
  await expect(drawer).toBeVisible();
  const switcher = drawer.getByTestId("strategy-switcher");
  const current = await switcher.locator('[aria-checked="true"]').getAttribute("data-strategy");
  const other = current === "rocchio_mmr" ? "bayes_bt" : "rocchio_mmr";
  await switchTo(page, other, drawer);
  // The stage keeps working under the new strategy. On a phone the drawer is a bottom sheet over
  // the reaction bar, so close it first; on desktop it stays open beside the stage.
  if (isMobile) {
    await drawer.getByRole("button", { name: "Close Lab" }).click();
    await expect(drawer).toBeHidden();
  }
  const before = await tid(page, "swipe-card").getAttribute("data-item-id");
  const sent = page.waitForResponse((r) => isEventPost(r.request()));
  await page.getByRole("button", { name: /^like/i }).click();
  expect((await sent).status()).toBe(201);
  await expect.poll(() => tid(page, "swipe-card").getAttribute("data-item-id")).not.toBe(before);
});

