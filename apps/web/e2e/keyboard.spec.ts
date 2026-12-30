import { expect, test, type Locator, type Page } from "@playwright/test";

import { advanced, attrNow, isEventPost, sessionIdOf, startFromLanding, tid } from "./support";

/**
 * Phase 3: the whole product with the keyboard only. No click, tap or mouse move is issued; an
 * init script counts every trusted mouse / pointer-mouse event the page receives and the test ends
 * by asserting there were none. Pages are reached through links and shortcuts, not `goto`
 * (except the first landing visit).
 */
test.skip(({ isMobile }) => isMobile, "keyboard-only flow runs on the desktop project");

async function countMouse(page: Page) {
  await page.addInitScript(() => {
    // Kept in sessionStorage so full page loads (plain <a> links) keep the running count.
    const bump = () => sessionStorage.setItem("e2e.mouse", String(Number(sessionStorage.getItem("e2e.mouse") ?? "0") + 1));
    for (const type of ["mousedown", "mouseup", "click", "pointerdown"]) {
      window.addEventListener(
        type,
        (e) => {
          // Keyboard activation of a button fires a synthetic `click` with detail 0 (and no
          // pointer); only count clicks a pointing device produced.
          if (!e.isTrusted) return;
          if (e instanceof PointerEvent && e.pointerType !== "mouse") return;
          if (type === "click" && (e as MouseEvent).detail === 0) return;
          bump();
        },
        true,
      );
    }
  });
}

/** Press Tab (or Shift+Tab) until `target` has focus, as a keyboard user would. */
async function tabTo(page: Page, target: Locator, { back = false, max = 80 } = {}) {
  for (let i = 0; i < max; i++) {
    if (await target.evaluate((el) => el === document.activeElement).catch(() => false)) return;
    await page.keyboard.press(back ? "Shift+Tab" : "Tab");
  }
  await expect(target).toBeFocused();
}

async function continueWithKeyboard(page: Page, route: RegExp) {
  const interstitial = tid(page, "stage-interstitial");
  await expect(interstitial).toBeVisible({ timeout: 20_000 });
  await expect(interstitial.getByRole("heading", { level: 1 })).toBeFocused();
  await tabTo(page, interstitial.getByTestId("interstitial-continue"));
  await page.keyboard.press("Enter");
  await expect(page).toHaveURL(route);
}

test("keyboard only: every stage and every page, without a pointer", async ({ page }) => {
  test.setTimeout(240_000);
  await countMouse(page);

  // Landing: the skip link is the first stop, then the primary action.
  await startFromLanding(page, "keyboard");
  const sessionId = sessionIdOf(page);

  // Stage 1: arrows, plus U to undo one.
  await expect(tid(page, "swipe-deck")).toBeFocused();
  const firstCard = await attrNow(page, "swipe-card", "data-item-id");
  await page.keyboard.press("ArrowRight");
  await advanced(page, "swipe-card", firstCard);
  const undone = page.waitForResponse((r) => r.request().method() === "PATCH" && r.url().endsWith("/profile"));
  await page.keyboard.press("u");
  expect((await undone).status()).toBe(200);
  await expect.poll(() => attrNow(page, "swipe-card", "data-item-id")).toBe(firstCard);
  const keys = ["ArrowRight", "ArrowLeft", "ArrowRight", "ArrowDown"];
  for (let i = 0; i < 30; i++) {
    if (await tid(page, "stage-interstitial").isVisible()) break;
    const before = await attrNow(page, "swipe-card", "data-item-id");
    await page.keyboard.press(keys[i % keys.length]!);
    await advanced(page, "swipe-card", before);
  }
  await continueWithKeyboard(page, /\/compare$/);

  // Stage 2: ← → B N.
  await expect(tid(page, "pair")).toBeVisible();
  const pairKeys = ["ArrowLeft", "ArrowRight", "b", "n"];
  for (let i = 0; i < 40; i++) {
    if (await tid(page, "stage-interstitial").isVisible()) break;
    const before = await attrNow(page, "pair-left", "data-item-id");
    await page.keyboard.press(pairKeys[i % pairKeys.length]!);
    await advanced(page, "pair-left", before);
  }
  await continueWithKeyboard(page, /\/pick$/);

  // Stage 3: arrow keys move between tiles, Space toggles the focused tile, digits toggle by
  // position, Enter submits.
  await expect(tid(page, "grid-tile")).toHaveCount(9);
  for (let i = 0; i < 10; i++) {
    if (await tid(page, "stage-interstitial").isVisible()) break;
    await expect(tid(page, "grid-tile").first()).toBeFocused();
    await page.keyboard.press("ArrowRight");
    await expect(tid(page, "grid-tile").nth(1)).toBeFocused();
    await page.keyboard.press("ArrowDown");
    await expect(tid(page, "grid-tile").nth(4)).toBeFocused();
    await page.keyboard.press("Space");
    await expect(tid(page, "grid-tile").nth(4)).toHaveAttribute("aria-pressed", "true");
    await page.keyboard.press("9");
    const sent = page.waitForRequest((r) => isEventPost(r));
    await page.keyboard.press("Enter");
    const body = (await sent).postDataJSON() as { event: { kind: string; picked_ids: string[] } };
    expect(body.event.kind).toBe("grid");
    expect(body.event.picked_ids).toHaveLength(2);
    await page.waitForTimeout(300);
  }
  await continueWithKeyboard(page, /\/recommendations$/);

  // Recommendations: focus lands on the heading; Tab into the first card, Y likes, W opens
  // "Why this?", Escape closes it and focus returns to the card.
  await expect(page.getByRole("heading", { level: 1, name: "Recommended for you" })).toBeFocused();
  const card = tid(page, "rec-card").first();
  await expect(card).toBeVisible();
  await tabTo(page, card);
  const liked = page.waitForResponse((r) => isEventPost(r.request()));
  await page.keyboard.press("y");
  expect((await liked).status()).toBe(201);
  await expect(card.getByRole("button", { name: "Like" })).toHaveAttribute("aria-pressed", "true");
  await page.keyboard.press("w");
  const why = page.getByRole("dialog");
  await expect(why).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(why).toBeHidden();

  // The shortcut sheet opens on ? and closes on Escape.
  await page.keyboard.press("Shift+Slash");
  const sheet = page.getByRole("dialog", { name: /keyboard shortcuts/i });
  await expect(sheet).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(sheet).toBeHidden();

  // Header navigation to the profile.
  const nav = page.getByRole("navigation", { name: "Session" }).filter({ visible: true });
  await tabTo(page, nav.getByRole("link", { name: "Profile" }), { back: true, max: 120 });
  await page.keyboard.press("Enter");
  await expect(page).toHaveURL(new RegExp(`/s/${sessionId}/profile$`));
  await expect(page.getByRole("heading", { level: 1, name: "Your taste, so far" })).toBeFocused();

  // Profile: mute the first facet with Space, then undo it with the toast-free control again.
  const facet = tid(page, "facet-card").first();
  await expect(facet).toBeVisible();
  const mute = facet.getByTestId("mute-facet");
  await tabTo(page, mute, { max: 150 });
  const patched = page.waitForResponse((r) => r.request().method() === "PATCH" && r.url().endsWith("/profile"));
  await page.keyboard.press("Space");
  expect((await patched).status()).toBe(200);
  await expect(mute).toHaveAttribute("aria-pressed", "true");
  const unpatched = page.waitForResponse((r) => r.request().method() === "PATCH" && r.url().endsWith("/profile"));
  await page.keyboard.press("Enter");
  expect((await unpatched).status()).toBe(200);
  await expect(mute).toHaveAttribute("aria-pressed", "false");

  // Lab: ` opens the drawer, its link opens the full Lab page.
  await page.keyboard.press("`");
  const drawer = page.getByRole("dialog", { name: "Lab" });
  await expect(drawer).toBeVisible();
  const fullLab = drawer.getByRole("link", { name: "Full Lab" });
  await tabTo(page, fullLab, { max: 60 });
  await page.keyboard.press("Enter");
  await expect(page).toHaveURL(new RegExp(`/s/${sessionId}/lab$`));
  await expect(page.getByRole("heading", { level: 1, name: "Lab" })).toBeFocused();

  // Strategy switch: Tab to the checked radio, arrow to another, Enter proposes, Enter confirms.
  // A drained Lab bucket refuses with 429 and a "Lab is busy" toast: wait it out and confirm again.
  const switcher = tid(page, "strategy-switcher");
  const checked = switcher.locator('[aria-checked="true"]');
  const current = await checked.getAttribute("data-strategy");
  let proposed: string | null = null;
  for (let attempt = 0; ; attempt++) {
    await tabTo(page, checked, { max: 80 });
    await page.keyboard.press("ArrowRight");
    proposed = await page.evaluate(() => document.activeElement?.getAttribute("data-strategy") ?? null);
    expect(proposed).not.toBeNull();
    expect(proposed).not.toBe(current);
    await page.keyboard.press("Enter");
    const confirm = page.getByRole("alertdialog").getByRole("button", { name: "Switch" });
    await expect(confirm).toBeFocused();
    const put = page.waitForResponse((r) => r.request().method() === "PUT" && r.url().endsWith("/strategy"));
    await page.keyboard.press("Enter");
    const res = await put;
    if (res.status() === 429 && attempt < 5) {
      await page.waitForTimeout(1000 * Math.min(5, Number(res.headers()["retry-after"] ?? "1") || 1));
      continue;
    }
    expect(res.status()).toBe(200);
    break;
  }
  await expect(switcher.locator(`[data-strategy="${proposed}"]`)).toHaveAttribute("aria-checked", "true");

  // Evaluation: the footer link, then back to the landing page through the wordmark.
  const evalLink = page.getByRole("contentinfo").getByRole("link", { name: /evaluation/i });
  await tabTo(page, evalLink, { back: true, max: 200 });
  await page.keyboard.press("Enter");
  await expect(page).toHaveURL(/\/evaluation$/);
  await expect(page.getByRole("heading", { level: 1, name: "Evaluation" })).toBeVisible();
  await expect(tid(page, "eval-empty").or(tid(page, "eval-report"))).toBeVisible();
  await tabTo(page, page.getByRole("link", { name: "Tastegraph" }).first(), { back: true, max: 200 });
  await page.keyboard.press("Enter");
  await expect(page).toHaveURL(/\/$/);
  await expect(page.getByRole("heading", { level: 1, name: "Taste, without the adjectives." })).toBeVisible();

  expect(await page.evaluate(() => Number(sessionStorage.getItem("e2e.mouse") ?? "0"))).toBe(0);
});

test("keyboard only: the skip link is the first stop and moves focus into the page", async ({ page }) => {
  await countMouse(page);
  for (const path of ["/", "/evaluation"]) {
    await page.goto(path);
    await expect(page.getByRole("heading", { level: 1 })).toBeVisible();
    await page.keyboard.press("Tab");
    const skip = page.getByRole("link", { name: "Skip to content" });
    await expect(skip).toBeFocused();
    await expect(skip).toBeInViewport();
    await page.keyboard.press("Enter");
    // Focus is now inside main, past the header's links.
    await expect.poll(() => page.evaluate(() => !!document.activeElement?.closest("main"))).toBe(true);
  }
  expect(await page.evaluate(() => Number(sessionStorage.getItem("e2e.mouse") ?? "0"))).toBe(0);
});
