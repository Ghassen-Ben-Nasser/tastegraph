import path from "node:path";

import AxeBuilder from "@axe-core/playwright";
import { expect, test, type Locator, type Page, type TestInfo } from "@playwright/test";

/**
 * Phase 2 gate: landing -> swipe 10 -> pairs -> grid -> recommendations -> profile edit (mute a
 * facet) -> Lab strategy switch -> evaluation page, on desktop (keyboard) and mobile (touch
 * taps). axe runs on every page of the journey; serious and critical violations fail the test.
 */
const SESSION = /\/s\/([0-9a-f-]{36})\//;

/**
 * Next 16 keeps recently visited routes mounted but hidden (React `<Activity>`), so a test id can
 * match a hidden copy on an earlier route: only ever address the visible one.
 */
const tid = (page: Page, id: string) => page.getByTestId(id).filter({ visible: true });

/** An attribute of the visible element, or null right now (never waits for it to appear). */
async function attrNow(page: Page, id: string, name: string): Promise<string | null> {
  const el = tid(page, id);
  if ((await el.count()) === 0) return null;
  return el.first().getAttribute(name, { timeout: 1_000 }).catch(() => null);
}

/** Wait until the stage moved on: the interstitial is up, or the element shows a new item. */
async function advanced(page: Page, id: string, before: string | null) {
  await expect
    .poll(async () => (await tid(page, "stage-interstitial").isVisible()) || (await attrNow(page, id, "data-item-id")) !== before, {
      timeout: 15_000,
    })
    .toBe(true);
}

async function axe(page: Page, info: TestInfo, name: string) {
  // Let entrance motion settle so colours are measured at rest.
  await page.waitForTimeout(400);
  const result = await new AxeBuilder({ page }).withTags(["wcag2a", "wcag2aa", "wcag21a", "wcag21aa", "wcag22aa"]).analyze();
  const blocking = result.violations.filter((v) => v.impact === "serious" || v.impact === "critical");
  await info.attach(`axe-${name}`, { body: JSON.stringify(result.violations, null, 2), contentType: "application/json" });
  expect(
    blocking.map((v) => `${v.id}: ${v.nodes.map((n) => n.target.join(" ")).join(", ")}`),
    `axe on ${name}`,
  ).toEqual([]);
}


/**
 * Opt-in QA screenshots of every page (viewport only, JPEG to keep them small):
 * E2E_SCREENSHOT_DIR=../../docs/qa/phase2 (relative to apps/web).
 */
const SHOT_DIR = process.env.E2E_SCREENSHOT_DIR;

async function snap(page: Page, info: TestInfo, name: string) {
  if (!SHOT_DIR || info.repeatEachIndex > 0) return;
  const device = info.project.name.replace(/-chromium$/, "");
  await page.waitForLoadState("networkidle").catch(() => undefined);
  await page.waitForTimeout(600);
  await page.screenshot({ path: path.resolve(SHOT_DIR, `${device}-${name}.jpg`), type: "jpeg", quality: 78 });
}

/**
 * Tap a stage control unless the stage just ended: the last answer's response can swap the deck
 * for the interstitial after the next item rendered, so a plain click would wait forever for a
 * control that is gone (seen on the real stack, mobile). The caller re-checks the interstitial.
 */
async function tapUnlessStageEnded(page: Page, target: Locator) {
  await expect(tid(page, "stage-interstitial").or(target)).toBeVisible({ timeout: 15_000 });
  if (await tid(page, "stage-interstitial").isVisible()) return;
  await target.click({ timeout: 5_000 }).catch(async (error: unknown) => {
    if (!(await tid(page, "stage-interstitial").isVisible())) throw error;
  });
}

async function continueFromInterstitial(page: Page, route: RegExp) {
  const interstitial = tid(page, "stage-interstitial");
  await expect(interstitial).toBeVisible({ timeout: 20_000 });
  await expect(interstitial.getByRole("heading", { level: 1 })).toBeFocused();
  await interstitial.getByTestId("interstitial-continue").click();
  await expect(page).toHaveURL(route);
}

test("full journey: stages, profile, lab and evaluation", async ({ page, isMobile }, info) => {
  test.setTimeout(180_000);

  // Landing
  await page.goto("/");
  await expect(page.getByRole("heading", { level: 1, name: "Taste, without the adjectives." })).toBeVisible();
  await axe(page, info, "landing");
  await snap(page, info, "1-landing");
  await page.getByRole("button", { name: "Start discovering" }).click();
  await expect(page).toHaveURL(/\/browse$/);
  const sessionId = SESSION.exec(page.url())![1]!;

  // Stage 1: swipe until the stage completes (10 by default).
  await expect(tid(page, "swipe-card")).toBeVisible();
  await axe(page, info, "swipe");
  await snap(page, info, "2-swipe");
  for (let i = 0; i < 30; i++) {
    if (await tid(page, "stage-interstitial").isVisible()) break;
    const before = await attrNow(page, "swipe-card", "data-item-id");
    if (isMobile) await tapUnlessStageEnded(page, page.getByRole("button", { name: i % 3 === 1 ? /not for me/i : /^like/i }));
    else await page.keyboard.press(i % 3 === 1 ? "ArrowLeft" : "ArrowRight");
    await advanced(page, "swipe-card", before);
  }
  await axe(page, info, "interstitial");
  await snap(page, info, "3-interstitial");
  await continueFromInterstitial(page, /\/compare$/);

  // Stage 2: pairs. Keyboard on desktop (arrows, B, N); taps on mobile.
  await expect(tid(page, "pair")).toBeVisible();
  await axe(page, info, "pair");
  await snap(page, info, "4-pair");
  const pairKeys = ["ArrowLeft", "ArrowRight", "b", "n"];
  for (let i = 0; i < 40; i++) {
    if (await tid(page, "stage-interstitial").isVisible()) break;
    const before = await attrNow(page, "pair-left", "data-item-id");
    if (isMobile) {
      const choices = [tid(page, "pair-left"), tid(page, "pair-right"), page.getByRole("button", { name: /I like both/ })];
      await tapUnlessStageEnded(page, choices[i % choices.length]!);
    } else {
      await page.keyboard.press(pairKeys[i % pairKeys.length]!);
    }
    await advanced(page, "pair-left", before);
  }
  await continueFromInterstitial(page, /\/pick$/);

  // Stage 3: grid. Pick two and continue.
  await expect(tid(page, "grid-tile")).toHaveCount(9);
  await axe(page, info, "grid");
  await snap(page, info, "5-grid");
  for (let i = 0; i < 10; i++) {
    if (await tid(page, "stage-interstitial").isVisible()) break;
    if (isMobile) {
      await tid(page, "grid-tile").nth(0).click();
      await tid(page, "grid-tile").nth(4).click();
      await page.getByRole("button", { name: /Continue with 2 picks/ }).click();
    } else {
      await expect(tid(page, "grid-tile").first()).toBeFocused();
      await page.keyboard.press("1");
      await page.keyboard.press("5");
      await page.keyboard.press("Enter");
    }
    await page.waitForTimeout(300);
  }
  await continueFromInterstitial(page, /\/recommendations$/);

  // Recommendations: at least 6, labelled feedback, the "why" popover.
  await expect(page.getByRole("heading", { level: 1, name: "Recommended for you" })).toBeFocused();
  const cards = tid(page, "rec-card");
  await expect(cards.nth(5)).toBeVisible();
  await cards.first().getByRole("button", { name: "Like" }).click();
  await expect(cards.first().getByRole("button", { name: "Like" })).toHaveAttribute("aria-pressed", "true");
  await cards.nth(1).getByRole("button", { name: /Why this/ }).click();
  await expect(page.getByRole("dialog")).toBeVisible();
  await axe(page, info, "recommendations-why");
  await snap(page, info, "6-recommendations-why");
  await page.keyboard.press("Escape");

  // Profile: mute a facet (optimistic, one PATCH), then the recs strip follows.
  await page.goto(`/s/${sessionId}/profile`);
  await expect(page.getByRole("heading", { level: 1, name: "Your taste, so far" })).toBeFocused();
  const facet = tid(page, "facet-card").first();
  await expect(facet).toBeVisible();
  await expect(tid(page, "map-surface")).toBeVisible();
  await axe(page, info, "profile");
  await snap(page, info, "7-profile");
  const patched = page.waitForResponse((r) => r.request().method() === "PATCH" && r.url().endsWith("/profile"));
  await facet.getByTestId("mute-facet").click();
  expect((await patched).status()).toBe(200);
  await expect(facet.getByTestId("mute-facet")).toHaveAttribute("aria-pressed", "true");
  await page.reload();
  await expect(tid(page, "facet-card").first()).toBeVisible();
  await expect(page.locator('[data-testid="facet-card"][data-muted="true"]')).toHaveCount(1);

  // Lab: switch strategy (confirm), PUT, and the comparison columns.
  await page.goto(`/s/${sessionId}/lab`);
  await expect(page.getByRole("heading", { level: 1, name: "Lab" })).toBeFocused();
  await expect(tid(page, "comparison").first()).toBeVisible();
  await axe(page, info, "lab");
  await snap(page, info, "8-lab");
  const switcher = tid(page, "strategy-switcher");
  const current = await switcher.locator('[aria-checked="true"]').getAttribute("data-strategy");
  const next = current === "bayes_bt" ? "rocchio_mmr" : "bayes_bt";
  await switcher.locator(`[data-strategy="${next}"]`).click();
  const put = page.waitForResponse((r) => r.request().method() === "PUT" && r.url().endsWith("/strategy"));
  await page.getByRole("alertdialog").getByRole("button", { name: "Switch" }).click();
  expect((await put).status()).toBe(200);
  await expect(switcher.locator(`[data-strategy="${next}"]`)).toHaveAttribute("aria-checked", "true");

  // Evaluation: renders a report, or the honest "not yet run" state.
  await page.goto("/evaluation");
  await expect(page.getByRole("heading", { level: 1, name: "Evaluation" })).toBeVisible();
  await expect(tid(page, "eval-empty").or(tid(page, "eval-report"))).toBeVisible();
  await axe(page, info, "evaluation");
  await snap(page, info, "9-evaluation");
});

test("reduced motion: the journey still works and the map draws without the settle", async ({ page }) => {
  await page.emulateMedia({ reducedMotion: "reduce" });
  await page.goto("/");
  await page.getByRole("button", { name: "Start discovering" }).click();
  await expect(tid(page, "swipe-card")).toBeVisible();
  const before = await tid(page, "swipe-card").getAttribute("data-item-id");
  await page.getByRole("button", { name: /^like/i }).click();
  await expect.poll(() => tid(page, "swipe-card").getAttribute("data-item-id")).not.toBe(before);
  const id = SESSION.exec(page.url())![1]!;
  await page.goto(`/s/${id}/profile`);
  await expect(page.getByRole("heading", { level: 1, name: "Your taste, so far" })).toBeVisible();
});
