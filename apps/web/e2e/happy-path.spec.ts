import { expect, test, type Page, type TestInfo } from "@playwright/test";
import path from "node:path";

/**
 * Phase 1 gate: landing -> start -> 10 swipes -> recommendations (>= 6 items).
 * Desktop uses the keyboard; the mobile project swipes with real touch input.
 */
const SWIPES = 10;
const MIN_RECS = 6;

/** Opt-in documentation screenshots: E2E_SCREENSHOT_DIR=../../docs/qa/phase1 (relative to apps/web). */
const SHOT_DIR = process.env.E2E_SCREENSHOT_DIR;

async function snap(page: Page, info: TestInfo, name: string) {
  if (!SHOT_DIR) return;
  const device = info.project.name.replace(/-chromium$/, "");
  // Let image decode / entrance motion settle so the capture shows the real resting state.
  await page.waitForLoadState("networkidle").catch(() => undefined);
  await page.waitForTimeout(600);
  await page.screenshot({ path: path.resolve(SHOT_DIR, `${device}-${name}.png`) });
}

async function startSession(page: Page, info?: TestInfo) {
  await page.goto("/");
  await expect(page.getByRole("heading", { level: 1, name: "Taste, without the adjectives." })).toBeVisible();
  if (info) await snap(page, info, "1-landing");
  await page.getByRole("button", { name: "Start discovering" }).click();
  await expect(page).toHaveURL(/\/s\/[0-9a-f-]{36}\/browse$/);
  await expect(page.getByTestId("swipe-card")).toBeVisible();
  await expectCardObjectNotUpscaled(page);
  if (info) await snap(page, info, "2-swipe-deck");
}

/** Review UX-03: the card's object box never exceeds the 256 px source in CSS px. */
async function expectCardObjectNotUpscaled(page: Page) {
  const object = page.getByTestId("swipe-card").getByTestId("plinth-object");
  const box = await object.boundingBox();
  if (!box) throw new Error("plinth object has no box");
  expect(box.width).toBeLessThanOrEqual(256.5);
  expect(box.height).toBeLessThanOrEqual(256.5);
}

const topCardId = (page: Page) => page.getByTestId("swipe-card").getAttribute("data-item-id");

async function expectRecommendations(page: Page, info: TestInfo) {
  await expect(page).toHaveURL(/\/s\/[0-9a-f-]{36}\/recommendations$/, { timeout: 20_000 });
  await expect(page.getByRole("heading", { level: 1, name: "Recommended for you" })).toBeVisible();
  const cards = page.getByTestId("rec-card");
  await expect(cards.nth(MIN_RECS - 1)).toBeVisible();
  expect(await cards.count()).toBeGreaterThanOrEqual(MIN_RECS);
  // Keyboard users land on the page heading, not in the footer (review UX-04).
  await expect(page.getByRole("heading", { level: 1, name: "Recommended for you" })).toBeFocused();
  await snap(page, info, "3-recommendations");
}

/** Touch swipe through CDP so Chromium emits real touch-derived pointer events. */
async function touchSwipe(page: Page, dx: number, dy = 0) {
  const card = page.getByTestId("swipe-card");
  const box = await card.boundingBox();
  if (!box) throw new Error("swipe card has no box");
  const x = box.x + box.width / 2;
  const y = box.y + box.height / 2;
  const cdp = await page.context().newCDPSession(page);
  await cdp.send("Input.dispatchTouchEvent", { type: "touchStart", touchPoints: [{ x, y }] });
  const steps = 8;
  for (let i = 1; i <= steps; i++) {
    await cdp.send("Input.dispatchTouchEvent", {
      type: "touchMove",
      touchPoints: [{ x: x + (dx * i) / steps, y: y + (dy * i) / steps }],
    });
  }
  await cdp.send("Input.dispatchTouchEvent", { type: "touchEnd", touchPoints: [] });
  await cdp.detach();
}

test("desktop: keyboard swipes lead to recommendations", async ({ page, isMobile }, info) => {
  test.skip(isMobile, "keyboard flow runs on the desktop project");
  await startSession(page, info);
  await expect(page.getByTestId("swipe-deck")).toBeFocused();

  for (let i = 0; i < SWIPES; i++) {
    if (page.url().includes("/recommendations")) break;
    const before = await topCardId(page);
    await page.keyboard.press(i % 3 === 1 ? "ArrowLeft" : "ArrowRight");
    if (i < SWIPES - 1) {
      await expect.poll(() => topCardId(page)).not.toBe(before);
    }
  }
  await expectRecommendations(page, info);
});

test("mobile: touch swipes lead to recommendations", async ({ page, isMobile }, info) => {
  test.skip(!isMobile, "touch flow runs on the mobile project");
  await startSession(page, info);
  const width = page.viewportSize()?.width ?? 400;

  for (let i = 0; i < SWIPES; i++) {
    if (page.url().includes("/recommendations")) break;
    const before = await topCardId(page);
    await touchSwipe(page, (i % 3 === 1 ? -1 : 1) * width * 0.6);
    if (i < SWIPES - 1) {
      await expect.poll(() => topCardId(page)).not.toBe(before);
    }
  }
  await expectRecommendations(page, info);
});

test("refresh resumes the same session", async ({ page }) => {
  await startSession(page);
  const url = page.url();
  const before = await topCardId(page);
  await page.reload();
  await expect(page).toHaveURL(url);
  await expect.poll(() => topCardId(page)).toBe(before);
});

test("undo retracts a saved swipe on the real API", async ({ page }) => {
  // Review C2: the mock implemented PATCH .../profile while the real API answered 405, so this
  // runs against whatever stack E2E_BASE_URL points at and checks the server's answer.
  await startSession(page);
  const first = await topCardId(page);
  const saved = page.waitForResponse((r) => r.request().method() === "POST" && r.url().includes("/events"));
  await page.getByRole("button", { name: /^like/i }).click();
  expect((await saved).status()).toBe(201);
  await expect.poll(() => topCardId(page)).not.toBe(first);

  const undone = page.waitForResponse((r) => r.request().method() === "PATCH" && r.url().endsWith("/profile"));
  await page.getByRole("button", { name: /undo/i }).click();
  const response = await undone;
  expect(response.status()).toBe(200);
  expect((await response.json()).seqs).toHaveLength(1);
  await expect.poll(() => topCardId(page)).toBe(first);
  await page.waitForTimeout(500);
  await expect(page.getByText(/didn't save/)).toHaveCount(0);
});
