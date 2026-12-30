import { expect, test, type Page } from "@playwright/test";

import { isEventPost, mouseDrag, startFromLanding, tid, touchDrag } from "./support";

/**
 * Phase 3: swipe gestures on the real stack. Desktop drags with the mouse, the mobile project
 * with real touch input (CDP touch events). Each committed drag must send exactly the verdict its
 * direction means; a short, slow drag snaps back and sends nothing.
 */
const topCard = (page: Page) => tid(page, "swipe-card").getAttribute("data-item-id");

type Verdict = "like" | "dislike" | "skip";

async function dragAndExpect(page: Page, isMobile: boolean, dx: number, dy: number, verdict: Verdict) {
  const card = tid(page, "swipe-card");
  const before = await topCard(page);
  const sent = page.waitForRequest((r) => isEventPost(r));
  if (isMobile) await touchDrag(page, card, dx, dy);
  else await mouseDrag(page, card, dx, dy);
  const request = await sent;
  const body = request.postDataJSON() as { event: { kind: string; item_id: string; verdict: string } };
  expect(body.event).toMatchObject({ kind: "swipe", item_id: before, verdict });
  expect((await request.response())?.status()).toBe(201);
  await expect.poll(() => topCard(page)).not.toBe(before);
}

test("drag right likes, drag left passes, drag down skips", async ({ page, isMobile }) => {
  await startFromLanding(page);
  await expect(tid(page, "swipe-card")).toBeVisible();
  const width = page.viewportSize()!.width;
  const height = page.viewportSize()!.height;
  await dragAndExpect(page, isMobile, width * 0.6, 0, "like");
  await dragAndExpect(page, isMobile, -width * 0.6, 0, "dislike");
  await dragAndExpect(page, isMobile, 0, height * 0.45, "skip");
});

test("a short slow drag snaps back and sends nothing", async ({ page, isMobile }) => {
  await startFromLanding(page);
  const card = tid(page, "swipe-card");
  await expect(card).toBeVisible();
  const before = await topCard(page);
  let sent = 0;
  page.on("request", (r) => isEventPost(r) && sent++);
  // 24 px over ~0.6 s: well under the commit distance and the flick velocity.
  if (isMobile) await touchDrag(page, card, 24, 0, 20);
  else await mouseDrag(page, card, 24, 0, 20);
  await page.waitForTimeout(800);
  expect(await topCard(page)).toBe(before);
  expect(sent).toBe(0);
  // It snapped back to rest, not off to one side.
  const box = (await card.boundingBox())!;
  const vw = page.viewportSize()!.width;
  expect(Math.abs(box.x + box.width / 2 - vw / 2)).toBeLessThan(vw * 0.1);
});

test("an upward drag never reacts", async ({ page, isMobile }) => {
  await startFromLanding(page);
  const card = tid(page, "swipe-card");
  await expect(card).toBeVisible();
  const before = await topCard(page);
  let sent = 0;
  page.on("request", (r) => isEventPost(r) && sent++);
  if (isMobile) await touchDrag(page, card, 0, -200);
  else await mouseDrag(page, card, 0, -200);
  await page.waitForTimeout(800);
  expect(await topCard(page)).toBe(before);
  expect(sent).toBe(0);
});
