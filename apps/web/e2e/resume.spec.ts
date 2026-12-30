import { expect, test } from "@playwright/test";

import { adopt, advanced, attrNow, isEventPost, seedSession, sessionIdOf, startFromLanding, tid } from "./support";

/**
 * Phase 3: a refresh (or coming back later) resumes at the same stage and in the same state:
 * the same card, pair or grid, the same counts, the same edits. `/s/{id}` itself routes to the
 * stage the API says is current.
 */
test("Stage 1: after a refresh the same card is on top and the count is kept", async ({ page }) => {
  await startFromLanding(page);
  for (let i = 0; i < 3; i++) {
    const before = await attrNow(page, "swipe-card", "data-item-id");
    const saved = page.waitForResponse((r) => isEventPost(r.request()));
    await page.getByRole("button", { name: /^like/i }).click();
    expect((await saved).status()).toBe(201);
    await advanced(page, "swipe-card", before);
  }
  const url = page.url();
  const top = await attrNow(page, "swipe-card", "data-item-id");
  const counter = await page.getByText(/\d+ of about \d+/).first().textContent();
  await page.reload();
  await expect(page).toHaveURL(url);
  await expect.poll(() => attrNow(page, "swipe-card", "data-item-id")).toBe(top);
  await expect(page.getByText(/\d+ of about \d+/).first()).toHaveText(counter!);
  // Recommendations are offered after 3 reactions, before and after the refresh.
  await expect(page.getByRole("navigation", { name: "Session" }).filter({ visible: true }).getByRole("link", { name: "Recommendations" })).toBeVisible();
});

test("the session root resumes at the current stage", async ({ page, request }) => {
  const s = await seedSession(request, { pairs: false });
  await adopt(page, s);
  await page.goto(`/s/${s.id}`);
  await expect(page).toHaveURL(new RegExp(`/s/${s.id}/(browse|compare)$`));
  const stage1Done = await seedSession(request);
  await adopt(page, stage1Done);
  await page.goto(`/s/${stage1Done.id}`);
  await expect(page).toHaveURL(new RegExp(`/s/${stage1Done.id}/(compare|pick)$`));
});

test("Stage 2: the same pair after a refresh", async ({ page, request }) => {
  const s = await seedSession(request, { pairs: false });
  await adopt(page, s);
  await page.goto(`/s/${s.id}/compare`);
  await expect(tid(page, "pair")).toBeVisible();
  // Answer one pair so the resume point is not the stage's first selection.
  const before = await attrNow(page, "pair-left", "data-item-id");
  const saved = page.waitForResponse((r) => isEventPost(r.request()));
  await tid(page, "pair-left").click();
  expect((await saved).status()).toBe(201);
  await advanced(page, "pair-left", before);
  const left = await attrNow(page, "pair-left", "data-item-id");
  const right = await attrNow(page, "pair-right", "data-item-id");
  await page.reload();
  await expect(tid(page, "pair")).toBeVisible();
  await expect.poll(() => attrNow(page, "pair-left", "data-item-id")).toBe(left);
  await expect.poll(() => attrNow(page, "pair-right", "data-item-id")).toBe(right);
});

test("Stage 3: the same nine pieces after a refresh", async ({ page, request }) => {
  const s = await seedSession(request);
  await adopt(page, s);
  await page.goto(`/s/${s.id}/pick`);
  await expect(tid(page, "grid-tile")).toHaveCount(9);
  const ids = () => tid(page, "grid-tile").evaluateAll((els) => els.map((e) => e.getAttribute("data-item-id")));
  const before = await ids();
  expect(new Set(before).size).toBe(9);
  await page.reload();
  await expect(tid(page, "grid-tile")).toHaveCount(9);
  await expect.poll(ids).toEqual(before);
});

test("recommendations keep their reactions and profile edits survive a refresh", async ({ page, request }) => {
  const s = await seedSession(request, { grid: true });
  await adopt(page, s);
  await page.goto(`/s/${s.id}/recommendations`);
  const first = tid(page, "rec-card").first();
  await expect(first).toBeVisible();
  const saved = page.waitForResponse((r) => isEventPost(r.request()));
  await first.getByRole("button", { name: "Save" }).click();
  const response = await saved;
  expect(response.status()).toBe(201);
  const savedId = (response.request().postDataJSON() as { event: { item_id: string } }).event.item_id;
  // After the refresh the saved piece is not offered again as if it were new. (Compare ids, not
  // titles: the catalog has distinct pieces with identical titles.)
  const listed = page.waitForResponse((r) => r.request().method() === "GET" && /\/v1\/sessions\/[^/]+\/recommendations\?/.test(r.url()) && r.ok());
  await page.reload();
  const fresh = (await (await listed).json()) as { items: { item: { id: string } }[] };
  await expect(tid(page, "rec-card").first()).toBeVisible();
  expect(fresh.items.map((x) => x.item.id)).not.toContain(savedId);
  await expect(tid(page, "rec-card")).toHaveCount(fresh.items.length);

  await page.goto(`/s/${s.id}/profile`);
  const facet = tid(page, "facet-card").first();
  await expect(facet).toBeVisible();
  const id = await facet.getAttribute("data-facet-id");
  const patched = page.waitForResponse((r) => r.request().method() === "PATCH" && r.url().endsWith("/profile"));
  await facet.getByTestId("mute-facet").click();
  expect((await patched).status()).toBe(200);
  await page.reload();
  await expect(page.locator(`[data-testid="facet-card"][data-facet-id="${id}"]`).filter({ visible: true })).toHaveAttribute("data-muted", "true");
});

test("a new tab on the landing page offers to resume", async ({ page, context }) => {
  await startFromLanding(page);
  const id = sessionIdOf(page);
  const before = await attrNow(page, "swipe-card", "data-item-id");
  await page.keyboard.press("ArrowRight");
  await advanced(page, "swipe-card", before);
  const top = await attrNow(page, "swipe-card", "data-item-id");
  await page.waitForTimeout(300);

  const other = await context.newPage();
  await other.goto("/");
  const resume = other.getByRole("link", { name: "Resume where you left off" }).first();
  await expect(resume).toBeVisible();
  await resume.click();
  await expect(other).toHaveURL(new RegExp(`/s/${id}/`));
  await expect.poll(() => attrNow(other, "swipe-card", "data-item-id")).toBe(top);
});
