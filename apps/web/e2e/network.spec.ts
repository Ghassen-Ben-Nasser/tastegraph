import { expect, test, type Page, type Route } from "@playwright/test";

import { adopt, EVENTS, expectNoSeriousAxe, isEventPost, seedSession, startFromLanding, tid } from "./support";

/**
 * Phase 3: what a person sees when the network or the API fails (DESIGN.md 12). Failures are
 * injected in the browser with `page.route` / `context.setOffline`; the API itself is the real one,
 * so every recovery is checked against the real server's answer.
 */
const topCard = (page: Page) => tid(page, "swipe-card").getAttribute("data-item-id");
/** A 503 problem the browser can read cross-origin (the API is on its own port). */
function unavailable(route: Route) {
  const origin = route.request().headers()["origin"] ?? "*";
  return route.fulfill({
    status: 503,
    contentType: "application/problem+json",
    headers: { "Retry-After": "1", "Access-Control-Allow-Origin": origin, "Access-Control-Expose-Headers": "Retry-After", Vary: "Origin" },
    body: JSON.stringify({ type: "about:blank", title: "Service Unavailable", status: 503 }),
  });
}
const toast = (page: Page, text: RegExp | string) => page.locator("[data-sonner-toast]").filter({ hasText: text });

test("a reaction that cannot reach the API rolls back, explains itself, and 'Try again' saves it", async ({ page }, info) => {
  await startFromLanding(page);
  await expect(tid(page, "swipe-card")).toBeVisible();
  const first = await topCard(page);

  // Every attempt (the first send and both automatic retries) is dropped.
  let aborted = 0;
  await page.route(EVENTS, async (route: Route) => {
    if (route.request().method() !== "POST") return route.fallback();
    aborted++;
    await route.abort("internetdisconnected");
  });
  await page.getByRole("button", { name: /^like/i }).click();
  // Optimistic: the card leaves at once ...
  await expect.poll(() => topCard(page)).not.toBe(first);
  // ... and comes back, with the reason, once the retries are spent.
  const failed = toast(page, "That reaction didn't save. The connection dropped. Try again.");
  await expect(failed).toBeVisible({ timeout: 10_000 });
  await expect.poll(() => topCard(page)).toBe(first);
  expect(aborted).toBe(3);
  await expectNoSeriousAxe(page, info, "rollback-toast");

  // The connection is back: "Try again" resends the same reaction and the server accepts it.
  await page.unroute(EVENTS);
  const saved = page.waitForResponse((r) => isEventPost(r.request()));
  await failed.getByRole("button", { name: "Try again" }).click();
  const response = await saved;
  expect(response.status()).toBe(201);
  const body = response.request().postDataJSON() as { event: { kind: string; item_id: string; verdict: string } };
  expect(body.event).toMatchObject({ kind: "swipe", item_id: first, verdict: "like" });
  await expect.poll(() => topCard(page)).not.toBe(first);
  await expect(failed).toHaveCount(0);
});

test("one dropped response is retried with the same Idempotency-Key and never shown", async ({ page }) => {
  await startFromLanding(page);
  await expect(tid(page, "swipe-card")).toBeVisible();
  const first = await topCard(page);

  const keys: string[] = [];
  let calls = 0;
  await page.route(EVENTS, async (route) => {
    if (route.request().method() !== "POST") return route.fallback();
    keys.push(route.request().headers()["idempotency-key"] ?? "");
    calls++;
    // The first attempt reaches the server but its answer is lost: the retry must be a replay.
    if (calls === 1) {
      await route.fetch();
      return route.abort("connectionreset");
    }
    return route.fallback();
  });
  const accepted = page.waitForResponse((r) => isEventPost(r.request()) && r.ok());
  await page.getByRole("button", { name: /^like/i }).click();
  expect([200, 201]).toContain((await accepted).status());
  expect(keys).toHaveLength(2);
  expect(keys[0]).toBe(keys[1]);
  await expect.poll(() => topCard(page)).not.toBe(first);
  await page.waitForTimeout(500);
  await expect(page.locator("[data-sonner-toast]")).toHaveCount(0);
});

test("API 503 on the first selection shows a calm error, and 'Try again' recovers", async ({ page, request }, info) => {
  const s = await seedSession(request, { pairs: false });
  await adopt(page, s);
  let refused = 0;
  await page.route(/\/v1\/sessions\/[^/]+\/next\?/, async (route) => {
    refused++;
    await unavailable(route);
  });
  await page.goto(`/s/${s.id}/compare`);
  const panel = page.getByText("Couldn't load the next pair.");
  await expect(panel).toBeVisible({ timeout: 15_000 });
  expect(refused).toBeGreaterThanOrEqual(1);
  await expect(tid(page, "pair")).toHaveCount(0);
  await expectNoSeriousAxe(page, info, "selection-503");

  await page.unroute(/\/v1\/sessions\/[^/]+\/next\?/);
  await page.getByRole("button", { name: "Try again" }).click();
  await expect(tid(page, "pair")).toBeVisible();
  await expect(tid(page, "pair-left")).toHaveAttribute("data-item-id", /.+/);
});

test("API 503 on one event is retried automatically and the reaction stays", async ({ page }) => {
  await startFromLanding(page);
  await expect(tid(page, "swipe-card")).toBeVisible();
  const first = await topCard(page);
  let calls = 0;
  await page.route(EVENTS, async (route) => {
    if (route.request().method() !== "POST") return route.fallback();
    calls++;
    if (calls === 1) {
      return unavailable(route);
    }
    return route.fallback();
  });
  const accepted = page.waitForResponse((r) => isEventPost(r.request()) && r.status() === 201);
  await page.keyboard.press("ArrowRight");
  await accepted;
  expect(calls).toBe(2);
  await expect.poll(() => topCard(page)).not.toBe(first);
  await expect(page.locator("[data-sonner-toast]")).toHaveCount(0);
});

test("offline: the banner explains, reactions are disabled, and they resume on reconnect", async ({ page, context }, info) => {
  await startFromLanding(page);
  await expect(tid(page, "swipe-card")).toBeVisible();
  const like = page.getByRole("button", { name: /^like/i });

  await context.setOffline(true);
  const banner = page.getByRole("status").filter({ hasText: "You're offline. Reactions will resume when you reconnect." });
  await expect(banner).toBeVisible();
  await expect(like).toBeDisabled();
  await expectNoSeriousAxe(page, info, "offline-banner");
  // The keyboard path is closed too: nothing is sent while offline.
  const before = await topCard(page);
  let sent = 0;
  page.on("request", (r) => isEventPost(r) && sent++);
  await tid(page, "swipe-deck").focus();
  await page.keyboard.press("ArrowRight");
  await page.waitForTimeout(400);
  expect(await topCard(page)).toBe(before);
  expect(sent).toBe(0);

  await context.setOffline(false);
  await expect(banner).toBeHidden();
  await expect(like).toBeEnabled();
  const saved = page.waitForResponse((r) => isEventPost(r.request()));
  await like.click();
  expect((await saved).status()).toBe(201);
  await expect.poll(() => topCard(page)).not.toBe(before);
});

test("a profile edit that fails rolls back and says why", async ({ page, request }, info) => {
  const s = await seedSession(request);
  await adopt(page, s);
  await page.goto(`/s/${s.id}/profile`);
  const facet = tid(page, "facet-card").first();
  await expect(facet).toBeVisible();
  const mute = facet.getByTestId("mute-facet");
  await expect(mute).toHaveAttribute("aria-pressed", "false");

  await page.route(/\/v1\/sessions\/[^/]+\/profile$/, (route) =>
    route.request().method() === "PATCH" ? route.abort("internetdisconnected") : route.fallback(),
  );
  await mute.click();
  const failed = toast(page, /didn't save\. The connection dropped\. Try again\./);
  await expect(failed).toBeVisible({ timeout: 10_000 });
  await expect(mute).toHaveAttribute("aria-pressed", "false");
  await expectNoSeriousAxe(page, info, "profile-rollback");

  // Nothing reached the server: a reload shows the facet still unmuted.
  await page.unroute(/\/v1\/sessions\/[^/]+\/profile$/);
  await page.reload();
  await expect(tid(page, "facet-card").first()).toBeVisible();
  await expect(page.locator('[data-testid="facet-card"][data-muted="true"]')).toHaveCount(0);
});

test("a recommendation reaction that fails offers 'Try again' and then saves", async ({ page, request }) => {
  const s = await seedSession(request, { grid: true });
  await adopt(page, s);
  await page.goto(`/s/${s.id}/recommendations`);
  const card = tid(page, "rec-card").first();
  await expect(card).toBeVisible();
  await page.route(EVENTS, (route) =>
    route.request().method() === "POST" ? route.abort("internetdisconnected") : route.fallback(),
  );
  await card.getByRole("button", { name: "Save" }).click();
  const failed = toast(page, "didn't save");
  await expect(failed).toBeVisible({ timeout: 10_000 });
  await expect(card.getByRole("button", { name: "Save" })).toHaveAttribute("aria-pressed", "false");

  await page.unroute(EVENTS);
  const saved = page.waitForResponse((r) => isEventPost(r.request()));
  await failed.getByRole("button", { name: "Try again" }).click();
  expect((await saved).status()).toBe(201);
  await expect(card.getByRole("button", { name: "Save" })).toHaveAttribute("aria-pressed", "true");
});
