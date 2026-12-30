import { randomUUID } from "node:crypto";

import AxeBuilder from "@axe-core/playwright";
import { expect, test, type APIRequestContext, type APIResponse, type Page } from "@playwright/test";

/**
 * Phase 2 UX review regressions that only a real layout engine can check (UX2-01, -02, -04, -05,
 * -08, -09, -14) plus the CSP (SEC-P2-04). Sessions are seeded straight through the API, then the
 * resume token is put where the app keeps it, so each check opens its page directly.
 */
const mock = process.env.E2E_MOCK === "1";
const API = process.env.E2E_API_URL ?? `http://localhost:${mock ? (process.env.MOCK_API_PORT ?? 8100) : 8000}`;

const tid = (page: Page, id: string) => page.getByTestId(id).filter({ visible: true });

interface Seeded {
  id: string;
  token: string;
}

/**
 * Seeding fires requests far faster than a person can, so on the real stack it can drain the
 * per-client rate bucket (429). Wait out `Retry-After` and resend the identical request (same
 * Idempotency-Key), as the API documents; anything else fails the test.
 */
async function withRateLimit(send: () => Promise<APIResponse>): Promise<APIResponse> {
  for (let attempt = 0; ; attempt++) {
    const res = await send();
    if (res.status() !== 429 || attempt >= 8) return res;
    const wait = Number(res.headers()["retry-after"] ?? "1");
    await new Promise((r) => setTimeout(r, 1000 * (Number.isFinite(wait) && wait > 0 ? Math.min(wait, 5) : 1)));
  }
}

async function post(request: APIRequestContext, s: Seeded, path: string, data: unknown) {
  const key = randomUUID();
  const res = await withRateLimit(() =>
    request.post(`${API}/v1/sessions/${s.id}${path}`, {
      headers: { Authorization: `Bearer ${s.token}`, "Idempotency-Key": key },
      data,
    }),
  );
  expect(res.ok(), `${path} ${res.status()}`).toBe(true);
  return res.json();
}

async function next(request: APIRequestContext, s: Seeded, mode: string, k: number) {
  const res = await withRateLimit(() =>
    request.get(`${API}/v1/sessions/${s.id}/next?mode=${mode}&k=${k}`, { headers: { Authorization: `Bearer ${s.token}` } }),
  );
  expect(res.ok()).toBe(true);
  return (await res.json()) as { items: { item: { id: string } }[] };
}

/** A session with Stage 1 and 2 done (mixed likes, so the profile has several facets). */
async function seed(request: APIRequestContext, { pairs = true } = {}): Promise<Seeded> {
  const created = await withRateLimit(() => request.post(`${API}/v1/sessions`, { data: {} }));
  expect(created.ok()).toBe(true);
  const body = (await created.json()) as { session: { id: string }; resume_token: string };
  const s = { id: body.session.id, token: body.resume_token };
  const ts = () => new Date().toISOString();
  for (let round = 0; round < 3; round++) {
    const sel = await next(request, s, "swipe", 6);
    for (const [i, it] of sel.items.entries()) {
      await post(request, s, "/events", { event: { kind: "swipe", item_id: it.item.id, verdict: i % 3 === 2 ? "dislike" : "like", dwell_ms: 800 }, client_ts: ts() });
    }
  }
  if (pairs) {
    for (let i = 0; i < 16; i++) {
      const sel = await next(request, s, "pair", 2);
      if (sel.items.length < 2) break;
      const outcomes = ["left", "right", "both", "neither"];
      await post(request, s, "/events", {
        event: { kind: "pair", left_id: sel.items[0]!.item.id, right_id: sel.items[1]!.item.id, outcome: outcomes[i % 4], dwell_ms: 900 },
        client_ts: ts(),
      });
    }
  }
  return s;
}

async function adopt(page: Page, s: Seeded) {
  await page.addInitScript(
    ([id, token]) => window.localStorage.setItem("tastegraph.sessions.v1", JSON.stringify([{ id, token, updatedAt: Date.now() }])),
    [s.id, s.token] as const,
  );
}

const overflowX = (page: Page) => page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);

test("UX2-01 / UX2-14: profile and Lab never scroll sideways on a phone", async ({ page, request, isMobile }) => {
  test.skip(!isMobile, "mobile layout check");
  const s = await seed(request);
  await adopt(page, s);
  await page.goto(`/s/${s.id}/profile`);
  await expect(tid(page, "facet-card").first()).toBeVisible();
  await expect(tid(page, "map-surface")).toBeVisible();
  expect(await overflowX(page)).toBeLessThanOrEqual(0);

  await page.goto(`/s/${s.id}/lab`);
  await expect(tid(page, "lab-reasoning").or(tid(page, "strategy-switcher")).first()).toBeVisible();
  await expect(tid(page, "latency-table")).toBeVisible();
  expect(await overflowX(page)).toBeLessThanOrEqual(0);
});

test("UX2-02: every facet card is in the page flow on desktop (no hidden inner scroll box)", async ({ page, request, isMobile }) => {
  test.skip(isMobile, "desktop layout check");
  await page.setViewportSize({ width: 1440, height: 900 });
  const s = await seed(request);
  await adopt(page, s);
  await page.goto(`/s/${s.id}/profile`);
  await expect(tid(page, "facet-card").first()).toBeVisible();
  const list = page.getByRole("list", { name: "Facets" }).filter({ visible: true });
  const box = await list.evaluate((el) => ({ overflowY: getComputedStyle(el).overflowY, scroll: el.scrollHeight, client: el.clientHeight }));
  expect(box.overflowY).toBe("visible");
  expect(box.scroll).toBeLessThanOrEqual(box.client + 1);
  // The last card can be scrolled into the page viewport.
  const last = tid(page, "facet-card").last();
  await last.scrollIntoViewIfNeeded();
  await expect(last).toBeInViewport({ ratio: 0.9 });
});

test("UX2-04: on a 1440x900 laptop the 3x3 grid and Continue fit the screen", async ({ page, request, isMobile }) => {
  test.skip(isMobile, "desktop layout check");
  await page.setViewportSize({ width: 1440, height: 900 });
  const s = await seed(request);
  await adopt(page, s);
  await page.goto(`/s/${s.id}/pick`);
  await expect(tid(page, "grid-tile")).toHaveCount(9);
  await expect(page.getByRole("button", { name: /^Continue/ }).filter({ visible: true })).toBeInViewport();
  await expect(page.getByRole("button", { name: /None of these/ }).filter({ visible: true })).toBeInViewport();
  await expect(tid(page, "grid-tile").nth(8)).toBeInViewport({ ratio: 0.9 });
});

test("UX2-08 / UX2-09: reacting never shifts the grid, and 'Not for me' keeps AA contrast", async ({ page, request, isMobile }) => {
  const s = await seed(request);
  await adopt(page, s);
  await page.goto(`/s/${s.id}/recommendations`);
  const cards = tid(page, "rec-card");
  await expect(cards.nth(3)).toBeVisible();
  const top = () => cards.first().evaluate((el) => el.getBoundingClientRect().top + window.scrollY);
  const before = await top();
  await cards.nth(0).getByRole("button", { name: "Like" }).click();
  await cards.nth(1).getByRole("button", { name: "Save" }).click();
  await cards.nth(2).getByRole("button", { name: /not for me/i }).click();
  await expect(page.getByRole("button", { name: /Refresh list/ })).toBeVisible();
  expect(await top()).toBe(before);

  await expect(cards.nth(2).getByTestId("verdict-chip")).toHaveText(/Not for me/);
  await page.waitForTimeout(400);
  const result = await new AxeBuilder({ page }).withTags(["wcag2aa"]).analyze();
  const contrast = result.violations.filter((v) => v.id === "color-contrast");
  expect(contrast.map((v) => v.nodes.map((n) => n.target.join(" ")).join(", ")), `axe color-contrast (${isMobile ? "mobile" : "desktop"})`).toEqual([]);
});

test("UX2-05: the Lab drawer opens on ` over the live stage, and the stage keeps working", async ({ page, request, isMobile }) => {
  test.skip(isMobile, "keyboard shortcut");
  const s = await seed(request, { pairs: false });
  await adopt(page, s);
  await page.goto(`/s/${s.id}/browse`);
  const card = tid(page, "swipe-card");
  await expect(card).toBeVisible();
  await expect(tid(page, "swipe-deck")).toBeFocused();
  await page.keyboard.press("`");
  const drawer = page.getByRole("dialog", { name: "Lab" });
  await expect(drawer).toBeVisible();
  await expect(tid(page, "lab-on-pill")).toBeVisible();
  const version = Number(await drawer.getByTestId("lab-drawer-body").getAttribute("data-state-version"));
  // Focus stayed on the deck: an arrow still swipes, and the drawer follows the new event.
  const before = await card.getAttribute("data-item-id");
  await page.keyboard.press("ArrowRight");
  await expect.poll(() => tid(page, "swipe-card").getAttribute("data-item-id")).not.toBe(before);
  await expect.poll(async () => Number(await drawer.getByTestId("lab-drawer-body").getAttribute("data-state-version"))).toBeGreaterThan(version);
  await page.waitForTimeout(400);
  const axe = await new AxeBuilder({ page }).include('[data-testid="lab-drawer"]').withTags(["wcag2a", "wcag2aa"]).analyze();
  expect(axe.violations.filter((v) => v.impact === "serious" || v.impact === "critical").map((v) => v.id)).toEqual([]);
  await page.keyboard.press("`");
  await expect(drawer).toBeHidden();
});

test("UX2-05: on a phone the header Lab button opens the drawer from the bottom", async ({ page, request, isMobile }) => {
  test.skip(!isMobile, "mobile layout check");
  const s = await seed(request, { pairs: false });
  await adopt(page, s);
  await page.goto(`/s/${s.id}/browse`);
  await expect(tid(page, "swipe-card")).toBeVisible();
  await tid(page, "lab-toggle").click();
  const drawer = page.getByRole("dialog", { name: "Lab" });
  await expect(drawer).toBeVisible();
  await expect(drawer.getByTestId("strategy-switcher")).toBeVisible();
  const box = (await drawer.boundingBox())!;
  const vh = page.viewportSize()!.height;
  expect(Math.round(box.y + box.height)).toBeGreaterThanOrEqual(vh - 1);
  expect(box.height).toBeLessThanOrEqual(vh * 0.71);
  await drawer.getByRole("button", { name: "Close Lab" }).click();
  await expect(drawer).toBeHidden();
});

test("SEC-P2-04: the CSP is sent and the app runs under it without violations", async ({ page, request }) => {
  const violations: string[] = [];
  page.on("console", (m) => {
    if (/Content[- ]Security[- ]Policy/i.test(m.text())) violations.push(m.text());
  });
  const res = await page.goto("/");
  expect(res?.headers()["content-security-policy"]).toContain("connect-src 'self'");
  await page.getByRole("button", { name: "Start discovering" }).click();
  await expect(tid(page, "swipe-card")).toBeVisible();
  await expect(tid(page, "swipe-card").locator("img").first()).toHaveJSProperty("complete", true);
  const s = await seed(request);
  await adopt(page, s);
  await page.goto(`/s/${s.id}/profile`);
  await expect(tid(page, "map-surface")).toBeVisible();
  await page.goto("/evaluation");
  await expect(page.getByRole("heading", { level: 1, name: "Evaluation" })).toBeVisible();
  expect(violations).toEqual([]);
});

/**
 * Review RV3-06 (b): the layout-shift guard checked for a class name only. This checks the
 * behaviour: while the report loads and after it renders, the site footer starts below the first
 * viewport, so its arrival cannot shift anything inside the viewport.
 */
test("Evaluation: the footer stays below the fold before and after the report renders", async ({ page }) => {
  let release: () => void = () => {};
  const gate = new Promise<void>((r) => (release = r));
  await page.route("**/v1/eval/report*", async (route) => {
    await gate;
    await route.continue();
  });
  await page.goto("/evaluation");
  await expect(page.getByRole("heading", { level: 1, name: "Evaluation" })).toBeVisible();
  const footerTop = () =>
    page.evaluate(() => {
      const f = document.querySelector("footer");
      return f ? { top: f.getBoundingClientRect().top + window.scrollY, vh: window.innerHeight } : null;
    });
  const loading = await footerTop();
  expect(loading).not.toBeNull();
  expect(loading!.top).toBeGreaterThanOrEqual(loading!.vh);
  release();
  await expect(page.getByTestId("eval-report").or(page.getByTestId("eval-empty")).first()).toBeVisible({ timeout: 20_000 });
  const ready = await footerTop();
  expect(ready!.top).toBeGreaterThanOrEqual(ready!.vh);
});
