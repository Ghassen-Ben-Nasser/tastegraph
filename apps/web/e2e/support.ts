import { randomUUID } from "node:crypto";

import AxeBuilder from "@axe-core/playwright";
import { expect, type APIRequestContext, type APIResponse, type Locator, type Page, type Request, type TestInfo } from "@playwright/test";

/**
 * Shared helpers for the Phase 3 end-to-end suite. Every spec runs against the real compose stack
 * (`make up && make seed`, then `make e2e`); nothing here assumes which strategy is served or what
 * it picks: assertions are about what the product does with whatever the API returns.
 */
export const mock = process.env.E2E_MOCK === "1";
export const API = process.env.E2E_API_URL ?? `http://localhost:${mock ? (process.env.MOCK_API_PORT ?? 8100) : 8000}`;

export const SESSION_URL = /\/s\/([0-9a-f-]{36})\//;
export const STORE_KEY = "tastegraph.sessions.v1";

/**
 * Next 16 keeps recently visited routes mounted but hidden (React `<Activity>`), so a test id can
 * match a hidden copy on an earlier route: only ever address the visible one.
 */
export const tid = (page: Page, id: string) => page.getByTestId(id).filter({ visible: true });

/** An attribute of the visible element, or null right now (never waits for it to appear). */
export async function attrNow(page: Page, id: string, name: string): Promise<string | null> {
  const el = tid(page, id);
  if ((await el.count()) === 0) return null;
  return el.first().getAttribute(name, { timeout: 1_000 }).catch(() => null);
}

/** Wait until the stage moved on: the interstitial is up, or the element shows a new item. */
export async function advanced(page: Page, id: string, before: string | null) {
  await expect
    .poll(async () => (await tid(page, "stage-interstitial").isVisible()) || (await attrNow(page, id, "data-item-id")) !== before, {
      timeout: 15_000,
    })
    .toBe(true);
}

export function sessionIdOf(page: Page): string {
  const m = SESSION_URL.exec(page.url());
  if (!m) throw new Error(`not on a session page: ${page.url()}`);
  return m[1]!;
}

/**
 * Let entrance motion settle so colours are measured at rest. A fixed pause is not enough
 * against a real network (a late fetch re-keys the recs strip and replays its fade), so also
 * wait, up to 2 s, until no opacity inside <main> changes between two samples 100 ms apart.
 * Elements that stay translucent on purpose do not hold it up.
 */
export async function settleMotion(page: Page): Promise<void> {
  await page.waitForTimeout(400);
  await page
    .waitForFunction(
      () => {
        const w = window as unknown as { __tgOpacity?: string };
        const now = [...document.querySelectorAll("main *")]
          .map((el) => getComputedStyle(el).opacity)
          .join(",");
        const still = w.__tgOpacity === now;
        w.__tgOpacity = now;
        return still;
      },
      undefined,
      { timeout: 2_000, polling: 100 },
    )
    .catch(() => undefined);
}

/** Serious and critical axe violations (WCAG 2.2 AA tags) on the page, or inside `include`. */
export async function expectNoSeriousAxe(page: Page, info: TestInfo, name: string, include?: string) {
  await settleMotion(page);
  let builder = new AxeBuilder({ page }).withTags(["wcag2a", "wcag2aa", "wcag21a", "wcag21aa", "wcag22aa"]);
  if (include) builder = builder.include(include);
  const result = await builder.analyze();
  const blocking = result.violations.filter((v) => v.impact === "serious" || v.impact === "critical");
  await info.attach(`axe-${name}`, { body: JSON.stringify(result.violations, null, 2), contentType: "application/json" });
  expect(
    blocking.map((v) => `${v.id}: ${v.nodes.map((n) => n.target.join(" ")).join(", ")}`),
    `axe on ${name}`,
  ).toEqual([]);
  // Every screen names itself with exactly one visible top-level heading (axe only rates a
  // missing one "moderate", but screen-reader users navigate by it).
  if (!include) await expect(page.locator("main h1").filter({ visible: true }), `one <h1> on ${name}`).toHaveCount(1);
}

// ------------------------------------------------------------------ seeding through the API

export interface Seeded {
  id: string;
  token: string;
}

/**
 * The API's per-client token bucket (`rate_limit_per_s` 20, `rate_limit_burst` 60, the
 * defaults in `services/api/src/tastegraph_api/settings.py`), mirrored from the requests these
 * helpers send. Every worker shares one client IP, which is why the real stack runs one worker.
 * The mirror is a lower bound on what the API charged (state reads also pay for replaying the
 * log, SEC-P4-01), so it can only make {@link settleRateBucket} wait too little, never forever.
 */
export const RATE_PER_S = 20;
export const RATE_BURST = 60;
const bucket = { tokens: RATE_BURST, at: Date.now() };

function refill(now = Date.now()): void {
  bucket.tokens = Math.min(RATE_BURST, bucket.tokens + ((now - bucket.at) / 1000) * RATE_PER_S);
  bucket.at = now;
}

function spendToken(): void {
  refill();
  bucket.tokens -= 1;
}

/** Milliseconds until the mirrored bucket is full again (0 when it is). */
export function rateBucketRefillMs(now = Date.now()): number {
  refill(now);
  return Math.ceil(((RATE_BURST - bucket.tokens) / RATE_PER_S) * 1000);
}

/**
 * Wait until the bucket the seeding drained has refilled, so the page's own first requests are
 * not refused with 429 (Phase 5 verification P5V-02: the recommendations page and the Lab
 * drawer failed on the second `--repeat-each` run right after a ~70-request seeding burst).
 * A no-op against the mock API, which has no rate limit.
 */
export async function settleRateBucket(): Promise<void> {
  if (mock) return;
  const ms = rateBucketRefillMs();
  if (ms > 0) await new Promise((r) => setTimeout(r, ms));
}

/**
 * Seeding fires requests far faster than a person can, so on the real stack it can drain the
 * per-client rate bucket (429). Wait out `Retry-After` and resend the identical request (same
 * Idempotency-Key), as the API documents; anything else is returned to the caller.
 */
export async function withRateLimit(send: () => Promise<APIResponse>): Promise<APIResponse> {
  for (let attempt = 0; ; attempt++) {
    spendToken();
    const res = await send();
    if (res.status() === 429) bucket.tokens = Math.min(bucket.tokens, 0);
    if (res.status() !== 429 || attempt >= 30) return res;
    const wait = Number(res.headers()["retry-after"] ?? "1");
    await new Promise((r) => setTimeout(r, 1000 * (Number.isFinite(wait) && wait > 0 ? Math.min(wait, 5) : 1)));
  }
}

const auth = (s: Seeded) => ({ Authorization: `Bearer ${s.token}` });

export async function createSession(request: APIRequestContext): Promise<Seeded> {
  const created = await withRateLimit(() => request.post(`${API}/v1/sessions`, { data: {} }));
  expect(created.ok(), `create session ${created.status()}`).toBe(true);
  const body = (await created.json()) as { session: { id: string }; resume_token: string };
  return { id: body.session.id, token: body.resume_token };
}

export async function apiPost(request: APIRequestContext, s: Seeded, path: string, data: unknown) {
  const key = randomUUID();
  const res = await withRateLimit(() =>
    request.post(`${API}/v1/sessions/${s.id}${path}`, { headers: { ...auth(s), "Idempotency-Key": key }, data }),
  );
  expect(res.ok(), `${path} ${res.status()} ${await res.text()}`).toBe(true);
  return res.json();
}

export async function apiGet<T>(request: APIRequestContext, s: Seeded, path: string): Promise<T> {
  const res = await withRateLimit(() => request.get(`${API}/v1/sessions/${s.id}${path}`, { headers: auth(s) }));
  expect(res.ok(), `${path} ${res.status()}`).toBe(true);
  return (await res.json()) as T;
}

export async function apiPatchProfile(request: APIRequestContext, s: Seeded, edits: unknown[]) {
  const profile = await apiGet<{ state_version: number }>(request, s, "/profile");
  const res = await withRateLimit(() =>
    request.patch(`${API}/v1/sessions/${s.id}/profile`, {
      headers: { ...auth(s), "Idempotency-Key": randomUUID() },
      data: { edits, expected_state_version: profile.state_version },
    }),
  );
  expect(res.ok(), `PATCH profile ${res.status()} ${await res.text()}`).toBe(true);
  return res.json();
}

export async function apiSetStrategy(request: APIRequestContext, s: Seeded, strategy: string) {
  const res = await withRateLimit(() =>
    request.put(`${API}/v1/sessions/${s.id}/strategy`, { headers: { ...auth(s), "Idempotency-Key": randomUUID() }, data: { strategy } }),
  );
  expect(res.ok(), `PUT strategy ${res.status()} ${await res.text()}`).toBe(true);
}

interface SelectionBody {
  items: { item: { id: string } }[];
}

export const nextSelection = (request: APIRequestContext, s: Seeded, mode: string, k: number) =>
  apiGet<SelectionBody>(request, s, `/next?mode=${mode}&k=${k}`);

const ts = () => new Date().toISOString();

/**
 * A session with Stage 1 done (and Stage 2 unless `pairs: false`): mixed likes, so a multi-facet
 * strategy has several facets to show. `grid: true` also answers Stage 3.
 */
export async function seedSession(request: APIRequestContext, { pairs = true, grid = false } = {}): Promise<Seeded> {
  const s = await createSession(request);
  for (let round = 0; round < 3; round++) {
    const sel = await nextSelection(request, s, "swipe", 6);
    for (const [i, it] of sel.items.entries()) {
      await apiPost(request, s, "/events", {
        event: { kind: "swipe", item_id: it.item.id, verdict: i % 3 === 2 ? "dislike" : "like", dwell_ms: 800 },
        client_ts: ts(),
      });
    }
  }
  if (pairs) {
    const outcomes = ["left", "right", "both", "neither"];
    for (let i = 0; i < 16; i++) {
      const sel = await nextSelection(request, s, "pair", 2);
      if (sel.items.length < 2) break;
      await apiPost(request, s, "/events", {
        event: { kind: "pair", left_id: sel.items[0]!.item.id, right_id: sel.items[1]!.item.id, outcome: outcomes[i % 4], dwell_ms: 900 },
        client_ts: ts(),
      });
    }
  }
  if (grid) {
    const sel = await nextSelection(request, s, "grid", 9);
    const ids = sel.items.map((x) => x.item.id);
    await apiPost(request, s, "/events", {
      event: { kind: "grid", shown_ids: ids, picked_ids: ids.slice(0, 2), dwell_ms: 1500 },
      client_ts: ts(),
    });
  }
  return s;
}

/** Put the seeded session where the app keeps resume tokens, before any page script runs. */
export async function adopt(page: Page, s: Seeded) {
  await settleRateBucket();
  await page.addInitScript(
    ([key, id, token]) => {
      // Only seed once per tab: a reload must keep whatever the app wrote since.
      if (window.sessionStorage.getItem("e2e.adopted") === id) return;
      window.sessionStorage.setItem("e2e.adopted", id);
      window.localStorage.setItem(key, JSON.stringify([{ id, token, updatedAt: Date.now() }]));
    },
    [STORE_KEY, s.id, s.token] as const,
  );
}

// ------------------------------------------------------------------ the UI journey

/**
 * Landing -> "Start discovering" -> Stage 1. Session creation has its own small rate bucket; when
 * a long run drains it the button explains the wait, so wait and press again like a person would.
 */
export async function startFromLanding(page: Page, how: "click" | "keyboard" = "click") {
  await page.goto("/");
  await expect(page.getByRole("heading", { level: 1, name: "Taste, without the adjectives." })).toBeVisible();
  const start = page.getByRole("button", { name: "Start discovering" });
  for (let attempt = 0; attempt < 20; attempt++) {
    if (how === "click") await start.click();
    else {
      await start.focus();
      await page.keyboard.press("Enter");
    }
    const outcome = await Promise.race([
      page.waitForURL(/\/s\/[0-9a-f-]{36}\/browse$/, { timeout: 15_000 }).then(() => "ok" as const),
      page
        .getByText("Too many requests in a short time.")
        .waitFor({ timeout: 15_000 })
        .then(() => "limited" as const),
    ]);
    if (outcome === "ok") return;
    await page.waitForTimeout(2_500);
  }
  throw new Error("session creation stayed rate-limited");
}

/**
 * Tap a stage control unless the stage just ended: the last answer's response can swap the deck
 * for the interstitial after the next item rendered, so a plain click would wait forever for a
 * control that is gone (seen on the real stack, mobile). The caller re-checks the interstitial.
 */
export async function tapUnlessStageEnded(page: Page, target: Locator) {
  await expect(tid(page, "stage-interstitial").or(target)).toBeVisible({ timeout: 15_000 });
  if (await tid(page, "stage-interstitial").isVisible()) return;
  await target.click({ timeout: 5_000 }).catch(async (error: unknown) => {
    if (!(await tid(page, "stage-interstitial").isVisible())) throw error;
  });
}

/** `POST /v1/sessions/{id}/events`, with or without the `next_mode` / `next_k` query. */
export const EVENTS = /\/v1\/sessions\/[^/]+\/events(?:\?.*)?$/;

export const isEventPost = (r: Request) => r.method() === "POST" && EVENTS.test(r.url());

/** Touch swipe through CDP so Chromium emits real touch-derived pointer events. */
export async function touchDrag(page: Page, target: Locator, dx: number, dy = 0, steps = 8) {
  const box = await target.boundingBox();
  if (!box) throw new Error("drag target has no box");
  const x = box.x + box.width / 2;
  const y = box.y + box.height / 2;
  const cdp = await page.context().newCDPSession(page);
  await cdp.send("Input.dispatchTouchEvent", { type: "touchStart", touchPoints: [{ x, y }] });
  for (let i = 1; i <= steps; i++) {
    await cdp.send("Input.dispatchTouchEvent", { type: "touchMove", touchPoints: [{ x: x + (dx * i) / steps, y: y + (dy * i) / steps }] });
    if (steps > 8) await page.waitForTimeout(30);
  }
  await cdp.send("Input.dispatchTouchEvent", { type: "touchEnd", touchPoints: [] });
  await cdp.detach();
}

/** Mouse drag with real pointer events (desktop). Slow drags carry no release velocity. */
export async function mouseDrag(page: Page, target: Locator, dx: number, dy = 0, steps = 12) {
  const box = await target.boundingBox();
  if (!box) throw new Error("drag target has no box");
  const x = box.x + box.width / 2;
  const y = box.y + box.height / 2;
  await page.mouse.move(x, y);
  await page.mouse.down();
  for (let i = 1; i <= steps; i++) {
    await page.mouse.move(x + (dx * i) / steps, y + (dy * i) / steps);
    if (steps > 12) await page.waitForTimeout(30);
  }
  await page.mouse.up();
}

interface SessionBody {
  progress: { current_stage: number; stages: { stage: number; mode: string; target: number; completed: number }[] };
}

/**
 * A session one answer short of finishing `mode`'s stage (earlier stages done), so the next answer
 * in the UI ends the stage and shows its interstitial.
 */
export async function seedOneShortOf(request: APIRequestContext, mode: "swipe" | "pair" | "grid"): Promise<Seeded> {
  const s = await createSession(request);
  const order = ["swipe", "pair", "grid"] as const;
  for (const m of order) {
    for (let guard = 0; guard < 60; guard++) {
      const { progress } = await apiGet<SessionBody>(request, s, "");
      const stage = progress.stages.find((x) => x.mode === m)!;
      const left = stage.target - stage.completed;
      if (m === mode ? left <= 1 : left <= 0) break;
      if (m === "swipe") {
        const sel = await nextSelection(request, s, "swipe", 1);
        await apiPost(request, s, "/events", {
          event: { kind: "swipe", item_id: sel.items[0]!.item.id, verdict: guard % 3 === 2 ? "dislike" : "like", dwell_ms: 800 },
          client_ts: ts(),
        });
      } else if (m === "pair") {
        const sel = await nextSelection(request, s, "pair", 2);
        await apiPost(request, s, "/events", {
          event: { kind: "pair", left_id: sel.items[0]!.item.id, right_id: sel.items[1]!.item.id, outcome: guard % 2 ? "left" : "right", dwell_ms: 900 },
          client_ts: ts(),
        });
      } else {
        const sel = await nextSelection(request, s, "grid", 9);
        const ids = sel.items.map((x) => x.item.id);
        await apiPost(request, s, "/events", { event: { kind: "grid", shown_ids: ids, picked_ids: ids.slice(0, 2), dwell_ms: 1500 }, client_ts: ts() });
      }
    }
    if (m === mode) break;
  }
  return s;
}

interface CatalogMapBody {
  item_ids: string[];
  categories: string[];
  category_index: number[];
}

/**
 * A session with two clearly separate tastes: likes from two categories, dislikes from a third,
 * so a multi-facet strategy finds two facets. Category pairs are tried in order (the catalog may
 * change; the last pair matches the mock API's categories, which skips the real-catalog pairs
 * whose categories it lacks); the first pair that the given check accepts is returned.
 *
 * Every reaction answers an item the API served (review SEC-P4-02: a swipe or feed event on an
 * item that was never served is 422 `not-served`). The reactions are feed verdicts on served
 * recommendation pages: a page holds up to 100 items, so a few pages reach `n` per category,
 * and the other items on a page need no answer.
 */
export async function seedTwoTastes(
  request: APIRequestContext,
  accept: (s: Seeded) => Promise<boolean>,
  pairs: readonly (readonly [string, string, string])[] = [
    ["lamp", "rug", "table"],
    ["sofa", "wall_art", "table"],
    ["mirror", "planter", "chair"],
    // More real-catalog pairs (Phase 5 verification): a session with two liked categories gets
    // two facets only about half the time, so three pairs alone left a full-catalog run with no
    // accepted session in 1 of 12 tests of a `--repeat-each=3` run.
    ["bed", "wall_art", "chair"],
    ["rug", "light_fixture", "sofa"],
    ["planter", "sofa", "table"],
    ["chair", "lighting", "table"],
  ],
  n = 12,
  maxPages = 8,
): Promise<Seeded> {
  const res = await withRateLimit(() => request.get(`${API}/v1/catalog/map`));
  expect(res.ok()).toBe(true);
  const map = (await res.json()) as CatalogMapBody;
  const categoryOf = new Map<string, string>();
  const sizes = new Map<string, number>();
  map.item_ids.forEach((id, i) => {
    const c = map.categories[map.category_index[i] ?? -1] ?? "";
    categoryOf.set(id, c);
    sizes.set(c, (sizes.get(c) ?? 0) + 1);
  });
  for (const [likeA, likeB, dislike] of pairs) {
    if ([likeA, likeB, dislike].some((c) => (sizes.get(c) ?? 0) < n)) continue;
    const s = await createSession(request);
    const want = new Map<string, { verdict: "like" | "dislike"; left: number }>([
      [likeA, { verdict: "like", left: n }],
      [likeB, { verdict: "like", left: n }],
      [dislike, { verdict: "dislike", left: n }],
    ]);
    const answered = new Set<string>();
    for (let page = 0; page < maxPages && [...want.values()].some((w) => w.left > 0); page++) {
      const recs = await apiGet<{ items: { item: { id: string } }[] }>(request, s, "/recommendations?n=100");
      let posted = 0;
      for (const { item } of recs.items) {
        const w = want.get(categoryOf.get(item.id) ?? "");
        if (!w || w.left === 0 || answered.has(item.id)) continue;
        await apiPost(request, s, "/events", { event: { kind: "feed", item_id: item.id, verdict: w.verdict, dwell_ms: 800 }, client_ts: ts() });
        answered.add(item.id);
        w.left -= 1;
        posted += 1;
      }
      if (posted === 0) break;
    }
    if (want.get(likeA)!.left > 0 || want.get(likeB)!.left > 0) continue;
    if (await accept(s)) return s;
  }
  throw new Error("no category pair produced a session the check accepts");
}

/**
 * Propose and confirm a switch. The Lab has its own small rate bucket (burst 5, then 1/s) that the
 * page's own comparisons share; when it is drained the switch is refused with 429 and the page says
 * the Lab is busy and for how long. Wait that long and switch again, as a person would.
 */
export async function switchTo(page: Page, target: string, scope: Page | Locator = page) {
  const switcher = scope === page ? tid(page, "strategy-switcher") : scope.getByTestId("strategy-switcher");
  for (let attempt = 0; ; attempt++) {
    await switcher.locator(`[data-strategy="${target}"]`).click();
    const dialog = scope.getByRole("alertdialog");
    await expect(dialog).toContainText("Your reactions are kept and replayed");
    const put = page.waitForResponse((r) => r.request().method() === "PUT" && r.url().endsWith("/strategy"));
    await dialog.getByRole("button", { name: "Switch" }).click();
    const res = await put;
    if (res.status() === 429 && attempt < 5) {
      const toast = page.locator("[data-sonner-toast]").filter({ hasText: /The switch didn't save\. The Lab is busy; wait \d+ seconds?/ });
      await expect(toast).toBeVisible();
      await expect(switcher.locator(`[data-strategy="${target}"]`)).toHaveAttribute("aria-checked", "false");
      await page.waitForTimeout(1000 * Math.min(5, Number(res.headers()["retry-after"] ?? "1") || 1));
      continue;
    }
    expect(res.status()).toBe(200);
    expect(res.request().postDataJSON()).toEqual({ strategy: target });
    await expect(switcher.locator(`[data-strategy="${target}"]`)).toHaveAttribute("aria-checked", "true");
    await expect(switcher.locator('[aria-checked="true"]')).toHaveCount(1);
    return (await res.json()) as { previous_strategy: string; replayed_events: number };
  }
}
