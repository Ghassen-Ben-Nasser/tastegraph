import { expect, test, type Page, type Response } from "@playwright/test";

import { API, adopt, apiGet, expectNoSeriousAxe, seedOneShortOf, sessionIdOf, settleRateBucket, tid } from "./support";

/**
 * Early results after stage 1, and the landing page's example result (desktop and mobile).
 *
 * 1. Stage 1 ends: the early-results screen shows six recommendations (with "Why this?") and the
 *    first look, then "Refine with quick comparisons" (stage 2) or "Skip to my recommendations".
 *    Either choice is a `POST .../journey` event; the recommendations page keeps stage 2 one tap
 *    away.
 * 2. "See an example result →" clones a fresh, pre-filled session per visitor and opens its
 *    profile: at least two looks, the map and recommendations.
 */

const journeyPost = (page: Page) =>
  page.waitForResponse((r: Response) => r.request().method() === "POST" && /\/v1\/sessions\/[^/]+\/journey$/.test(r.url()));

/** One answer short of the end of stage 1, then the last swipe in the UI. */
async function reachEarlyResults(page: Page, request: Parameters<typeof seedOneShortOf>[0]) {
  const s = await seedOneShortOf(request, "swipe");
  await adopt(page, s);
  await page.goto(`/s/${s.id}/browse`);
  await expect(tid(page, "swipe-card")).toBeVisible();
  await page.getByRole("button", { name: /^like/i }).click();
  const screen = tid(page, "early-results");
  await expect(screen).toBeVisible({ timeout: 20_000 });
  await expect(page.getByRole("heading", { level: 1, name: "Good start. Here's what we have so far." })).toBeFocused();
  await expect(tid(page, "early-rec")).toHaveCount(6, { timeout: 20_000 });
  return s;
}

/** Both ways on are on screen without scrolling (pinned on phones; review UX-ER-01). */
async function expectActionsInViewport(page: Page) {
  const viewport = page.viewportSize()!;
  for (const name of ["Refine with quick comparisons", "Skip to my recommendations"]) {
    const box = await page.getByRole("link", { name }).boundingBox();
    expect(box, name).not.toBeNull();
    expect(box!.y, `${name} starts on screen`).toBeGreaterThanOrEqual(0);
    expect(box!.y + box!.height, `${name} ends on screen`).toBeLessThanOrEqual(viewport.height);
  }
}

test("stage 1 ends on early results; skip goes to the recommendations, which still offer stage 2", async ({ page, request, isMobile }, info) => {
  const s = await reachEarlyResults(page, request);
  await expect(tid(page, "interstitial-counts")).toContainText("So far: 10 reactions");
  // Phones: the actions are pinned to the bottom of the first screen, and stay there on scroll.
  if (isMobile) {
    await expectActionsInViewport(page);
    await tid(page, "early-rec").last().scrollIntoViewIfNeeded();
    await expectActionsInViewport(page);
  }
  // Nothing is "current" in the stepper while the visitor chooses (review UX-ER-05).
  await expect(page.getByRole("navigation", { name: "Progress" }).locator("[aria-current]")).toHaveCount(0);
  // The existing "Why this?" popover, on the first of the six.
  await tid(page, "early-rec").first().getByRole("button", { name: "Why this?" }).click();
  const why = page.getByRole("dialog");
  await expect(why).toContainText(/Because you liked|Why this piece/, { timeout: 15_000 });
  await page.keyboard.press("Escape");
  await expect(why).toBeHidden();
  await expectNoSeriousAxe(page, info, "early-results");
  await page.screenshot({ path: info.outputPath("early-results.png"), fullPage: true });

  const logged = journeyPost(page);
  await page.getByRole("link", { name: "Skip to my recommendations" }).click();
  const res = await logged;
  expect(res.status()).toBe(201);
  expect(res.request().postDataJSON()).toMatchObject({ event: { kind: "early_results_choice", choice: "skip" } });
  await expect(page).toHaveURL(new RegExp(`/s/${s.id}/recommendations$`));
  await expect(tid(page, "rec-card").nth(5)).toBeVisible({ timeout: 20_000 });
  // The header no longer offers "Keep browsing" (extra stage-1 swipes); the refine link leads on.
  await expect(page.getByRole("link", { name: "Keep browsing" })).toHaveCount(0);
  // The profile is as it was: the skip logged nothing into the session's strategy log.
  const session = await apiGet<{ stats: { interactions_total: number }; progress: { current_stage: number } }>(request, s, "");
  expect(session.stats.interactions_total).toBe(10);
  expect(session.progress.current_stage).toBe(2);
  const refine = tid(page, "recs-refine");
  await expect(refine).toHaveText("Refine with quick comparisons");
  await refine.click();
  await expect(page).toHaveURL(new RegExp(`/s/${s.id}/compare$`));
  await expect(tid(page, "pair")).toBeVisible({ timeout: 20_000 });
});

test("refine with quick comparisons continues to stage 2 as before", async ({ page, request }) => {
  const s = await reachEarlyResults(page, request);
  // A reload, and a resume, bring the early results back instead of more swipes (review UX-ER-03).
  await page.reload();
  await expect(tid(page, "early-results")).toBeVisible({ timeout: 20_000 });
  await expect(tid(page, "swipe-card")).toHaveCount(0);
  await page.goto(`/s/${s.id}`);
  await expect(page).toHaveURL(new RegExp(`/s/${s.id}/browse$`), { timeout: 20_000 });
  await expect(tid(page, "early-results")).toBeVisible({ timeout: 20_000 });
  await expect(tid(page, "early-rec")).toHaveCount(6, { timeout: 20_000 });
  const logged = journeyPost(page);
  await page.getByRole("link", { name: "Refine with quick comparisons" }).click();
  const res = await logged;
  expect(res.status()).toBe(201);
  expect(res.request().postDataJSON()).toMatchObject({ event: { kind: "early_results_choice", choice: "refine" } });
  await expect(page).toHaveURL(new RegExp(`/s/${s.id}/compare$`));
  await expect(tid(page, "pair")).toBeVisible({ timeout: 20_000 });
  // Answered: resuming now opens stage 2 itself.
  await page.goto(`/s/${s.id}`);
  await expect(page).toHaveURL(new RegExp(`/s/${s.id}/compare$`), { timeout: 20_000 });
});

/** Landing -> "See an example result" -> the clone's profile; returns its session id. */
async function openExample(page: Page): Promise<string> {
  await settleRateBucket();
  await page.goto("/");
  const link = page.getByRole("button", { name: "See an example result" });
  await expect(link).toBeVisible();
  for (let attempt = 0; attempt < 10; attempt++) {
    const created = page.waitForResponse((r) => r.request().method() === "POST" && r.url().endsWith("/v1/sessions/example"));
    await link.click();
    const res = await created;
    if (res.status() === 201) break;
    expect(res.status(), "only the rate limit may refuse the example").toBe(429);
    await expect(tid(page, "example-error")).toBeVisible();
    await page.waitForTimeout(2_500);
  }
  await expect(page).toHaveURL(/\/s\/[0-9a-f-]{36}\/profile$/, { timeout: 20_000 });
  return sessionIdOf(page);
}

test("see an example result: a fresh clone per visitor with two looks, recommendations and a profile", async ({ page, browser }, info) => {
  const first = await openExample(page);
  await expect(page.getByRole("heading", { level: 1, name: "An example taste profile" })).toBeVisible({ timeout: 20_000 });
  await expect(tid(page, "example-note")).toContainText("This is an example: a sample set of reactions");
  await expect(page.getByRole("heading", { level: 2, name: /^\d+ looks so far$/ })).toBeVisible();
  const looks = Number((await page.getByRole("heading", { level: 2, name: /looks so far$/ }).textContent())?.match(/\d+/)?.[0]);
  expect(looks).toBeGreaterThanOrEqual(2);
  expect(await tid(page, "facet-card").count()).toBe(looks);
  await expect(tid(page, "recs-strip").getByRole("listitem")).toHaveCount(6, { timeout: 20_000 });
  await expectNoSeriousAxe(page, info, "example-profile");
  await page.screenshot({ path: info.outputPath("example-profile.png"), fullPage: true });

  // Its recommendations page works like any session's, and the journey is complete.
  await page.getByRole("navigation", { name: "Session" }).getByRole("link", { name: "Recommendations" }).click();
  await expect(page).toHaveURL(new RegExp(`/s/${first}/recommendations$`));
  await expect(tid(page, "rec-card").nth(5)).toBeVisible({ timeout: 20_000 });
  await expect(tid(page, "recs-refine")).toHaveCount(0);
  await expect(tid(page, "example-note")).toContainText("This is an example");

  // A second visitor (a new browser context) gets a session of their own.
  const other = await browser.newContext({ baseURL: info.project.use.baseURL });
  const otherPage = await other.newPage();
  const second = await openExample(otherPage);
  expect(second).not.toBe(first);
  // What the first visitor does in their copy never reaches the second one: muting a look in
  // one clone leaves every look in the other unmuted.
  await page.goto(`/s/${first}/profile`);
  const mutedIn = (p: Page, id: string) =>
    p.evaluate(
      async ([api, sid, key]) => {
        const token = (JSON.parse(localStorage.getItem(key) ?? "[]") as { id: string; token: string }[]).find((x) => x.id === sid)!.token;
        const r = await fetch(`${api}/v1/sessions/${sid}/profile`, { headers: { Authorization: `Bearer ${token}` } });
        return ((await r.json()) as { facets: { muted: boolean }[] }).facets.filter((f) => f.muted).length;
      },
      [API, id, "tastegraph.sessions.v1"] as const,
    );
  expect(await mutedIn(otherPage, second)).toBe(0);
  await tid(page, "mute-facet").first().click();
  await expect(tid(page, "mute-facet").first()).toHaveAttribute("aria-pressed", "true", { timeout: 15_000 });
  await expect.poll(() => mutedIn(page, first)).toBe(1);
  expect(await mutedIn(otherPage, second)).toBe(0);
  await other.close();
});
