import { describe, expect, it } from "vitest";

import { FakeBackend } from "../fake-backend";

/**
 * Phase 5 integration (review COR-05 part 5): the FakeBackend behind `E2E_MOCK=1` must answer like
 * the real API where the e2e suite depends on it, or the mock run passes things the real stack
 * rejects (and the other way round).
 */
function session(b: FakeBackend) {
  const created = b.createSession();
  const body = created.body as { session: { id: string }; resume_token: string };
  return { id: body.session.id, auth: `Bearer ${body.resume_token}` };
}

let key = 0;
function post(b: FakeBackend, s: { id: string; auth: string }, event: Record<string, unknown>, query = {}) {
  key += 1;
  return b.postEvent(s.id, s.auth, `k-${key}`, { event, client_ts: new Date().toISOString() } as never, query);
}

describe("FakeBackend parity with the real API", () => {
  it("rejects a swipe on a card that was never served, or one already answered (SEC-P4-02)", () => {
    const b = new FakeBackend();
    const s = session(b);
    const unserved = post(b, s, { kind: "swipe", item_id: b.items[5]!.id, verdict: "like" });
    expect(unserved.status).toBe(422);
    expect((unserved.body as { type: string }).type).toBe("urn:tastegraph:problem:not-served");

    const sel = b.getNext(s.id, s.auth, "swipe", 2).body as { items: { item: { id: string } }[] };
    const first = sel.items[0]!.item.id;
    expect(post(b, s, { kind: "swipe", item_id: first, verdict: "skip" }).status).toBe(201);
    expect(post(b, s, { kind: "swipe", item_id: first, verdict: "like" }).status).toBe(422);
    // A skipped card is answered: it is not served again.
    const again = b.getNext(s.id, s.auth, "swipe", 2).body as { items: { item: { id: string } }[] };
    expect(again.items.map((x) => x.item.id)).not.toContain(first);
  });

  it("accepts a feed verdict only on an item of a served recommendation page", () => {
    const b = new FakeBackend();
    const s = session(b);
    expect(post(b, s, { kind: "feed", item_id: b.items[0]!.id, verdict: "like" }).status).toBe(422);
    const page = b.getRecommendations(s.id, s.auth, 10).body as { items: { item: { id: string } }[] };
    const id = page.items[0]!.item.id;
    expect(post(b, s, { kind: "feed", item_id: id, verdict: "like" }).status).toBe(201);
    expect(post(b, s, { kind: "feed", item_id: id, verdict: "like" }).status).toBe(422);
    expect(post(b, s, { kind: "feed", item_id: id, verdict: "save" }).status).toBe(201);
  });

  it("caps grid k at 12 and every k at 48 (SEC-P4-01)", () => {
    const b = new FakeBackend();
    const s = session(b);
    expect(b.getNext(s.id, s.auth, "grid", 13).status).toBe(422);
    expect(b.getNext(s.id, s.auth, "grid", 12).status).toBe(200);
    expect(b.getNext(s.id, s.auth, "swipe", 49).status).toBe(422);
    const sel = b.getNext(s.id, s.auth, "swipe", 1).body as { items: { item: { id: string } }[] };
    const res = post(b, s, { kind: "swipe", item_id: sel.items[0]!.item.id, verdict: "like" }, { next_mode: "grid", next_k: 13 });
    expect(res.status).toBe(422);
  });

  it("memoises the recommendation page until the next event", () => {
    const b = new FakeBackend({ strictServedCheck: false });
    const s = session(b);
    const one = b.getRecommendations(s.id, s.auth, 12);
    const lab = () => (b.getSession(s.id, s.auth).body as { state_version: number }).state_version;
    const version = lab();
    expect(typeof version).toBe("number");
    const two = b.getRecommendations(s.id, s.auth, 12);
    expect(two.body).toEqual(one.body);
    expect(lab()).toBe(version); // no second `served` row
    post(b, s, { kind: "swipe", item_id: b.items[0]!.id, verdict: "like" });
    b.getRecommendations(s.id, s.auth, 12);
    expect(lab()).toBe(version + 2); // the event, then a fresh page
  });

  it("gives a boosted facet a larger share of the recommendations", () => {
    const b = new FakeBackend({ strictServedCheck: false, items: 120 });
    const s = session(b);
    const byCat = (c: string) => b.items.filter((i) => i.category === c).slice(0, 12);
    for (const it of [...byCat("chair"), ...byCat("lighting")]) post(b, s, { kind: "swipe", item_id: it.id, verdict: "like" });
    const share = () => {
      const page = b.getRecommendations(s.id, s.auth, 12).body as { items: { facet_id: string | null }[] };
      return page.items.filter((x) => x.facet_id === "f-lighting").length / page.items.length;
    };
    const before = share();
    expect(before).toBeLessThan(1);
    key += 1;
    expect(b.editProfile(s.id, s.auth, `k-${key}`, { edits: [{ kind: "boost_facet", facet_id: "f-lighting", factor: 2 }] } as never).status).toBe(200);
    expect(share()).toBeGreaterThan(before);
  });
});
