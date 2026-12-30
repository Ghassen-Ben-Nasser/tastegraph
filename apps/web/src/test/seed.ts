import type { SessionApi, SwipeVerdict } from "@/lib/api";

let n = 0;

/** Post swipe reactions through the real client (and so through MSW), in order. */
export async function seedSwipes(api: SessionApi, entries: [itemId: string, verdict: SwipeVerdict][]): Promise<void> {
  for (const [item_id, verdict] of entries) {
    n += 1;
    await api.postEvent(
      { kind: "swipe", item_id, verdict, dwell_ms: 900 },
      { idempotencyKey: `seed-${n}-${item_id}`, clientTs: new Date().toISOString() },
    );
  }
}
