"use client";

import { SwipeDeck } from "../deck/swipe-deck";
import { JourneyView } from "./journey-view";

export { RECS_LINK_AFTER } from "./journey-view";

/** Stage 1 page body: one piece at a time. */
export function BrowseView({ sessionId }: { sessionId: string }) {
  return <JourneyView sessionId={sessionId} mode="swipe" renderSurface={(props) => <SwipeDeck {...props} />} />;
}
