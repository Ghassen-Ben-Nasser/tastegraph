"use client";

import { PickGrid } from "../grid/pick-grid";
import { JourneyView } from "./journey-view";

/** Stage 3 page body: a 3x3 grid of favourites. */
export function PickView({ sessionId }: { sessionId: string }) {
  return <JourneyView sessionId={sessionId} mode="grid" renderSurface={(props) => <PickGrid {...props} />} />;
}
