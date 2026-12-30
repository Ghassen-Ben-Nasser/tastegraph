"use client";

import { PairChooser } from "../pair/pair-chooser";
import { JourneyView } from "./journey-view";

/** Stage 2 page body: two pieces side by side. */
export function CompareView({ sessionId }: { sessionId: string }) {
  return <JourneyView sessionId={sessionId} mode="pair" renderSurface={(props) => <PairChooser {...props} />} />;
}
