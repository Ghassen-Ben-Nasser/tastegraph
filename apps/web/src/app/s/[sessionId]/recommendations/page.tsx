import type { Metadata } from "next";
import { Suspense } from "react";

import { SkeletonPlinth } from "@/components/plinth";
import { RecommendationsView } from "@/components/session/recommendations-view";

export const metadata: Metadata = { title: "Recommended for you, Tastegraph" };

async function Recommendations({ params }: { params: Promise<{ sessionId: string }> }) {
  const { sessionId } = await params;
  return <RecommendationsView sessionId={sessionId} />;
}

export default function RecommendationsPage({ params }: PageProps<"/s/[sessionId]/recommendations">) {
  return (
    <Suspense
      fallback={
        <main id="main" className="mx-auto grid w-full max-w-[1280px] flex-1 grid-cols-2 gap-4 px-5 pt-40 sm:grid-cols-4 lg:px-16">
          <SkeletonPlinth />
          <SkeletonPlinth />
        </main>
      }
    >
      <Recommendations params={params} />
    </Suspense>
  );
}
