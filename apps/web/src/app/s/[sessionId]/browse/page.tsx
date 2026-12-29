import type { Metadata } from "next";
import { Suspense } from "react";

import { SkeletonPlinth } from "@/components/plinth";
import { BrowseView } from "@/components/session/browse-view";

export const metadata: Metadata = { title: "Browse, Tastegraph" };

async function Browse({ params }: { params: Promise<{ sessionId: string }> }) {
  const { sessionId } = await params;
  return <BrowseView sessionId={sessionId} />;
}

/** The session id is request data, so the static shell is the deck's skeleton. */
export default function BrowsePage({ params }: PageProps<"/s/[sessionId]/browse">) {
  return (
    <Suspense
      fallback={
        <main id="main" className="mx-auto flex w-full max-w-[360px] flex-1 flex-col items-center px-5 pt-24">
          <SkeletonPlinth />
        </main>
      }
    >
      <Browse params={params} />
    </Suspense>
  );
}
