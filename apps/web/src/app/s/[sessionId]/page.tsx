import type { Metadata } from "next";
import { Suspense } from "react";

import { SkeletonPlinth } from "@/components/plinth";
import { SessionRouter } from "@/components/session/session-router";

export const metadata: Metadata = { title: "Tastegraph" };

async function Body({ params }: { params: Promise<{ sessionId: string }> }) {
  const { sessionId } = await params;
  return <SessionRouter sessionId={sessionId} />;
}

export default function Page({ params }: PageProps<"/s/[sessionId]">) {
  return (
    <Suspense
      fallback={
        <main className="mx-auto flex w-full max-w-[360px] flex-1 flex-col items-center px-5 pt-24">
          <SkeletonPlinth />
        </main>
      }
    >
      <Body params={params} />
    </Suspense>
  );
}
