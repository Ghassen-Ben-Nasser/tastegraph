import type { Metadata } from "next";
import { Suspense } from "react";

import { SkeletonPlinth } from "@/components/plinth";
import { LabView } from "@/components/lab/lab-view";

export const metadata: Metadata = { title: "Lab, Tastegraph" };

async function Body({ params }: { params: Promise<{ sessionId: string }> }) {
  const { sessionId } = await params;
  return <LabView sessionId={sessionId} />;
}

export default function Page({ params }: PageProps<"/s/[sessionId]/lab">) {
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
