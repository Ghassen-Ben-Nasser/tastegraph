import Link from "next/link";

import { SiteHeader } from "@/components/site-header";
import { EmptyState } from "@/components/states/error-panel";
import { buttonVariants } from "@/components/ui/button";

/** Unknown routes stay on the wall, with the header and a way home (review UX-14). */
export default function NotFound() {
  return (
    <>
      <SiteHeader />
      <main className="mx-auto flex w-full max-w-[1280px] flex-1 flex-col items-center px-5 pt-16 pb-24 sm:px-8">
        <EmptyState
          level={1}
          title="This page isn't on the wall."
          action={
            <Link href="/" className={buttonVariants()}>
              Back to the start
            </Link>
          }
        >
          The link may be old, or the address may have a typo.
        </EmptyState>
      </main>
    </>
  );
}
