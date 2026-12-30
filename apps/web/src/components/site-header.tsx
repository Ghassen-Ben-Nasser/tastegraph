import Link from "next/link";

/** Wordmark left, stage progress centre on journey screens, text actions right (DESIGN.md 9). */
export function SiteHeader({ center, actions }: { center?: React.ReactNode; actions?: React.ReactNode }) {
  return (
    <header className="mx-auto grid w-full max-w-[1280px] grid-cols-[1fr_auto] items-center gap-4 px-5 py-5 sm:px-8 lg:grid-cols-[1fr_auto_1fr] lg:px-16">
      <Link
        href="/"
        className="relative justify-self-start rounded-control text-h3 font-semibold tracking-tight text-ink after:absolute after:-inset-y-2 after:content-[''] lab:text-lab-ink"
      >
        Tastegraph
      </Link>
      {center ? <div className="col-span-2 row-start-2 lg:col-span-1 lg:col-start-2 lg:row-start-1">{center}</div> : <div className="hidden lg:block" />}
      <div className="flex items-center justify-self-end gap-4 text-label">{actions}</div>
    </header>
  );
}
