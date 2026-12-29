import { Check } from "lucide-react";
import Link from "next/link";

import type { StageProgressData } from "@/lib/api";
import { STAGE_LABELS, countLabel } from "@/lib/progress";
import { cn } from "@/lib/utils";

interface Segment {
  stage: number;
  label: string;
  state: "done" | "current" | "future";
  href?: string;
}

/**
 * Header rail: `1 Browse`, `2 Compare`, `3 Pick`, `Profile` (DESIGN.md 9.2). Stages and counts
 * come from the API's `progress`; nothing here hard-codes a target. Done segments are links only
 * when a route for them is passed in `hrefs`.
 */
export function StageProgress({
  progress,
  hrefs = {},
}: {
  progress: StageProgressData;
  hrefs?: Partial<Record<number, string>>;
}) {
  const current = progress.current_stage;
  const ordered = [...progress.stages].sort((a, b) => a.stage - b.stage);
  const segments: Segment[] = [
    ...ordered.map((s) => ({
      stage: s.stage,
      label: STAGE_LABELS[s.mode],
      state: (s.stage < current ? "done" : s.stage === current ? "current" : "future") as Segment["state"],
      href: hrefs[s.stage],
    })),
    {
      stage: 4,
      label: "Profile",
      state: current >= 4 ? "current" : "future",
      href: hrefs[4],
    },
  ];
  const active = ordered.find((s) => s.stage === current) ?? null;
  const activeLabel = active ? STAGE_LABELS[active.mode] : "Profile";
  const activeCount = countLabel(active);

  return (
    <nav aria-label="Progress" className="w-full">
      {/* Desktop and tablet rail */}
      <ol className="hidden items-center justify-center gap-3 text-label sm:flex">
        {segments.map((seg, i) => {
          const content = (
            <>
              {seg.state === "done" ? (
                <Check aria-hidden="true" className="size-4" strokeWidth={1.5} />
              ) : seg.stage <= 3 ? (
                <span aria-hidden="true">{seg.stage}</span>
              ) : null}
              <span>{seg.label}</span>
              {seg.state === "done" && <span className="sr-only">, done</span>}
            </>
          );
          const className = cn(
            "inline-flex items-center gap-1.5 border-b-2 pb-1 font-medium",
            seg.state === "current" ? "border-verdigris text-ink" : "border-transparent",
            seg.state === "done" && "text-ink-2",
            seg.state === "future" && "text-ink-3",
          );
          return (
            <li key={seg.stage} className="flex items-center gap-3">
              {i > 0 && <span aria-hidden="true" className="h-px w-6 bg-hairline lg:w-10" />}
              {seg.state === "done" && seg.href ? (
                <Link href={seg.href} className={cn(className, "rounded-control hover:text-ink")}>
                  {content}
                </Link>
              ) : (
                <span className={className} aria-current={seg.state === "current" ? "step" : undefined}>
                  {content}
                </span>
              )}
            </li>
          );
        })}
      </ol>
      {/* Mobile: "Browse, 6 of about 10" plus a 4-segment hairline bar */}
      <div className="flex flex-col gap-2 sm:hidden">
        <p className="text-label font-medium text-ink" aria-current="step">
          {activeLabel}
          {activeCount ? `, ${activeCount}` : ""}
        </p>
        <div aria-hidden="true" className="grid grid-cols-4 gap-1">
          {segments.map((seg) => (
            <span
              key={seg.stage}
              data-state={seg.state}
              className={cn("h-0.5", seg.state === "future" ? "bg-hairline" : "bg-verdigris")}
            />
          ))}
        </div>
      </div>
    </nav>
  );
}
