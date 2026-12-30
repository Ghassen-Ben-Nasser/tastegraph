import { CircleAlert } from "lucide-react";

import { cn } from "@/lib/utils";

/**
 * Heading level of a panel's title. A panel that replaces a whole screen (an unknown route, a
 * session that is gone, a stage that failed to load) is that screen's only heading, so it is the
 * page's `<h1>`; a panel inside a page that keeps its own `<h1>` stays an `<h2>` (Phase 3 QA).
 */
export type PanelLevel = 1 | 2;

function PanelTitle({ level, className, children }: { level: PanelLevel; className: string; children: React.ReactNode }) {
  const Tag = level === 1 ? "h1" : "h2";
  return <Tag className={className}>{children}</Tag>;
}

/**
 * Blocking error in place of the content it replaces. Copy gives direction, not mood
 * (DESIGN.md 12): what happened, then how to fix it. `ink` on `error-wash`, heading in `error`.
 */
export function ErrorPanel({
  title,
  children,
  action,
  className,
  level = 2,
}: {
  title: string;
  children?: React.ReactNode;
  action?: React.ReactNode;
  className?: string;
  level?: PanelLevel;
}) {
  return (
    <div role="alert" className={cn("w-full max-w-md rounded-control bg-error-wash p-6 text-ink", className)}>
      <div className="flex items-start gap-3">
        <CircleAlert aria-hidden="true" className="mt-0.5 size-5 shrink-0 text-error" strokeWidth={1.5} />
        <div className="flex flex-col gap-2">
          <PanelTitle level={level} className="text-h3 font-semibold text-error">
            {title}
          </PanelTitle>
          {children && <div className="text-body">{children}</div>}
          {action && <div className="pt-2">{action}</div>}
        </div>
      </div>
    </div>
  );
}

/** Empty state: an invitation to act, on the shelf surface. */
export function EmptyState({
  title,
  children,
  action,
  className,
  level = 2,
}: {
  title: string;
  children?: React.ReactNode;
  action?: React.ReactNode;
  className?: string;
  level?: PanelLevel;
}) {
  return (
    <div className={cn("w-full max-w-md rounded-control bg-shelf p-6 text-ink", className)}>
      <PanelTitle level={level} className="text-h3 font-semibold">
        {title}
      </PanelTitle>
      {children && <div className="mt-2 text-body text-ink-2">{children}</div>}
      {action && <div className="mt-4">{action}</div>}
    </div>
  );
}

/** Persistent offline banner (DESIGN.md 12). */
export function OfflineBanner() {
  return (
    <div role="status" className="w-full bg-shelf px-5 py-3 text-label text-ink">
      You&apos;re offline. Reactions will resume when you reconnect.
    </div>
  );
}
