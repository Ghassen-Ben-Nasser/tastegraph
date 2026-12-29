import { CircleAlert } from "lucide-react";

import { cn } from "@/lib/utils";

/**
 * Blocking error in place of the content it replaces. Copy gives direction, not mood
 * (DESIGN.md 12): what happened, then how to fix it. `ink` on `error-wash`, heading in `error`.
 */
export function ErrorPanel({
  title,
  children,
  action,
  className,
}: {
  title: string;
  children?: React.ReactNode;
  action?: React.ReactNode;
  className?: string;
}) {
  return (
    <div role="alert" className={cn("w-full max-w-md rounded-control bg-error-wash p-6 text-ink", className)}>
      <div className="flex items-start gap-3">
        <CircleAlert aria-hidden="true" className="mt-0.5 size-5 shrink-0 text-error" strokeWidth={1.5} />
        <div className="flex flex-col gap-2">
          <h2 className="text-h3 font-semibold text-error">{title}</h2>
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
}: {
  title: string;
  children?: React.ReactNode;
  action?: React.ReactNode;
  className?: string;
}) {
  return (
    <div className={cn("w-full max-w-md rounded-control bg-shelf p-6 text-ink", className)}>
      <h2 className="text-h3 font-semibold">{title}</h2>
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
