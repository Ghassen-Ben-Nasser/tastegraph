"use client";

import Link from "next/link";
import { useSyncExternalStore } from "react";

import { latestSession } from "@/lib/session-store";
import { cn } from "@/lib/utils";

const noop = () => () => {};

/** Offered only when a resume token exists in this browser (DESIGN.md 9.1). */
export function ResumeLink({ className, label = "Resume where you left off" }: { className?: string; label?: string }) {
  const id = useSyncExternalStore(
    noop,
    () => latestSession()?.id ?? null,
    () => null,
  );
  if (!id) return null;
  return (
    <Link
      href={`/s/${id}/browse`}
      className={cn("rounded-control text-label font-medium text-verdigris underline-offset-4 hover:underline", className)}
    >
      {label}
    </Link>
  );
}
