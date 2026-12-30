"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useState } from "react";

import { characterShortcutBlocked } from "@/lib/shortcut-prefs";
import { TAP_AREA, cn } from "@/lib/utils";

import { LabDrawer, isTypingTarget, setLabDrawerOpen, useLabDrawerOpen } from "../lab/lab-drawer";

const link = cn(
  "rounded-control text-label font-medium underline-offset-4 hover:underline aria-[current=page]:text-ink aria-[current=page]:underline lab:aria-[current=page]:text-lab-ink",
  TAP_AREA,
);

/**
 * Header actions on session pages: Recommendations (once there is something to base them on),
 * Profile, and an unobtrusive Lab toggle (DESIGN.md 9: text buttons, right). Outside the Lab page,
 * "Lab" (or the ` key) opens the Lab drawer over the live stage, with a "Lab on" pill while it is
 * open (DESIGN.md 9.8). The Lab page itself stays the full view.
 */
export function SessionNav({
  sessionId,
  showRecommendations = true,
  className,
}: {
  sessionId: string;
  showRecommendations?: boolean;
  className?: string;
}) {
  const pathname = usePathname();
  const labHref = `/s/${sessionId}/lab`;
  const onLabPage = pathname === labHref;
  const drawerOpen = useLabDrawerOpen();
  const open = drawerOpen && !onLabPage;
  const [autoFocus, setAutoFocus] = useState(true);

  useEffect(() => {
    if (onLabPage) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== "`" || e.metaKey || e.ctrlKey || e.altKey || isTypingTarget(e.target) || characterShortcutBlocked(e)) return;
      e.preventDefault();
      setAutoFocus(false);
      setLabDrawerOpen(!drawerOpen);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [drawerOpen, onLabPage]);

  const items = [
    ...(showRecommendations ? [{ href: `/s/${sessionId}/recommendations`, label: "Recommendations", tone: "text-verdigris lab:text-lab-accent" }] : []),
    { href: `/s/${sessionId}/profile`, label: "Profile", tone: "text-ink-2 lab:text-lab-ink-2" },
  ];
  return (
    <nav aria-label="Session" className={cn("flex items-center gap-4", className)}>
      {items.map((item) => (
        <Link
          key={item.href}
          href={item.href}
          aria-current={pathname === item.href ? "page" : undefined}
          className={cn(link, item.tone)}
        >
          {item.label}
        </Link>
      ))}
      {onLabPage ? (
        <Link href={labHref} aria-current="page" className={cn(link, "text-ink-3 lab:text-lab-ink-2")}>
          Lab
        </Link>
      ) : (
        <button
          type="button"
          aria-expanded={open}
          aria-keyshortcuts="`"
          onClick={() => {
            setAutoFocus(true);
            setLabDrawerOpen(!open);
          }}
          className={cn(link, "inline-flex items-center gap-2 text-ink-3")}
          data-testid="lab-toggle"
        >
          Lab
          {open && (
            <span className="rounded-full bg-lab-accent px-2 py-0.5 text-caption font-medium text-lab-bg no-underline" data-testid="lab-on-pill">
              Lab on
            </span>
          )}
        </button>
      )}
      {/* A hidden (Activity) route hides its portals too, so only the visible route's drawer shows. */}
      {!onLabPage && <LabDrawer sessionId={sessionId} open={open} autoFocus={autoFocus} />}
    </nav>
  );
}
