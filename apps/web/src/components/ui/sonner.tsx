"use client";

import { Toaster as Sonner, type ToasterProps } from "sonner";

/**
 * Toasts are the inverse `scrim` surface with plinth text (DESIGN.md 4.1, 12). Sonner renders
 * them in a polite live region; blocking errors use ErrorPanel (role="alert") instead.
 */
const Toaster = (props: ToasterProps) => (
  <Sonner
    theme="light"
    position="bottom-center"
    offset={96}
    mobileOffset={88}
    toastOptions={{
      unstyled: true,
      classNames: {
        toast:
          "flex w-[min(92vw,420px)] items-center gap-4 rounded-control bg-scrim px-4 py-3 text-label text-plinth shadow-float",
        title: "flex-1",
        actionButton:
          "shrink-0 rounded-control bg-plinth px-3 py-1.5 text-label font-medium text-ink hover:bg-verdigris-wash",
        cancelButton: "shrink-0 text-label text-plinth underline",
      },
    }}
    {...props}
  />
);

export { Toaster };
