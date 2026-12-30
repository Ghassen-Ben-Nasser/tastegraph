import type { Metadata, Viewport } from "next";

import { MotionPrefs } from "@/components/motion-prefs";
import { SiteFooter } from "@/components/site-footer";
import { ShortcutSheet } from "@/components/shortcut-sheet";
import { SkipLink } from "@/components/skip-link";
import { Toaster } from "@/components/ui/sonner";
import { TooltipProvider } from "@/components/ui/tooltip";
import { cn } from "@/lib/utils";

import { mono, sans, serif } from "./fonts";
import "./globals.css";

export const metadata: Metadata = {
  title: "Tastegraph",
  description: "React to pieces of furniture. Tastegraph learns what you're drawn to from your choices alone.",
};

export const viewport: Viewport = {
  themeColor: "#e7eae6",
  viewportFit: "cover",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="en" className={cn("h-full antialiased", sans.variable, serif.variable, mono.variable)}>
      <body className="flex min-h-full flex-col bg-wall font-sans text-ink">
        <SkipLink />
        <MotionPrefs>
          <TooltipProvider delayDuration={300}>
            {/*
              The one #main id (skip-link fallback target): routes render a plain <main>, because
              Next keeps visited routes mounted but hidden, and two id="main" would collide (UX2-19).
            */}
            <div id="main" className="flex flex-1 flex-col">
              {children}
            </div>
            <SiteFooter />
            <ShortcutSheet />
            <Toaster />
          </TooltipProvider>
        </MotionPrefs>
      </body>
    </html>
  );
}
