import type { Metadata, Viewport } from "next";

import { MotionPrefs } from "@/components/motion-prefs";
import { SiteFooter } from "@/components/site-footer";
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
        <a
          href="#main"
          className="sr-only rounded-control bg-plinth px-4 py-2 text-label focus:not-sr-only focus:fixed focus:top-3 focus:left-3 focus:z-50"
        >
          Skip to content
        </a>
        <MotionPrefs>
          <TooltipProvider delayDuration={300}>
            {children}
            <SiteFooter />
            <Toaster />
          </TooltipProvider>
        </MotionPrefs>
      </body>
    </html>
  );
}
