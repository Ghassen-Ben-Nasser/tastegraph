// Typefaces from docs/DESIGN.md section 3. All SIL OFL 1.1, self-hosted by next/font at build time.
import { Albert_Sans, JetBrains_Mono, Newsreader } from "next/font/google";

export const sans = Albert_Sans({
  subsets: ["latin"],
  weight: "variable",
  style: ["normal", "italic"],
  variable: "--font-albert-sans",
  display: "swap",
});

export const serif = Newsreader({
  subsets: ["latin"],
  style: ["normal", "italic"],
  axes: ["opsz"],
  variable: "--font-newsreader",
  display: "swap",
});

export const mono = JetBrains_Mono({
  subsets: ["latin"],
  variable: "--font-jetbrains-mono",
  display: "swap",
});
