import { ABO_HOME_URL, CC_BY_URL, REPO_URL } from "@/lib/config";
import { TAP_AREA } from "@/lib/utils";

import { ShortcutSheetButton } from "./shortcut-sheet";

// Inline links in running text: the tap area grows, the line does not (QA3-X15).
const link = `underline decoration-1 underline-offset-2 hover:text-ink ${TAP_AREA}`;

/** Attribution on every page (DESIGN.md 15; links per DATA_LICENSE.md). */
export function SiteFooter() {
  return (
    <footer className="mt-auto w-full bg-shelf">
      <div className="mx-auto max-w-[1280px] px-5 py-8 sm:px-8 lg:px-16">
        <p className="max-w-[66ch] text-caption text-ink-3">
          Product images and metadata:{" "}
          <a className={link} href={ABO_HOME_URL} rel="noopener noreferrer" target="_blank">
            Amazon Berkeley Objects (ABO) dataset
          </a>
          , licensed under{" "}
          <a className={link} href={CC_BY_URL} rel="license noopener noreferrer" target="_blank">
            CC BY 4.0
          </a>
          . Credit for the data, including all images: Amazon.com. Images may have been resized and
          filtered. Tastegraph is an independent demo and is not
          affiliated with the dataset&apos;s publishers. Typefaces: Albert Sans, Newsreader, JetBrains
          Mono (SIL OFL 1.1).
          {" "}
          <a className={link} href="/evaluation">
            Evaluation
          </a>
          .{" "}
          <ShortcutSheetButton className={link} />.
          {REPO_URL && (
            <>
              {" "}
              <a className={link} href={`${REPO_URL}/blob/main/DATA_LICENSE.md`} rel="noopener noreferrer" target="_blank">
                Data license
              </a>
              .
            </>
          )}
        </p>
      </div>
    </footer>
  );
}
