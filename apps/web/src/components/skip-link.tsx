"use client";

/**
 * "Skip to content". Hidden routes kept by Next's `<Activity>` also carry a `<main>`, so this
 * focuses the visible one. Routes' mains carry no id (two hidden/visible copies would collide);
 * `#main` is the root layout's wrapper, the fallback before hydration (UX2-19).
 */
export function SkipLink() {
  return (
    <a
      href="#main"
      onClick={(e) => {
        const main = [...document.querySelectorAll<HTMLElement>("main")].find((m) => m.getClientRects().length > 0);
        if (!main) return;
        e.preventDefault();
        if (!main.hasAttribute("tabindex")) main.setAttribute("tabindex", "-1");
        main.focus();
        main.scrollIntoView({ block: "start" });
      }}
      className="sr-only rounded-control bg-plinth px-4 py-2 text-label focus:not-sr-only focus:fixed focus:top-3 focus:left-3 focus:z-50"
    >
      Skip to content
    </a>
  );
}
