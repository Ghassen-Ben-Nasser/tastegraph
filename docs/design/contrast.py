"""WCAG 2.1 contrast check for Tastegraph design tokens (stdlib only).

Run:  python3 -I docs/design/contrast.py
Exits non-zero if any pair misses its required ratio.
"""

from __future__ import annotations

import sys

TOKENS: dict[str, str] = {
    # Gallery register (light)
    "wall": "#E7EAE6",
    "plinth": "#FFFFFF",
    "shelf": "#F3F5F2",
    "ink": "#1C2422",
    "ink-2": "#4B5552",
    "ink-3": "#5C6663",
    "verdigris": "#2B675D",
    "verdigris-press": "#20514A",
    "verdigris-wash": "#DCE9E5",
    "brass": "#6A4F0E",
    "brass-wash": "#F3ECD8",
    "error": "#A1322B",
    "error-wash": "#F8E6E3",
    "control-edge": "#7A8380",
    "scrim": "#1C2422",
    # Lab register (dark)
    "lab-bg": "#162024",
    "lab-panel": "#1F2A2F",
    "lab-raised": "#28353B",
    "lab-ink": "#E4EAE7",
    "lab-ink-2": "#A5B2AE",
    "lab-accent": "#7FC8B9",
    "lab-warn": "#E8BC63",
    "lab-error": "#F2948A",
    "lab-edge": "#6B7B77",
    # Strategy series (charts). Light steps for static report images, dark steps for the Lab.
    "series-rocchio_mmr": "#2F78CF",
    "series-bayes_bt": "#C9601F",
    "series-multifacet": "#7A63D9",
    "series-hybrid": "#0E8F78",
    "lab-series-rocchio_mmr": "#5B9BE6",
    "lab-series-bayes_bt": "#E07B39",
    "lab-series-multifacet": "#A08BEF",
    "lab-series-hybrid": "#2FB39A",
}

# (foreground, background, required ratio, usage)
TEXT = 4.5
LARGE = 3.0  # >= 24px regular or >= 18.66px bold
UI = 3.0  # non-text: control boundaries, focus rings, chart marks (WCAG 1.4.11)
PAIRS: list[tuple[str, str, float, str]] = [
    ("ink", "wall", TEXT, "body text on page"),
    ("ink", "plinth", TEXT, "body text on image tile / popover"),
    ("ink", "shelf", TEXT, "body text on secondary surface"),
    ("ink-2", "wall", TEXT, "secondary text on page"),
    ("ink-2", "plinth", TEXT, "secondary text on tile"),
    ("ink-2", "shelf", TEXT, "secondary text on shelf"),
    ("ink-3", "wall", TEXT, "captions, item metadata on page"),
    ("ink-3", "plinth", TEXT, "captions on tile"),
    ("ink-3", "shelf", TEXT, "captions on shelf"),
    ("verdigris", "wall", TEXT, "links / accent text on page"),
    ("verdigris", "plinth", TEXT, "links / accent text on tile"),
    ("verdigris", "shelf", TEXT, "accent text on shelf"),
    ("plinth", "verdigris", TEXT, "primary button label"),
    ("plinth", "verdigris-press", TEXT, "primary button label, pressed/hover"),
    ("ink", "verdigris-wash", TEXT, "text on selected tile / chosen pair"),
    ("verdigris-press", "verdigris-wash", TEXT, "accent text on selected wash"),
    ("brass", "brass-wash", TEXT, "wildcard tag label"),
    ("brass", "plinth", TEXT, "wildcard tag label on tile"),
    ("error", "plinth", TEXT, "error text on tile"),
    ("error", "wall", TEXT, "error text on page"),
    ("ink", "error-wash", TEXT, "error banner body"),
    ("error", "error-wash", TEXT, "error banner heading"),
    ("plinth", "scrim", TEXT, "toast text (inverse)"),
    ("control-edge", "plinth", UI, "input / slider track boundary on tile"),
    ("control-edge", "wall", UI, "input boundary on page"),
    ("verdigris", "wall", UI, "focus ring on page"),
    ("verdigris", "plinth", UI, "focus ring on tile"),
    ("ink", "plinth", UI, "liked-item marker on TasteMap"),
    ("lab-ink", "lab-bg", TEXT, "Lab body text"),
    ("lab-ink", "lab-panel", TEXT, "Lab panel text"),
    ("lab-ink", "lab-raised", TEXT, "Lab raised row text"),
    ("lab-ink-2", "lab-bg", TEXT, "Lab secondary text"),
    ("lab-ink-2", "lab-panel", TEXT, "Lab secondary text on panel"),
    ("lab-ink-2", "lab-raised", TEXT, "Lab secondary text on raised"),
    ("lab-accent", "lab-panel", TEXT, "Lab accent text / active strategy"),
    ("lab-accent", "lab-bg", TEXT, "Lab accent text on bg"),
    ("lab-bg", "lab-accent", TEXT, "Lab primary button label"),
    ("lab-warn", "lab-panel", TEXT, "Lab latency over budget"),
    ("lab-error", "lab-panel", TEXT, "Lab error text"),
    ("lab-edge", "lab-panel", UI, "Lab control boundary"),
    ("lab-edge", "lab-bg", UI, "Lab control boundary on bg"),
    ("lab-accent", "lab-bg", UI, "Lab focus ring"),
    ("lab-ink-2", "lab-panel", UI, "baseline series (dashed / dotted) on Lab chart"),
    ("series-rocchio_mmr", "plinth", UI, "chart line, static report"),
    ("series-bayes_bt", "plinth", UI, "chart line, static report"),
    ("series-multifacet", "plinth", UI, "chart line, static report"),
    ("series-hybrid", "plinth", UI, "chart line, static report"),
    ("lab-series-rocchio_mmr", "lab-panel", UI, "chart line, Lab"),
    ("lab-series-bayes_bt", "lab-panel", UI, "chart line, Lab"),
    ("lab-series-multifacet", "lab-panel", UI, "chart line, Lab"),
    ("lab-series-hybrid", "lab-panel", UI, "chart line, Lab"),
]


def _lin(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def luminance(hex_: str) -> float:
    h = hex_.lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) / 255 for i in (0, 2, 4))
    return 0.2126 * _lin(r) + 0.7152 * _lin(g) + 0.0722 * _lin(b)


def ratio(a: str, b: str) -> float:
    la, lb = sorted((luminance(a), luminance(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


def main() -> int:
    fails = 0
    print("| Foreground | Background | Ratio | Needs | Result | Usage |")
    print("|---|---|---:|---:|---|---|")
    for fg, bg, need, usage in PAIRS:
        r = ratio(TOKENS[fg], TOKENS[bg])
        ok = r >= need
        fails += not ok
        print(
            f"| `{fg}` {TOKENS[fg]} | `{bg}` {TOKENS[bg]} | {r:.2f}:1 | {need:.1f}:1 "
            f"| {'pass' if ok else 'FAIL'} | {usage} |"
        )
    print(f"\n{len(PAIRS) - fails}/{len(PAIRS)} pairs pass")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
