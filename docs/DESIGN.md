# Tastegraph: visual direction

Status: Accepted for Phase 1 build. Date: 2026-12-29. Owner: frontend.
Scope: everything a person sees in `apps/web`. The Gallery register covers the visitor journey; the Lab register is for the evaluator. Token values here are what the code uses. If they change, change this file and re-run `docs/design/contrast.py` in the same commit.

This doc contains no product metrics. Wherever a screen shows a number (latency, P@10, confidence), the number comes from the API or from `docs/eval/report.json` at runtime. Layout parameters such as swipe thresholds and durations are design choices. Their final values get tuned in Phase 3 QA, and they are marked as such.

---

## 1. Concept: wall, plinth, back of house

The ABO product shots are objects photographed on white. Put them on a white page and they lose their edges and turn into a catalogue. Tastegraph treats them the way a gallery treats objects:

- **Wall.** The page is a cool, mineral plaster grey (`wall` #E7EAE6). It is a little green and never cream.
- **Plinth.** Every product image sits on a white square tile (`plinth` #FFFFFF) with generous inset. The photo's own white background merges into the plinth, so the object looks like it is standing on it. The tone step from wall to plinth does the separating, so tiles need no shadow and no border.
- **Wall label.** Text about an object is set small, precise and left-aligned under the plinth, like a museum label.
- **Back of house.** The Lab register is the gallery's workshop: dark slate, denser, with numbers and reasoning on view. It uses the same type family and the same accent hue, stepped for a dark surface. It always appears as a separate surface (a drawer or its own page), never mixed into Gallery screens.

The one memorable move is the **salon hang** on the landing page, plus one typographic idea used everywhere: **words the system guesses are set in italic serif.** Facet labels and "best guess" descriptions use Newsreader italic. Everything the person did (their picks, counts, actions) is set in the sans. The type itself carries the honesty rule from the brief: labels are only our best guess at words for what you picked.

### 1.1 Plan review against generic defaults

I checked the first draft against the usual generated-page defaults and changed these parts:

| First instinct | Why it was generic | Revised to |
|---|---|---|
| Warm off-white page and a clay accent | This is the most common "premium" default. It also tints white product shots yellow. | Cool plaster wall with a verdigris (patinated copper) accent. It suits furniture materials (brass, copper, oxidised metal) and stays neutral next to wood tones in photos. |
| White cards with soft shadows | The SaaS card kit. With white-background photos you get a box inside a box. | Shadowless plinths separated by tone. Shadow is reserved for floating layers only (popover, drawer, toast). |
| One radius on everything | Flattens hierarchy | Radius encodes the kind of object: 2px for plinths (crisp object bases), 6px for controls, full pill for tags and segmented controls. |
| Uppercase tracked labels above headings, mono for small data | Template chrome | Sentence case everywhere and no eyebrows. Mono is used only for literal machine output (raw state JSON, event payloads) in the Lab. |
| Serif display for every heading | It is a mood, not a decision | The serif has one semantic job: hedged, machine-guessed words, plus the two large display moments (landing and profile title). Every other heading is sans. |
| Red/green like and dislike colours | Fails for colour-blind users and reads as "right and wrong" | "Like" uses the accent, "Not for me" uses neutral ink. A text label always appears too. Disliking is not an error. |

---

## 2. Design principles

1. **The object leads.** Images take most of every screen in the journey. Chrome stays quiet and low-contrast in weight, though never in colour contrast: all text meets AA.
2. **A design tool, not a survey.** No question numbers, no radio buttons, no "Question 4 of 30". Progress names a stage ("Compare") and counts reactions in plain words.
3. **Say what the system is unsure of.** Confidence is shown in words and supporting counts ("Based on 7 picks"). We never show false-precision percentages. Guessed words are typographically marked (italic serif).
4. **Every reaction answers back.** Each swipe, pick or edit gets a visible response within one frame (optimistic UI). Any rollback is explained in words.
5. **One surface per register.** The Gallery stays calm. Technical depth lives in the Lab and is never sprinkled through the Gallery.
6. **Accessible by construction.** Every interaction works by keyboard, by touch and by pointer. Reduced motion has a designed fallback, not just disabled animation. Contrast is computed (section 5).

---

## 3. Typography

All three families are on Google Fonts under SIL OFL 1.1, loaded through `next/font/google` (self-hosted at build, no runtime request to Google). Licenses were checked by fetching each family's `OFL.txt` from the google/fonts repository:

```bash
curl -s https://raw.githubusercontent.com/google/fonts/main/ofl/albertsans/OFL.txt | head -3
curl -s https://raw.githubusercontent.com/google/fonts/main/ofl/newsreader/OFL.txt | head -3
curl -s https://raw.githubusercontent.com/google/fonts/main/ofl/jetbrainsmono/OFL.txt | head -3
# each prints: "This Font Software is licensed under the SIL Open Font License, Version 1.1."
```

| Role | Family | Axes used | Where |
|---|---|---|---|
| UI and text (sans) | **Albert Sans**, variable 100–900 with italics | wght 400 / 500 / 600 | All UI, body, wall labels, buttons, Lab |
| Display and hedged words (serif) | **Newsreader**, variable, opsz 6–72, wght 200–800, roman and italic | wght 400, opsz auto, italic for hedged words | Landing headline, profile title, facet labels, "best guess" phrases |
| Literal machine output (mono) | **JetBrains Mono**, variable 400–700 | wght 400 | Lab only: raw state JSON, event payloads, ids |

Albert Sans is a Scandinavian-modernist grotesk, which fits furniture vernacular without being a brand typeface. I rejected a grotesk named after and maintained by a media company because of the "no real company brand" rule.

```ts
// apps/web/src/app/fonts.ts
import { Albert_Sans, Newsreader, JetBrains_Mono } from "next/font/google";
export const sans = Albert_Sans({ subsets: ["latin"], variable: "--font-sans", display: "swap" });
export const serif = Newsreader({
  subsets: ["latin"], style: ["normal", "italic"], axes: ["opsz"],
  variable: "--font-serif", display: "swap",
});
export const mono = JetBrains_Mono({ subsets: ["latin"], variable: "--font-mono", display: "swap" });
```

Verify in Phase 1: whether Albert Sans ships the `tnum` feature. Tabular numerals are needed in Lab tables and charts. Check: `uv run --with fonttools python -I -c "from fontTools.ttLib import TTFont; ..."` on the downloaded woff2, looking for a `tnum` GSUB feature. If it is missing, Lab numeric columns fall back to JetBrains Mono, scoped to the numeric cells only. TBD (Phase 1).

### 3.1 Scale

The scale is the classical one from *The Elements of Typographic Style* (Bringhurst: 12, 14, 16, 18, 21, 24, 36, 48, 72). Root size is 16px. Sizes are given in rem so that user zoom and font settings are respected.

| Token | Size / line height | Family, weight | Use |
|---|---|---|---|
| `text-display` | 72 / 76 px (desktop), 48 / 52 px (mobile) | Newsreader 400, opsz auto, tracking −0.01em | Landing headline only |
| `text-title` | 48 / 54 px (desktop), 36 / 42 px (mobile) | Newsreader 400 | Profile page title ("Your taste, so far") |
| `text-h1` | 36 / 42 px | Albert Sans 500 | Page titles (Recommendations, Evaluation) |
| `text-h2` | 24 / 30 px | Albert Sans 500 | Stage prompt ("Which do you prefer?") |
| `text-facet` | 24 / 30 px | Newsreader italic 400 | Facet label (a hedged word) |
| `text-h3` | 18 / 26 px | Albert Sans 600 | Section headings, card titles |
| `text-body` | 16 / 26 px | Albert Sans 400 | Body copy, max 66ch |
| `text-label` | 14 / 20 px | Albert Sans 500 | Buttons, wall labels (item name) |
| `text-caption` | 12 / 18 px | Albert Sans 400, `ink-3` | Item category, attribution, kbd hints |
| `text-lab` | 14 / 20 px | Albert Sans 400 (tnum) | Lab panel default |
| `text-lab-mono` | 12 / 18 px | JetBrains Mono 400 | Lab raw state |

Rules:
- Sentence case everywhere: buttons, headings, tags. No all-caps labels and no letter-spaced eyebrows.
- Body measure stays within 66ch, and the landing paragraph within 52ch. Serif running text, which only appears in the profile intro, gets +2px line height.
- Item names come from ABO `item_name`, which runs long and keyword-stuffed. Wall labels clamp to 2 lines (`line-clamp-2`), and the full name goes in the image `title` and in the "why" popover. The pipeline should give us a cleaned display name (open question).
- Weights stay at 400, 500 and 600. No bold 700+ in the Gallery register. Emphasis comes from size and space.
- Figures in the Lab and Evaluation pages use tabular numerals. Gallery counts ("7 picks") use proportional figures.

---

## 4. Color tokens

The light Gallery register is the only Gallery theme for v1. The Lab register is dark by design and is the "dark mode" of this product. A dark Gallery theme is optional and out of scope until after Phase 6. If it gets added, it must be a selected theme stepped from these hues and re-validated, not an automatic inversion.

### 4.1 Gallery register (light)

| Token | Hex | Role |
|---|---|---|
| `wall` | #E7EAE6 | Page background (cool plaster) |
| `plinth` | #FFFFFF | Image tiles, popovers, inputs. Matches the product-shot white |
| `shelf` | #F3F5F2 | Secondary surface: footer, profile edit tray, empty-state panels |
| `ink` | #1C2422 | Primary text, liked markers on the map |
| `ink-2` | #4B5552 | Secondary text, "Not for me" button label |
| `ink-3` | #5C6663 | Captions, metadata, keyboard hints (still AA on every light surface) |
| `verdigris` | #2B675D | Accent: primary buttons, links, focus ring, "Like", selection |
| `verdigris-press` | #20514A | Hover and pressed primary; accent text on washes |
| `verdigris-wash` | #DCE9E5 | Selected plinth (grid pick, chosen side of a pair) |
| `brass` | #6A4F0E | Wildcard tag text and outline |
| `brass-wash` | #F3ECD8 | Wildcard tag fill |
| `error` | #A1322B | Error text and icon. Never used for "dislike" |
| `error-wash` | #F8E6E3 | Error banner fill |
| `control-edge` | #7A8380 | Input, slider-track and checkbox boundaries, disliked-marker ring (≥3:1, WCAG 1.4.11) |
| `hairline` | #D3D7D3 | Decorative dividers only. Never the only boundary of a control |
| `scrim` | #1C2422 at 40% (overlay), 100% (toast) | Modal overlay and inverse toast |

### 4.2 Lab register (dark)

| Token | Hex | Role |
|---|---|---|
| `lab-bg` | #162024 | Lab page and drawer background |
| `lab-panel` | #1F2A2F | Panels and chart surface |
| `lab-raised` | #28353B | Hovered or selected rows, active segment |
| `lab-ink` | #E4EAE7 | Primary text |
| `lab-ink-2` | #A5B2AE | Secondary text, axis labels, baseline series |
| `lab-accent` | #7FC8B9 | Active strategy, focus ring, primary button fill |
| `lab-warn` | #E8BC63 | Latency over budget (always paired with a text label and icon) |
| `lab-error` | #F2948A | Request failures |
| `lab-edge` | #6B7B77 | Control boundaries, gridlines at 40% opacity (decorative) |

### 4.3 Chart series (Evaluation page and Lab)

Colour follows the strategy, never its rank. The order is fixed and never cycled. The two baselines are not categorical hues. They are drawn as neutral reference lines (`lab-ink-2`): `random` dotted, `popularity` dashed. Each one is direct-labelled.

| Strategy id | UI name | Light (static report images) | Dark (Lab) | Line style |
|---|---|---|---|---|
| `random` | Random | `ink-3` | `lab-ink-2` | dotted 2px |
| `popularity` | Popularity | `ink-3` | `lab-ink-2` | dashed 2px |
| `rocchio_mmr` | A: Rocchio + MMR | #2F78CF | #5B9BE6 | solid 2px, circle markers |
| `bayes_bt` | B: Bayesian pairwise | #C9601F | #E07B39 | solid 2px, square markers |
| `multifacet` | C: Multi-facet | #7A63D9 | #A08BEF | solid 2px, triangle markers |
| `hybrid` | Hybrid | #0E8F78 | #2FB39A | solid 2px, diamond markers |

I validated these with the dataviz skill's palette validator. It is not vendored into this repo; Phase 2 adds an equivalent Vitest check for the series tokens. Commands I ran and their results:

```text
$ node <dataviz-skill>/scripts/validate_palette.js "#5B9BE6,#E07B39,#A08BEF,#2FB39A" --mode dark --surface "#1F2A2F"
  [PASS] Lightness band         all 4 inside L 0.48–0.7
  [PASS] Chroma floor           all 4 >= 0.1
  [PASS] CVD separation         worst adjacent #2FB39A↔#A08BEF ΔE 13.2 (deutan) · tritan 11.2
  [PASS] Normal-vision floor    worst adjacent #2FB39A↔#A08BEF ΔE 22.1 (normal)
  [PASS] Contrast vs surface    all 4 >= 3:1
  → ALL CHECKS PASS

$ node <dataviz-skill>/scripts/validate_palette.js "#2F78CF,#C9601F,#7A63D9,#0E8F78" --mode light --surface "#FFFFFF"
  [PASS] Lightness band         all 4 inside L 0.43–0.78
  [PASS] Chroma floor           all 4 >= 0.1
  [PASS] CVD separation         worst adjacent #0E8F78↔#7A63D9 ΔE 17.1 (deutan) · tritan 8.6
  [PASS] Normal-vision floor    worst adjacent #0E8F78↔#7A63D9 ΔE 23.7 (normal)
  [PASS] Contrast vs surface    all 4 >= 3:1
  → ALL CHECKS PASS

$ node <dataviz-skill>/scripts/validate_palette.js "#5B9BE6,#E07B39,#A08BEF,#2FB39A" --mode dark --surface "#1F2A2F" --pairs all
  [FAIL] CVD separation         worst all-pairs #A08BEF↔#5B9BE6 ΔE 1.9 (deutan)
  [FAIL] Normal-vision floor    worst all-pairs #A08BEF↔#5B9BE6 ΔE 9.3 (normal)
```

What follows from the all-pairs failure (honest constraint): line charts use the adjacent pairlist and pass. Each line also carries a marker shape and an end-of-line direct label, so colour is never the only cue. **Scatter-type charts** (such as the diversity-vs-precision plot) must not show all four strategies by colour alone. They use small multiples (one panel per strategy, highlighted against grey context) or a marker-shape encoding with direct labels. Two alternative 4-hue sets also failed all-pairs CVD (`#5B9BE6,#E07B39,#2FB39A,#E2649A`: worst 1.0 ΔE deutan; `#5B9BE6,#E39A2F,#2FB39A,#D46BA8`: worst 2.8 ΔE deutan), consistent with the skill's note that no four hues pass all-pairs.

### 4.4 CSS variables and Tailwind

Tokens are CSS custom properties in `apps/web/src/app/globals.css`. Tailwind v4 maps them in `@theme` (`--color-wall: #E7EAE6;` and so on), so classes read `bg-wall`, `text-ink-2`, `ring-verdigris`. The Lab register is scoped by `[data-register="lab"]`, which redefines a parallel set (`--color-surface`, `--color-text`, …) used by shared primitives. shadcn/ui's `--background`, `--foreground`, `--primary`, `--ring`, `--border` and `--muted-foreground` are aliased to these tokens per register.

---

## 5. Contrast (WCAG 2.1 AA), computed

The thresholds are 4.5:1 for body text, 3:1 for large text (≥24px regular or ≥18.66px bold), and 3:1 for non-text UI (control boundaries, focus indicators, chart marks; SC 1.4.11). Every text/background pair the UI uses is listed below. Command (stdlib-only Python; exits 1 on any failure):

```bash
python3 -I docs/design/contrast.py
```

Output of that command, run 2026-12-29:

| Foreground | Background | Ratio | Needs | Result | Usage |
|---|---|---:|---:|---|---|
| `ink` #1C2422 | `wall` #E7EAE6 | 13.07:1 | 4.5:1 | pass | body text on page |
| `ink` #1C2422 | `plinth` #FFFFFF | 15.85:1 | 4.5:1 | pass | body text on image tile / popover |
| `ink` #1C2422 | `shelf` #F3F5F2 | 14.46:1 | 4.5:1 | pass | body text on secondary surface |
| `ink-2` #4B5552 | `wall` #E7EAE6 | 6.36:1 | 4.5:1 | pass | secondary text on page |
| `ink-2` #4B5552 | `plinth` #FFFFFF | 7.72:1 | 4.5:1 | pass | secondary text on tile |
| `ink-2` #4B5552 | `shelf` #F3F5F2 | 7.04:1 | 4.5:1 | pass | secondary text on shelf |
| `ink-3` #5C6663 | `wall` #E7EAE6 | 4.90:1 | 4.5:1 | pass | captions, item metadata on page |
| `ink-3` #5C6663 | `plinth` #FFFFFF | 5.94:1 | 4.5:1 | pass | captions on tile |
| `ink-3` #5C6663 | `shelf` #F3F5F2 | 5.42:1 | 4.5:1 | pass | captions on shelf |
| `verdigris` #2B675D | `wall` #E7EAE6 | 5.41:1 | 4.5:1 | pass | links / accent text on page |
| `verdigris` #2B675D | `plinth` #FFFFFF | 6.56:1 | 4.5:1 | pass | links / accent text on tile |
| `verdigris` #2B675D | `shelf` #F3F5F2 | 5.98:1 | 4.5:1 | pass | accent text on shelf |
| `plinth` #FFFFFF | `verdigris` #2B675D | 6.56:1 | 4.5:1 | pass | primary button label |
| `plinth` #FFFFFF | `verdigris-press` #20514A | 8.98:1 | 4.5:1 | pass | primary button label, pressed/hover |
| `ink` #1C2422 | `verdigris-wash` #DCE9E5 | 12.70:1 | 4.5:1 | pass | text on selected tile / chosen pair |
| `verdigris-press` #20514A | `verdigris-wash` #DCE9E5 | 7.20:1 | 4.5:1 | pass | accent text on selected wash |
| `brass` #6A4F0E | `brass-wash` #F3ECD8 | 6.50:1 | 4.5:1 | pass | wildcard tag label |
| `brass` #6A4F0E | `plinth` #FFFFFF | 7.67:1 | 4.5:1 | pass | wildcard tag label on tile |
| `error` #A1322B | `plinth` #FFFFFF | 6.98:1 | 4.5:1 | pass | error text on tile |
| `error` #A1322B | `wall` #E7EAE6 | 5.76:1 | 4.5:1 | pass | error text on page |
| `ink` #1C2422 | `error-wash` #F8E6E3 | 13.15:1 | 4.5:1 | pass | error banner body |
| `error` #A1322B | `error-wash` #F8E6E3 | 5.79:1 | 4.5:1 | pass | error banner heading |
| `plinth` #FFFFFF | `scrim` #1C2422 | 15.85:1 | 4.5:1 | pass | toast text (inverse) |
| `control-edge` #7A8380 | `plinth` #FFFFFF | 3.90:1 | 3.0:1 | pass | input / slider track boundary on tile |
| `control-edge` #7A8380 | `wall` #E7EAE6 | 3.21:1 | 3.0:1 | pass | input boundary on page |
| `verdigris` #2B675D | `wall` #E7EAE6 | 5.41:1 | 3.0:1 | pass | focus ring on page |
| `verdigris` #2B675D | `plinth` #FFFFFF | 6.56:1 | 3.0:1 | pass | focus ring on tile |
| `ink` #1C2422 | `plinth` #FFFFFF | 15.85:1 | 3.0:1 | pass | liked-item marker on TasteMap |
| `lab-ink` #E4EAE7 | `lab-bg` #162024 | 13.60:1 | 4.5:1 | pass | Lab body text |
| `lab-ink` #E4EAE7 | `lab-panel` #1F2A2F | 12.04:1 | 4.5:1 | pass | Lab panel text |
| `lab-ink` #E4EAE7 | `lab-raised` #28353B | 10.36:1 | 4.5:1 | pass | Lab raised row text |
| `lab-ink-2` #A5B2AE | `lab-bg` #162024 | 7.57:1 | 4.5:1 | pass | Lab secondary text |
| `lab-ink-2` #A5B2AE | `lab-panel` #1F2A2F | 6.70:1 | 4.5:1 | pass | Lab secondary text on panel |
| `lab-ink-2` #A5B2AE | `lab-raised` #28353B | 5.76:1 | 4.5:1 | pass | Lab secondary text on raised |
| `lab-accent` #7FC8B9 | `lab-panel` #1F2A2F | 7.60:1 | 4.5:1 | pass | Lab accent text / active strategy |
| `lab-accent` #7FC8B9 | `lab-bg` #162024 | 8.58:1 | 4.5:1 | pass | Lab accent text on bg |
| `lab-bg` #162024 | `lab-accent` #7FC8B9 | 8.58:1 | 4.5:1 | pass | Lab primary button label |
| `lab-warn` #E8BC63 | `lab-panel` #1F2A2F | 8.25:1 | 4.5:1 | pass | Lab latency over budget |
| `lab-error` #F2948A | `lab-panel` #1F2A2F | 6.56:1 | 4.5:1 | pass | Lab error text |
| `lab-edge` #6B7B77 | `lab-panel` #1F2A2F | 3.30:1 | 3.0:1 | pass | Lab control boundary |
| `lab-edge` #6B7B77 | `lab-bg` #162024 | 3.73:1 | 3.0:1 | pass | Lab control boundary on bg |
| `lab-accent` #7FC8B9 | `lab-bg` #162024 | 8.58:1 | 3.0:1 | pass | Lab focus ring |
| `lab-ink-2` #A5B2AE | `lab-panel` #1F2A2F | 6.70:1 | 3.0:1 | pass | baseline series (dashed / dotted) on Lab chart |
| `series-rocchio_mmr` #2F78CF | `plinth` #FFFFFF | 4.46:1 | 3.0:1 | pass | chart line, static report |
| `series-bayes_bt` #C9601F | `plinth` #FFFFFF | 4.06:1 | 3.0:1 | pass | chart line, static report |
| `series-multifacet` #7A63D9 | `plinth` #FFFFFF | 4.55:1 | 3.0:1 | pass | chart line, static report |
| `series-hybrid` #0E8F78 | `plinth` #FFFFFF | 4.02:1 | 3.0:1 | pass | chart line, static report |
| `lab-series-rocchio_mmr` #5B9BE6 | `lab-panel` #1F2A2F | 5.09:1 | 3.0:1 | pass | chart line, Lab |
| `lab-series-bayes_bt` #E07B39 | `lab-panel` #1F2A2F | 4.94:1 | 3.0:1 | pass | chart line, Lab |
| `lab-series-multifacet` #A08BEF | `lab-panel` #1F2A2F | 5.20:1 | 3.0:1 | pass | chart line, Lab |
| `lab-series-hybrid` #2FB39A | `lab-panel` #1F2A2F | 5.62:1 | 3.0:1 | pass | chart line, Lab |

51/51 pairs pass

Rules that follow:
- Placeholder text in inputs uses `ink-3` (it passes 4.5:1), never a lighter grey.
- `hairline` (#D3D7D3) is decorative and is never the only cue for a control boundary.
- Text over a photograph is never allowed. Wall labels sit under the plinth, never on the image. The only overlay on an image is the wildcard tag and the selected check, and both sit on their own opaque fills.
- axe in Playwright (Phase 3) is the final check on rendered pages. This table checks tokens; axe checks how they are used.

---

## 6. Spacing, grid, shape, elevation

- **Base unit 4px.** Scale: 4, 8, 12, 16, 24, 32, 48, 64, 96, 128 (`space-1` … `space-32` in Tailwind's default 4px steps). Gallery screens use the large end (48–128 between regions). The Lab uses 8–24.
- **Grid.** Desktop (≥1024px): 12 columns, max content width 1280px, 32px gutters, 64px side margins. Tablet (640–1023px): 8 columns, 24px gutters, 32px margins. Mobile (<640px): 4 columns, 16px gutters, 20px margins.
- **Alignment.** Text is left-aligned throughout. Only two things are centred: the swipe card and the stage prompt above interaction surfaces, where the object is the axis. Wall labels left-align to the plinth edge.
- **Plinth inset.** The image is inset 8% on each side inside its plinth (`p-[8%]`), so objects never touch the tile edge. Edge-to-edge photos would turn back into a catalogue.
- **Radius.** 2px on plinths and image tiles. 6px on buttons, inputs, popovers and the drawer's inner panels. Full radius on tags, kbd hints and segmented controls. 0 on the Lab drawer's outer edge, which is flush with the viewport.
- **Elevation.** There are no shadows on in-flow content. One shadow token, `shadow-float: 0 1px 2px rgb(28 36 34 / 0.08), 0 12px 32px rgb(28 36 34 / 0.12)`, is used only by popovers, the "why" popover, toasts, the dragged swipe card and the mobile bottom sheet. On drag, the swipe card gets `shadow-float` so it reads as lifted off the wall.

---

## 7. Image treatment

**Source constraint (verified).** The ABO small set is "Catalog imagery, in original and smaller (256px) resolution" (`grep -n 256 data/raw/abo/README.md` → line 58). A 256px source shown at 256 CSS px on a 2x display is soft. The design handles this in two tiers:

| Tier | Source | Max rendered size (CSS px) | Used for |
|---|---|---|---|
| T1 (default for v1) | ABO small, 256px | 256 (1x), plinth up to 320 wide with 8% inset | Grid, pairs, recs, facet thumbnails, map hover |
| T2 (if pipeline provides) | ABO original, resized per item to 1024 | 480 | Swipe card, pair chooser on desktop |

Until T2 exists, the swipe card plinth is 360px wide on desktop with the object at ≤256 CSS px inside it. Generous plinth margin is part of the look, so a smaller object on a bigger plinth reads as intentional. Phase 1 ships T1. Whether T2 is possible is an investigation item for the Phase 1 pipeline, recorded in ADR-0008 ("Investigation item"): build an offset index of the originals tar with HTTP range requests over the 512-byte tar headers and fetch only the selected items' originals. If that is infeasible, all cards stay designed for about 320 CSS px (T1). Exact intrinsic dimensions (longer side or fixed box) are verified in Phase 1 from the images metadata CSV inside the tar. TBD (Phase 1).

- **Aspect ratio.** The plinth is always 1:1 (`aspect-square`). The image uses `object-fit: contain`, centred, with the 8% inset. Product shots vary in aspect, and contain keeps every object whole. Cropping is never allowed: the object is the data.
- **Backgrounds.** We assume photos are on near-white. On selected plinths (`verdigris-wash`), the image uses `mix-blend-mode: multiply` so its white background takes on the wash and the object appears to sit on a tinted plinth. This only works if backgrounds really are white. The pipeline reports a background-whiteness statistic per item, and items that fail get a plain ring selection style instead of multiply (open question).
- **Formats.** AVIF, then WebP, then JPEG through `next/image` with explicit `sizes`. Thumbnails come from the pipeline/CDN and are never re-optimised by Vercel at runtime. Use `unoptimized` plus our own srcset, to avoid image-optimisation costs.
- **Blur-up.** The pipeline emits a 16px-wide WebP LQIP as base64 per item. It renders on the plinth at `filter: blur(12px)` and scale 1.05, clipped to the inset box. The full image fades in over 160ms on `onLoad`. Reduced motion: an instant swap, no fade.
- **Prefetch.** The swipe deck preloads the next 3 candidates (`<link rel="preload" as="image" imagesrcset>`). The pair chooser preloads the next pair, the grid preloads the next 9 thumbnails at idle. Rendering never waits on an image: the LQIP is always there first.
- **Hover (fine pointers only, `@media (hover: hover)`).** The image does not zoom. The wall label under the plinth goes from `ink-3` to `ink` and the plinth shows a 1px inset `control-edge` ring. On recommendations, hover also reveals the tile's action row. Touch shows that row permanently.
- **Alt text.** Use the cleaned item name plus category ("Walnut side table with round top, table"). The fallback is "Product photo, {category}". Decorative LQIPs get `alt=""` and `aria-hidden`.
- **Broken image.** The plinth stays, showing a small outline glyph (lucide `ImageOff`, `ink-3`), the text "Image unavailable" and the item name. The item still counts and can still be reacted to.

---

## 8. Motion

Framer Motion everywhere. There is one orchestrated, non-user-triggered moment: the taste-map settle on first profile view, where points ease from their catalog positions as facet regions fade in (600ms total). Every other motion answers a user action.

### 8.1 Tokens

| Token | Duration | Easing | Use |
|---|---|---|---|
| `instant` | 90ms | `cubic-bezier(0.2, 0, 0, 1)` | Press states, toggles, check on grid pick |
| `quick` | 160ms | `cubic-bezier(0.2, 0, 0, 1)` | Image fade-in, hover label, tag appear |
| `base` | 240ms | `cubic-bezier(0.2, 0, 0, 1)` | Popover, pair choice confirm, stage change |
| `slow` | 400ms | `cubic-bezier(0.2, 0, 0, 1)` | Drawer, stage transition, recs re-rank crossfade |
| `exit` | 0.75× the entering duration | `cubic-bezier(0.4, 0, 1, 1)` | Anything leaving |

### 8.2 Swipe deck physics (starting values, tuned in Phase 3 QA on a real phone)

- `drag` is on both axes, but only three outcomes exist: right = like, left = not for me, down = not sure. Upward drag snaps back.
- Rotation follows x: `rotate = clamp(x / 24, −6°, 6°)`, with the pivot at the card's bottom centre (like tipping an object on its base).
- Commit when |x| > 30% of the card width or |velocity.x| > 500 px/s. Down commits when y > 25% of card height or velocity.y > 500 px/s.
- Below threshold, snap back with a spring: `{ type: "spring", stiffness: 420, damping: 36, mass: 0.9 }`.
- On commit, the exit carries the release velocity (`velocity` handed to the spring), flying to ±(viewport width + card width) for left/right or +viewport height for down. Opacity goes to 0 over the last 40%.
- Intent feedback while dragging: a wall-label chip fades in at the card's top edge, "Like" (verdigris text on `verdigris-wash`) or "Not for me" (`ink-2` on `shelf`), with opacity tied to the drag distance. It is never a colour wash over the photo.
- The next card sits behind at scale 0.96, 0 offset, and rises to 1.0 with `base` as the top card leaves. Only one card peeks, to keep the deck from looking like a stack of playing cards.
- Button and keyboard actions run the same exit animation with a synthetic velocity, so every input looks the same.
- Undo: the last card flies back in from the side it left, using `base`. Undo sends `PATCH …/profile` with `{kind: "undo", target_seq}` (the `seq` returned when the reaction was accepted); the card becomes eligible again. Redo is not offered.
- Rollback (API failure): the card returns with the spring and a toast explains what happened (section 12).

### 8.3 Other interactions

- **Pair choice.** The chosen plinth gets `verdigris-wash` and a ring (`instant`). After a 240ms hold so the person sees what they chose, both items cross-fade to the next pair (`base`). For "Both", both plinths get the wash. For "Neither", both dim to 60% opacity.
- **Grid pick.** Toggling animates the wash, ring and a check in the corner (`instant`). Tiles never reorder.
- **Profile edits.** Mute dims the facet card to 50% and strikes nothing through. Boost shows a ×1.5 / ×2 chip. The recommendations strip cross-fades (`slow`) and `aria-live="polite"` announces "Recommendations updated."
- **Lab drawer.** Slides in from the right (`slow`); on mobile the bottom sheet slides up.
- **Charts.** No entrance animation. Data appears at rest. Hover crosshair moves are not animated.

### 8.4 `prefers-reduced-motion: reduce`

This is implemented once with `useReducedMotion()` in a `MotionPrefs` provider, and every component reads it.

| Normal | Reduced |
|---|---|
| Card drags with rotation and spring | The card still follows the finger (direct manipulation stays), with no rotation. On commit it fades out over 120ms instead of flying. Snap-back is an instant reset |
| Next card rises from scale 0.96 | Appears at full size, opacity 0 → 1 over 120ms |
| Pair cross-fade after 240ms hold | Hold kept (it's feedback, not decoration), then an instant swap |
| Taste-map settle | Points render in final position at once |
| Drawer slides | Drawer appears with a 120ms fade |
| Image blur-up fade | Instant swap |

No motion ever conveys information on its own. Every outcome also has text in a live region.

---

## 9. Screens

Wireframes are schematic: boxes marked `[  ]` are plinths. All screens share a header (wordmark "Tastegraph" in Albert Sans 600, left; stage progress centre on journey screens; "Profile" and "Lab" text buttons right) and the footer from section 15.

### 9.1 Landing

The hero is a **salon hang**: 7 real catalog items, taken from the k-medoids coverage set so they are diverse by construction, hung on the wall in plinths of three sizes in an asymmetric arrangement. It is static, and the items are chosen at build time from the seed so the page is cacheable. The headline and CTA sit to the left.

```
Desktop ≥1024
┌──────────────────────────────────────────────────────────────────────────┐
│ Tastegraph                                                Resume  Lab    │
│                                                                          │
│  Taste, without                          [    ]   [  ]                   │
│  the adjectives.                         [    ]          [      ]        │
│  (Newsreader 72)                                [  ]     [      ]        │
│                                          [  ]                            │
│  React to pieces of furniture. Tastegraph       [    ]   [  ]            │
│  learns what you are drawn to from your         [    ]                   │
│  choices alone, then shows you a map of                                  │
│  your taste that you can edit.                                           │
│                                                                          │
│  ( Start discovering )   How it works                                    │
│                                                                          │
│ ─────────────────────────────────────────────────────────────────────── │
│  How it works: three short stages (Browse, Compare, Pick), then          │
│  your profile. Three columns, one sentence each, numbered (a sequence).  │
└──────────────────────────────────────────────────────────────────────────┘
Mobile <640: headline 48px, paragraph, CTA full-width, then the salon hang
reflows to a 2-column offset arrangement of 4 items below the CTA.
```

- No sign-up. "Start discovering" creates an anonymous session and goes to Stage 1. If a resume token exists in localStorage, a secondary "Resume where you left off" link appears next to the CTA.
- The salon-hang items are not interactive (they are `aria-hidden` decoration with a single `role="img"` group label: "A selection of pieces from the catalog").

### 9.2 Stage progress (shared)

The stages really are a sequence, so they are numbered. A horizontal rail in the header has four labelled segments: `1 Browse`, `2 Compare`, `3 Pick`, `Profile`. The current segment uses `ink` text and a 2px verdigris underline, done segments get a check glyph, future ones are `ink-3`. Under the stage prompt, a quiet count in words: "6 of about 10". "About" is used because strategies may end a stage early when they are confident. The target counts per stage come from the API (`progress.stages[i].target` on `Session` and `Selection`; server defaults: Browse 10, Compare 12, Pick at least 1 grid round), not from constants in the UI.

- `role="navigation"` with `aria-label="Progress"`. Each segment is a link only when that stage is done (you can revisit the profile). The current one gets `aria-current="step"`.
- Mobile: collapses to "Browse, 6 of about 10" plus a 4-segment hairline bar.
- Paused: on the early-results screen (9.3) the visitor has not chosen to go on yet, so no segment is current: Browse shows as done, Compare as future, and the mobile line reads "Browse, done".

### 9.3 Stage 1: swipe deck

```
┌─────────────────────────────────────────────┐
│   1 Browse ─── 2 Compare ─── 3 Pick ─── Profile
│                                             │
│        Would you put this in a room?        │  text-h2, centred
│              6 of about 10                  │  caption
│                                             │
│           ┌───────────────────┐             │
│           │                   │             │
│           │      [object]     │  plinth     │
│           │                   │  360 (T1) / 480 (T2)
│           └───────────────────┘             │
│           Walnut side table with round…     │  wall label, 2 lines
│           Table                             │  caption
│                                             │
│    ( ← Not for me )  ( ↓ Not sure )  ( Like → )
│                                             │
│                Undo  (U)                    │  text button, disabled at start
└─────────────────────────────────────────────┘
```

- The buttons are the accessible primary path, and gestures are an enhancement. "Like" is the verdigris fill. "Not for me" and "Not sure" are outline buttons (`control-edge` border, `ink-2` text). The key hints are `kbd` pills inside the buttons, hidden on coarse pointers.
- The card is a `div role="group"` with `aria-roledescription="card"` and the item name as its label. Focus goes to the card on stage entry so arrow keys work at once.
- Dwell time is captured from image `onLoad` to the reaction, and sent in the event.
- Mobile: the card is full-width minus margins, and the buttons become a fixed bottom bar (3 equal-width targets, 56px tall, safe-area aware). Gestures are primary on touch.
- Early results: when stage 1 ends, the deck gives way to "Good start. Here's what we have so far.": the top 6 recommendations with "Why this?", the first look if one has formed, then "Refine with quick comparisons" (primary) and "Skip to my recommendations" (outline). On mobile the two actions are a sticky bottom block (full width, safe-area aware) so they are on the first screen. The screen is remembered until answered: a reload of /browse or a resume shows it again instead of more swipes.

### 9.4 Stage 2: pair chooser

```
┌──────────────────────────────────────────────────────────┐
│                Which do you prefer?                      │
│                   3 of about 12                          │
│                                                          │
│   ┌──────────────────┐          ┌──────────────────┐     │
│   │                  │          │                  │     │
│   │     [object]     │          │     [object]     │     │
│   │                  │          │                  │     │
│   └──────────────────┘          └──────────────────┘     │
│   Oak bench, slatted…           Lacquered console…       │
│   Bench          (1)            Console        (2)       │
│                                                          │
│            ( Both, I like both  B )  ( Neither  N )      │
│                         Undo (U)                         │
└──────────────────────────────────────────────────────────┘
```

- Each plinth is a single large button (`aria-label="Prefer: {item name}"`). Click or tap selects it.
- "Both" and "Neither" are outline buttons centred below. They are equal first-class options, not hidden in a menu. Their microcopy reassures: "Both" means "I like both", and "Neither" means "Neither is for me".
- Mobile: stays side by side (two columns of ~160px plinths, which suits T1 256px sources) so the comparison stays at a glance. Wall labels clamp to 1 line. Both and Neither sit in the fixed bottom bar.

### 9.5 Stage 3: 3×3 pick grid

```
┌──────────────────────────────────────────────────────┐
│           Pick any you love. Or none.                │
│                Round 1 of about 3                    │
│                                                      │
│     [  1   ]   [  2   ]   [  3 ✓ ]                   │
│     [  4   ]   [  5 ✓ ]   [  6   ]                   │
│     [  7   ]   [  8   ]   [  9   ]                   │
│      Wildcard ◦ (tag on tile 7, bottom-left)          │
│                                                      │
│   2 picked      ( None of these  0 )  ( Continue ↵ ) │
└──────────────────────────────────────────────────────┘
```

- Each tile is a toggle button (`aria-pressed`). Selected tiles get the `verdigris-wash` plinth with multiply, a 2px inset verdigris ring, and a check in a 24px verdigris circle at the top-right. Selection is never shown by colour alone: the check carries it too.
- **Wildcard tag.** This is a small pill at the tile's bottom-left inside the plinth: `brass` text on `brass-wash`, a 1px `brass` outline, 12px Albert Sans 500, with the text "Wildcard". It shows only on exploration slots, as reported by `selection.items[i].slot == "explore"` from the API. A tooltip (and on touch, a tap on the tag) says "We added this one to explore beyond what you've picked so far." The tile's accessible name gets ", wildcard" appended. It must stay subtle: the tag never covers the object, because the inset leaves room for it.
- Tiles are numbered 1–9 in a small `ink-3` corner hint shown only when keyboard use is detected (`:focus-visible` anywhere since load). The numbering matches the keys.
- "Continue" reads "Continue with 2 picks" when there are picks. "None of these" is always available and is modelled as a grid event with empty `picked_ids`.
- Mobile: a 3×3 grid of ~104px plinths fits a 360px screen. Wall labels are hidden in the grid on mobile (long-press, or the info icon, opens the name).

### 9.6 Taste profile

```
Desktop
┌───────────────────────────────────────────────────────────────────────────┐
│  Your taste, so far                                        (Newsreader 48)│
│  Built from 31 reactions. Edit anything below; recommendations follow.    │
│                                                                           │
│ ┌───────────────────────────────────┐  ┌──────────────────────────────┐   │
│ │ TasteMap (canvas on plinth)       │  │ Facet card                   │   │
│ │   · · ·  ·   ·  ·    ·            │  │ [ ][ ][ ][ ]  representative │   │
│ │  ·  (( region A ))  ●  ·          │  │ Warm wood, low and simple    │   │
│ │ ·   ●  ●  ✕     ·   ·  ·          │  │ (italic serif = our guess)   │   │
│ │   ·   ·   (( region B ))  ●       │  │ Fairly sure, based on 9 picks│   │
│ │  · · ·   ●   ✕   ·                │  │ ▮▮▯  weight ───────○──       │   │
│ │  Legend: ● liked  ○ not for me    │  │ ( Mute )  ( Boost ×1.5 ▾ )   │   │
│ │  ◌ your taste regions  + zoom –   │  ├──────────────────────────────┤   │
│ └───────────────────────────────────┘  │ Facet card B …               │   │
│                                        └──────────────────────────────┘   │
│  Labels are our best guess at words for what you picked. They don't       │
│  steer your recommendations. Your picks do.                               │
│                                                                           │
│  Exploration   Stay close to my picks ──────○────── Show me surprises     │
│                                                                           │
│  Recommendations, updated live   [ ][ ][ ][ ][ ][ ]   See all             │
└───────────────────────────────────────────────────────────────────────────┘
```

The reaction count ("31") and pick counts ("9") in this wireframe are example strings for layout; the real ones come from the API.

- **TasteMap.** A canvas (WebGL only if the canvas is too slow for the catalog size; measured in Phase 2) sitting on a large plinth. Catalog items are 3px `hairline` dots as context. Liked items are 8px filled `ink` dots with a 2px plinth ring. "Not for me" items are 8px `control-edge` rings. Facet regions are soft contour hulls in verdigris at 12% fill with a 1.5px verdigris outline, each labelled at its centroid with the facet's italic-serif label. Facets are told apart by label and position, not hue, which keeps the map calm and avoids the all-pairs colour limit. Hovering or focusing a dot shows a plinth thumbnail popover (item name, your reaction). Zoom and pan use the wheel or pinch, `+`/`−` buttons, and arrow keys when the map is focused. "Reset view" is a button. There is a keyboard and screen-reader alternative: a "List view" toggle renders the same data as a table (item, your reaction, nearest facet).
- **Facet card.** 4 representative plinths (`representative item ids`), the label in `text-facet` italic serif, and confidence in words plus a 3-step meter (`▮▯▯` Early guess / `▮▮▯` Fairly sure / `▮▮▮` Confident). The words come from the API's confidence value mapped by thresholds that are set from eval data in Phase 2 (TBD, Phase 2). The supporting count is always shown: "based on 9 picks". The weight shows as a thin bar. Controls: Mute (toggle, `aria-pressed`), Boost (a select ×1, ×1.5, ×2, matching `boost_facet(factor)`), and, on hovering a representative image, a "Remove from profile" × button (`remove_item`).
- **Hedge copy** sits directly under the facets, in body text and not in a tooltip, so nobody can miss it.
- **Exploration slider.** A shadcn `Slider` from 0 to 1 (`set_exploration`). The endpoints read "Stay close to my picks" and "Show me surprises". Its accessible value text says "Exploration: balanced".
- Every edit is optimistic. Recommendations below re-fetch, cross-fade, and are announced. On failure, the edit rolls back and a toast says why.
- Mobile: a single column with the title, then facet cards (horizontally scrollable with snap points, one card per view, a peek of the next), then the map (full-width square, pinch zoom), then the slider and the recs strip.

### 9.7 Recommendations

```
┌──────────────────────────────────────────────────────────────────┐
│ Recommended for you                         Exploration ──○──    │
│ Keep reacting; every like and pass refines this list.            │
│                                                                  │
│  [      ]  [      ]  [      ]  [      ]                          │
│  Name…     Name…     Name…     Name…                             │
│  ♡ Like  ✕ Pass  ⌑ Save   Why this?                              │
│  …                                                               │
│                      ( Show 12 more )                            │
└──────────────────────────────────────────────────────────────────┘
```

- The grid has 4 columns on desktop, 3 on tablet and 2 on mobile. All plinths are equal, with no masonry, so ranks read in order. The order is the server's diversity re-ranked order.
- Actions per tile are "Like", "Not for me" and "Save" (feed events), as icon plus text label buttons. Text labels show at ≥1024px. On smaller screens they are icon-only with `aria-label` and a tooltip.
- **"Why this?" popover** (shadcn `Popover`, `shadow-float`): "Because you liked these 2 pieces" with the 2 nearest liked thumbnails (from the explanation endpoint), then the facet it belongs to in italic serif ("Part of *warm wood, low and simple*, our best guess at a name"), then the full item name. In Lab mode, the popover adds the score and the strategy's reasoning string in the Lab register's inner panel.
- "Show 12 more" is a button, not infinite scroll, so the footer and attribution stay reachable by keyboard.
- Feedback is optimistic. The tile acknowledges with a check ("Liked"). The list does not reshuffle under the cursor: new ranking applies on the next "Show more" or when the person presses "Refresh list", which appears after 3 reactions ("Your list has new suggestions. Refresh list").

### 9.8 Lab panel (evaluator drawer)

It opens with the header "Lab" button or the `` ` `` key. Desktop: a right drawer 440px wide, full height, `lab-bg`, which pushes no layout and overlays with no scrim so the Gallery stays visible beside it. Mobile: a bottom sheet with 60% and 95% snap points. This is the Lab register: denser, 14px, with tabular figures.

```
┌ Lab ─────────────────────────────── × ┐
│ Strategy                              │
│ (Random|Popularity|A|B|C|Hybrid)      │  segmented, switches live
│ Embedding  SigLIP 2 ▾                 │  model + version from API
│───────────────────────────────────────│
│ Why these items                       │
│  #1 Oak bench: resolves uncertainty   │  reasoning strings verbatim
│     between facet 1 and facet 2       │
│  #2 Console: wildcard, unvisited      │
│     region                            │
│───────────────────────────────────────│
│ Model state                           │
│  facets K, per-facet n / weight /     │  small table, tnum
│  confidence; posterior summary        │
│  (strategy-provided key/values)       │
│───────────────────────────────────────│
│ Latency                               │
│  next   ▁▂▁▃▁▂  last {n} ms  p95 …    │  sparkline + budget line
│  recs   ▁▁▂▁▁▂  …           budget 300│
│───────────────────────────────────────│
│ Events (last 10)       ▸ Raw state    │  mono, collapsible JSON
└───────────────────────────────────────┘
```

The latency values in the wireframe are placeholders. The real values come from `latency_ms` on API responses and from the Lab state endpoint.

- Switching strategy shows a confirm in place: "Switch to B: Bayesian pairwise? Your reactions are kept and replayed into the new model." This matches the API: `PUT …/strategy` replays the session's full event log (reactions, edits, undos and served selections) into the new strategy's state, deterministically (ADR-0005). Facet mutes and boosts made under another strategy do not carry over, because facet ids belong to the strategy that made them. The switch itself is not a separate event: later events are tagged with the new strategy (the `events.strategy` column), and `sessions.strategy` names the active one.
- The budget lines are taken from the brief's targets (next-item p95 120ms server-side, recommendations p95 300ms) and labelled "target". Over budget shows `lab-warn` text with a warning icon and the word "over".
- "Raw state" is a JSON viewer in JetBrains Mono 12px, with collapsible nodes, copy-to-clipboard, and b64 arrays shown as `float32[64] (b64)` rather than dumped in full.
- Persistent indicator: when Lab is on, a small `lab-accent` "Lab on" pill appears in the header so screenshots and the video make the mode obvious.

### 9.9 Evaluation page (`/lab/evaluation`)

This is a full page in the Lab register, read from `docs/eval/report.json` at build time. The hero is the main convergence chart, not a stat tile, because convergence is the characteristic result.

```
┌────────────────────────────────────────────────────────────────────┐
│ Evaluation                                  report: <git sha> <date>│
│ Simulated designers, N users × S seeds per type (from report.json) │
│ User type ( Unimodal | Multi-modal | Text persona | Noisy | … )    │ ← one filter row
│ Embedding ( SigLIP 2 | DINOv2 | Hybrid )                           │
│                                                                    │
│  Precision@10 vs interactions (5,10,20,30,40) with 95% CI bands    │ hero chart
│  ── A   ── B   ── C   ── Hybrid   ··· Random   - - Popularity      │ direct labels
│                                                     Table view ▸   │
│                                                                    │
│  Interactions to reach threshold   │  Latency p50 / p95 per call   │ dot + CI interval
│  (dot + interval, per strategy)    │  (dot plot, target line)      │
│                                                                    │
│  Diversity vs precision (small multiples, one per strategy)        │
│  Facet recovery (multi-modal users)   │  Ablations (small multiples)│
│                                                                    │
│  Findings: short narrative, pulled from report.json "notes" plus   │
│  EVALUATION.md links. Ground-truth note: in-space users are an     │
│  upper bound and are shown in a separate, labelled section.        │
└────────────────────────────────────────────────────────────────────┘
```

- Chart rules (dataviz method): one y-axis per chart, never a dual axis. Lines are 2px with ≥8px markers, CI as a 16%-opacity band of the series colour, and a recessive grid (`lab-edge` at 40%). Each chart has a legend and direct end-labels. Hover shows a crosshair and a tooltip with mean, CI and n. Every chart has a "Table view" toggle rendering the same rows as an accessible table. Text never uses series colours: it stays `lab-ink` / `lab-ink-2`.
- The in-space (upper-bound) simulated users are shown in a visibly separate section headed "Upper bound: users defined in the same embedding space". They are never mixed into the headline chart.
- Each chart caption ends with the reproduce command, `make eval`, and the report's generation metadata (git sha, date, seeds) from `report.json`.
- Empty state (no report committed yet): "No evaluation report yet. Run `make eval` to generate docs/eval/report.json, then rebuild." No placeholder charts with fake data, ever.
- Mobile: charts stack full-width, filters become two `Select`s, and small multiples go 2-up.

---

## 10. Mobile vs desktop

| Concern | Mobile (<640, coarse pointer) | Desktop (≥1024, fine pointer) |
|---|---|---|
| Primary input | Touch gestures plus a fixed bottom action bar | Keyboard plus click; drag also works with a mouse |
| Swipe card | Full width minus 20px margins | 360px (T1) / 480px (T2) centred |
| Pair | Side by side, 2 × ~160px | Side by side, 2 × up to 400px with a 64px gap |
| Grid | 3×3 at ~104px, labels hidden | 3×3 at up to 220px, labels shown |
| Keyboard hints | Hidden | `kbd` pills in buttons, `?` opens the shortcut sheet |
| Hover affordances | None. Actions always visible | Reveal on hover and focus |
| Lab | Bottom sheet | Right drawer |
| Touch targets | ≥48×48px | ≥32×32px (WCAG 2.5.5 is AAA; we exceed 2.5.8 AA's 24px) |
| Safe areas | `env(safe-area-inset-bottom)` on the action bar | — |

---

## 11. Keyboard map and focus

Single-key shortcuts are active only while their surface (deck, pair, grid, recs grid) has focus. They are ignored inside inputs, and they can be turned off in the shortcut sheet. That meets WCAG 2.1.4 Character Key Shortcuts. Every shortcut has a visible button equivalent.

| Context | Keys | Action |
|---|---|---|
| Global | `?` | Open the keyboard shortcuts sheet (`Dialog`) |
| Global | `` ` `` | Toggle the Lab drawer |
| Global | `Esc` | Close popover, sheet, drawer or dialog (innermost first) |
| Global | `Tab` / `Shift+Tab` | Standard order: header, stage prompt, surface, actions, footer |
| Swipe deck | `→` | Like |
| Swipe deck | `←` | Not for me |
| Swipe deck | `↓` | Not sure (skip) |
| Swipe deck | `U` or `Ctrl/⌘+Z` | Undo last reaction |
| Pair | `1` or `←` | Prefer left |
| Pair | `2` or `→` | Prefer right |
| Pair | `B` | Both (I like both) |
| Pair | `N` | Neither |
| Pair | `U` or `Ctrl/⌘+Z` | Undo |
| Grid | `1`–`9` | Toggle tile in reading order |
| Grid | Arrow keys | Move focus between tiles (roving tabindex); `Space` toggles |
| Grid | `Enter` | Continue with picks |
| Grid | `0` | None of these |
| Recommendations | Arrow keys | Move focus between tiles (roving tabindex) |
| Recommendations | `Y` / `X` / `S` | Like / Not for me / Save the focused tile |
| Recommendations | `W` | Open "Why this?" for the focused tile |
| Taste map (focused) | Arrows / `+` / `−` / `0` | Pan / zoom in / zoom out / reset |
| Facet card | `M` / `Space` on Mute | Mute (when card focused) |

**Focus style.** `:focus-visible` only. A 2px solid `verdigris` outline with a 2px offset. Verdigris measures 5.41:1 on the wall and 6.56:1 on the plinth (section 5). Primary buttons are filled verdigris, so the offset gap shows the surface colour between button and ring, keeping the ring distinguishable. Plinth buttons (pair, grid) use a 3px outline with a 3px offset, so the ring reads at image scale. In the Lab, the ring is `lab-accent` (8.58:1 on `lab-bg`). Focus never moves unexpectedly. After a swipe commits, focus stays on the deck container, and the new card's name is announced through `aria-live="polite"`, for example "Liked. Next: Oak bench with slatted seat. 7 of about 10."

---

## 12. Empty, loading and error states

Loading:
- **Session create or resume:** the landing CTA shows an inline spinner and the label "Starting…". Over 2s, the caption "Setting up your session" appears. No full-page spinner.
- **Next items:** the LQIP plinths render immediately from prefetched data. If no data arrives within 150ms, show skeleton plinths: `shelf`-toned squares with a static 1px `hairline` inset. No shimmer animation, which reads as busy against the calm wall.
- **Profile and recommendations:** skeleton plinths and facet-card outlines in final layout positions, so there is zero layout shift (CLS). The map shows the catalog dots first (cached), then the user layer.

Empty:
- **Profile before any reactions:** "Your profile fills in as you react to pieces. Start with a few quick choices." Button: "Start discovering".
- **Profile with likes but no facets yet:** "Not enough picks to see a pattern yet. A few more likes will do it." Button: "Keep going".
- **Recommendations with nothing left** (catalog exhausted under current filters): "You've seen everything that fits your profile right now. Try moving the exploration slider toward surprises." Button: "Show me surprises" (sets exploration to 0.8).
- **All facets muted:** "Every facet is muted, so there's nothing to recommend from. Unmute one to see suggestions."
- **Lab state before the first event:** "No events yet. React to a piece and the model state appears here."

Errors (direction, not mood; no apology, no vagueness):
- **Reaction failed to save** (optimistic rollback), as a toast: "That reaction didn't save. The connection dropped. Try again." Button: "Try again". The card animates back.
- **Next items failed:** an inline panel in place of the deck: "Couldn't load the next pieces. The server didn't respond. Your progress is saved." Button: "Try again".
- **Session expired or not found on resume:** "That session isn't available any more. Start a new one; it only takes a minute." Button: "Start discovering".
- **Optimistic-concurrency conflict** (state version changed, for example in two tabs): "This session changed in another tab. Reload to see the latest." Button: "Reload".
- **Rate limited:** "Too many requests in a short time. Wait a few seconds, then try again." A retry button counts down from the server's `Retry-After`.
- **Offline** (`navigator.onLine` false): a persistent `shelf` banner, "You're offline. Reactions will resume when you reconnect." Interaction buttons are disabled with that reason as their description.
- **Image failed:** see section 7.
- **Evaluation report missing:** see section 9.9.

All error text uses `ink` on `error-wash` with an `error` icon and heading. Measured ratios are in section 5. `role="alert"` is used only for blocking errors. Toasts use `role="status"`.

---

## 13. Microcopy voice

Plain, calm and second person. The voice belongs to a knowledgeable gallery assistant: brief, specific, never chirpy. Sentence case. No exclamation marks. No ML vocabulary in the Gallery register ("model", "embedding", "posterior" and "algorithm" only appear in the Lab). An action keeps its name through the flow: the button "Save" leads to the toast "Saved".

| Moment | String |
|---|---|
| Landing headline | Taste, without the adjectives. |
| Landing paragraph | React to pieces of furniture. Tastegraph learns what you're drawn to from your choices alone, then shows you a map of your taste that you can edit. |
| Primary CTA | Start discovering |
| Resume | Resume where you left off |
| Stage 1 prompt | Would you put this in a room? |
| Stage 1 buttons | Not for me / Not sure / Like |
| Stage 1 → 2 transition | Good start. Now a few side-by-side choices. |
| Stage 2 prompt | Which do you prefer? |
| Stage 2 buttons | I like both / Neither is for me |
| Stage 3 prompt | Pick any you love. Or none. |
| Wildcard tooltip | We added this one to explore beyond what you've picked so far. |
| Grid continue | Continue with 3 picks / None of these |
| Profile title | Your taste, so far |
| Hedge (always visible) | Labels are our best guess at words for what you picked. They don't steer your recommendations. Your picks do. |
| Confidence | Early guess, based on 2 picks / Fairly sure, based on 9 picks / Confident, based on 16 picks (counts from API; thresholds TBD Phase 2) |
| Mute | Mute / Muted. Won't shape recommendations |
| Boost | Boost ×1.5 / Boosted |
| Remove | Remove from profile → toast "Removed from your profile. Undo" |
| Slider ends | Stay close to my picks / Show me surprises |
| Recs intro | Keep reacting; every like and pass refines this list. |
| Why popover | Because you liked these 2 pieces |
| Refresh nudge | Your list has new suggestions. Refresh list |
| Save | Save → "Saved" |
| Lab switch confirm | Switch to B: Bayesian pairwise? Your reactions are kept and replayed into the new model. |
| Lab latency | next item {n} ms (target 120 ms p95), with {n} from the API |
| Footer | see section 15 |

Don't: "Awesome!", "Oops, something went wrong", "Our AI thinks you'll love…", "Question 4/30", "Submit".

---

## 14. Component inventory → shadcn/ui primitives

| Tastegraph component | Built from (shadcn/ui and libs) | Notes |
|---|---|---|
| `AppHeader` | `NavigationMenu` (desktop), `Sheet` (mobile menu), `Button` (ghost) | Wordmark, StageProgress, Profile, Lab |
| `StageProgress` | custom `nav` + `Progress` (mobile hairline bar) | `aria-current="step"` |
| `Plinth` / `ProductImage` | `AspectRatio` + `next/image` (unoptimized, own srcset) | LQIP, broken state, multiply on wash |
| `SwipeDeck` | custom + Framer Motion `motion.div` drag, `Button`, `Kbd` (custom), `Tooltip` | Undo, live region, reduced motion |
| `PairChooser` | `Button` (plinth-as-button variant), `Button` outline ×2 | 1/2/B/N |
| `PickGrid` | `Toggle` (per tile, `aria-pressed`), `Badge` (wildcard variant), `Tooltip` | Roving tabindex |
| `WildcardTag` | `Badge` variant `wildcard`, `Tooltip`/`Popover` on touch | brass tokens |
| `TasteMap` | custom canvas component; `Popover` (hover thumb), `Button` (zoom), `Toggle` (List view), `Table` (list view) | Keyboard pan/zoom |
| `FacetCard` | `Card` (re-skinned: `shelf` surface, no shadow), `Toggle` (Mute), `Select` (Boost), `Button` (remove), custom `ConfidenceMeter` | Hedged label in serif italic |
| `ExplorationSlider` | `Slider`, `Label` | `aria-valuetext` |
| `RecommendationGrid` | grid + `Plinth`, `Button` icon+label, `Popover` (Why), `Tooltip` | Show more button |
| `WhyPopover` | `Popover`, `Plinth` thumbnails | Lab adds a reasoning block |
| `LabPanel` | `Sheet` (side=right desktop, bottom mobile), `ToggleGroup` (strategy), `Select` (embedding), `Table`, `Collapsible` (raw state), `ScrollArea`, `AlertDialog` (switch confirm) | `data-register="lab"` |
| `LatencySparkline` | custom SVG | Target line plus text |
| `EvalChart` family | custom SVG (or a light charting lib decided in Phase 2), `ToggleGroup` filters, `Table` view | Dataviz rules in 9.9 |
| `ShortcutSheet` | `Dialog`, `Switch` (single-key shortcuts on/off) | `?` |
| `Toast` | `Sonner` (shadcn's toast) | `role="status"`, inverse `scrim` |
| `ErrorPanel` / `EmptyState` | `Alert` (re-skinned), `Button` | Copy in section 12 |
| `Skeleton` | `Skeleton` (shimmer animation removed) | Static `shelf` |
| `SiteFooter` | plain `footer`, `Separator` | Attribution |

Icons: `lucide-react` (ISC license), at 1.5px stroke, 16 or 20px, `currentColor`.

---

## 15. Footer and attribution

The footer is on every page, on the `shelf` surface, set in `text-caption` `ink-3` (5.42:1 on shelf):

> Product images and metadata: Amazon Berkeley Objects (ABO) dataset, licensed under CC BY 4.0. Images may have been resized and filtered. Tastegraph is an independent demo and is not affiliated with the dataset's publishers. Typefaces: Albert Sans, Newsreader, JetBrains Mono (SIL OFL 1.1).

"CC BY 4.0" links to `https://creativecommons.org/licenses/by/4.0/`. "Amazon Berkeley Objects (ABO) dataset" links to the dataset's home page as recorded in `DATA_LICENSE.md`, which is owned by the orchestrator. The footer also links "Data license" to `DATA_LICENSE.md` on GitHub (once the repo is public) and "Evaluation". The Lab-register footer is the same text in `lab-ink-2` on `lab-bg`.

---

## 16. Accessibility checklist (build acceptance)

- [ ] Every interactive surface works with keyboard only (section 11) and with a screen reader (live regions on every reaction).
- [ ] `python3 -I docs/design/contrast.py` exits 0. axe reports no serious or critical issues on every page (Phase 3).
- [ ] `prefers-reduced-motion` fallbacks per section 8.4, covered by a Playwright test with `reducedMotion: "reduce"`.
- [ ] Focus visible on every control, never removed. No focus traps except modal `Dialog` / `AlertDialog`.
- [ ] Alt text on every product image. Decorative images are `aria-hidden`.
- [ ] Colour is never the only carrier: like / not for me / selection / wildcard / latency-over-budget / chart series all have text or shape too.
- [ ] Touch targets ≥48px on coarse pointers.
- [ ] Text resizes to 200% without loss of content (rem-based sizes, no fixed-height text containers).

## 17. Open items and TBDs

- T2 image tier (originals resized to 1024px for swipe and pair) depends on the pipeline. TBD (Phase 1/2).
- Exact ABO small-image dimensions (longer side vs box) and per-item background whiteness. TBD (Phase 1, pipeline data report).
- Albert Sans `tnum` support. TBD (Phase 1).
- Confidence word thresholds (Early guess / Fairly sure / Confident) set from eval data. TBD (Phase 2).
- Swipe physics constants tuned on a real touch device. TBD (Phase 3 QA).
- TasteMap renderer (Canvas 2D vs WebGL) chosen by measured frame time at catalog size. TBD (Phase 2).
- Charting approach for the Evaluation page (hand-rolled SVG vs a small library). TBD (Phase 2).
