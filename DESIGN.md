# Varense: Design System v2

> Warm espresso instrument. Soft-edged, quietly lit, every number precise.

**Theme:** dark only. **Applies to:** every page: the app (`/app`), the landing pages (`/`, `/about`, `/methodology`, `/privacy`, `/terms`) and the loading screen. What the landing pages do differently is in **Landing pages** below.

v2 replaces v1 entirely. The v1 rules "zero radius everywhere", "no gradients" and "no shadows" are retired. Where any older doc, comment or `CLAUDE.md` line disagrees with this file, this file wins.

The reference mockup is `design/reference/dashboard-v2.dc.html`. It shows the look. It does not show the layout rules for real data; those are in **Layout for real data** below, and they matter more than the mockup.

---

## Core rules

1. **Colour is signal.** Mint is for interaction only (buttons, links, focus, active state); the candle in the logo is part of the brand, not a signal. Loss red is for losses only. Caution amber marks "watch this". Positive figures are bone, not green.
2. **Depth comes from lighter surfaces, not shadows.** Each layer up is a step lighter. No drop shadows on cards. (Two exceptions: the frosted panel on the hero, which uses `backdrop-filter`, not a shadow, and the site pages' nav bar, which uses it because content scrolls under it.)
3. **Borders are alpha, never solid hex.** They blend over the smoke background and over each other.
4. **Nested corners are concentric.** Inner radius = outer radius − padding. Never put a 16px-radius box 4px inside a 16px-radius box.
5. **One signature gradient.** The amber smoke gradient appears in exactly two places: the hero panel and the active-tab underline. Never on cards, buttons, charts or text.
6. **Every number is Azeret Mono with tabular figures, and never wraps.**
7. **Layouts are driven by content, never by fixed heights.** See Layout for real data.

---

## Tokens

All colours are authored in OKLCH. Hex in comments is the nearest sRGB value, for reference only.

```css
:root {
  /* Surfaces: darkest to lightest. Each step up = closer to the viewer. */
  --bg:          oklch(0.145 0.008 45);   /* #0C0908 page */
  --surface-1:   oklch(0.165 0.009 50);   /* sidebar shell, tab bar, segmented tracks */
  --surface-2:   oklch(0.190 0.010 55);   /* cards, sidebar sections */
  --surface-3:   oklch(0.225 0.012 55);   /* inputs, chips, wells */
  --surface-4:   oklch(0.255 0.013 55);   /* active segment, hover rows, popovers */

  /* Text */
  --text-1:      oklch(0.960 0.010 80);   /* #F6F1EA bone: values, headings */
  --text-2:      oklch(0.810 0.020 70);   /* #C9BFB3 body, emphasised data */
  --text-3:      oklch(0.690 0.025 65);   /* #A79A8D labels, captions, axis */
  --text-4:      oklch(0.610 0.025 65);   /* #8E8175 footer, ≥12px on --bg only */

  /* Lines (alpha over bone) */
  --line-1:      rgb(246 241 234 / 0.06);  /* card edges, gridlines */
  --line-2:      rgb(246 241 234 / 0.08);  /* inputs, chips, shells */
  --line-top:    rgb(246 241 234 / 0.11);  /* top edge of cards: light catching an edge */
  --line-strong: rgb(246 241 234 / 0.14);  /* hero frosted panel, focus-adjacent */

  /* Signal */
  --accent:        oklch(0.800 0.150 163);  /* #4FD8A0 interaction only */
  --accent-hover:  oklch(0.870 0.110 163);  /* #7FE8BC */
  --accent-ink:    oklch(0.145 0.008 45);   /* text on --accent */
  --accent-line:   rgb(79 216 160 / 0.45);
  --accent-wash:   rgb(79 216 160 / 0.05);
  --loss:          oklch(0.640 0.180 22);   /* #E0555A */
  --loss-wash:     rgb(224 85 90 / 0.12);
  --caution:       oklch(0.760 0.130 80);   /* #D9A441 */
  --caution-wash:  rgb(217 164 65 / 0.08);
  --caution-line:  rgb(217 164 65 / 0.18);
  --series-2:      oklch(0.740 0.090 245);  /* Compare tab second portfolio only */

  /* One per holding in "By holding" charts, in portfolio order (see Charts) */
  --holding-1:     oklch(0.840 0.090 55);   /* light apricot */
  --holding-2:     oklch(0.740 0.110 265);  /* periwinkle */
  --holding-3:     oklch(0.640 0.130 95);   /* olive */
  --holding-4:     oklch(0.930 0.050 325);  /* pale pink */
  --holding-5:     oklch(0.540 0.090 250);  /* deep blue */

  /* Signature gradient (hero only) */
  --gradient-signature:
    radial-gradient(in oklch ellipse 55% 85% at 80% 8%,  oklch(0.74 0.11 68), transparent 62%),
    radial-gradient(in oklch ellipse 48% 75% at 52% 112%, oklch(0.50 0.10 48), transparent 66%),
    radial-gradient(in oklch ellipse 38% 60% at 104% 96%, oklch(0.84 0.09 82 / 0.7), transparent 60%),
    linear-gradient(112deg in oklch, oklch(0.14 0.008 45) 22%, oklch(0.24 0.04 50) 55%, oklch(0.40 0.07 55));
  --gradient-underline: linear-gradient(90deg in oklch, oklch(0.84 0.09 82), oklch(0.62 0.11 55));

  /* Page atmosphere: the landing page's smoke, static */
  --atmosphere:
    radial-gradient(in oklch ellipse 900px 420px at 62% -6%, oklch(0.42 0.07 60 / 0.55), transparent 70%),
    radial-gradient(in oklch ellipse 700px 600px at 102% 70%, oklch(0.32 0.05 55 / 0.45), transparent 70%);

  /* Radius: outer shells, then insets computed as outer − padding */
  --r-hero: 26px;   /* hero shell, padding 6 → inner 20 */
  --r-shell: 22px;  /* sidebar shell, padding 6 → sections 16 */
  --r-card: 20px;   /* standalone cards */
  --r-metric: 18px; /* metric shell, padding 5 → inner 13 */
  --r-section: 16px;
  --r-control: 12px; /* tab buttons, large buttons inside a 16px bar with 4px padding */
  --r-input: 10px;
  --r-seg: 7px;     /* segment inside a 10px track with 3px padding */
  --r-pill: 999px;

  /* Spacing: 4px base, compact */
  --space-1: 4px;  --space-2: 8px;  --space-3: 12px; --space-4: 16px;
  --space-5: 20px; --space-6: 24px; --space-8: 32px; --space-10: 40px;

  /* Type */
  --font-display: 'Newsreader', Georgia, serif;        /* words only: headings, verdicts */
  --font-body:    'IBM Plex Sans', system-ui, sans-serif;
  --font-label:   'IBM Plex Mono', ui-monospace, monospace; /* uppercase tracked labels */
  --font-num:     'Azeret Mono', ui-monospace, monospace;   /* every number */

  /* Motion */
  --ease: cubic-bezier(0.4, 0, 0.2, 1);
  --dur-fast: 120ms; --dur: 220ms; --dur-slow: 300ms; --dur-draw: 700ms;
}
```

Fonts are self-hosted, latin subset, `font-display: swap` everywhere, all declared in `src/fonts.css`. Weights: Newsreader 200/300 (+ italic 200), IBM Plex Sans 300/400/500, IBM Plex Mono 400/500, Azeret Mono 200/300/400/500. `--font-num` always with `font-feature-settings: "tnum", "zero"`. Each family is followed by a system fallback matched to its size (`size-adjust`, `ascent-override`, `descent-override`), so text doesn't jump when the font arrives. `index.html` preloads the three files a site page's first screen needs, and skips them on `/app`.

**Headings on the site pages** (`/`, `/about`, `/methodology`, `/privacy`, `/terms`): 'Newsreader Site', the variable Newsreader with its optical size axis (`font-optical-sizing: auto`), always weight 500 and upright, never italic. The logo is outlines, not text, so it needs no font. The app keeps the 200/300 Newsreader above; the dashboard preview on `/` does too, because it shows the app.

**Where to change them.** The tokens and shared components are in `portfolio-risk-ui/src/index.css`, for every page. `portfolio-risk-ui/design/tokens.json` holds the landing pages' type scale, spacing and smoke, and the PDF reports' light print palette. Fixed on purpose: the four Google logo colours in the sign-in dialog.

### Type roles

| Role | Font | Size | Weight | Tracking | Notes |
|---|---|---|---|---|---|
| label | label | 10px | 500 | 0.14em | uppercase, `--text-3` |
| caption | body | 11px | 300–400 | 0 | `--text-3` |
| body-sm | body | 12–13px | 300–400 | 0 | |
| body | body | 14–17px | 300 | 0 | |
| heading | display | 24px | 300 | −0.02em | card titles ("Portfolio growth") |
| verdict | display | 28px | 300 | −0.02em | "Elevated", "Moderate" |
| num-sm | num | 11–13px | 400–500 | 0 | inputs, pills, table cells |
| num-md | num | fluid, 15–20px | 400 | −0.04em | secondary metric values |
| num-lg | num | fluid, 22–32px | 300 | −0.06em | primary metric values |
| num-hero | num | fluid, max 92px | 200 | −0.07em | the hero figure |

Azeret Mono gives the decimal point and the thousands comma a full character's width, which reads as a gap at large sizes. Hero and metric values go through `components/Figure.jsx`, which tightens both separators (`.figure-sep`). Tables, axes and inputs don't, so their columns stay aligned.

Numbers use a true minus sign (−, U+2212), carry their sign and unit, and the unit may be dimmer (the hero `%` at 60% opacity).

---

## Layout for real data

The mockup's numbers are short. Real ones are not: `−$1,284,330`, `−127.4%`, `BRK.B`, five tickers, a 4-character Sharpe or a missing value. These rules keep every card clean at any value and any width.

**Numbers never wrap, never overflow, never squash the layout.**
- Every number element: `white-space: nowrap; font-variant-numeric: tabular-nums; min-width: 0`.
- Metric and hero values size to their container, not the viewport. The card is a size container and the value uses `cqi`:
  ```css
  .metric        { container-type: inline-size; }
  .metric-value  { font-size: clamp(22px, 18.6cqi, 32px); }    /* num-lg */
  .metric-value.sm { font-size: clamp(15px, 11.6cqi, 20px); }  /* num-md */
  .hero-value    { font-size: clamp(48px, 12cqi, 92px); }
  ```
  `cqi` measures the card's content box, which is about 173px in a five-card row at 1440px, so these reach 32px and 20px there. The longest formatted values are 7 characters and fill at most three quarters of the card.
- Dollar values over 7 characters use compact notation (`−$1.28M`), with the full value in the tooltip. Two places write them in full: the sidebar's dollar split, whose rows must visibly add up, and the PDF reports. One shared formatter in `src/lib/format.js` handles sign, minus glyph, compact notation and `—` for null. No component formats numbers on its own.
- Company figures keep the currency they come in, with its symbol or code (`NT$54.2T`, `DKK 1.24T`), and are never converted, compared or scored across currencies. An unknown currency gets no symbol.

**Text wraps deliberately or not at all.**
- Labels: one line, `overflow: hidden; text-overflow: ellipsis`, full text in `title`. Exception: stress-test scenario names are words the reader needs whole, so they wrap.
- Figures in bold inside insight text (`<strong>`) never break, not even after the minus sign.
- Sub-lines under a value: at most two lines (`-webkit-line-clamp: 2`).
- Insight text and paragraphs wrap freely, with `max-width: 68ch`.

**Grids flex to their content, never to fixed heights.**
- Metric rows follow the width of the row, not the viewport, and never leave a card alone beside a gap. Wrap `.metric-grid` in `.metric-row` (a grid cannot query its own size) and the CSS does the rest, for any number of cards:

  | Row width | Layout | Five cards |
  |---|---|---|
  | 860px and up | one line of equal columns (up to 5 cards) | 5 |
  | 480–859px | 6-column grid, each card spans 2; two left over span 3 each, one left over spans 6 | 3 + 2 |
  | under 480px | 2 columns; an odd last card spans both | 2 + 2 + 1 |

  Exactly four cards in the 480–859px range go 2 + 2 (each spans 3), never 3 + 1.

  Every tab uses this for its metric cards, through `MetricRow` in `MetricCard.jsx`. The wider last-line cards scale their values down so all numbers in a row group stay the same size. Skeletons use the same wrapper.
- Cards in a row stretch to equal height, and their content stays top-aligned (`align-content: start`). No `height:` on any card; use `min-height` only for chart areas.
- Every flex or grid child that holds text gets `min-width: 0`.
- Charts take their height from a `min-height` on their wrapper plus `flex: 1`, never from the text around them.

**Every data component has four states:** loading (static skeleton blocks in `--surface-3`, no shimmer loop), empty (`—` and a one-line reason), error (a one-line message in `--text-2`, no raw errors), and loaded. A card's size does not change between states. Empty and error use `.state-box` (`—` in `--font-num` over one line of text). When the loaded layout has a known shape, as in the stress test, every other state is laid over an invisible copy of it (`.state-frame` > `.state-ghost` + `.state-over`), so the sizes match exactly rather than roughly.

**Data that arrives later.** (`heavyPending` and `NoteSwap` in `HeavyTierPending.jsx`.) Monte Carlo, the frontier and the backtest come with the slower full analysis, after the summary is already on screen. While it loads, a tab keeps its full layout: metric cards keep their labels with `—` and "Full analysis loading" as the sub-line, and charts show the message in their usual box. The insight box keeps room for the text to come (`reserve` on `InsightBox`, a rough character count). If it never arrives, the same places say "… is not available for this run" (`heavyLoading` from `useAnalysis` tells the two apart). A data limit shows the busy notice in the chart box (`BusyNotice.jsx`): what ran out, a countdown for the minute limit, which tries again by itself once, and a retry button.

**Test fixture.** Every component is checked against `src/dev/stressFixture.js`, a full API response with extreme values: five tickers including `BRK.B`, a $10,000,000 portfolio, every metric negative, null beta/alpha, 2-digit and 7-digit dollar values, and a 1-month period. Check at 390, 768, 1280 and 1440px.

---

## Components

**Page.** The app is a fixed frame: `.app-shell` is exactly `100dvh` (never `vh`), the document does not scroll, and the sidebar, the active tab and the drawer each scroll inside it. `dvh` follows the iOS Safari address bar, so the frame resizes when the bar shows or hides and the last row stays reachable. Because the document never scrolls, Safari normally leaves the bar in place. Background `var(--atmosphere), var(--bg)`. Padding 12px; sidebar and main separated by 12px gaps, not hairlines. (Site pages scroll normally.)

**Sidebar shell.** `--surface-1`, `--r-shell`, 6px padding, `1px solid var(--line-1)`. Contains sections on `--surface-2`, `--r-section` (22 − 6), `border: 1px solid var(--line-1)`, `border-top-color: var(--line-top)`, padding 14px. Brand row: `<Logo size={17} />` + version in label style.

**Card.** `--surface-2`, `--r-card`, `1px solid var(--line-1)`, top edge `--line-top`, padding 20px 22px. Title in heading role.

**Metric card.** Two layers. The shell is `rgb(246 241 234 / 0.025)` with `--line-1`, `--r-metric`, 5px padding. The inner is `--surface-2`, radius 13px, top edge `--line-top`, padding 14px 16px, `container-type: inline-size`. Inside: label, value (num-lg or num-md), sub. The value colour is `--text-1`, or `--loss` / `--caution` when it carries meaning. No coloured top borders.

**Hero.** Shell `--r-hero`, 6px padding, `rgb(246 241 234 / 0.03)`. Inner panel radius 20px, `background: var(--gradient-signature)`, with a static topographic contour SVG overlay (`stroke: rgb(246 241 234 / 0.13)`, 1px) behind the content. Content: label, num-hero value, one sentence in body 17px at 84% bone. The optional frosted panel is `rgb(12 9 8 / 0.35)`, `backdrop-filter: blur(14px)`, `--line-strong`, radius 16 with a 6px inset → 10. Text on the gradient sits on its dark side (left); check 4.5:1 there. When the hero is 560px or narrower the text covers the gradient's light areas too, so `.hero-content` gets a flat `rgb(12 9 8 / 0.6)` layer behind it. Keep that layer: without it the text fails contrast on phones.

**Tab bar.** Track `--surface-1`, radius 16, 4px padding, `--line-2`. Buttons radius 12 (16 − 4), 40px tall, body 13px. Active button: `--surface-4`, `--text-1`, `inset 0 1px 0 rgb(246 241 234 / 0.08)` and a 2px `--gradient-underline` bar inset 14px from each side, 5px from the bottom. Inactive: `--text-3`. On narrow screens the bar scrolls horizontally with the carousel edge mask.

**Segmented control** (period, weight mode). Track `--surface-1`, radius 10, 3px padding. Segments radius 7. Active segment as for tabs, without the underline.

**Inputs and selects.** `--surface-3`, `--r-input`, `1px solid var(--line-2)`, padding 11px 12px. Tickers and values in `--font-num` 13px. Focus: `outline: 2px solid var(--accent); outline-offset: 2px`.

**Range sliders.** `accent-color: var(--accent)`, 18px tall.

**Chips and carousels** (benchmark picker, any horizontal list). Pills `--r-pill`, 34–40px tall. Selected: bone fill, `--bg` text. Unselected: `--surface-3`, `--line-2`. The scrolling row uses `mask: linear-gradient(90deg, transparent, black 15% 85%, transparent)`, with enough inline padding that the selected chip at either end sits outside the fade.

**Buttons.** Primary: `--accent` fill, `--accent-ink` text, label font 13px/500, radius 16 in the sidebar (or 12 inside a 16px track), at least 48px tall. Outline: transparent, `--accent-line` border, `--accent` text. Dashed add-button: `1px dashed var(--accent-line)`, `--accent-wash`. Text: `.btn-text`, `--accent`. Hover brightens; no movement, no scale. `.btn-md` is the dashboard tour's on `/`: 44px tall, 14px text.

**Icon swap.** Two icons stacked in one box. The outgoing icon goes to `opacity: 0; filter: blur(4px); transform: scale(0.6)` over `--dur` with `--ease`; the incoming one reverses that. Reduced motion: opacity only. Used for Run analysis (play → check), copy/copied and similar.

**Icons.** Inline stroke SVG only, `stroke: currentColor`. Stroke width matches the adjacent text weight: 300–400 text → 1.5, 500 → 1.75, 600 → 2.

**Logo.** The name "Varense" in the headline font (Newsreader 500), drawn as outlines. The right side of the V is a green candlestick that ends higher than the V began.
- The outlines live in one place, `src/components/logoPaths.js`. The site and app draw them with `<Logo>` (`Logo.jsx`), the PDF reports with `reportLogo` (`pdfReportShared.js`). Never redraw them, copy the paths or set the name in type instead. The files in `public/` are made from the same outlines: change them together.
- `<Logo size={23} />` is the full name; `size` is the height of the capitals. The candle stands above that height on purpose, so leave room above it and never put the logo in a box that clips. Sizes: 23 in the nav bar, 18 in the footer, 17 in the sidebar and the sign-in window.
- `<Logo variant="mark" size={44} />` is the V alone, for square or centred places: the start screen (44), the loading screen (32) and the icons. `size` includes the candle. At 24px and under a thicker drawing is used.
- The letters are always `--text-1` on the site and in the app, also under the pointer: no hover or focus style recolours them. Focus shows the usual outline. The candle is always `--accent`. On paper it is `UP_ON_PAPER` (`#17845A`), because mint is too pale there.
- Files: `favicon.svg`, `favicon.ico`, `favicon-256.png` and `apple-touch-icon.png` are the V on `#0C0908`. `mark.svg` and `wordmark.svg` are for dark backgrounds, the `-inverse` ones for light.

**Insight box.** `--caution-wash` (or the loss or accent wash that matches the message), radius 12, `1px solid` the matching line, padding 12px 16px. Label in label style in the signal colour, body in body-sm `--text-2`, emphasis in `--text-1` weight 500. Neutral is the default, for any message that is not a warning or a loss: `rgb(246 241 234 / 0.03)` fill, `1px solid var(--line-2)`, label in `--text-3`.

**Horizontal scroll.** A table or matrix that is wider than its card scrolls inside the card (`ScrollX`, class `.scroll-x`) with the carousel edge mask, and is focusable. It never squashes its columns. `.data-table` has a 520px minimum width.

**Split row.** Two related cards side by side use `.split-2`: `repeat(auto-fit, minmax(min(360px, 100%), 1fr))`, so they stack when there is no room.

**Tooltip and popover.** `--surface-4`, radius 12, `--line-strong`, padding 10px 12px, max-width 280px, fade only.

**Pills** (period summary). `--r-pill`, `rgb(246 241 234 / 0.04)`, `--line-2`, num-sm 11px `--text-3`. When the holdings share less history than was asked for, a one-line note sits under them (`.period-note`, 13px `--text-2`). The dates, day count, hero wording, Compare and both PDFs use the shared days (`src/lib/sharedPeriod.js`).

**Footer.** Top hairline `--line-1`, caption in `--text-4`, links inherit colour.

**Stock Drawer.** Slides from the right, 360px, `--surface-1` panel with a 20px left radius, sections as sidebar sections (radius 14). At 520px and below it fills the screen with square corners. The head (ticker, company, a 40px close button) stays put while the sections scroll. While the quote loads, every section and label is already in place with a skeleton for each figure, so nothing moves when it arrives. If the quote fails, the message replaces the quote sections and the chart stays. The price chart shows the change over the last 30 trading days of the analysed period, drawn from `per_ticker_cumulative_returns` in the analysis response, never from a new request. A ticker that response does not cover has no chart section at all.

**Overlays.** Dialogs, both drawers, full-screen charts and the tour all use `useOverlay`: focus moves in and returns to where it was, Tab stays inside, Escape closes. They can stack, and only the top one answers Escape. A dialog is `--surface-2`, `--r-card`, 24px padding, over a 60% black backdrop, with a close button. Every field has a visible label.

**Tour.** A 2px `--accent` ring, 10px outside the control it points at, with the page dimmed 50% around it, and a popover beside it when there is room, otherwise below, otherwise above. Both follow the control (`useAnchorRect`) as the sidebar slides or scrolls. Clicks pass through the dimming, so the real control works. No other popover dims the page.

**Toast.** Popover surface, bottom centre, five seconds, `role="alert"` (`src/lib/toast.js`). Only for a failure with no place of its own on the page; never `alert()`.

**Reading pages.** Learn: one card per section, `heading` for the section, 19px/300 display for each term, body 14px/300 at no more than 68ch. Term and text sit side by side from 760px of card width. The level switcher stays above the scrolling part. Figures in prose are `--font-num` at 0.88em (`splitFigures` in `src/lib/figures.js`); years, ordinals and names such as S&P 500 stay in the body font. Privacy and Terms: one 68ch column, 15px body, sections divided by a hairline.

---

## Charts

- Gridlines `--line-1`, horizontal only. Axis lines hidden. Axis text `--font-num` 10px `--text-3`.
- Your portfolio: `--text-1` (bone) 1.5px line, area fill flat `rgb(246 241 234 / 0.06)`. Benchmark: `--text-4` 1.5px dashed `5 4`. Zero line: `rgb(246 241 234 / 0.16)` dashed `4 4`.
- Drawdown, VaR tails, loss bars: `--loss` line, `--loss-wash` fill.
- By holding: `--holding-1` to `--holding-5` in portfolio order, 1.5px lines. They differ in lightness as well as hue (0.54, 0.64, 0.74, 0.84, 0.93), so they survive colour blindness and greyscale. Checked under simulated protanopia, deuteranopia and tritanopia: every pair is at least 11 apart (OKLab distance × 100), at least 10 from loss, caution, mint and the benchmark, and at least 3:1 on `--surface-2`. Repeat that check before changing one. The legend and tooltip always name the ticker.
- Compare: portfolio A is bone and portfolio B `--series-2` in every line, legend, column header and name marker; the benchmark stays dashed `--text-4`. Comparison or caution series: `--caution`.
- Strategy variants (the backtest's equal split) use a holding colour, `--holding-2`: never `--holding-1`, which is too close to bone.
- When series can overlap (the backtest, Compare), the legend is the switch (`SeriesLegend`, with `SeriesTooltip`): each entry is a button (`aria-pressed`) that hides or shows its line, hidden entries in `--text-3` struck through, and one line always stays on. The y axis rescales to the lines shown. The tooltip lists every series on that date in legend order, hidden ones in `--text-3`, values in `--font-num`.
- Chart area fills are flat. The signature gradient never appears inside a chart.
- Frontier heat ramp: interpolate `in oklch` from `oklch(0.52 0.08 50)` through `oklch(0.62 0.11 55)` to `oklch(0.90 0.06 85)`. The low end was `oklch(0.30 0.04 50)`, which measured 1.34:1 on `--surface-2` and hid the lowest-Sharpe mixes; every point on the ramp now reaches 3:1 there (tested in `frontier.test.js`).
- Frontier chart (canvas): one 2–3px square per 3px cell, the highest Sharpe winning the cell, drawn low to high Sharpe. The efficient boundary is a 1.5px bone line at 75%: the upper hull of the simulated mixes from the lowest-risk point to the highest-return point (`efficientBoundary` in `src/lib/frontier.js`), so it only ever rises. Markers are 10px squares: best Sharpe bone, lowest risk bone outline, your mix `--caution`. Their labels sit beside them on a patch of `--surface-2`, placed clear of each other and of every marker (`placePointLabels` in `canvasLabels.js`). Touch picks only the three markers, with 44px targets.
- Comparison tables: one row per measure with A, B and the difference (B minus A, taken between the rounded figures so the line adds up). The better value is marked by weight, 500 against 300, plus hidden text for screen readers; never by colour. Under 520px the headers shorten to A, B and Diff, so all four columns fit a phone.
- Ranked tables (Valuation): a holding without a score gets `—` for its rank and sorts last; equal scores share a rank. The selected row and the hovered row are `--surface-3`. Company names are cut with an ellipsis and carry the full name in `title`.
- A wide table whose rows are holdings keeps the holding column in view (`.sticky-col`, opaque, left edge mask off) while the figures scroll under it.
- Rows known in advance (the tickers) are drawn while loading, with skeletons in the cells, so the table keeps its height. A holding that failed to load says why across its own row.
- Compare: the set-up card closes when the run starts, not when it finishes, so the results below it don't jump. A failed run opens it again.
- Two runs over different periods are joined on the dates they share, and every line restarts from zero on the first of them. Monte Carlo results are compared as growth, not dollars, because the starting values can differ.
- Weight tables: one row per holding with a square in its `--holding-N` colour, each weight in `--font-num` over a 3px bar in the same colour, inside a horizontal scroll.
- Risk gauge: four arcs, 10px stroke, from low to high: bone 22%, bone 38%, `--caution`, `--loss`. Bone needle, square pivot. Verdict word below in the verdict role.
- Markers are 6px squares, not circles. Line caps butt.
- Tooltips use the Tooltip spec, values in `--font-num`.
- Rolling charts (volatility, Sharpe): volatility in `--caution` with `--caution-wash` fill, Sharpe in bone with the portfolio fill. The full-period value is a reference line in the zero-line style, extended into the domain. The latest and full-period figures sit beside the heading in `--font-num`.
- Returns histogram (canvas): bars `rgb(246 241 234 / 0.22)`, bars beyond the VaR cutoff `--loss`, normal curve bone at 35%. VaR is a `--loss` line dashed `5 4`, CVaR a `--caution` line dashed `2 3`, the mean `--text-3`. Marker labels sit in a band above the plot in `--font-num`. When two would touch, the later one drops to the next row (`stackLabels` in `src/lib/canvasLabels.js`), and labels are drawn last on a patch of `--surface-2` so no line runs through one. Axis ticks come from `niceTicks` and skip any label that would touch the one before it. Every tick shares one precision, set by the step.
- Histograms share `src/lib/histogramCanvas.js`. `binValues` aligns the bins so the cutoff (VaR, or the starting value) is a bar edge: each bar is wholly on one side of it and takes one colour. `drawHistogram` draws gridlines, bars, an optional overlay, the zero-style reference line, marker lines and labels, and the axis. New canvas histograms use it rather than drawing their own.
- Monte Carlo fan ("Simulated year"): the simulated paths themselves, under the summary lines. No band fills.
  - Strands (canvas, `components/McStrands.jsx`): the 300 paths the API sends (the first 300 of 1,000 independent simulations, so an unbiased sample), 1px each, one stroke per path so overlaps build up. Bone at 10% when a path ends at or above the starting value, `--loss` at 13% when it ends below (`mcStrands` in `lib/monteCarlo.js`). A single strand shows at the edges; the middle fills in.
  - Summary lines (Recharts, on top): median bone 2px solid; the 95th (good year) bone 1.5px dashed `5 4`; the 5th (bad year) `--loss` 1.5px dashed `5 4`; the starting value `--text-3` dashed `4 4`. Each sits on a halo of `--surface-2` at 75%, 4px (5px under the median), so it reads over the thickest strands. They are per-day percentiles over all 1,000 simulations (`percentile_bands`), so each ends on the matching metric card's value.
  - True scale: the y axis spans every drawn path, the summary lines and the start, padded 3%, with round ticks inside (`mcRange`, `moneyAxisFit` in `chartTheme.js`). No path is clipped. When one extreme path flattens the rest, it shows as it is.
  - Legend: Median, Good year 95th, Bad year 5th, Start, and Simulated paths (a three-strand swatch). The note under the chart gives the real counts and start: "300 of the 1,000 simulated years shown. Red paths end below $10,000, the dashed line where every path starts." (`mcStrandNote`).
  - Height: 420px, 300px at 600px and below (`.chart-box--mc`), the same while loading or missing. The tooltip lists the 95th, median and 5th for the hovered day, top to bottom.
  - Motion: the strands draw left to right once in 700ms with the lines, then stop; a new run or scenario draws again, a resize does not. Each frame adds only the days since the last one, so the cost of filling 300 paths is spread across the reveal. The canvas stops at 2x density and keeps a point every 2px on narrow charts. Nothing moves under reduced motion.
  - The x axis reads Now, 3 mo … 12 mo. Full screen and the bear, base and bull scenarios use the same chart.
- Final-value histogram: the 1st to 99th percentile of final values, with anything beyond collected in the end bars (their tooltip says "or more" / "up to"). Bars ending below the start `--loss`; Start (`--text-3`, dashed) and Median (bone, solid) are labelled markers.
- Correlation (Dashboard card, Compare, both PDFs, CSV): the average correlation between each pair of holdings, from −1 to 1, two decimals in `--font-num`. The sub-line is one word: "Low" below 0.30, "Moderate" from 0.30 to 0.60, "High" above 0.60, judged on the two decimals shown (`src/lib/correlation.js`). High is `--caution`. In Compare, lower is better. A single holding has no pair and gets `—`. The API also sends a 0 to 100 score; it is shown nowhere. Never call a result "well diversified": the figure ignores sector and factor exposure.
- Correlation matrix: cells interpolate in oklch from `--surface-3` at 0 to `oklch(0.62 0.11 55)` at +1 (moving together reads warmer), and toward `oklch(0.74 0.09 245)` (the `--series-2` hue) at −1 (`src/lib/corrColor.js`). Text switches between `--text-1` and `--bg`, whichever is stronger. Where neither reaches 4.5:1, the cell's lightness is nudged out of that band. A test covers every value from −1 to 1 in steps of 0.01. The scale bar above the matrix uses the same ramp.
- Sector exposure: horizontal bars in bone, largest first, opacity `0.4 + 0.6 × weight / largest` (unclassified 0.3). A holding with no sector data shows `— No sector data` in place of a bar; no data at all is the empty state.
- Stress tests: one metric card per scenario (name as label, worst peak-to-trough loss in `--loss`, dollar loss as the sub-line), then a details table (window, peak and trough dates, worst day, recovery). A holding without prices for the whole window is named under its scenario (`src/lib/stress.js`); if none has them, the card shows `—` and says so in a horizontal scroll. It is the first card on Risk Analysis, results first and "Why stress testing matters" last, so a ticker link opens on the losses without scrolling. While the analysis loads, the same card shows its scenario names over skeletons.

---

## Motion

Motion reveals data; it never decorates chrome.

| Element | Animation | Duration |
|---|---|---|
| Chart line | draw left to right | 700ms |
| Chart area | fade in after the line | 300ms |
| Metric value | count up | 600ms |
| Cards | fade + rise 8px, stagger 40ms | 300ms |
| Tab underline | slides between tabs | 220ms |
| Icon swap | blur-fade as above | 220ms |
| Tooltip | fade | 120ms |
| Drawer | slide from right | 220ms |
| 2008 line on `/` | draws itself once | 4s |

**The 2008 line** on the homepage draws once when the page loads. It climbs and slows into the peak, falls faster and faster while the big figure counts down with it to exactly $4,260, waits a beat at the low, then recovers. The labels come up as the line reaches them. The finished chart shows straight away under reduced motion, when the page opens on a link such as `/#questions`, and when coming back from another page. The line is painted once and uncovered by a sliding window, so it stays smooth on a slow phone: never redraw its path on every frame. The timing is in `components/landing/heroDraw.js`. Screenshots and the share image wait until `.hero-chart` no longer has `is-drawing`.

Never: hover scale, bounce, pulse, looping shimmer or ambient motion in the app. Under `prefers-reduced-motion`, keep opacity fades only.

---

## Accessibility

- Text contrast 4.5:1 (3:1 at 24px+). `--text-3` is the lowest tone allowed on `--surface-2` and lighter; `--text-4` only on `--bg`.
- Real `<button>`, `<input>`, `<label>`, `<select>`. Icon-only buttons get `aria-label`. Decorative SVG gets `aria-hidden`.
- Touch targets at least 40px (44px for primary actions) on touch screens, set under `@media (pointer: coarse)`. With a mouse, small controls such as segments and icon buttons may be shorter.
- Focus is always visible: 2px `--accent` outline with a 2px offset.

---

## Landing pages

`/`, `/about`, `/methodology`, `/privacy` and `/terms`. They scroll with the window; the app does not.

**Shared with the app** (the same class or component, never a copy):
- Every token: colour, fonts, radii, spacing, motion. There is one stylesheet, `src/index.css`; `src/site.css` only adds landing layout and must not redefine a token.
- Buttons (`.btn-primary`, `.btn-outline`, `.btn-text`, with `.btn-md`), `Logo`, `.label`, `.card`, `.pill`, `.heading`, inputs, focus ring.
- The colour rules. Section labels are `--text-3`, step numbers `--text-3` in `--font-num`, body copy `--text-2`. Mint only on links and buttons, with two exceptions: the scroll progress line above the nav bar and the candle in the logo.
- Contrast: 4.5:1 for all text, measured on the rendered page. Text over the moving smoke uses bone at 86% on a soft dark backing (`.home-hero-copy::before`). That includes the phone headline where the 2008 line crosses its letters.

**Nav bar.** One glass bar across the full width of the screen on all five pages (`components/landing/Nav.jsx`: `Nav`, and `PageNav` on `/methodology`, which has a way back instead of section links). The app's header is separate and doesn't take these sizes.
- The bar runs edge to edge along the top, with square corners, a 1px line under it and no shadow. The glass is `.site-nav::before`: a blur over a dark tint, `--nav-tint`. The tint is 0.42 at the top of the page and fades to 0.60 once it has scrolled 40px, because the mint buttons pass right under the links. At 768px and below it is always 0.72, because photos and buttons pass under the logo. It keeps the links at 4.5:1 over anything that scrolls under it.
- `--layout-navHeight` is the bar's height: 76px, or 64px at 600px and below (`navHeightPhone`). The button, the menu toggle and the link backgrounds have a 12px radius.
- Logo `size={23}`, the full name at every width. Below 360px it is 19px high, so it shares the line with the button and the menu.
- Links 15px in bone. On `/` they sit on the page's centre line: the row is a grid of two equal outer columns around them, so a wider logo or button doesn't push them off centre. The section on screen has a light background (`aria-current`). At 768px and below they move into the menu, and the row is just logo and buttons.
- "Open the app" is a solid bone button on every page, so "See my risk" is the only mint button on `/` and `/about`.
- Scroll progress: a 3px mint line along the very top of the screen, on all five pages. It is decorative (`aria-hidden`) and follows the scroll directly, with no easing.
- The logo and the button line up with the content's edges on `/`, `/about` and `/methodology`. `/privacy` and `/terms` have the same bar and footer, 1180px of content, over narrower text.
- A section reached through a link (`#what`, `/#how`, `/methodology#sharpe-ratio`) puts its first line `--layout-anchorGap` (40px) below the bar: `.site-section` sets `scroll-margin-top` from its own padding (`--pad-y`), `/methodology` sets it on each measure, and `ScrollManager` honours it for links that come through the router. It waits for the page's code to arrive before it settles, so a link still works on a slow connection.

**Footer.** One component on all five pages (`components/landing/Footer.jsx`, words in `src/content/landing.ts`): logo and version, the disclaimer, four columns of links, then the copyright and "Built for people who read the footnotes." It lines up with its page's own header. Links in `--text-2`, column headings `.label`, the last line in `--text-4`. The section links are full paths (`/#what`), so they work from any page. At 600px and below the columns go two by two.

**`/about`.** The founder's photo and words: the heading across the page, the photo (360px) beside the text, then "See my risk", which opens `/` at the top with the ticker input focused (`/#start`). Its title and share text are in `about.meta`: the build writes them into `about.html`, which `vercel.json` serves at `/about`, because link previews don't run the app.

**`/methodology`.** "How every number is worked out", in two columns 1180px wide: an index (210px) and the measures (680px). No cards, boxes or rules between the measures: space and headings separate them.
- The words, formulas and page title are in `src/content/methodology.ts`. Each measure says, in this order: what it tells you, the formula, the recorded example (from `sampleData.js`, never typed in) and "Our choice" in `--caution` where Varense does something a textbook might not. The detail, the code and where it is in the app open on a click. Every statement is checked against the code, so change its entry when a calculation changes.
- Formulas are MathML (`components/landing/Formula.jsx`), in Newsreader, left-aligned, 25px (24px below 1024px, and scaled to the screen on phones so the longest fits at 320px). Browsers draw them; there is no maths library.
- The index stays in view and marks the measure being read with a short mint line. On a short screen it scrolls to keep the mark visible. At 768px and below it is a two-column list at the top and marks nothing.
- The ids of the measures are public links (`/methodology#sharpe-ratio`). Don't rename them.
- Like `/about`, it has its own title and share text (`meta`), which the build writes into `methodology.html`.

**`/privacy` and `/terms`.** One shell, `components/TrustPage.jsx`, around the text in each page file. Their titles, descriptions and share text are in `legalMeta` (`src/content/landing.ts`), written into `privacy.html` and `terms.html` the same way. Change the date at the top whenever the text changes.

**Stays editorial:**
- The layout and section order of `/`. The words are in `src/content/landing.ts`, the sections in `pages/Landing.jsx` and `components/landing/`, 1180px of content. Every section has its own layout, divided by space, lines and scale. No rows of same-size boxes: cards appear only inside the dashboard preview.
- The first screen of `/` holds only the nav bar, "You know the upside. / What about the rest?", a two-line lead (Newsreader 400, the second line `--caution`), the ticker input, the button, "Free, no account" and the 2008 line's caption, in one screen (`min(100svh, 1100px)`). The headline scales with the screen's width and height, each sentence on one line. On phones the input and the button are full width, one under the other. The space under the form is always kept for the ticker message, so it moves nothing.
- The 2008 line runs edge to edge behind the headline (`.hero-line`). It is placed in the headline's own `em`, so it meets the words at the same places on every screen. A mask keeps it at 24% behind the start of the words, rising to 36% by the middle of the screen, and it is at full strength only once it has dropped clear of them. 24% keeps the letters at 4.5:1 where the line crosses "before one happens.". On phones the headline fills the width, so the whole line stays at 26%, the most that keeps the letters at 4.5:1 where it crosses them. The red area under the fall fades in from clear at the top to 17% at the low, so it never ends in a hard edge. Its labels never go under the nav bar or onto the form; below 380px the two upper ones take two lines each.
- The type scale: Newsreader 500 up to 96px, body copy 17 to 20px at weight 300. `design/tokens.json` turns into `.type-*` classes.
- The smoke behind the hero. It is the origin of the signature gradient and appears only there; the other landing pages use `--atmosphere`. The simulated year and the closing section have one still glow each.
- No scroll or chart animations, except the 2008 line, which draws once (see Motion). The other chart components take a `progress` from 0 to 1, for later.

**Charts on `/`.** Static SVG for the shapes, stretched, with HTML labels on top so type keeps its size. No label may touch a line at any width. Red means a loss and is always paired with a sign or words. In "Is there a better mix?" the best mix is a bone square and yours a `--caution` square, as in the app. The daily-returns axis ends with the main group, and its last bar counts any day beyond. Charts below the first screen load when they are near (`Lazy.jsx`), in a box that already has their height.

**Questions.** Eleven, the first one open. From 769px the heading stays in view (sticky, `--layout-anchorGap` below the nav bar) while the list scrolls. Every answer is checked against the code and `/privacy`.

**The dashboard tour.** `DashboardPreview.jsx` is built from the app's own components (`HeroPanel`, `MetricCard`, `RiskGauge`) and helpers (`lib/dashboard.js`), with static charts (`Plot.jsx`), so a change in the app shows here too. It is always laid out 1240px wide and scaled with a transform. `Tour.jsx` measures the `data-part` elements to place the ring and dots. Below 620px it zooms in on the active part. The preview is `inert` with a text description, and its one-line notes come from `components/landing/sampleMetrics.js`.

**Data on `/`.** One recorded run of the real engine (`src/content/sampleData.js`) and real prices for the crashes, saved as small files in `src/content/home/`. The page makes no API calls. Regenerate all of it with `scripts/make-sample-data.mjs`; don't edit it. `landing.test.js` checks every figure in the copy against it. Never import Recharts, axios, Supabase or a page of the app here.

**Retired addresses.** `/pro` goes to `/methodology`, and `/overview` and everything under it goes to `/`. They are temporary redirects in `vercel.json`, so they work on Vercel only, not in `npm run dev`. A new deck at `/overview` needs its redirect removed first.

**Copy.** Every factual claim has to be true of the code: counts, data sources, cache times, limits. Check it when the engine changes.

---

## Do and don't

**Do**
- Build every new surface from the tokens; no raw hex or rgb literals in components except alpha lines.
- Compute nested radii from the outer radius and padding.
- Run the stress fixture at all four widths before calling a component done.

**Don't**
- Put the signature gradient anywhere but the hero and the tab underline.
- Use green for positive numbers, or mint on anything that isn't interactive (the logo's candle is the exception).
- Add drop shadows for depth.
- Set a fixed height on any box that contains text.
- Format a number outside `src/lib/format.js`.
- Use `100vh`.
