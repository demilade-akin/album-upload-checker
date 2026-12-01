# Design guide

**Purpose:** HTML pages and visual outputs match the moloch Beamer theme of `reports/presentation/slides.tex`.
The results browser (`scripts/14_results_browser.py`) is the reference. Shared CSS lives in `assets/style.css`.

![Results browser, 1440 px](docs/design/results_browser.png)

## Colours
| Variable | Value | Use |
|---|---|---|
| `--teal` | `#23373B` | header bar, links, buttons, matrix shading (as `rgba(35,55,59,a)` in JS) |
| `--teal-2` | `#2F4A4F` | probability bars that are not the prediction |
| `--orange` | `#EB811B` | the one accent: header rule, active filters, selected cell, pinned card, predicted bar |
| `--green` / `--red` | `#14B03D` / `#C0504D` | moloch green and muted red, base of the chip tints |
| `--green-bg` / `--green-text` | `#E3F5E8` / `#0B7A2A` | agrees, passed |
| `--red-bg` / `--red-text` | `#F8E5E4` / `#9E3330` | wrong, failed |
| `--orange-bg` / `--orange-line` | `#FDF1E5` / `#F3C89C` | hand-check box, filter chips |
| `--orange-text` / `--orange-chip-text` | `#8A4706` / `#9A4F07` | text on orange tints |
| `--bg` | `#FAFAFA` | page background |
| `--card` | `#FFFFFF` | cards and panels |
| `--text` / `--muted` | `#1E2B2E` / `#5F6B6D` | body text / labels and secondary text |
| `--line` / `--thumb-bg` | `#E4E8E8` / `#EEF1F1` | control borders, empty bars / image backdrop, neutral chip |
| `--on-teal` / `--on-teal-muted` | `#FFFFFF` / white at 75% | text on the header |
| `--toolbar-bg` | `#FAFAFA` at 96% | sticky toolbar |

## Typography
System stack: `-apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif`.
Scale: stat numbers 36 px light, page title 28 px semibold, matrix counts 20 px semibold, count line 16 px,
body, controls and card titles 15 px, card rows 14 px, labels and notes 13 px. **Nothing below 13 px** (projector).
Panel headings are 13 px uppercase muted. Numbers use tabular figures.

## Spacing and shape
8 px grid: `--s1` 8, `--s2` 16, `--s3` 24, `--s4` 32, `--s5` 40, `--s6` 48. Page gutter 32, panel padding 24,
card body padding 16, grid gap 24. Radius 8 for cards and panels (`--radius`), 6 for controls and matrix cells
(`--radius-sm`), pills for chips. Shadow `--shadow` at rest, `--shadow-hover` on hover. No heavy borders.

## Components
- **Header bar:** full width teal, white text, 3 px orange rule below, like a moloch frame title.
- **Stat numbers:** 36 px light white numbers with 13 px muted labels below, in a row on the right.
- **Filter controls:** labelled selects and checkboxes. An active control gets an orange border, and each active
  filter shows as a removable orange chip next to the count.
- **Cards:** white, shadow, thumbnail on a grey backdrop, then title, muted details, data rows and links.
  Hover lifts the shadow. A pinned card gets an orange outline.
- **Markers:** green chip for agree or pass, red chip for disagree or fail, grey chip for no data.
- **Confusion matrix:** teal fill with alpha set by the row share, white text above 45%, a check mark on the
  diagonal, orange outline on the selected cell.

## Rules
- One accent colour: orange. Green and red only mean right and wrong.
- No CDNs or external libraries. Inline `assets/style.css` so every page works offline as one file.
- Use the report's terms in visible text: "type" not "part", "disc" not "medium".
- Check every new page with Playwright screenshots at 1440 and 1024 px before calling it done.
