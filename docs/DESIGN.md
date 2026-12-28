# Interface design

The interface exists to help one kind of reader, a person who has fitted a biological-age model and has to decide how far to trust it.
It is built like a short paper with working parts rather than a dashboard: every result is a page with a title, a label, numbered
figures with captions, and tables behind the figures. Version 1.0 was a Next.js application in a generic product style; version 2.0
replaced it instead of restyling it.

## Decisions

**Provenance is always visible.** Every run and every dataset carries a stamp that says whether the data are real, simulated or
uploaded. A model trained on anything but real data repeats that on the Predict page, where it is easiest to forget. The standalone
report opens with the same stamp. An external run on two cohorts of different kinds is stamped *Mixed data*, in the report and in the
run list, and the form for starting one says so before it is started.

**Colour carries meaning and nothing else.**

| Colour | Means |
| --- | --- |
| Blue (`--s1`) | trained models, and the data under study |
| Orange (`--s2`) | published formulas that were not trained on this data and are ranked against the models (a coefficient-file clock scored on all of its probes). PhenoAge is not ranked, so it is not drawn in the model-comparison figure; it has a table of its own, "Reference formulas, not ranked" |
| Grey (`--base`) | the baseline that always guesses the average age |
| Amber (`--warn-*`) | the data are simulated or uploaded |
| Red and blue bars (`--raise`, `--lower`) | a measurement pushes the predicted age up or down |

There are no gradients, shadows, emoji or decorative icons, and no cards: hierarchy comes from type size, weight, spacing and thin
rules. Status is never colour alone; every stamp and bar has a word next to it.

**Type.** Titles and reading text are set in a serif (Charter, falling back to Sitka, Cambria, Iowan Old Style or Georgia); controls,
tables and chart labels in the system sans-serif. Both are system fonts, so the page requests nothing from anywhere else. Body text is
15 px on a 1.55 line, reading text is capped at 68 characters, and headings are sentence case.

**Figures are numbered, captioned and backed by a table.** Each caption says how to read the figure and what it does not show, and
each figure has a "Show the data behind this figure" table with the same numbers. The standalone report prints those tables as well.
Rules for the charts themselves:

* one axis, never two; the baseline is always drawn so a number can be judged against it;
* direct labels on the marks, and a legend whenever there are two series or more;
* intervals are drawn as whiskers, and the caption says that bootstrap intervals over samples are optimistic;
* sample points are translucent so density shows, and the identity line ("perfect prediction") is drawn so regression to the mean
  is visible at a glance;
* each chart is drawn at the width of the column it sits in, so one SVG unit is one CSS pixel and text never shrinks on a phone.

**Uncertainty comes first.** The prediction interval is shown with every predicted age, in the same size as the estimate.
Acceleration is described as "a statistical quantity about the model, not a diagnosis", and the interface never says "your biological
age is" as if it were a measurement.

**Plain words.** Buttons say what they do ("Predict biological age", "Fill with training medians"). Errors say what happened and what
to change, in the interface's voice and without apologising. Empty states say what to do next.

**No outside requests.** The interface loads no fonts, scripts, styles or images from other sites, and the Content-Security-Policy
enforces it. Every string from a dataset or an uploaded file is inserted as text, never as markup.

## Colour validation

The two categorical colours were checked with the dataviz palette validator (lightness band, chroma floor, colour-blind and
normal-vision separation, and 3:1 contrast against the surface), in both themes, against the page and the sheet colour each sits on.

| Theme | `--s1` | `--s2` | Separation of s1 and s2 (ΔE in OKLab, ×100) | Contrast against the surfaces, s1 / s2 |
| --- | --- | --- | --- | --- |
| Light, on page `#f6f7f8` and sheet `#ffffff` | `#2a78d6` | `#e9652e` | 33.6 normal vision; 25.1 and 33.0 for the two colour-blind cases tested | 4.1 to 4.4 / 3.1 to 3.3 |
| Dark, on page `#14191f` and sheet `#1a2027` | `#3987e5` | `#d95926` | 31.8 normal vision; 26.8 and 32.4 for the two colour-blind cases tested | 4.5 to 4.9 / 4.2 to 4.6 |

The first orange tried measured 2.98:1 on the light page colour, just under the 3:1 line, so it was darkened to `#e9652e`.

The grey baseline is not a category, so it is neutral on purpose and sits below the validator's chroma floor for categorical hues.
It is therefore always labelled on the chart and drawn as a different mark (a rule or a bar) instead of being told apart by colour.
It and `--control`, the grey used for form-control borders and thin reference lines, keep at least 3:1 against the page, the sheet
and the wash in both themes. All text pairs, including text on the amber, red and blue washes and on buttons, reach at least 4.5:1;
the lowest is 4.78:1 (secondary text on the wash, light theme). The contrast figures were computed with the WCAG formula.

## Responsive behaviour

The layout is a single column of at most 1,080 px. Below 700 px, forms take the full width and tables that are too wide to scroll
sensibly become stacked blocks with a "Header: value" line per cell; below 600 px the header becomes two rows. Charts choose a
narrow layout below 560 px of column width (labels above the bars instead of beside them, shorter axis titles). The check in
`scripts/ui_smoke.py` fails if any page scrolls sideways at 390 px.

## Behaviour and accessibility

* Usable from the keyboard: a skip link, a visible focus ring on controls and on the hit areas of chart marks, table rows that open
  with Enter, and a router that moves focus to the main area after navigation.
* One `h1` per page and no skipped heading levels, a `main` and a `nav` landmark, a name for every control, and progress and results
  announced through live regions. The hash router keeps the browser's back button working and every page can be bookmarked.
* Light and dark themes follow the system setting, and a button overrides it and remembers the choice.
* Motion is limited to one 0.7 second growth of bars when a chart first appears and the progress bar's width; both stop when the
  system asks for reduced motion.
* Printing the app hides the navigation and buttons. The standalone report has its own print layout and includes the tables.

## What was and was not tested

Verified in headless Chromium by `scripts/ui_smoke.py`: seven pages at 1280 and 390 px, in both themes, with no console messages, no
sideways scrolling, no unrendered values, the heading, landmark, control-name and focus-ring checks above, and a prediction made
through the form. These are structural checks, not an accessibility audit. Contrast and colour separation were computed.

Not tested: screen readers, browsers other than Chromium, touch devices other than emulation, and users. If you test it with people,
the first things to look at are the Runs page's first-run flow and how the Predict page's interval and warnings are understood.

## Where things live

| Path | What |
| --- | --- |
| `bioage/web/static/index.html`, `app.css` | the page shell and the styles |
| `bioage/web/static/js/main.js`, `api.js`, `dom.js`, `shared.js`, `charts.js` | router, API client, DOM helpers, shared helpers, SVG charts |
| `bioage/web/static/js/views/` | one module per page: `runs`, `run`, `datasets`, `predict`, `methods` |
| `bioage/reporting/assets/tokens.css` | the colour and type tokens, shared by the app and the standalone report |
| `bioage/reporting/run_report.py`, `svgplots.py` | the standalone report and its Python-drawn charts |

There is no build step. To change the interface, edit these files and reload; `tests/test_api.py` checks that every import and every
API path the interface uses exists.
