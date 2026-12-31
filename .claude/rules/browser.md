---
paths:
  - "configs/browser/**"
  - "configs/scenarios/**"
  - "configs/records/**"
  - "reports/**"
  - "docs/apps/**"
  - "src/geobench/browser/**"
  - "src/geobench/figures/standard/**"
  - "scripts/score_bench.py"
  - "scripts/build_browser.py"
  - "tests/test_browser.py"
---

# The apps in the docs

**The rule: new data and new plots go into the apps in the change that adds them.** Whoever looks at the site must find every dataset, every result and every plot that the repository holds.

| The change adds… | It also adds, in the same pull request | What catches a miss |
|---|---|---|
| A record in `configs/records/` | A dataset in `configs/browser/datasets/` that names it under `records` | `tests/test_browser.py` |
| A scenario or a tutorial report | A bench in `configs/browser/benches/` that names it under `scenario` or `report`, with its parts, its results and its plots | `tests/test_browser.py` |
| A variant, a method or a score to a scenario that has a bench | A result or a part of that bench | The reviewer |
| A plot of a result (in a report, a notebook or the docs) | The same plot on the bench's page, as a function in `docs/apps/browser/plots.js` named under `plots` | The reviewer |
| A standard plot in `geobench.figures.standard` | Its line in `docs/apps/plots/plots.yaml`, with the plot in both apps of plots (`docs/apps/plots.md`, `docs/apps/plots-static.md`) | `tests/test_plot_apps.py` |

`configs/browser/not_shown.yaml` lists what was here before the browser and has no page yet. It only shrinks: a pull request that adds a line to it is asked to add the page instead.

## Where things are

| Path | Owns |
|---|---|
| `configs/browser/categories.yaml` | The kinds of problem and the problems of each; a problem without a file in `problems/` is shown as "no page yet" |
| `configs/browser/problems/` | A problem's page: why it is hard, its contract, its scores |
| `configs/browser/plots.yaml` | Which plots the page of each problem has, by the question they answer, and the standard plot that each is drawn as |
| `configs/browser/datasets/`, `models/` | A dataset in numbers (carrier, size, reference, download, papers), a model in a line |
| `configs/browser/benches/` | A bench: one problem on one dataset, a fixed part hidden, a score for each part, who answered, and its plots |
| `src/geobench/browser/` | `records` (reads and checks the records, and puts the scores in), `fills` (the scores and maps of a bench with holes in maps), `whole_maps` (its front, sharpness and spectrum, on the days that every method filled), `gaps` (the same for a record with gaps), `estimates` (the same for profiles with one quantity estimated from the others), `sections` (the same for sections that a filter maps from a few visits a cycle), `alarms` (the hours that alarms lost, and the record with each of them) |
| `scripts/score_bench.py` | The stage `browser_bench@<bench>`: scores from the maps, or the record, a scenario saved, into `results/metrics/browser/<bench>.json` (committed) and `docs/apps/browser/data/<bench>/` (DVC, on Azure). No method runs again |
| `scripts/build_apps.py`, `scripts/build_browser.py` | Copy the apps into the built site, and write `records.json` beside the browser; `pixi run docs` runs both |
| `docs/apps/shared/` | The drawing code and the fonts that every app loads: one copy |
| `docs/apps/browser/` | The browser: `app.js` (pages), `plots.js` (plots), no text about a record and no number |

## Records

- An id is its file's name. A name in braces in a text, such as `{line.all.rmse:.2f}`, is a metric of the bench (of the bench under `example`, for a problem), so no score is typed.
- A result needs its answers saved: mark its variant `save_fields: true` in the scenario. A part that was not run stays empty; nothing is estimated for it.
- `plots` answers four questions (`right`, `where`, `range`, `blind`), each with a `plot` or with `none` and the reason. The kind of data says how a plot is drawn, and the problem says which plots a page has: every plot that `configs/browser/plots.yaml` lists for the problem, and any others the bench needs. A new kind of plot goes into that file and into the table of `docs/design/standard_plots.md`.
- A bench from a tutorial report with no scores has `figures` in place of `plots`: every figure of the report's `draw.py`, with its title. The stage `draw` writes them into `docs/apps/browser/data/<bench>/` too, and `pages.yml` pulls that stage. A report of several pages has a bench for each, which names its script and stage under `drawn_by` (`draw_types`).
- A contract assumes nothing about noise, priors, smoothness or dynamics, and its answer is a set of draws.
- A bench has one score for each part, and none over all parts. Methods are ranked inside one part only. Lists show the first part, or every part marked `main: true` when the answer turns from one to the next.
- `score_bench.py` chooses `fills`, `gaps`, `estimates`, `sections` or `alarms` by the scenario's `runner`. A bench of another kind needs a module beside them with the same two functions: the scores, and the files behind the plots. A bench whose module needs the GeoStack libraries, as `whole_maps` and `sections` do, names the `geostack` environment in the stage's item in `dvc.yaml`.

## Look at it

`pixi run docs`, then `python -m http.server -d _build/html` and open `/apps/browser/`. Look at each new page on a wide screen and on a phone, in light and dark. Without `pixi run data-pull` the maps are missing and the page says so.
