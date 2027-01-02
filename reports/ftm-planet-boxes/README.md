# The planet as a few boxes

The fits and figures of chapter 31 of the methane series in plumax (`docs/methane/`): all of the world's methane in one box or two, what its carbon says of the sources, why the growth has two explanations, and what a cut buys.

| Page | Scripts | Bench in the browser |
|---|---|---|
| 31.1 One box (`ftm_one_box.md`) | `fit_one_box.py`, `draw_one_box.py`, `one_box.js` | `methane-one-box` |
| 31.2 Two boxes (`ftm_two_boxes.md`) | `fit_two_boxes.py`, `draw_two_boxes.py`, `two_boxes.js` | `methane-two-boxes` |
| 31.3 Isotopes (`ftm_isotopes.md`) | `fit_isotopes.py`, `draw_isotopes.py`, `isotopes.js` | `methane-isotopes` |
| 31.4 More leaks or less OH? (`ftm_leaks_or_oh.md`) | `fit_stories.py`, `draw_leaks_or_oh.py`, `leaks_or_oh.js` | `methane-leaks-or-oh` |
| 31.5 What a cut buys (`ftm_what_a_cut_buys.md`) | `fit_cut.py`, `draw_what_a_cut_buys.py`, `what_a_cut_buys.js` | `methane-what-a-cut-buys` |

## The data

`data/planet.csv` (DVC, `data.dvc`) has a row a year. `fetch_planet.py` wrote it, and isn't a stage. The address and commit of each source are in `configs/reports/ftm-planet-boxes.yaml`.

| Columns | Source |
|---|---|
| methane and methyl chloroform of the planet, 1750 to 2025, and the forcing | Indicators of Global Climate Change 2025, CC BY 4.0 |
| emissions by sector: PRIMAP-hist, EDGAR, GFED | the same group, CC0 |
| methane and its heavy carbon by hemisphere, 2000 to 2025 | NOAA GML and the University of Colorado, CC0, averaged by S. Pandey |
| methane's loss to OH in CAMS EAC4, 2003 to 2025 | S. Pandey, from Copernicus Atmosphere Monitoring Service information |
| sulphur hexafluoride by hemisphere, 1994 to 2021 | NOAA GML |
| methyl chloroform by hemisphere, 1983 to 2015 | Turner and others (2017), MIT |

## What it says

- With a lifetime of 9.1 years the tap gave 538 Tg a year in 2000 to 2006 and 609 in 2020 to 2024. Learned until 1997, the box is 6 ppb off until 2006 (the straight line 31, a line through five years 8) and 149 ppb too low in 2025.

| Usual miss of a forecast, ppb | 3 years | 5 years | 10 years |
|---|---|---|---|
| box, tap keeps rising | 10 | 15 | 41 |
| straight line | 14 | 23 | 49 |
| box, fixed tap | 21 | 34 | 64 |
| last value | 23 | 37 | 69 |

- The halves mix in 1.29 years (1.20 to 1.37). The north has 71 % of the taps with equal OH and 76 % with 26 % more. Methyl chloroform says 0.92 (0.75 to 1.25) times the OH of the south.
- Microbes let out 61 Tg a year more in 2020 to 2024 than in 2001 to 2006 (54 to 69), and fossil gas 9 more (2 to 15), if the drain stayed as it was. In 100 made-up worlds the 90 % ranges held the truth 84 times for the total of fossil gas and 89 times for its change.
- With the level alone a story with only OH fits as well as one with only taps. With carbon and methyl chloroform too it's 32 nats behind, and the taps rose by 47 to 128 Tg with OH between −5 and +11 %.
- A cut of 30 % by 2030 lowers the level by 309 ppb in 2040 and cools by 0.10 °C in 2050 (0.06 to 0.16), or by 0.15 against a tap that keeps rising.

| File | What it is |
|---|---|
| `planet.py` | The box, solved year by year with diffrax, and the fit with its errors |
| `planet.js` | What the figures share |
| `fits/<name>.json` | Every number of a page |
| `html/<page>/<page>.mjs` | Every figure of a page in one module: what the page loads. Beside it, one HTML file a figure |

```bash
pixi run data-pull --recursive reports/ftm-planet-boxes
pixi run dvc repro reports/ftm-planet-boxes/dvc.yaml   # about four minutes
cp reports/ftm-planet-boxes/html/*/*.mjs ../plumax/docs/methane/figures/   # plumax holds a copy of each module
```
