# Two climates in one law

The fits and figures of chapter 9 of the extremes series in pyrox (`docs/xtreme/`): attribution and records. Each page has its own script to fit, script to draw, drawing code and checks. The law that follows the globe, its fit, the heat, the rain and the temperature of the globe are those of chapter 7, in [`xev-iberia-drivers`](../xev-iberia-drivers/README.md).

| Page | Scripts | Bench in the browser |
|---|---|---|
| 9.1 How much more likely? (`xev_probability_ratio.md`) | `fit_probability_ratio.py`, `draw_probability_ratio.py`, `probability_ratio.js`, `check_probability_ratio.py` | `iberia-more-likely-heat` |
| 9.2 How much more intense? (`xev_intensity.md`) | `fetch_stations.py` (by hand), `fit_intensity.py`, `draw_intensity.py`, `intensity.js`, `check_intensity.py` | `iberia-hotter-and-wetter` |
| 9.3 Records (`xev_records.md`) | `fit_records.py`, `draw_records.py`, `records.js`, `check_records.py` | `seville-records` |

## What it says

**9.1 The probability ratio**

- **Madrid's hottest day, 42.2 °C on 14 August 2021, comes once in 9 years (5 to 23) in the climate of 2021.** In 76 % of the draws the climate without the warming practically never gets there, so the ratio of the two chances has no upper limit. Its low end is about 150.
- **The ratio belongs to a height:** at least 28 for 40 °C and 65 for 41 °C.
- **The choice of the law matters most.** With a scale that moves too, the low end for the event is 2, and 9 for 40 °C.
- **What to do with the event itself matters less.** On made-up records that end with their hottest year, a fit with that year finds it 1.3 times too common if the trend is weak, and one without it 0.9 times as common as it is. With a trend like Madrid's all is within 0.8 to 1.0. The likelihood divided by the chance that the last year is the highest changes little: 1.2 and 1.0.
- **Fits that end in 2000 foresaw a ratio of 3.5** for a level that came once in 10 years until then, and 4.2 came.
- **In 95 % of the cells the warming made a hot day more likely**, and in 74 % at least ten times. In the middle cell it is at least 31 times.

**9.2 The change in intensity**

- **The day that is just as rare as Madrid's 42.2 °C has 38.3 °C without the warming**, so the change is 4.0 °C (3.1 to 4.8). It needs no shape, so it has two ends where the ratio of 9.1 has one.
- **If the scale moves too it is 2.5 °C (0.6 to 3.9).** For a day of every second year both laws agree: 4.0 and 3.9.
- **The rain of the maps drifts.** For each degree of the globe the wettest day grew by 17 % (9 to 24) in the cells nearest to the 40 stations, and by −4 % (−10 to 2) at the stations themselves. The cells have 74 % of a station's wettest day in the 1950s and 88 % since 2020. Heat has no such drift.
- **One station says next to nothing about rain:** −7 % (−37 to 37) in València.
- **Foreseen in 2000, the change of the hottest day is off by 0.9 °C at a typical station**, against 1.6 for "no change". For the wettest day it is off by 17 %, against 9.

**9.3 Records**

- **Seville's hottest day of the year has set 4 records in 75 years, and 4.9 are due** in a climate that stands still. A count sees a warming like Seville's in 9 % of made-up records, and a line that is just as strict in 83 %.
- **The dates of the calendar show the warming:** 71 hot records and 13 cold ones from 2021 to 2025, with 25 of each due, and 10 to 43 with the years in a random order.
- **With a drift the chance of a record is a softmax of the locations**, and it levels off at 1 − exp(−β/σ): 22 % a year for the mean of the globe, which had 15 records in 51 years. That holds for a Gumbel. Seville's law has a ceiling, and there the drift counts for more: 3.7 % in year 75, where the formula says 2.3.
- **Foreseen in 2000:** 328 hot records of the dates later, and 255 came. 84 cold ones, and 91 came. Without a trend it would be 138 and 151, and with the line of all 75 years 277 and 80.
- **In 60 % of Iberia's cells the hottest day since 1950 came in the last five years.** With the years in a random order it is up to 25 %.

| File | What it is |
|---|---|
| `climates.py`, `climates.js` | What the pages share: a ratio that can be infinite, its range, and the standard plot of yearly maxima |
| `pages.py` | Writes the figures of a page |
| `data/` | The hottest and the wettest day of each year at AEMET's long stations, and the cell of each (`data.dvc`) |
| `fits/<page>.json`, `fits/<page>.npz` | Every number of a page, and its maps |
| `html/<page>/<page>.mjs` | Every figure of a page in one module: what the page loads. Beside it, one HTML file a figure |

```bash
pixi run data-pull --recursive reports/xev-iberia-space-maxima reports/xev-iberia-drivers reports/xev-two-climates
pixi run dvc repro reports/xev-two-climates/dvc.yaml
cp reports/xev-two-climates/html/*/*.mjs ../pyrox/docs/xtreme/figures/   # pyrox holds a copy of each module
```

We acknowledge the E-OBS dataset and the data providers in the ECA&D project (https://www.ecad.eu). E-OBS is for research and education that isn't commercial. The temperature of the globe is NOAAGlobalTemp 6.1 (Vose et al., 2021). The stations are from AEMET, and the days of Seville from NOAA's GHCN-Daily.
