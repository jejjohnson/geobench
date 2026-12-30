# Two climates in one law

The fits and figures of chapter 9 of the extremes series in pyrox (`docs/xtreme/`): attribution and records. Each page has its own script to fit, script to draw, drawing code and checks. The law that follows the globe, its fit, the heat, the rain and the temperature of the globe are those of chapter 7, in [`xev-iberia-drivers`](../xev-iberia-drivers/README.md).

| Page | Scripts | Bench in the browser |
|---|---|---|
| 9.1 How much more likely? (`xev_probability_ratio.md`) | `fit_probability_ratio.py`, `draw_probability_ratio.py`, `probability_ratio.js`, `check_probability_ratio.py` | `iberia-more-likely-heat` |

## What it says

**9.1 The probability ratio**

- **Madrid's hottest day, 42.2 °C on 14 August 2021, comes once in 9 years (5 to 23) in the climate of 2021.** In 76 % of the draws the climate without the warming practically never gets there, so the ratio of the two chances has no upper limit. Its low end is about 150.
- **The ratio belongs to a height:** at least 28 for 40 °C and 65 for 41 °C.
- **The choice of the law matters most.** With a scale that moves too, the low end for the event is 2, and 9 for 40 °C.
- **What to do with the event itself matters less.** On made-up records that end with their hottest year, a fit with that year finds it 1.3 times too common if the trend is weak, and one without it 0.9 times as common as it is. With a trend like Madrid's all is within 0.8 to 1.0. The likelihood divided by the chance that the last year is the highest changes little: 1.2 and 1.0.
- **Fits that end in 2000 foresaw a ratio of 3.5** for a level that came once in 10 years until then, and 4.2 came.
- **In 95 % of the cells the warming made a hot day more likely**, and in 74 % at least ten times. In the middle cell it is at least 31 times.

| File | What it is |
|---|---|
| `climates.py`, `climates.js` | What the pages share: a ratio that can be infinite, its range, and the standard plot of yearly maxima |
| `pages.py` | Writes the figures of a page |
| `fits/<page>.json`, `fits/<page>.npz` | Every number of a page, and its maps |
| `html/<page>/<page>.mjs` | Every figure of a page in one module: what the page loads. Beside it, one HTML file a figure |

```bash
pixi run data-pull --recursive reports/xev-iberia-space-maxima reports/xev-iberia-drivers reports/xev-two-climates
pixi run dvc repro reports/xev-two-climates/dvc.yaml
cp reports/xev-two-climates/html/*/*.mjs ../pyrox/docs/xtreme/figures/   # pyrox holds a copy of each module
```

We acknowledge the E-OBS dataset and the data providers in the ECA&D project (https://www.ecad.eu). E-OBS is for research and education that isn't commercial. The temperature of the globe is NOAAGlobalTemp 6.1 (Vose et al., 2021).
