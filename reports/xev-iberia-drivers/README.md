# What drives the extremes of Iberia

The fits and figures of chapter 7 of the extremes series in pyrox (`docs/xtreme/`): covariates in the parameters of a GEV. Each page has its own script to fit, script to draw, drawing code and checks, and all of them share the maps, the indices and the fit.

| Page | Scripts | Bench in the browser |
|---|---|---|
| 7.1 Global warming as a covariate (`xev_warming.md`) | `fit_warming.py`, `draw_warming.py`, `warming.js`, `check_warming.py` | `iberia-warming-heat` |

The heat is that of `../xev-iberia-space-maxima` (E-OBS 34.0e, 997 cells of 0.25°). The first figure of a page is drawn like GeoBench's standard plot of yearly maxima (`geobench.figures.standard.extremes.yearly_maxima`), and the maxima against their driver like its plot of maxima against the warming.

What came out of 7.1:

- **In the cell of Madrid the hottest day of the year warms by 3.6 °C (2.8 to 4.3) for each degree of the globe.** The 100-year level is 44.2 °C in the climate of 2025, and 42.3 °C if the law stands still.
- **The law that stands still is wrong in both halves.** Its 10-year level is passed 0 times until 1987 and 9 times after.
- **The globe wins on hidden years by 23 nats, and the calendar by 25.** 76 years can't tell them apart. Only the globe can answer a question about a warmer world.
- **Fitted until 2000, the law that follows the globe is 21 nats better on the 25 years after it**, and it rises a bit too fast: 6 of 25 years are hotter than its typical year.
- **On made-up records with Madrid's trend** the range of today's level holds the truth in 90 % if the law follows the globe, and in 72 % if it stands still, which is 1.2 °C too low on average.
- **In 95 % of the cells the effect is clear**, 3.0 °C per degree in the middle one. The cells are worth about 20 independent places.

| File | What it is |
|---|---|
| `fetch_data.py` | Gets the rain of E-OBS, the temperature of the globe and 21 monthly indices, by hand |
| `maps.py` | The data: cells, years, warming |
| `laws.py` | A GEV that follows covariates, and its posterior: Newton's method to the top, and importance sampling round it, for a thousand records at once |
| `figures.py`, `drivers.js` | What the figures of all pages share |
| `fits/<page>.json`, `fits/<page>.npz` | Every number of a page, and its maps |
| `html/<page>/<page>.mjs` | Every figure of a page in one module: what the page loads. Beside it, one HTML file a figure |

```bash
pixi run data-pull --recursive reports/xev-iberia-space-maxima reports/xev-iberia-drivers
pixi run dvc repro reports/xev-iberia-drivers/dvc.yaml
cp reports/xev-iberia-drivers/html/*/*.mjs ../pyrox/docs/xtreme/figures/   # pyrox holds a copy of each module
```

We acknowledge the E-OBS dataset and the data providers in the ECA&D project (https://www.ecad.eu). E-OBS is for research and education that isn't commercial. The temperature of the globe is NOAAGlobalTemp 6.1 (Vose et al., 2021), and the indices are those of NOAA's Physical Sciences Laboratory, Climate Prediction Center and National Centers for Environmental Information.
