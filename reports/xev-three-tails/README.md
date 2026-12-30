# Three tails

The fits and figures of chapter 4 of the extremes series in pyrox (`docs/xtreme/`): maxima and the GEV. Each page has its own script to fit, script to draw, drawing code and checks, and all of them share the data, the priors and the axis.

| Page | Scripts | Bench in the browser |
|---|---|---|
| 4.1 The GEV: location, scale, shape, three types (`xev_three_types.md`) | `fit_types.py`, `draw_types.py`, `three_types.js`, `check_types.py` | `seville-three-types` |

The data is the hottest day of each year at Seville airport from 1951 to 2022, from the days of `../xev-seville-hottest-day` (NOAA, GHCN-Daily). The priors are those of that report. The first figure is drawn like GeoBench's standard plot of yearly maxima (`geobench.figures.standard.extremes.yearly_maxima`).

What came out of 4.1:

- **The law of one year also describes longer blocks.** For blocks of four years it predicts a location of 43.8 °C and a scale of 1.2 °C, and a fit to the 18 blocks alone gives 43.5 and 1.3 °C.
- **Seville has a ceiling.** 99.2 % of the posterior has a negative shape. The best Weibull is 4.2 nats better than the best Gumbel, and its 100-year level is 46.2 °C and not 49.0 °C.
- **Most records can't tell.** In made-up records of 30 years with Seville's shape, the posterior is sure of the ceiling in 18 % of them, and with 72 years in 67 %.

| File | What it is |
|---|---|
| `laws.py` | The data, the posterior of a GEV on a grid, and what it says |
| `figures.py`, `laws.js` | What the figures of all pages share |
| `fits/<page>.json` | Every number of a page |
| `html/<page>/<page>.mjs` | Every figure of a page in one module: what the page loads. Beside it, one HTML file a figure |

```bash
pixi run data-pull --recursive reports/xev-seville-hottest-day reports/xev-three-tails
pixi run dvc repro reports/xev-three-tails/dvc.yaml
cp reports/xev-three-tails/html/*/*.mjs ../pyrox/docs/xtreme/figures/   # pyrox holds a copy of each module
```

Source of the days: Menne et al. (2012), https://doi.org/10.7289/V5D21VHZ.
