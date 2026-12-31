# Three tails

The fits and figures of chapter 4 of the extremes series in pyrox (`docs/xtreme/`): maxima and the GEV. Each page has its own script to fit, script to draw, drawing code and checks, and all of them share the data, the priors and the axis.

| Page | Scripts | Bench in the browser |
|---|---|---|
| 4.1 The GEV: location, scale, shape, three types (`xev_three_types.md`) | `fit_types.py`, `draw_types.py`, `three_types.js`, `check_types.py` | `seville-three-types` |
| 4.2 Gumbel: the light tail (`xev_gumbel.md`) | `fit_gumbel.py`, `draw_gumbel.py`, `gumbel.js`, `check_gumbel.py` | `seville-straight-line` |
| 4.3 Fréchet: heavy tails, missing moments (`xev_frechet.md`) | `fit_frechet.py`, `draw_frechet.py`, `frechet.js`, `check_frechet.py` | `valencia-power-tail` |
| 4.4 Weibull: a tail with an end point (`xev_weibull.md`) | `fit_weibull.py`, `draw_weibull.py`, `weibull.js`, `check_weibull.py` | `seville-ceiling` |
| 4.5 Return levels and periods, with error bars (`xev_return_levels.md`) | `fit_levels.py`, `draw_levels.py`, `levels.js`, `check_levels.py` | `seville-error-bars` |

The data is the hottest day of each year at Seville airport from 1951 to 2022, from the days of `../xev-seville-hottest-day` (NOAA, GHCN-Daily). 4.3 has the rain of València from 1938 to 2025, from `../xev-valencia-wettest-day` (AEMET, NOAA). The priors are those of that report. The first figure is drawn like GeoBench's standard plot of yearly maxima (`geobench.figures.standard.extremes.yearly_maxima`).

What came out of 4.1:

- **The law of one year also describes longer blocks.** For blocks of four years it predicts a location of 43.8 °C and a scale of 1.2 °C, and a fit to the 18 blocks alone gives 43.5 and 1.3 °C.
- **Seville has a ceiling.** 99.2 % of the posterior has a negative shape. The best Weibull is 4.2 nats better than the best Gumbel, and its 100-year level is 46.2 °C and not 49.0 °C.
- **Most records can't tell.** In made-up records of 30 years with Seville's shape, the posterior is sure of the ceiling in 18 % of them, and with 72 years in 67 %.

What came out of 4.2:

- **The straight line is too hot, and sure of itself.** A Gumbel gives 49.1 °C (48.0 to 50.5) once in 100 years, and the GEV 46.6 °C (45.9 to 48.1).
- **No month of Seville has a straight line.** The shapes go from −0.16 in December to −0.40 in October.
- **The largest of 365 normal values isn't a Gumbel yet.** The closest GEV has a shape of −0.08.
- **Two numbers beat three when the shape is zero, or 0.1 and the record has up to 72 years.** Below zero they never do.

What came out of 4.3:

- **A new record of rain can be far above the old one.** Once a year in València passes 262.6 mm, it's as likely above 320 mm as below. A Gumbel says 286 mm.
- **Averages of damage come from storms nobody has seen.** If damage goes with the cube of the rain, 39 % of its average comes from storms rarer than once in 88 years.
- **Hill's estimator is about twice too large for rain,** since rain starts at zero and not where the power does.
- **A prior from 15,137 stations gets closest to the 100-year level** (12 % off after 88 years, 16 % with any shape), and its 90 % range holds the truth in 83 %.

What came out of 4.4:

- **There's a ceiling, and the record doesn't know where:** 49.5 °C, from 47.3 to 62.1.
- **In 1994 the most likely ceiling was 45.8 °C, and 1995 had 46.6 °C.** The posterior's range held it.
- **The 100-year level hardly cares.** It moves by 1.6 °C when the assumed ceiling goes from 48 to 60 °C.
- **With 30 years of data the most likely ceiling is passed within 50 years in 22 % of made-up records.**

What came out of 4.5:

- **Four ways, four ranges for the 100-year level.** Delta method 45.5 to 47.0 °C, bootstrap 45.3 to 46.9, profile likelihood 45.7 to 47.5, posterior 45.9 to 48.1.
- **The symmetric range fails on one side only.** On 1,600 made-up records the delta method was never too high, and too low in 16 to 23 % of them. The profile was too low in 8 to 10 %.
- **The most likely level doesn't keep its promise.** With 30 years of data, the "100-year level" is really passed with a chance of 2.5 % a year for heat and 2.1 % for rain.
- **For 50 years with a chance of 10 %** the level in Seville is 47.4 °C (46.4 to 49.8), and 47.9 °C with the doubt inside.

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
