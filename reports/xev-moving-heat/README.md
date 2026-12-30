# A law that moves

The fits and figures of chapter 8 of the extremes series in pyrox (`docs/xtreme/`): priors on the trend. Each page has its own script to fit, script to draw, drawing code and checks. The hottest day of each year in Seville comes from [`xev-seville-hottest-day`](../xev-seville-hottest-day/README.md), those of Iberia from [`xev-iberia-space-maxima`](../xev-iberia-space-maxima/README.md), and the law, its priors and the axis from [`xev-three-tails`](../xev-three-tails/README.md).

| Page | Scripts | Bench in the browser |
|---|---|---|
| 8.1 A linear trend in the location (`xev_linear_trend.md`) | `fit_linear_trend.py`, `draw_linear_trend.py`, `linear_trend.js`, `check_linear_trend.py` | `seville-straight-trend` |
| 8.2 P-splines (`xev_splines.md`) | `fit_splines.py`, `draw_splines.py`, `splines.js`, `check_splines.py` | `seville-smooth-trend` |
| 8.3 A GP in time on the location (`xev_gp_trend.md`) | `fit_gp_trend.py`, `draw_gp_trend.py`, `gp_trend.js`, `check_gp_trend.py` | `seville-gp-trend` |
| 8.4 Location, scale and shape all moving (`xev_all_moving.md`) | `fit_all_moving.py`, `draw_all_moving.py`, `all_moving.js`, `check_all_moving.py` | `iberia-three-trends` |
| 8.5 Return levels that change year by year (`xev_moving_levels.md`) | `fit_moving_levels.py`, `draw_moving_levels.py`, `moving_levels.js`, `check_moving_levels.py` | `iberia-moving-levels` |

## What it says

**8.1 A linear trend in the location**

- **The slope** is 0.21 °C in ten years (0.05 to 0.37), above zero with a chance of 98 %. The 100-year level goes from 45.7 °C in the climate of 1951 to 47.2 °C in that of 2022. A law that stands still says 46.6 °C.
- **A prior that's tight around zero is a strong claim.** With ±0.05 °C in ten years most of the slope is gone. Between ±0.5 and ±2 nothing changes.
- **Count the years from the middle.** With the calendar year as it is, NUTS takes 372 steps for a draw instead of 10.
- **Short records hide a slope.** On made-up records, 0.2 °C in ten years shows in 10 % of those with 30 years, 65 % with 72 and 95 % with 100. At that slope and with 50 years or less, a law that stands still gives the better 100-year level of the last year.
- **On the next year**, from 1981 to 2026, the moving law leads by 1.9 nats, give or take 1.6.

**8.2 P-splines**

- **The curve** climbs by 0.13 °C in ten years until 1975 (−0.29 to 0.40) and by 0.25 after it (0.06 to 0.48). The second slope is the steeper one with a chance of 91 %.
- **The number of bumps doesn't matter**, from 7 to 21, since the roughness is scaled by the distance of the knots. The record hardly says how rough the curve is.
- **The curve is no better than the line** at the next year, nor on made-up records, also when their truth bends. Its band holds the truth more often.
- **After 2022 the prior decides how it goes on.** In 2072 the location is 44.0 °C (40.5 to 49.2) if slopes go on, and 42.2 °C (40.7 to 44.3) if levels do.

**8.3 A GP in time**

- **The record hardly knows the lengthscale.** Before the data it is between 8 and 79 years, and after them between 10 and 90. From the best lengthscale to the worst the evidence changes by a factor of 3.
- **After the last year the curve goes back to its mean.** With a flat mean the location of 2072 is 41.9 °C (40.6 to 43.7), below that of 2022. Around a line it is 43.5 °C (41.1 to 46.0).
- **On made-up records with a steady rise** of 0.2 °C in ten years, the flat mean is 0.7 °C too low ten years after the end and 1.7 °C after fifty. Around a line it is at most 0.3 °C too low.
- **In gaps of ten years** the line, the spline and the two GPs are within 0.7 nats of each other, and the law that stands still is 0.6 behind the last of them.

**8.4 Location, scale and shape all moving**

- **The location** rises clearly in 93 % of the 997 cells of Iberia. The scale shows a trend in 8 % and the shape in 2 %. A third of the records with shuffled years have as many.
- **Hidden years** don't like the larger laws better: −0.6 nats in the middle cell with a moving scale, and −0.8 with a moving shape too.
- **The price** is the range of the 100-year level of 2025: 2.2 °C wide in the middle cell with a moving location, 2.8 with a moving scale, 4.6 with all three.
- **A trend that doesn't show can still matter.** On made-up records whose scale shrinks by 5 % in ten years, the trend shows in 35 %, and a law without it holds the true level in 52 % of its ranges in place of 90 %.

**8.5 Return levels that change year by year**

- **In Madrid** the 100-year level goes from 39.2 °C in the climate of 1950 to 43.2 °C in that of 2025. For the years from 2026 to 2075 the level that is passed with a chance of 10 % is 46.2 °C, and 43.2 °C with a law that stands still.
- **The future slope matters most.** If the warming stops after 2025 the level should be 44.1 °C, and 48.9 °C if it goes twice as fast.
- **Levels from the past**, built to be passed once in the next 25 years: after 2000 the cells passed them 5.5 times with a law that stands still and 2.5 times with one that moves; after 1990, 2.5 and 1.1 times; after 1980, 3.9 and 4.1 times, since there was hardly a slope to see until then.

| File | What it is |
|---|---|
| `moving.py` | A GEV whose location, log scale and shape are linear in some coefficients, and its posterior without a chain: a Student t at the top of the posterior for each hyperparameter, and exact weights |
| `trends.py` | Straight lines in time, and Seville's record |
| `curves.py` | P-splines, and what pages 8.2 and 8.3 ask of any curve |
| `iberia.py` | Three lines in time for each cell of Iberia |
| `maps.py` | The figures of the pages on Iberia, with the map of chapter 7 |
| `pages.py`, `moving.js` | What the figures of all pages share |
| `fits/<page>.json` | Every number of a page |
| `html/<page>/<page>.mjs` | Every figure of a page in one module: what the page loads. Beside it, one HTML file a figure |

```bash
pixi run data-pull --recursive reports/xev-seville-hottest-day reports/xev-iberia-space-maxima reports/xev-moving-heat
pixi run dvc repro reports/xev-moving-heat/dvc.yaml
cp reports/xev-moving-heat/html/*/*.mjs ../pyrox/docs/xtreme/figures/   # pyrox holds a copy of each module
```

Source of the days of Seville: Menne et al. (2012), https://doi.org/10.7289/V5D21VHZ. We acknowledge the E-OBS dataset and the data providers in the ECA&D project (https://www.ecad.eu), Cornes et al. (2018). It is free for research and education that isn't commercial.
