# A law that moves

The fits and figures of chapter 8 of the extremes series in pyrox (`docs/xtreme/`): priors on the trend. Each page has its own script to fit, script to draw, drawing code and checks. The hottest day of each year in Seville comes from [`xev-seville-hottest-day`](../xev-seville-hottest-day/README.md), and the law, its priors and the axis from [`xev-three-tails`](../xev-three-tails/README.md).

| Page | Scripts | Bench in the browser |
|---|---|---|
| 8.1 A linear trend in the location (`xev_linear_trend.md`) | `fit_linear_trend.py`, `draw_linear_trend.py`, `linear_trend.js`, `check_linear_trend.py` | `seville-straight-trend` |
| 8.2 P-splines (`xev_splines.md`) | `fit_splines.py`, `draw_splines.py`, `splines.js`, `check_splines.py` | `seville-smooth-trend` |
| 8.3 A GP in time on the location (`xev_gp_trend.md`) | `fit_gp_trend.py`, `draw_gp_trend.py`, `gp_trend.js`, `check_gp_trend.py` | `seville-gp-trend` |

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

| File | What it is |
|---|---|
| `moving.py` | A GEV whose location, log scale and shape are linear in some coefficients, and its posterior without a chain: a Student t at the top of the posterior for each hyperparameter, and exact weights |
| `trends.py` | Straight lines in time, and Seville's record |
| `curves.py` | P-splines, and what pages 8.2 and 8.3 ask of any curve |
| `pages.py`, `moving.js` | What the figures of all pages share |
| `fits/<page>.json` | Every number of a page |
| `html/<page>/<page>.mjs` | Every figure of a page in one module: what the page loads. Beside it, one HTML file a figure |

```bash
pixi run data-pull --recursive reports/xev-seville-hottest-day reports/xev-moving-heat
pixi run dvc repro reports/xev-moving-heat/dvc.yaml
cp reports/xev-moving-heat/html/*/*.mjs ../pyrox/docs/xtreme/figures/   # pyrox holds a copy of each module
```

Source of the days: Menne et al. (2012), https://doi.org/10.7289/V5D21VHZ.
