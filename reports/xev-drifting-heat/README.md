# A law that drifts

The fits and figures of chapter 10 of the extremes series in pyrox (`docs/xtreme/`): state-space extremes. Each page has its own script to fit, script to draw, drawing code and checks. The days of Seville come from [`xev-seville-hottest-day`](../xev-seville-hottest-day/README.md), the law, its priors and the axis from [`xev-three-tails`](../xev-three-tails/README.md), and the curves to compare with from [`xev-moving-heat`](../xev-moving-heat/README.md).

| Page | Scripts | Bench in the browser |
|---|---|---|
| 10.1 A random walk in the GEV location (`xev_random_walk.md`) | `fit_random_walk.py`, `draw_random_walk.py`, `random_walk.js`, `check_random_walk.py` | `seville-random-walk` |
| 10.2 A Markov GP with a GEV likelihood (`xev_markov_gp.md`) | `fit_markov_gp.py`, `draw_markov_gp.py`, `markov_gp.js` | `seville-markov-gp` |
| 10.3 Filtering return levels as years arrive (`xev_filtering.md`) | `fit_filtering.py`, `draw_filtering.py`, `filtering.js` | `seville-filtering` |

## What it says

**10.1 A random walk in the GEV location**

- **The step** is below 0.24 °C a year with a chance of 95 %, and 0.09 in the middle. The record can't tell a small step from none.
- **After the last year a walk stays** at 42.1 °C, and its band opens: 41.5 to 43.2 in 2022 and 40.9 to 44.0 in 2072. A line goes on to 43.5 °C.
- **On made-up records** the typical error of the 100-year level is 0.49 °C when nothing moves (0.48 with a law that stands still) and 0.70 °C with steps of 0.25 °C a year (1.05). A jump of 1.5 °C is smeared: ten years later the walk is still 0.4 °C too low.
- **On the next year**, from 1981 to 2026, the walk leads the law that stands still by 1.3 nats, give or take 0.9.
- **Sample the steps, not the places.** Of 2,000 draws, NUTS gets 640 independent ones of the step size with the first and 6 with the second.

**10.2 A Markov GP with a GEV likelihood**

- **Every month speaks.** Over the record, the 90 % range of the location is 0.8 °C wide with all months and 1.2 °C with one value a year. For the 100-year level it's 1.1 and 2.5 °C.
- **Expectation propagation is good enough**: its evidence is within 0.02 nats of the exact one. Laplace and posterior linearisation return minus infinity on the same record, because a GEV with a negative shape rules out some states.
- **Both states are needed**: together they explain the record 30 nats better than the season alone. On the next month, from 1981 to 2026, the slow state leads by 60 ± 9 nats, and the fast one adds 2.4 ± 2.4.

**10.3 Filtering return levels as years arrive**

- **The 100-year level has a date.** At the end of 1960 it was 47.0 °C (44.6 to 52.9), at the end of 1994 45.9 °C (45.0 to 48.0), and in 2026 47.1 °C (46.1 to 48.9). The summer of 1995 alone lifted it by 1.1 °C.
- **Two numbers are enough.** A bank of filters that keep a mean and a variance stays within 0.11 °C of the filter on a grid, for the middle of the level from 1960 on. The fit makes this comparison itself (`check` in its file).
- **The forecasts** of 1960 to 2026 are right at the hot end: 8 of 67 years pass their 1-in-10 height. Their middle runs low, 42 of 67 years are above it.

| File | What it is |
|---|---|
| `walk.py` | A GEV whose location walks: the filter, the smoother and the evidence, exact on a grid |
| `months.py` | A GEV for every month with a slow state and a fast one: the fit by expectation propagation, and the filter that goes through the months once |
| `sheets.py`, `walk.js` | What the figures of all pages share |
| `fits/<page>.json` | Every number of a page |
| `html/<page>/<page>.mjs` | Every figure of a page in one module: what the page loads. Beside it, one HTML file a figure |

```bash
pixi run data-pull --recursive reports/xev-seville-hottest-day reports/xev-moving-heat reports/xev-drifting-heat
pixi run dvc repro reports/xev-drifting-heat/dvc.yaml
cp reports/xev-drifting-heat/html/*/*.mjs ../pyrox/docs/xtreme/figures/   # pyrox holds a copy of each module
```

Source of the days of Seville: Menne et al. (2012), https://doi.org/10.7289/V5D21VHZ.
