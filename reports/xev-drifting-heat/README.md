# A law that drifts

The fits and figures of chapter 10 of the extremes series in pyrox (`docs/xtreme/`): state-space extremes. Each page has its own script to fit, script to draw, drawing code and checks. The days of Seville come from [`xev-seville-hottest-day`](../xev-seville-hottest-day/README.md), the law, its priors and the axis from [`xev-three-tails`](../xev-three-tails/README.md), and the curves to compare with from [`xev-moving-heat`](../xev-moving-heat/README.md).

| Page | Scripts | Bench in the browser |
|---|---|---|
| 10.1 A random walk in the GEV location (`xev_random_walk.md`) | `fit_random_walk.py`, `draw_random_walk.py`, `random_walk.js`, `check_random_walk.py` | `seville-random-walk` |

## What it says

**10.1 A random walk in the GEV location**

- **The step** is below 0.24 °C a year with a chance of 95 %, and 0.09 in the middle. The record can't tell a small step from none.
- **After the last year a walk stays** at 42.1 °C, and its band opens: 41.5 to 43.2 in 2022 and 40.9 to 44.0 in 2072. A line goes on to 43.5 °C.
- **On made-up records** the typical error of the 100-year level is 0.49 °C when nothing moves (0.48 with a law that stands still) and 0.70 °C with steps of 0.25 °C a year (1.05). A jump of 1.5 °C is smeared: ten years later the walk is still 0.4 °C too low.
- **On the next year**, from 1981 to 2026, the walk leads the law that stands still by 1.3 nats, give or take 0.9.
- **Sample the steps, not the places.** Of 2,000 draws, NUTS gets 640 independent ones of the step size with the first and 35 with the second.

| File | What it is |
|---|---|
| `walk.py` | A GEV whose location walks: the filter, the smoother and the evidence, exact on a grid |
| `sheets.py`, `walk.js` | What the figures of all pages share |
| `fits/<page>.json` | Every number of a page |
| `html/<page>/<page>.mjs` | Every figure of a page in one module: what the page loads. Beside it, one HTML file a figure |

```bash
pixi run data-pull --recursive reports/xev-seville-hottest-day reports/xev-moving-heat reports/xev-drifting-heat
pixi run dvc repro reports/xev-drifting-heat/dvc.yaml
cp reports/xev-drifting-heat/html/*/*.mjs ../pyrox/docs/xtreme/figures/   # pyrox holds a copy of each module
```

Source of the days of Seville: Menne et al. (2012), https://doi.org/10.7289/V5D21VHZ.
