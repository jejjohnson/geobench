# Peaks over a threshold

The fits and figures of chapter 5 of the extremes series in pyrox (`docs/xtreme/`): exceedances and the generalised Pareto distribution (GPD). Each page has its own script to fit, script to draw, drawing code and checks, and all of them share the storms, the priors and the law.

| Page | Scripts | Bench in the browser |
|---|---|---|
| 5.1 The GPD on peaks over a threshold (`xev_gpd.md`) | `fit_gpd.py`, `draw_gpd.py`, `gpd.js`, `check_gpd.py` | `valencia-excess` |

The data is the rain of every day in València from 1938 to 2025, from `../xev-valencia-wettest-day` (NOAA, GHCN-Daily). The line, the 99th percentile of all days, and the rule for what's one storm are those of `../xev-valencia-storms`, and so are the priors. The first figure is drawn like GeoBench's standard plot of yearly maxima (`geobench.figures.standard.extremes.yearly_maxima`).

What came out of 5.1:

- **The rain has a heavy tail.** 270 storms above 26.5 mm give a shape of 0.27 (0.16 to 0.41) and a scale of 19.2 mm (16.2 to 22.7).
- **The law moves with the line as it should, up to about 60 mm.** Fitted at 26.5 mm, it says 94 storms above 50 mm that go 36 mm further, and there are 95 that go 35 mm further. Above 100 mm it says 54 mm and they go 37.
- **An exponential misses the storm of 1956.** It expects 0.03 storms above 262 mm in 88 years, and the GPD 1.3 (0.4 to 2.9).
- **The storms alone don't choose the GPD.** On hidden years a gamma and a Weibull score as well (+2.9 ± 3.8 and +3.8 ± 3.1 nats), and they put the storm of 1956 three to eight times further away.

| File | What it is |
|---|---|
| `peaks.py` | The rain, the storms above a line, and the posterior of the GPD on a grid |
| `figures.py`, `peaks.js` | What the figures of all pages share |
| `fits/<page>.json` | Every number of a page |
| `html/<page>/<page>.mjs` | Every figure of a page in one module: what the page loads. Beside it, one HTML file a figure |

```bash
pixi run data-pull --recursive reports/xev-valencia-wettest-day reports/xev-valencia-peaks
pixi run dvc repro reports/xev-valencia-peaks/dvc.yaml
cp reports/xev-valencia-peaks/html/*/*.mjs ../pyrox/docs/xtreme/figures/   # pyrox holds a copy of each module
```

Source of the days: Menne et al. (2012), https://doi.org/10.7289/V5D21VHZ.
