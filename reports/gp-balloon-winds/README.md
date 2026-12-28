# Winds and heights from weather balloons

The data, fits and figures of tutorial 15.3 of the GP series in pyrox (`docs/gp/gp_winds.md`): Gaussian processes that are tied by physics. The readings are the wind and the height of the 500 hPa surface over North America, from the balloons of 0 UTC on every third day of January to March and of of November to 22 December 2026: 48 maps, with 73 of 93 stations on a typical one. The archive's files for 2026 were downloaded on 28 December, and a later download will have later days. Half of the maps are for the settings, and the other half for the scores.

**A wind that was hidden**, from the other balloons. A fifth of the stations is hidden at a time, on 24 maps. The error is the typical length of the error arrow, and the typical wind is 24 m/s.

| Balloons that are left | u and v apart | a slope (curl-free) | a turned slope (divergence-free) | both (Helmholtz) | a turned slope, and the heights |
|--:|--:|--:|--:|--:|--:|
| 10 | 13.0 m/s | 16.6 m/s | 11.5 m/s | 11.5 m/s | 11.0 m/s |
| 20 | 10.7 m/s | 16.0 m/s | 9.4 m/s | 9.3 m/s | 9.0 m/s |
| 40 | 8.9 m/s | 15.5 m/s | 7.6 m/s | 7.6 m/s | 7.2 m/s |
| all, 59 | 7.8 m/s | 15.2 m/s | 6.7 m/s | 6.7 m/s | 6.3 m/s |

**Heights and winds**, with the geostrophic balance or with a mixing matrix that was learned (ICM):

| Hidden | Read | Balance | One Coriolis parameter for the map | Learned mix |
|---|---|--:|--:|--:|
| wind | winds elsewhere | 6.8 m/s | 6.7 m/s | 7.9 m/s |
| wind | heights elsewhere | 8.2 m/s | 8.7 m/s | 24.2 m/s |
| wind | both elsewhere | 6.3 m/s | 6.3 m/s | 7.9 m/s |
| height | heights elsewhere | 18.2 m | 18.2 m | 18.3 m |
| height | both elsewhere | 13.9 m | 14.5 m | 18.2 m |
| all heights | all winds, and one height | 28 m | 39 m | 197 m |

What came out:

- **The wind at this height is a turned slope.** With both parts in the model, the plain slope gets 0.9 m/s and the turned one 9.0 m/s. The evidence of 24 maps is 480 nats above separate GPs, and the plain slope alone is 1,999 below.
- **A learned mix finds no connection between height and wind**, because their covariance is zero at the same place and changes its sign across it. A mix can only be a number times the kernel.
- **It is an average.** On 17 March, with 40 balloons, the turned slope is not better than separate GPs (11.8 against 11.6 m/s, computed in the figure).

| File | What it is |
|---|---|
| `data/balloons.npz`, `data/outlines.npz` | The soundings at 500 and 250 hPa and the lines of the map, from `fetch_data.py`, which names the sources. No login is needed |
| `fits/settings.json` | The settings of the seven models, and their evidence |
| `fits/scores.json` | The two tables above, with log scores and the share of 90 % ranges that hold |
| `html/<figure>.html` | One figure a file, that needs no network |
| `html/winds.mjs` | Every figure in one module: what the tutorial's page loads |
| `winds.js` | The drawing code, without the numbers. It computes the GPs of the maps in the browser |
| `balloons.py` | The conformal map, and the winds along its axes |
| `model.py` | The covariances, from kernellib's kernels, and the fits |
| `check.py` | The map, the balance and the evidence against small steps, gaussx and dense formulas |

```bash
pixi run data-pull --recursive reports/gp-balloon-winds
pixi run dvc repro reports/gp-balloon-winds/dvc.yaml      # the fits and scores (under two minutes) and every figure
```

The stages use the environment of [`gp-ships-and-drifters/`](../gp-ships-and-drifters/). pyrox holds a copy of the module. After a change here, copy it over:

```bash
cp reports/gp-balloon-winds/html/winds.mjs ../pyrox/docs/gp/figures/
```
