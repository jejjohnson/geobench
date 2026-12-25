# One big solve becomes two small ones

The data, fits and figures of tutorial 3.3 of the GP series in pyrox (`docs/gp/gp_grid.md`): the daily temperature of ten thermometers on one cable at the equator, 110° W, from June 1996 to January 1998, through the El Niño of 1997. The table is complete, so its covariance is a Kronecker product of the days and the depths. An eleventh thermometer, at 80 m, was silent for 75 days and is patched exactly.

| File | What it is |
|---|---|
| `data/temperature.csv` | One row per day, one column per depth, °C |
| `fits/settings.json` | The best settings (as logarithms: memory, reach, noise, one size per depth) and their score, for ten thermometers, for all eleven, for each half of the record, and for both halves with the same settings |
| `fits/kernels.csv` | The score for a rougher and a smoother kernel in time and in depth. The rough one wins in both |
| `fits/map.npz` | The map and its error bar on every day down to 200 m, the patterns of the two sides, the score along the memory, and the 75 silent days filled in |
| `fits/hidden.csv` | Every thermometer from 10 to 200 m guessed without it, and six windows of 40 days hidden at 80 m, next to a straight line and to the neighbours. The settings are fitted again each time |
| `fits/alike.csv` | How alike two neighbouring thermometers are from day to day, from month to month, and in the model. This is why the error bars are too wide |
| `fits/timing.csv` | Seconds and memory for one score, dense and from the two sides, on the machine that ran it |
| `html/<figure>.html` | One figure a file, that needs no network |
| `html/grid.mjs` | Every figure in one module: what the tutorial's page loads |
| `grid.js` | The drawing code, without the numbers. The small tools and the styles are the introduction's, in [`gp-four-forms/`](../gp-four-forms/) |
| `model.py` | The covariance of each side, and the solve, the score, its gradient, the map and the patch |
| `fetch_data.py` | How `data/` was made: NOAA's TAO/TRITON array, without an account |

```bash
pixi run data-pull --recursive reports/gp-full-grid
pixi run dvc repro reports/gp-full-grid/dvc.yaml      # the fits (under a minute on four cores) and every figure
```

pyrox holds a copy of the module. After a change here, copy it over:

```bash
cp reports/gp-full-grid/html/grid.mjs ../pyrox/docs/gp/figures/
```
