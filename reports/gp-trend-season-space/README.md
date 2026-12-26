# Trend + season + space

The data, fits and figures of tutorial 3.4 of the GP series in pyrox (`docs/gp/gp_sums.md`): 43 years of monthly sea surface temperature in the Mediterranean, 516 months at 270 boxes of one degree, as a sum of a trend, a season and the weather. The 139,320 readings are solved exactly, because the parts fit in two Kronecker products.

What came out:

- The mean of 2015 to 2024 is 1.12 ± 0.07 °C above that of 1982 to 1991 (straight lines through each box: 1.17 ± 0.05).
- The usual periodic kernel keeps its mean over the year, so a season with a long memory can hold the trend. The warming in the trend is then 0.35 ± 0.31 °C and the score is 500 lower.
- On twelve made-up seas with a known trend the sum is as good as straight lines, not better (0.113 and 0.115 °C in a box).
- On four hidden years it loses to them (0.93 and 0.78 °C), because its trend forgets in three years. One straight line that the whole sea shares, added after we saw this, brings it to 0.74 °C.

| File | What it is |
|---|---|
| `data/boxes.csv` | The boxes, and how many of the sixteen cells of each are sea |
| `data/monthly.csv` | The temperature (°C), a row for each month and a column for each box |
| `fits/settings.json` | The settings with the highest score |
| `fits/cost.json` | What the fit cost on one core |
| `fits/parts.npz`, `draws.npz` | Trend, season and weather at every month and box with their standard deviations, and five draws at five places |
| `fits/warming.csv` | The last ten years minus the first ten in every box, from the sum of GPs and from straight lines |
| `fits/alternatives.csv`, `leak.npz` | Other choices of parts and maps, and the yearly means of trend and season under two season kernels |
| `fits/hidden.csv`, `hidden.npz` | 2021 to 2024, predicted from the years before |
| `fits/made_up.csv` | Twelve seas with a known trend |
| `html/<figure>.html` | One figure a file, that needs no network |
| `html/sums.mjs` | Every figure in one module: what the tutorial's page loads |
| `sums.js` | The drawing code, without the numbers. The small tools and the styles are the introduction's, in [`gp-four-forms/`](../gp-four-forms/) |
| `model.py` | The kernels, the exact solve, its score, gradient, parts, error bars and forecasts |
| `check.py` | Compares `model.py` with the dense covariance on a small grid; run it after a change there |
| `fetch_sea.py` | How `data/` was made, from NOAA's OISST v2.1, without an account |

```bash
pixi run data-pull --recursive reports/gp-trend-season-space
pixi run dvc repro reports/gp-trend-season-space/dvc.yaml      # the fits (about 5 minutes on four cores) and every figure
```

pyrox holds a copy of the module. After a change here, copy it over:

```bash
cp reports/gp-trend-season-space/html/sums.mjs ../pyrox/docs/gp/figures/
```
