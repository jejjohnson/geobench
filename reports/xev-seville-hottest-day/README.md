# Seville's hottest day

The data, fits and figures of tutorial 1.1 of the extremes series in pyrox (`docs/xtreme/xev_hottest_day.md`): one record, one law, one return level. We keep the hottest day of each year at Seville airport from 1951 to 2022, fit a generalised extreme-value distribution (GEV) with NUTS, and read off the temperature that comes once in a hundred years.

The record is AEMET's: the highest temperature of every month, with its day. Four months have no value (June and October 1965, December 2002, June 2020), and we fill them from the days of the same station in NOAA's GHCN-Daily. The 860 months that both have are equal. The years 2023 to 2026 are NOAA's, and no fit has seen them. The single days in the first figure are NOAA's too, and it is drawn like GeoBench's standard plot of yearly maxima (`geobench.figures.standard.extremes.yearly_maxima`).

| The 100-year temperature | Median | 90 % |
|---|--:|--:|
| **All 72 years** | **46.6 °C** | 45.9 to 48.2 °C |
| The same, without filling June 1965 | 46.5 °C | 45.8 to 48.0 °C |
| 1951 to 1986 alone | 45.8 °C | 44.9 to 48.1 °C |
| 1987 to 2022 alone | 47.6 °C | 46.3 to 51.5 °C |
| With a location that drifts, for 1951 | 45.7 °C | 44.8 to 47.4 °C |
| With a location that drifts, for 2022 | 47.2 °C | 46.3 to 48.9 °C |

What came out:

- **The tail has a ceiling**: the shape is −0.22 (−0.33 to −0.08), and 99.3 % of the draws are below zero. Where the ceiling is, the record doesn't say: 49.4 °C, with a range from 47.3 to 62.9 °C.
- **A missing month can hide the hottest day.** June 1965 is not in AEMET's table, and it had 45.2 °C. Without it the year's maximum would be 42.8 °C.
- **The ranges hold if the law does**: of 400 records of 72 years made from the fitted law, 92 % have the true level in their 90 % range. For 36 years it's 92 % too.
- **The climate doesn't stand still**: the maxima rise by 0.21 °C in ten years (0.06 to 0.37), so one level for all years is too low for today.
- **NUTS needs a start at the data.** From NumPyro's own start, all of 20 chains end at a shape near −1, where the law's ceiling sits on the record. A grid over the parameters gives that corner less than 10⁻¹¹ of the probability.

| File | What it is |
|---|---|
| `data/aemet.csv`, `data/noaa.csv` | The hottest day of each month (AEMET), and every day (NOAA), from `fetch_data.py`. AEMET's table is in the project's storage, so that part needs its variables |
| `fits/fit.json`, `fits/draws.npz` | Every fit, the check, the level year by year, and 2,000 draws |
| `fits/starts.json`, `fits/judged.json` | The chains that got lost, and the made-up records |
| `html/<figure>.html` | One figure a file, that needs no network |
| `docs/apps/browser/data/seville-hottest-day/` | The same figures, for the page of the bench in the browser of the docs |
| `html/hottest_day.mjs` | Every figure in one module: what the tutorial's page loads |
| `seville.js` | The drawing code, without the numbers |
| `seville.py` | The record, the model, NUTS and the grid |
| `check.py` | The maxima against NOAA's days, the law against SciPy, and NUTS against the grid |

```bash
pixi run data-pull --recursive reports/xev-seville-hottest-day
pixi run dvc repro reports/xev-seville-hottest-day/dvc.yaml      # the fits (about five minutes) and every figure
```

pyrox holds a copy of the module. After a change here, copy it over:

```bash
cp reports/xev-seville-hottest-day/html/hottest_day.mjs ../pyrox/docs/xtreme/figures/
```

Source of the monthly record: AEMET. NOAA's: Menne et al. (2012), https://doi.org/10.7289/V5D21VHZ.
