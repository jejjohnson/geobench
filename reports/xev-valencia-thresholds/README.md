# What counts as a lot of rain in València

The fits and figures of tutorial 3.1 of the extremes series in pyrox (`docs/xtreme/xev_thresholds.md`): thresholds. We put four kinds of line over 88 years of daily rain, one amount for all days, a percentile, a line for each season, month or date, and a line that rolls, and look at which days are above it, which are left out, and what the storm that comes once in 100 years is then.

The days are NOAA's (GHCN-Daily, SP000008416), from the report of tutorial 1.2. 330 of them are missing, all since 2000. The first figure is GeoBench's standard plot of yearly maxima (`geobench.figures.standard.extremes.yearly_maxima`), with a second view of the days above a line.

| Line, 99th percentile | From … to | Days above | Wettest day left out | Once in 100 years |
|---|--:|--:|--:|--:|
| one for all days | 26.5 mm | 319 | 26.4 mm | 280 mm (215 to 401) |
| each season | 14.6 to 41.6 mm | 319 | 41.4 mm | 274 mm (207 to 399) |
| each month | 7.5 to 58.7 mm | 325 | 58.7 mm | 264 mm (201 to 383) |
| each date, with 15 days around | 8.0 to 59.8 mm | 309 | 57.1 mm | 254 mm (196 to 364) |
| rolling, 365 days | 5.5 to 62.7 mm | 334 | 96.8 mm, which has no line | 277 mm (211 to 401) |

On 300 simulated records of 88 years, whose 100-year storm is 349 mm:

| What is kept | Truth inside the 90 % range | Width | Typical error |
|---|--:|--:|--:|
| the wettest day of each year | 93 % | 231 mm | 63 mm |
| one line, 99th percentile | 95 % | 239 mm | 64 mm |
| a line for each month | 94 % | 249 mm | 63 mm |
| rolling, 365 days | 89 % | 333 mm | 93 mm |
| one line, 10 mm | 87 % | 172 mm | 54 mm |
| one line, 50 mm | 88 % | 211 mm | 69 mm |

What came out:

- **"The 99th percentile" is 26.5 mm of all days and 78.5 mm of the wet ones.**
- **The height of the line moves the 100-year storm more than its kind**: from 319 mm (10 mm) to 231 mm (60 mm).
- **319 days say no more about it than 88 yearly maxima.**
- **For one month the kind decides.** With one line for all days, no July passed its 10-year amount in 88 years and 22 Octobers did, where 8.8 are expected. With a line for each month it's 5 to 14.
- **A percentile of fewer than 101 days is the largest of them.** A window of 15 days, the default of `rolling_threshold`, keeps 0.1 mm and leaves out 95.0 mm.
- **A rolling line has holes that nobody sees.** With the default `min_periods` and 91 days, 89 % of the days since 2000 have no line.

| File | What it does |
|---|---|
| `thresholds.py` | The record, the lines, and the posterior of the excess on a grid |
| `fit.py` | Everything the page says about the record. Twenty seconds |
| `made.py`, `judge.py` | A climate whose laws are known, and every line on records drawn from it. Two minutes on four cores |
| `check.py` | The lines against pandas, and NUTS against the grid. By hand |
| `draw.py`, `lines.js` | The five figures |

The days come from `../xev-valencia-wettest-day`, so pull that report's data first. pyrox holds a copy of the module. After a change here, copy it over:

```bash
cp reports/xev-valencia-thresholds/html/thresholds.mjs ../pyrox/docs/xtreme/figures/
```

Source: Menne et al. (2012), https://doi.org/10.7289/V5D21VHZ.
