# What to keep of 72 years in Seville

The fits and figures of tutorial 2.1 of the extremes series in pyrox (`docs/xtreme/xev_block_maxima.md`): annual, seasonal and r-largest maxima. We take every day at Seville airport from 1951 to 2022, keep one value a week, a month, a season or a year, or one to ten values a year, and ask what each choice says about the temperature that comes once in 100 years. Then we simulate a climate whose answer is known, and look at which ranges hold it.

The days are NOAA's (GHCN-Daily) and come from `../xev-seville-hottest-day`. The yearly maxima are those of that report. The first figure is drawn like GeoBench's standard plot of yearly maxima (`geobench.figures.standard.extremes.yearly_maxima`).

| Kept of each year | Once in 100 years | A typical year has | Simulated: truth inside the 90 % range | Simulated: typical error |
|---|--:|--:|--:|--:|
| the hottest day | 46.6 °C (45.9 to 48.1) | 42.3 °C (42.0 to 42.7) | 91 % | 0.63 °C |
| 3 hottest days | 46.4 °C (45.9 to 47.2) | 43.0 °C (42.8 to 43.3) | 70 % | 0.63 °C |
| 10 hottest days | 46.1 °C (45.8 to 46.6) | 43.3 °C (43.1 to 43.5) | 45 % | 0.63 °C |
| 2 hottest spells | 46.5 °C (45.8 to 47.7) | 42.4 °C (42.1 to 42.8) | 87 % | 0.57 °C |
| 3 hottest spells | 46.3 °C (45.8 to 47.1) | 42.6 °C (42.3 to 42.9) | 85 % | 0.54 °C |
| 5 hottest spells | 46.3 °C (45.8 to 47.1) | 42.6 °C (42.4 to 42.9) | 78 % | 0.54 °C |
| 10 hottest spells | 46.1 °C (45.9 to 46.5) | 42.9 °C (42.7 to 43.2) | 44 % | 0.62 °C |

What came out:

- **A block has to hold the whole cycle of the seasons.** One GEV through the maxima of 3,756 weeks says that every second year passes 44.3 °C. In the record it's 42.45 °C.
- **The hottest days of a year are one event.** In 42 % of the years the second-hottest day is next to the hottest, and the three hottest days come from two spells on average.
- **More days a year only make the range narrower.** With ten days the typical error stays at 0.63 °C, and the 90 % range holds the truth in 45 % of the simulated records.
- **One day per spell helps a little.** With three spells a year the error is 0.54 °C, and the range is still too narrow.
- **A hole is worse than single gaps.** 30 days in a row, lost from each hot season, make the yearly maximum 0.49 °C too low. 30 % of all days, lost here and there, make it 0.29 °C too low.

| File | What it is |
|---|---|
| `fits/fit.json` | What is kept, every fit, and the missing days |
| `fits/judged.json` | The simulated records |
| `html/<figure>.html` | One figure a file, that needs no network |
| `docs/apps/browser/data/seville-block-maxima/` | The same figures, for the page of the bench in the browser of the docs |
| `html/block_maxima.mjs` | Every figure in one module: what the tutorial's page loads |
| `blocks.js` | The drawing code, without the numbers |
| `maxima.py` | The days, the spells, the largest values and their law |
| `judge.py` | The simulated climate, and the test of the ranges |
| `check.py` | The kept values against another search and AEMET, the law against the GEV, and the grid against NUTS |

```bash
pixi run data-pull --recursive reports/xev-seville-hottest-day reports/xev-seville-block-maxima
pixi run dvc repro reports/xev-seville-block-maxima/dvc.yaml      # the fits (about five minutes) and every figure
```

pyrox holds a copy of the module. After a change here, copy it over:

```bash
cp reports/xev-seville-block-maxima/html/block_maxima.mjs ../pyrox/docs/xtreme/figures/
```

Source of the days: Menne et al. (2012), https://doi.org/10.7289/V5D21VHZ.
