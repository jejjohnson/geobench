# Forecasts of El Niño and their scores

The data, forecasts and figures of tutorial 17.2 of the GP series in pyrox (`docs/gp/gp_scores.md`): the CRPS, coverage and rank histograms. The index is Niño 3.4, the sea surface temperature of a box at the equator as an anomaly from the average of 1991 to 2020, one value a month since 1854. Two GPs are fitted to 1900 to 1979, and forecast the next twelve months from every month since December 1979 (552 forecasts). `calm` has a kernel that is the same for all months; `season` multiplies it with the spread of each calendar month before 1980.

**Four forecasts**, mean CRPS in °C:

| Months ahead | `calm` | `season` | a normal year (mean and spread of the last 30 years) | it stays as it is |
|--:|--:|--:|--:|--:|
| 1 | 0.137 | 0.140 | 0.502 | 0.148 |
| 3 | 0.297 | 0.282 | 0.501 | 0.340 |
| 6 | 0.443 | 0.412 | 0.502 | 0.540 |
| 9 | 0.514 | 0.492 | 0.510 | 0.670 |
| 12 | 0.533 | 0.525 | 0.522 | 0.732 |

**Coverage of the 90 % range**, in total and for the calendar months with the lowest and the highest share:

| | 1 month ahead | 6 months | 12 months |
|---|--:|--:|--:|
| `calm` | 98 % (91 to 100) | 89 % (80 to 98) | 87 % (72 to 98) |
| `season` | 96 % (87 to 100) | 90 % (78 to 98) | 86 % (80 to 91) |

**Whole paths** of `season` (100 members), and the same members with each month shuffled:

| | Paths | Shuffled |
|---|--:|--:|
| CRPS of single months | 0.392 °C | 0.392 °C |
| energy score of the twelve months | 1.59 °C | 1.67 °C |
| the average of the year is in its 90 % range | 86 % | 44 % |
| the highest month is in its 90 % range | 84 % | 52 % |

What came out:

- **The total hides the seasons.** For twelve months ahead, 82 % of 1,000 simulated perfect forecasts have a less even histogram than `calm`, but only one has such large differences between the calendar months. The factor for each month repairs it for twelve months, and makes it worse for the first months, where May and June get too narrow:

  | Difference between the best and the worst calendar month, and how many perfect forecasts have one as large | `calm` | `season` |
  |---|--:|--:|
  | 2 months ahead | 13 points, 70 % | 26 points, 0.2 % |
  | 3 months | 17 points, 18 % | 24 points, 0.9 % |
  | 6 months | 17 points, 12 % | 20 points, 5 % |
  | 12 months | 26 points, 0.1 % | 11 points, 60 % |

- **Against a normal year, the GP wins for about seven months.** The forecasts overlap: 552 of them are worth some 40 independent ones in this comparison. `season` beats `calm` clearly for six months (Diebold–Mariano statistic −2.8), not for one or twelve (1.1 and −0.6).
- **One month ahead, the error bars are too long** (error 0.24 °C, said 0.32 °C).
- **Selecting the strong El Niños rewards crying wolf:** 0.5 °C added to every forecast improves the CRPS from 0.95 to 0.63 °C on the months above 1.5 °C, and worsens it from 0.39 to 0.51 °C on all.

| File | What it is |
|---|---|
| `data/nino34.npz` | The index up to November 2026, from `fetch_data.py`, which names the source. No login is needed. The file at the source grows, and its newest months are revised |
| `fits/forecast.json` | The settings, all forecasts and their scores (`forecast.py`) |
| `fits/fair.json` | What the scores of a perfect forecast look like (`fair.py`) |
| `fits/paths.json` | Paths against shuffled paths, and the forecast that cries wolf (`paths.py`) |
| `html/<figure>.html` | One figure a file, that needs no network |
| `html/scores.mjs` | Every figure in one module: what the tutorial's page loads |
| `scores.js` | The drawing code, without the numbers. The histogram and the CRPS are computed in the browser |
| `nino.py`, `model.py` | The index and the months that are forecast; the kernel, the fit and the forecasts |
| `check.py` | The forecasts against a plain solve, that they don't see the future, and the scores against their definitions |

```bash
pixi run data-pull --recursive reports/gp-el-nino
pixi run dvc repro reports/gp-el-nino/dvc.yaml      # every fit and every figure, about a minute
```

The scores are from diagnostix, which is why this report has an environment of its own (`pyproject.toml`, `uv.lock`). pyrox holds a copy of the module. After a change here, copy it over:

```bash
cp reports/gp-el-nino/html/scores.mjs ../pyrox/docs/gp/figures/
```
