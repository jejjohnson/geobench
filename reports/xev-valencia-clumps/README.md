# How much do València's extremes clump?

The fits and figures of tutorial 3.3 of the extremes series in pyrox (`docs/xtreme/xev_extremal_index.md`): the extremal index θ, one divided by the mean number of days in a clump. We estimate it by runs and from the gaps (the intervals estimator of Ferro and Segers, 2003) for València's rain and hot nights, and take it apart into weather, season and climate: with a line for each month, with one for each month of 11 years, and with the years shuffled, which throws the weather away.

The rain is NOAA's (GHCN-Daily, SP000008416), from the report of tutorial 1.2, and the nights are from that of 3.2. Pull the data of both first.

| θ from the gaps | Nights | Nights without weather | Rain | Rain without weather |
|---|--:|--:|--:|--:|
| one line for all days | 0.07 | 0.07 | 0.87 | 0.91 |
| a line for each month | 0.35 | 0.50 | 0.99 | 0.98 |
| each month of 11 years | 0.70 | 0.99 | 0.91 | 1.00 |

Mean estimate on 400 simulated records of 88 years for each known θ:

| True θ | Runs, r = 1 | Runs, r = 10 | Gaps | Gaps, with a season | Gaps, a line for each month |
|--:|--:|--:|--:|--:|--:|
| 1 | 0.99 | 0.90 | 0.98 | 0.68 | 0.98 |
| 0.6 | 0.60 | 0.56 | 0.61 | 0.51 | 0.62 |
| 0.3 | 0.30 | 0.29 | 0.31 | 0.30 | 0.34 |

What came out:

- **The 0.07 of the nights has no weather in it.** The shuffled record has the same number.
- **A season looks like clumps**: where there are none, the gaps give 0.68. A line for each month repairs it.
- **For the rain θ explains the empty years.** With 0.85, 4.1 of 88 years should have no day above the line, and 4 have none. For the nights 48 have none, and θ would have to be 0.17.
- **θ of the rain rises with the line**, from 0.76 at the 95th percentile to 0.92 at the 99.8th.
- `estimate_extremal_index(method="intervals")` of pyrox-xtreme isn't written yet, so `clumps.py` has it.

| File | What it does |
|---|---|
| `clumps.py` | The two records, θ in two ways, and its range from years drawn again |
| `fit.py` | Everything the page says about the records. Ten seconds |
| `made.py`, `judge.py` | Records whose θ is known, and every estimate on them. A minute on four cores |
| `check.py` | θ against other ways to compute it, and the simulated records against their law. By hand |
| `draw.py`, `clumps.js` | The five figures |

pyrox holds a copy of the module. After a change here, copy it over:

```bash
cp reports/xev-valencia-clumps/html/extremal_index.mjs ../pyrox/docs/xtreme/figures/
```

Source: Menne et al. (2012), https://doi.org/10.7289/V5D21VHZ.
