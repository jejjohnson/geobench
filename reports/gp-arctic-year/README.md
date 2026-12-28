# A year in the Arctic, with uneven noise

The data, fits and figures of tutorial 14.3 of the GP series in pyrox (`docs/gp/gp_uneven.md`): a regression whose noise is a second Gaussian process. The observations are the daily mean temperatures of Longyearbyen (Svalbard, 78° N), 1981 to 2020, from NOAA's Global Surface Summary of the Day. In January a day is easily 8 °C away from the mean, in July only 2 °C. We learn from one to five years, one day in eight, and judge on twenty other years.

| Three years to learn from | Nats a reading | 90 % ranges that hold | The same, in the worst month | The spread is wrong by a factor of |
|---|--:|--:|--:|--:|
| One noise | −3.22 | 87 % | 67 % and 100 % | 1.84 |
| A window of 31 days | −3.01 | 90 % | 82 % | 1.25 |
| Two GPs | −2.96 | 89 % | 84 % | 1.17 |

Averages over 12 draws of the years. The factor is typical (e to the root mean square of the log ratio), against the spread of all 25 years.

What came out:

- **One noise looks fine on average, and is wrong in nearly every month.** Its 90 % ranges hold in two thirds of the days in February, and in all of them in July.
- **The second GP matters most with few readings.** With one year the window gives the worst forecast of the three (−3.95 nats), and two GPs the best (−3.07).
- **Two days, both 11 °C too warm, are not the same.** 28 July 2020 is 5.9 standard deviations from its mean, 7 January 2013 only 1.3. With one noise it is 1.9 and 1.7.
- **Every day is worse than one day in eight.** The weather lasts for some days, so in 7 of 12 years the model takes it for the season (−3.97 against −3.07 nats).

| File | What it is |
|---|---|
| `data/` | The temperatures, from `fetch_data.py`, which names the source. No login is needed |
| `fits/sweep.json` | Three ways, 1, 3 and 5 years, and four distances between the readings, with 12 draws of the years |
| `fits/one.json`, `one.npz` | The fits of the page: 1985, 1990 and 1995 with each way, 1992 with every day and one in eight, and the two strange days |
| `html/<figure>.html` | One figure a file, that needs no network |
| `html/uneven.mjs` | Every figure in one module: what the tutorial's page loads |
| `noise.js` | The drawing code, without the numbers |
| `model.py` | One noise, the window, and the variational bound with two GPs |
| `check.py` | The bound against an ordinary GP and against 40,000 draws of the noise, and the spread against random readings |

```bash
pixi run data-pull --recursive reports/gp-arctic-year
pixi run dvc repro reports/gp-arctic-year/dvc.yaml      # the fits (about four minutes) and every figure
```

The fits use the environment of [`gp-ships-and-drifters/`](../gp-ships-and-drifters/). pyrox holds a copy of the module. After a change here, copy it over:

```bash
cp reports/gp-arctic-year/html/uneven.mjs ../pyrox/docs/gp/figures/
```
