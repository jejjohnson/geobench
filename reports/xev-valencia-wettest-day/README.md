# The wettest day in València, under two laws

The data, fits and figures of tutorial 1.2 of the extremes series in pyrox (`docs/xtreme/xev_normal_tail.md`): why a mean and a normal law fail in the tail. We keep the wettest day of each year in València from 1938 to 2025, fit a normal law and a generalised extreme-value distribution (GEV) to the same 88 numbers with NUTS, and compare what they say about the storm of 17 November 1956, when 262.6 mm fell in a day.

The record is AEMET's: the most rain in a day for every month, with its day. January 2006 has no value, and we fill it from the days of the same station in NOAA's GHCN-Daily. The 1,055 months that both have are equal. NOAA leaves out 330 days, but its days add up to AEMET's monthly totals to 1.9 mm or better in every month, so no storm is lost. The first figure is drawn like GeoBench's standard plot of yearly maxima (`geobench.figures.standard.extremes.yearly_maxima`).

| | Normal law | GEV |
|---|--:|--:|
| Once in 10 years | 135 mm (125 to 146) | 135 mm (119 to 158) |
| **Once in 100 years** | **182 mm** (168 to 198) | **261 mm** (203 to 376) |
| Once in 500 years | 206 mm (190 to 226) | 383 mm (262 to 668) |
| A day like 1956 comes once in | 54,000 years (6,100 to 720,000) | 103 years (37 to 506) |
| The same, fitted without 1956 | 530,000 years | 163 years |
| Years outside the 90 % band of the check | 36 of 88 | 0 of 88 |

What came out:

- **The two laws agree inside the record and part beyond it.** At ten years they give the same level, and at 100 years the normal law is 79 mm lower.
- **In 1955 the normal law gave the storm one chance in 12,000 a year, and the GEV one in 130**, with 18 years to learn from and everything unknown averaged over. It came the next year.
- **The normal law is sure of its wrong answer.** On 400 records of 88 years made from the fitted GEV, its 90 % range holds the true 100-year level in 4 % of them, and its level is 28 % too low. With 40 years it's 14 %.
- **The GEV costs width when the normal law is right**: on records made from the normal law its range is 1.5 to 2 times as wide, and its level 1 to 4 % too high. It holds the truth in 86 to 90 %.
- **One year decides less than it seems.** Each year left out once, the GEV predicts the 88 years better by 16.0 nats (standard error 6.5), and 5.2 of them are 1956.
- **For the heat of Seville the normal law does no harm**: 46.4 °C against the GEV's 46.6 °C, since that tail is short.

| File | What it is |
|---|---|
| `data/station.csv`, `data/inland.csv`, `data/noaa.csv` | The months of València and of Turís (AEMET), and every day in València (NOAA), from `fetch_data.py`. AEMET's table is in the project's storage, so that part needs its variables |
| `fits/fit.json`, `fits/draws.npz` | Every fit, the check, the levels year by year, and 2,000 draws of each law |
| `fits/judged.json` | The made-up records |
| `html/<figure>.html` | One figure a file, that needs no network |
| `docs/apps/browser/data/valencia-wettest-day/` | The same figures, for the page of the bench in the browser of the docs |
| `html/normal_tail.mjs` | Every figure in one module: what the tutorial's page loads |
| `rain.js` | The drawing code, without the numbers |
| `rain.py` | The record, both models, NUTS and the grid |
| `check.py` | The maxima against NOAA's days, the GEV against SciPy, and NUTS against the grid |

Seville's record and its GEV come from `../xev-seville-hottest-day`, so pull that report too:

```bash
pixi run data-pull --recursive reports/xev-seville-hottest-day reports/xev-valencia-wettest-day
pixi run dvc repro reports/xev-valencia-wettest-day/dvc.yaml      # the fits (about three minutes) and every figure
```

pyrox holds a copy of the module. After a change here, copy it over:

```bash
cp reports/xev-valencia-wettest-day/html/normal_tail.mjs ../pyrox/docs/xtreme/figures/
```

Source of the monthly record: AEMET. NOAA's: Menne et al. (2012), https://doi.org/10.7289/V5D21VHZ.
