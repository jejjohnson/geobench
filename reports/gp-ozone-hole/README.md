# The ozone hole of one day, from 4.9 million pixels

The data, fits and figures of tutorial 9.1 of the GP series in pyrox (`docs/gp/gp_lowrank.md`): the total ozone south of 45° S on 1 October 2024, 4,905,147 pixels in 14 orbits of Sentinel-5P (TROPOMI). The table of the exact GP has 192 TB. Here the prior is replaced by one with a few patterns: 433 places (Nyström), or a grid with 3,025 points and cubic weights (KISS-GP). Everything the readings say is then in one small sum per orbit.

**4.9 million pixels are not 4.9 million opinions.** Two orbits that follow each other differ by 7.6 DU where they see the same place, and the difference is correlated over 550 km. If all pixels of an orbit in a square of 550 km count as one reading, 809 groups are left.

| | Every pixel its own error | Shared errors |
|---|--:|--:|
| Area below 220 DU, million km², 433 places | 20.331 ± 0.004 | 20.13 ± 0.12 |
| The same, a grid point every 200 km | 20.316 ± 0.005 | 20.10 ± 0.13 |
| 14 hidden orbits, 433 places | 18.2 DU, 79 % inside two bars | 11.0 DU, 98 % |
| The same, a grid point every 200 km | 14.9 DU, 90 % | 11.1 DU, 99 % |
| The same, the exact GP on every thousandth reading | 12.9 DU, 97 % | 13.4 DU, 97 % |

So with independent errors, all readings predict a hidden orbit worse than a thousandth of them. With shared errors they are 1.7 DU better (0.0 to 3.3, 95 % of the draws of whole orbits), so 14 orbits don't settle it. The side of the squares is measured again without the hidden orbit (500 to 600 km). The mean of the latitude is off by 48.7 DU, and 50 rings and waves by 22.0 DU.

Not in the error bar of the area: the first and the last orbit see the same region 22 hours apart, and differ by 57 DU there. The map is an average over the day.

| File | What it is |
|---|---|
| `data/ozone.npz` | Latitude, longitude, ozone (DU) and orbit of each good pixel, from `fetch_ozone.py` |
| `data/land.json` | The coast on the flat map (Natural Earth) |
| `data/times.csv` | Seconds and memory of the page's own code on the whole day, from `in_page.py`. A measurement, run once |
| `fits/settings.json` | The settings: the mean of eight exact fits on 4,000 random readings each |
| `fits/shared.json`, `shared.npz` | The differences between two orbits that follow each other, and how far they are correlated |
| `fits/explain.json`, `explain.npz` | The page's steps with its first guesses: the patterns on all readings, and each simpler prior against the exact GP on 5,000 |
| `fits/day.json`, `day.npz` | The whole day: maps, error bars and 400 samples of the area, for three priors and two ways to treat the errors, and for other squares and settings |
| `fits/hidden.json`, `hidden.csv` | The 14 hidden orbits, by method, and a tenth of their readings |
| `html/<figure>.html` | One figure a file, that needs no network |
| `html/lowrank.mjs` | Every figure in one module: what the tutorial's page loads |
| `ozone.js` | The drawing code, without the numbers. The small tools and the styles are from [`gp-four-forms/`](../gp-four-forms/), [`gp-many-functions/`](../gp-many-functions/) and [`gp-two-coasts/`](../gp-two-coasts/) |
| `model.py` | The kernel, the patterns, and the sums per orbit |
| `check.py` | All of these against dense algebra, on 700 readings |

```bash
pixi run data-pull --recursive reports/gp-ozone-hole
pixi run dvc repro reports/gp-ozone-hole/dvc.yaml      # about 20 minutes on four cores; `:draw` alone takes seconds
```

pyrox holds a copy of the module. After a change here, copy it over:

```bash
cp reports/gp-ozone-hole/html/lowrank.mjs ../pyrox/docs/gp/figures/
```
