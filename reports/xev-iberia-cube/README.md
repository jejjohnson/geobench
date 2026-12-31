# Extremes on cubes

The fits and figures of chapter 23 of the extremes series in pyrox (`docs/xtreme/`): 76 years of the reanalysis ERA5 over Iberia, 995 cells of a quarter of a degree. Each page has its own script to draw and its own drawing code. The gauges and the map of the land are those of chapter 13 ([`xev-spatial-fields`](../xev-spatial-fields/README.md)), with its fields, and the daily stations those of chapter 14 ([`xev-iberia-together`](../xev-iberia-together/README.md)). The law of a cell comes from [`xev-iberia-stations`](../xev-iberia-stations/README.md), and the map from [`xev-moving-heat`](../xev-moving-heat/README.md).

| Page | Scripts | Bench in the browser |
|---|---|---|
| 23.1 Maxima and thresholds on an ERA5 cube (`xev_cube_maxima.md`) | `fit_extract.py`, `draw_cube_maxima.py`, `cube_maxima.js` | `iberia-cube-maxima` |
| 23.2 A GEV at every cell with vmap (`xev_every_cell.md`) | `fit_every.py`, `draw_every_cell.py`, `every_cell.js` | `iberia-every-cell` |
| 23.3 Return-level maps from a reanalysis (`xev_reanalysis_maps.md`) | `fit_maps.py`, `draw_reanalysis_maps.py`, `reanalysis_maps.js` | `iberia-reanalysis-maps` |
| 23.4 Station or cell? Representativeness (`xev_station_or_cell.md`) | `fit_area.py`, `fit_gauges.py`, `draw_station_or_cell.py`, `station_or_cell.js` | `valencia-station-or-cell` |

## What it says

**23.1 Maxima and thresholds on an ERA5 cube**

- **When the day starts matters.** The wettest 24 hours of a year have 1.15 times the rain of its wettest day (1.12 to 1.18).
- **One threshold for the whole map is no use for a fit**: 30 mm is passed on 17.8 days a year in one cell and once in 8 years in another. The 99th percentile of all days gives every cell the same amount of data.
- **The mean before the maximum costs 10 %** in a block of 5 × 5 cells, and half over all of Iberia.
- **A diary it isn't**: a station and its cell have their wettest day of the year on the same date in 27 % of the years, and their hottest in 58 %.

**23.2 A GEV at every cell with vmap**

- **27 of 995 cells never arrive** if Newton has no brake, and 16 of them give a finite number.
- **One shape for all is 0.04 ± 0.013**, not ± 0.003: cells share their storms, and 995 of them are worth 45.
- **Sharing the shape helps hidden years by half a nat in 100 years**, and between 50 km and all of Iberia the scores can't tell.

**23.3 Return-level maps from a reanalysis**

- **Right about itself**: 10.0 % of the hidden years of the cells pass their 1-in-10 height.
- **Far too low for a gauge**: of 12,551 gauge-years 38 % pass that height, and 12.6 % the 1-in-100 height.
- **A region needs cells that draw the same years**: the mean 100-year level over Iberia is 72.7 to 76.5 mm, and 74.3 to 74.8 if they don't.
- **The gap shrinks**: a cell has 62 % of its station's wettest day in the 1950s and 73 % in the 2010s, and its hottest day is 2.5 °C too cool in the 1960s and 1.6 today.

**23.4 Station or cell? Representativeness**

- **A perfect square of that size would keep about 79 % of a gauge's wettest day** near the Mediterranean and 90 % elsewhere, from 61 pairs of stations. ERA5 keeps 65 and 75 %.
- **As a covariate the reanalysis gains 3.8 nats in 100 years** (3.0 to 4.6) at 596 unseen gauges over the map of chapter 13, and 73 of 7,081 years pass their 1-in-100 height, where 71 should.
- **From a cell to a gauge in it** the 100-year level grows by 1.61 (1.25 to 2.08).

| File | What it is |
|---|---|
| `fetch_cube.py` | Reads the hours of ERA5 from an open copy, makes the days, and checks four hours against a second copy. Not a stage: `data.dvc` holds what it wrote |
| `cube.py` | The cube, its cells, and whole years drawn again |
| `every.py` | A table of fits, each cell with each shape on a grid, and draws, levels and scores from it |
| `beside.py` | The reanalysis at the places of the gauges |
| `boards.py`, `cube.js` | What the figures of the pages share |
| `fits/<name>.json` | Every number of a page |
| `html/<page>/<page>.mjs` | Every figure of a page in one module: what the page loads. Beside it, one HTML file a figure |

```bash
pixi run data-pull --recursive reports/xev-iberia-space-maxima reports/xev-iberia-stations reports/xev-iberia-together reports/xev-spatial-fields reports/xev-iberia-cube
pixi run dvc repro reports/xev-iberia-cube/dvc.yaml
cp reports/xev-iberia-cube/html/*/*.mjs ../pyrox/docs/xtreme/figures/   # pyrox holds a copy of each module
```

Sources: ERA5, Copernicus Climate Change Service, through the open copies of Open-Meteo (CC BY 4.0) and Google; AEMET (gauges, heat); GHCN-Daily of NOAA (daily stations, public domain).
