# The total of a basin

The fits and the figures of chapter 29 of the methane series in plumax (`docs/methane/`): how much methane the New Mexico part of the Permian lets go, by a plane, by a satellite with wide pixels, and by the official list.

| Page | Scripts | Bench in the browser |
|---|---|---|
| 29.1 Seen, missed and diffuse (`ftm_seen_missed_diffuse.md`) | `fit_account.py`, `draw_seen_missed_diffuse.py` | `methane-seen-missed-diffuse` |
| 29.2 Annual totals from snapshots (`ftm_annual_totals.md`) | `fit_snapshots.py`, `draw_annual_totals.py` | `methane-annual-totals` |
| 29.3 Wide pixels (`ftm_wide_pixels.md`) | `fit_worlds.py`, `fit_wide.py`, `draw_wide_pixels.py` | `methane-wide-pixels` |
| 29.4 Bottom-up and top-down (`ftm_bottom_up_top_down.md`) | `fit_compare.py`, `draw_bottom_up_top_down.py` | `methane-bottom-up-top-down` |

## The data

All of it is in `data/` (DVC, `data.dvc`). The scripts that made it aren't stages: they read large archives, a catalogue that grows each day, or files that were downloaded by hand.

| File | What it holds | Made by |
|---|---|---|
| `tropomi.npz` | every reading of 2024 within some 400 km of the basin, 462 looks | `fetch_tropomi.py` |
| `winds.npz`, `layers.npz` | hourly winds of ERA5 near the ground; the winds of all layers on 24 days | `fetch_winds.py` |
| `flights.json` | the strips and plumes of six campaigns of a plane, 2019 to 2024 | `fetch_flights.py` |
| `ground.npz` | wells and the gas they make, stations and plants (OGIM v3.1); 500 estimates of the sites below and above each size (Williams and others); the EPA's list on a map | `fetch_ground.py` |
| `weekly.csv` | published weekly fits of TROPOMI (Cusworth and others) for the same rectangle | `fetch_ground.py` |

The catalogue has only the bounds of the strips before 2024. They are drawn again, 3 km wide, and 97 % of the plumes lie in the strip they came from.

Contains modified Copernicus Sentinel-5P data of 2024, processed by SRON, and ERA5 data of the Copernicus Climate Change Service.

## What it says

- New Mexico's part lets go 151 t/h (123 to 192) in spring 2024: 81 seen by the plane above 100 kg/h, 20 missed, 49 from smaller sites, 1.3 from cows and landfills. The wind that all plumes share moves it most.
- Six campaigns over the same 1,700 km2 say 12 to 29 t/h. Beyond the chance of the days, the basin moves by a spread of 0.40 in the logarithm: a year is 0.44 to 2.25 times one snapshot.
- TROPOMI weighs the whole Permian at 383 t/h (301 to 491) and New Mexico's part at 55 (42 to 76) for 2024. The fit alone says 326 and 45: on made basins it returns only 0.83 and 0.79 of the truth, because winds are wrong.
- The EPA's list has 22 t/h for 2020, 39 with the gas output of 2024. The leaks that the plane saw are already twice that. The numbers from the sky say 117 t/h together (62 to 200).

Our own guesses are marked in `configs/reports/ftm-basin-total.yaml`: how wrong the winds are, and that 80 % of the gas is methane.

## The files

| File | What it is |
|---|---|
| `wide.py` | TROPOMI in cells, the wind, where the air came from, and the fit of a map |
| `flights.py` | The plane's strips, how often each place was seen, and the chance to see a leak (from `xev-permian-looks`) |
| `basin.js`, `drawing.py` | What the figures share |
| `fits/<name>.json` | Every number of a page |
| `html/<page>/<page>.mjs` | Every figure of a page in one module: what the page loads. Beside it, one HTML file a figure |

```bash
pixi run data-pull --recursive reports/ftm-basin-total reports/xev-permian-looks
pixi run dvc repro reports/ftm-basin-total/dvc.yaml   # some minutes on four cores
cp reports/ftm-basin-total/html/*/*.mjs ../plumax/docs/methane/figures/   # plumax holds a copy of each module
```
