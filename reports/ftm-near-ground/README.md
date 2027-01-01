# The weather near the ground

The fits and figures of chapter 2 of the methane series in plumax (`docs/methane/`): the wind and the heat that carry a plume, and how wrong a weather model's wind is.

| Page | Scripts | Bench in the browser |
|---|---|---|
| 2.1 The wind with height (`ftm_wind_profile.md`) | `fit_profile.py`, `draw_wind_profile.py`, `wind_profile.js` | `methane-wind-profile` |
| 2.2 Six letters and a lid (`ftm_six_letters.md`) | `fit_letters.py`, `draw_six_letters.py`, `six_letters.js` | `methane-six-letters` |
| 2.3 Which wind? (`ftm_which_wind.md`) | `fit_winds.py`, `draw_which_wind.py`, `which_wind.js` | `methane-which-wind` |

## The data

One year, 2024, by the hour, from open archives. `fetch_weather.py` writes `data/` and is not a stage: `data.dvc` holds what it wrote.

| File | What it is |
|---|---|
| `data/airport_<place>.npz` | The hourly reports of eleven airports: wind at 10 m, direction, clouds (NOAA Global Hourly) |
| `data/mast_<place>.npz` | Means of five minutes at eight masts: wind at 1.5 m, sunlight (US Climate Reference Network) |
| `data/balloons.npz` | The balloons of Norman, Oklahoma, twice a day, up to 5 km, by the minute they were let go (IGRA) |
| `data/era5.npz` | ERA5 at every place and hour: wind at 10 and 100 m, heat flux, mixing height, temperature, pressure, between the four cells around it |
| `data/hrrr.npz` | HRRR at the nearest cell: the analysis of every hour, and the forecast of the 12 UTC run for 17 to 20 UTC |

## What it says

- The wind at 10 m is 1.4 (warm ground) to 2.7 times (cold ground) that at 1.5 m. Monin and Obukhov's law with one fitted roughness says 1.6 to 2.5. At a second mast 2 km away it is off in strong sun (1.7 measured, 2.3 by the law) and far off at night: 6.7 measured, 3.8 by the law.
- The letter from sun and wind and the one from the Obukhov length agree in 47 % of 8,639 hours, and within one letter in 86 %.
- ERA5's mixing height is within a factor of two of the balloons in 86 % of the cases before sunset and in 66 % at sunrise. There the choice of the critical number changes the height by a factor of six.

| Around noon, against ten airports | ERA5 | HRRR, analysis | HRRR, 5 to 8 hours ahead |
|---|---|---|---|
| scatter, as a share of the mean wind | 36 % | 26 % | 39 % |
| correlation, mean over the airports | 0.83 | 0.91 | 0.78 |
| correlation, mean over eight masts that HRRR probably doesn't read | 0.78 | 0.82 | 0.78 |
| an 80 % bar of "30 %" holds, model below 3 m/s | 49 % | 57 % | 46 % |
| an 80 % bar of an unknown arrow holds, model below 3 m/s | 78 % | 79 % | 79 % |

The bars are fitted on nine airports and tried on the tenth, in turn. The airports are not independent of HRRR's analysis, which reads them, so its bar is a lower limit elsewhere; the forecast's is the safe one. HRRR's winds follow the lines of its Lambert map: `fit_winds.py` turns them to the north (3 to 4 degrees here).

| File | What it is |
|---|---|
| `weather.py` | Reads `data/`, and holds the law of the wind near the ground |
| `air.js` | What the figures share: curves against height, points over two axes |
| `fits/<name>.json` | Every number of a page |
| `html/<page>/<page>.mjs` | Every figure of a page in one module: what the page loads. Beside it, one HTML file a figure |

```bash
pixi run data-pull --recursive reports/ftm-near-ground
pixi run dvc repro reports/ftm-near-ground/dvc.yaml   # about a minute and a half
cp reports/ftm-near-ground/html/*/*.mjs ../plumax/docs/methane/figures/   # plumax holds a copy of each module
```

Sources: NOAA's Global Hourly archive, US Climate Reference Network, IGRA and HRRR (from the University of Utah's archive), all public; ERA5, by the Copernicus Climate Change Service, from NCAR's open copy.
