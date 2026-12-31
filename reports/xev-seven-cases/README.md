# Whole cases

The fits and figures of chapter 24 of the extremes series in pyrox (`docs/xtreme/`), in which every page answers one question from the news with the methods of several chapters. Each page has its own fit, its own script to draw and its own drawing code.

| Page | Scripts | Bench in the browser |
|---|---|---|
| 24.1 Iberia, July 2022 (`xev_july_2022.md`) | `fit_july.py`, `draw_july.py`, `july_2022.js` | `iberia-july-2022` |
| 24.2 Valencia, October 2024 (`xev_valencia_rain.md`) | `fit_rain.py`, `draw_rain.py`, `valencia_rain.js` | `valencia-october-2024` |
| 24.3 Mediterranean marine heatwaves under warming (`xev_marine_heatwaves.md`) | `fit_sea.py`, `draw_sea.py`, `marine_heatwaves.js` | `mediterranean-marine-heatwaves` |
| 24.4 Winter storms and the NAO (`xev_winter_storms.md`) | `fit_storms.py`, `draw_storms.py`, `winter_storms.js` | `north-sea-winter-storms` |
| 24.5 An aftershock forecast with ETAS (`xev_aftershock_forecast.md`) | `fit_law.py`, `fit_aftershocks.py`, `check_aftershocks.py`, `draw_aftershocks.py`, `aftershock_forecast.js` | `central-italy-first-hours` |
| 24.6 A methane source: on, off, and seen or not (`xev_methane_source.md`) | `fit_leak.py`, `check_leak.py`, `draw_leak.py`, `methane_source.js` | `permian-one-source` |

## What it says

**24.1 Iberia, July 2022**

- **Once in 41 years in the climate of 2022** (14 to 227) for the hottest week over all of Iberia, and 3.4 °C hotter than before the warming (2.6 to 4.1).
- **Other definitions say 5 to 51 years.** The best definition of each year makes 33 of 76 years look like once in 10 or rarer; with the choice counted in it's 4.

**24.2 Valencia, October 2024**

- **The return period has no usable value**: fifteen reasonable fits say 19,000 to 7.7 million years. The same fits put the 100-year level between 195 and 241 mm.
- **On made records** a storm that is the reason for the study makes such storms look 3.2 times too common. Left out, or with the reason told, it's 1.4.

**24.3 Marine heatwaves**

- **The number has a top**: the same weather gives 1.4 heatwaves a year in the old sea, 5.9 at +0.7 °C and 0.4 at +2 °C.
- **Told in 2003**, for 2004 to 2025: a rate that follows the globe expects 369 heatwaves, the shifted weather 92, and 74 came.

**24.4 Winter storms and the NAO**

- **One unit of the NAO brings 1.48 times the gales** (1.37 to 1.60), and 1.03 times the lows (0.98 to 1.08).
- **On hidden winters** the number gains 35 nats and the size 2. A forecast from November is worth 5 of the 33 nats that the index itself knows.

**24.5 An aftershock forecast**

- **One hour after Amatrice** 95 % of the futures of a plain fit run away. If the model knows that every family of quakes ends, it says 93 quakes of 3 or more in seven days (29 to 985), and 114 came.
- **In 18 forecasts after three shocks** what came lies in the 90 % range 7 times for the plain fit, 9 times if families end, and 18 times if the missed quakes are counted, too. The five after Visso are all far too low, since Norcia followed: 18 of 23 with them.
- **Numbers borrowed from older sequences** make the range after Amatrice a bit shorter (a factor of 6.5 from end to end, against 8.4), and change little later. On 100 made sequences they matter most: 92 inside with all three, 70 without them, 43 if the list is trusted, too.
- **The chance of a 6 or more** within a week was 0.5 % on the midnight before Norcia (6.5), five times that of the week before.

**24.6 A methane source**

- **497 sources gave off 23,300 t in 17 days** (21,400 to 25,400); the mean rate times the share of looks says 33,800 t.
- **On made basins** the histories give 1.01 times the truth and the simple sum 1.57. On hidden flights it's 1.21 and 1.45.

| File | What it is |
|---|---|
| `fetch_sea.py`, `fetch_wind.py`, `fetch_rain.py` | Read OISST, ERA5 and AEMET's table and write `data/`. Not stages: `data.dvc` holds what they wrote |
| `cases.py` | Ranges, and the fits as files |
| `sea.py` | The sea day by day, its line, and spells above it |
| `leak.py` | Histories of a source that agree with its looks, on the chain of chapter 20 |
| `aftershocks.py` | ETAS in time, what a network misses, the numbers of older sequences, and made quakes |
| `panels.py`, `panels.js` | What the figures of the pages share |
| `fits/<name>.json` | Every number of a page |
| `html/<page>/<page>.mjs` | Every figure of a page in one module: what the page loads. Beside it, one HTML file a figure |

```bash
pixi run data-pull --recursive reports/xev-seven-cases reports/xev-iberia-space-maxima reports/xev-iberia-cube reports/xev-iberia-drivers reports/xev-nao-storm-counts reports/xev-central-italy data/raw/permian_looks
pixi run dvc repro reports/xev-seven-cases/dvc.yaml
cp reports/xev-seven-cases/html/*/*.mjs ../pyrox/docs/xtreme/figures/   # pyrox holds a copy of each module
```

Sources: E-OBS 34.0e (ECA&D, for research and education that isn't commercial); AEMET (gauges); OISST 2.1 and NOAAGlobalTemp (NOAA); ERA5, Copernicus Climate Change Service, through the open copy of Open-Meteo (CC BY 4.0); the NAO of NOAA's Climate Prediction Center; tracks of lows by Li (2026); the quakes of Tan, Waldhauser and Ellsworth (2021), and the numbers of Lolli and Gasperini (2003); the looks and plumes of Cusworth and others (2026, CC BY 4.0).
