# Around the planet

The model, the fits and the figures of chapter 32 of the methane series in plumax (`docs/methane/`): a gas carried around the globe by the winds of 2019, what lifts it, what burns it, where it comes from, and how it looks to a satellite, a station and a plane.

| Page | Scripts | Bench in the browser |
|---|---|---|
| 32.1 Carry a gas on a sphere (`ftm_globe.md`) | `fit_globe.py`, `draw_globe.py`, `globe.js` | `methane-around-the-planet` |
| 32.2 Up and over (`ftm_up_and_over.md`) | `fit_up.py`, `draw_up_and_over.py`, `up_and_over.js` | `methane-up-and-over` |
| 32.3 Burn it (`ftm_burn.md`) | `fit_burn.py`, `draw_burn.py`, `burn.js` | `methane-burn` |
| 32.4 Emission maps (`ftm_emission_maps.md`) | `fit_emission_maps.py`, `draw_emission_maps.py`, `emission_maps.js` | `methane-emission-maps` |
| 32.5 What the model should see (`ftm_what_it_sees.md`) | `fit_seen.py`, `draw_what_it_sees.py`, `what_it_sees.js` | `methane-what-it-sees` |

## The model

`air.py` carries any number of gases at once in JAX, on 46 rows, 72 columns and 29 layers. The flows of a day are its mean air flows. `mend` pushes them until every column adds up with its weight, and `carry` then takes a day in 48 steps: van Leer's limited slopes around, north and up, storms, mixing near the ground, sources and losses. A gas takes about 0.2 s a day on four cores with 32 bits, and 0.4 with 64.

`run_gases.py <group>` makes the long runs that the pages share, as the groups in `configs/reports/ftm-around-the-planet.yaml` say. Every year of them has the winds of 2019. Any change to `air.py`, `burn.py`, `planet.py` or that section makes all of them run again.

## The data

All of it is in `data/` (DVC, `data.dvc`), written by `fetch_winds.py`, `fetch_maps.py` and `fetch_marks.py`, which aren't stages. The address of each source is in the configuration.

| File | What it holds | Source |
|---|---|---|
| `winds.npz` | each day of 2019: air through the walls, weight, storms, mixing, warmth, heights, the tropopause | MERRA-2, NASA GMAO, on the 4 by 5 degree grid of the GEOS-Chem project |
| `winds_by_parts.npz` | the same air every three hours for eleven days of July | the same |
| `maps.npz` | sources by month: EDGAR 8, GFEI 3, GRPI, nine models of WetCHARTs, LPJ-EOSIM, GFED 4, CAMS termites, seeps, ResME reservoirs; soils (MeMo), OH, the loss above the weather, the first air, and the pattern of SF₆ | the GEOS-Chem project's open bucket |
| `pixels.json` | the strongest pixels of five EDGAR files, before they are added up | EDGAR 8, the same bucket |
| `stations.csv` | monthly flasks of methane and SF₆ | NOAA GML, CC0 |
| `plane.csv` | methane of HIPPO, 2009 to 2011 | NOAA GML |
| `age.csv` | the age of the air by balloon and plane | Garny and others (2024), CC BY 4.0 |
| `satellite.npz` | TROPOMI corrected with GOSAT, a mean for each box and day of 2019, with its averaging kernel | Balasus and others (2023); contains modified Copernicus Sentinel data [2019] |
| `coast.json` | coasts | Natural Earth, public domain |

## What it says

- Winds as they come make an even gas wrong by 81 ppb in a day. A push of 0.23 m/s mends that.
- With storms 43 % of a July puff from Texas is above 6 km after five days, and 1 % without. Read near the ground, north and south mix in 1.36 years, 1.45 without storms and 3.7 without the mixing near the ground. The air of the stratosphere is more than three times too young.
- Methane lives 9.1 years. South of 20° S its season is made by OH: the full model misses it by 2.8 ppb at the median station, a steady fire by 12.6. Between 20 and 50° N no run beats saying that there's no season.
- EDGAR 8 has one pixel in India with 8.2 Tg of methane from cattle a year, and three more with 2 to 6. TROPOMI sees a third of the first box's excess, and next to nothing in Brazil.
- Another map of a source changes the pattern between 46 stations by 0.6 (rice) to 7 ppb (wetlands), and the model misses it by 10. Four more stations next to big sources are missed by 60 to 80.
- Our stratosphere near the poles holds too much methane. TROPOMI, the plane and the age of the air say so. It makes 41 ppb of misfit at 70° N, and 19 are left once the satellite's guess replaces the top of the model.

## The files

| File | What it is |
|---|---|
| `air.py` | The model |
| `burn.py` | OH, and what it does to methane |
| `planet.py`, `world.js`, `drawing.py` | What the scripts and the figures share |
| `fits/<name>.json` | Every number of a page; `fits/<group>.npz` holds the last year of a long run |
| `html/<page>/<page>.mjs` | Every figure of a page in one module: what the page loads. Beside it, one HTML file a figure |

```bash
pixi run data-pull --recursive reports/ftm-around-the-planet
pixi run dvc repro reports/ftm-around-the-planet/dvc.yaml   # about three hours, ten minutes of it without the long runs
cp reports/ftm-around-the-planet/html/*/*.mjs ../plumax/docs/methane/figures/   # plumax holds a copy of each module
```
