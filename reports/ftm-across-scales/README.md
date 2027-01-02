# Across the scales

The fits and the figures of chapter 30 of the methane series in plumax (`docs/methane/`): one field of emission seen by a point imager, an area mapper and a global mapper, and how to go from one scale to another, in space and in time.

| Page | Scripts | Bench in the browser |
|---|---|---|
| 30.1 Three kinds of satellite (`ftm_three_eyes.md`) | `fit_views.py`, `draw_three_eyes.py` | `methane-three-eyes` |
| 30.2 Going up (`ftm_going_up.md`) | `fit_up.py`, `draw_going_up.py` | `methane-going-up` |
| 30.3 Going down (`ftm_going_down.md`) | `fit_down.py`, `draw_going_down.py` | `methane-going-down` |
| 30.4 All at once (`ftm_all_at_once.md`) | `fit_joint.py`, `draw_all_at_once.py` | `methane-all-at-once` |
| 30.5 A plume in a grid cell (`ftm_plume_in_a_cell.md`) | `fit_nested.py`, `draw_plume_in_a_cell.py` | `methane-plume-in-a-cell` |
| 30.6 Snapshot, day, year (`ftm_snapshot_to_year.md`) | `fit_year.py`, `draw_snapshot_to_year.py` | `methane-snapshot-to-year` |
| 30.7 To the world (`ftm_to_the_world.md`) | `fit_world.py`, `draw_to_the_world.py` | `methane-to-the-world` |

`field.py` holds the box, its squares and the made fields, `views.py` what each satellite sees of a field.

## The data

`data/` (DVC, `data.dvc`) has four small files. The scripts that made them aren't stages: they read files that were downloaded by hand.

| File | What it holds | Made by |
|---|---|---|
| `methanesat.npz` | six maps of MethaneSAT over the Permian, cut to the box (Bushey and others, CC BY 4.0) | `fetch_maps.py` |
| `regions.csv`, `flares.csv` | oil and gas methane of ten US basins and 18 countries by TROPOMI, sites and flares (Conrad, CC BY 4.0; OGIM v3.1) | `fetch_world.py` |
| `countries.csv` | gas and oil made by each country (Our World in Data, CC BY 4.0) | `fetch_world.py` |

The rest is borrowed: the plane, the sites, the winds and TROPOMI's fit from `ftm-basin-total`, Tanager-1's looks from `ftm-planet-plumes`, and the gas site by the minute from `ftm-memory`.

Contains modified Copernicus Sentinel-5P data of 2024, processed by SRON, and ERA5 data of the Copernicus Climate Change Service.

## What it says

- On made fields, all satellites at once with an offset each give the total to 14 %, where each of them alone gives it to 18 to 23 %. Without the offsets the 90 % range holds the truth in 65 % of the fields.
- The real box has 55 t/h (30 to 80). To agree, Tanager-1 has to read 2.4 times the joint map's large leaks, MethaneSAT 0.26 times and TROPOMI 0.79 times its gas.
- Within a square of 28 km, a map of sites places the gas no better than no map at all. Finds of other days do.
- Hand a puff to the grid when it's as wide as a cell.
- One picture of 1,000 sites is worth years of looks at one, if the sites don't have bad seasons together.
- The world's oil and gas: 52 Mt a year (37 to 111), 25 of it seen from space.
