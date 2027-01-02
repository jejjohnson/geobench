# Capstones

The fits and figures of chapter 35 of the methane series in plumax (`docs/methane/`): the whole chain of the series on real cases, each with one number and one error bar.

| Page | Scripts | Bench in the browser |
|---|---|---|
| 35.1 One scene (`ftm_one_scene.md`) | `fit_scene.py`, `draw_one_scene.py`, `one_scene.js` | `methane-one-scene` |
| 35.2 One facility, one year (`ftm_one_year.md`) | `look_landsat.py`, `fit_year.py`, `exam_year.py`, `fit_wide.py`, `draw_one_year.py`, `one_year.js` | `methane-one-year` |
| 35.3 One basin (`ftm_one_basin.md`) | `fit_basin.py`, `draw_one_basin.py`, `one_basin.js` | `methane-one-basin` |
| 35.4 One planet, one year (`ftm_one_planet.md`) | `fit_one_planet.py`, `draw_one_planet.py`, `one_planet.js` | `methane-one-planet` |
| 35.5 Blind test (`ftm_blind_test.md`) | `answer_scene.py`, `fit_meter.py`, `draw_blind_test.py`, `blind_test.js` | `methane-blind-test` |

## How it fits together

`opened.py` opens a scene of Tanager-1 that no chapter has looked at, and `chain.py` takes it from light to a rate: the filter of chapters 12 and 13, the test for methane of chapter 18, the outline and the effective wind of chapter 19, and leaks that are put into the same scene to say how wrong each link is. `fit_scene.py` (35.1) and `answer_scene.py` (35.5) use the same chain with the same settings.

`year.py` (35.2) holds a hidden chain of days, off or on at one of 48 rates, that reads the looks of chapter 26's detector. `fit_wide.py` turns TROPOMI's days into the wind with the code of chapter 34.

`basin.py` (35.3) turns each record of chapters 29 and 30 over a square of 40 km into one total with its errors (chance, the instrument's own, and the season, which instruments share when they look in the same quarter), and `combine` puts them into one sum on a grid. How far each instrument is off, and how often one is broken, are our guesses: they're in the settings, and `fit_basin.py` tries others.

`versions.py` (35.4) runs the closed inversion of chapter 33 in 108 versions. Sums over the readings are made once for each instrument, so a version, or a hidden station, costs a few small matrices.

## The blind answer

`fits/answer.json` was written before anyone here looked at the meter's results. Its SHA-256 is `b3ea58b85ec3f3a245ce78697185c4003886710728b9136762a9792cfebe2ec1`, and [commit d5f390eb](https://github.com/jejjohnson/geobench/commit/d5f390eb712ce5e8d66ae2ed0396e0dc5066a8c2) holds its first half and the code of that hour. Running the stage again gives the same file. **Don't change what moves this number**: no setting or code of `chain`, `opened`, `fit_scene` or `answer_scene`, and nothing they read from chapters 2, 12, 13, 18 and 19 (the stage `answer_scene` in `dvc.yaml` lists it all). `tests/tutorials/test_capstones.py` fails if the file changes.

## The data

`data/` (DVC, `data.dvc`) is written by the `fetch_*.py`, which aren't stages.

| File | What it holds | Source |
|---|---|---|
| `midland.npz`, `casa_grande.npz` | two scenes, 2,110 to 2,390 nm | Planet, Tanager open data, CC BY 4.0 |
| `weather.npz`, `meter_winds.json` | winds of HRRR around the pictures, and airports | NOAA |
| `well_weather.npz` | a year of ERA5 at the well, and the airport 27 km away | Copernicus Climate Change Service (NCAR's copy); NOAA |
| `landsat.npz`, `landsat.json` | Landsat 8 over the well | U.S. Geological Survey (Google's copy) |
| `wide.npz` | TROPOMI around the well, July 2019 to December 2020 | contains modified Copernicus Sentinel data [2019, 2020] |
| `catalogue.json` | the published plumes in the scene of 35.1, read after the answer | Carbon Mapper |
| `claims.csv` | what satellite teams said, and the meter | Stanford's tests of 2021 (Sherwin and others 2023) and 2022 (Sherwin and others 2024) |

## What it says

Ranges hold 90 %.

- **35.1** One leak near Midland lets out 690 kg/h (330 to 1,190). The wind makes the largest part of the bar, the step from light to gas the smallest. The bars hold 90 % of 730 planted leaks (72 % below 150 kg/h); with the wind taken as exact, 61 %.
- **35.2** A well in Algeria let go 41 kt in a year (32 to 53). Its 122 looks alone say 38 to 43: what all looks share is most of the error. TROPOMI can't tell the well from the field.
- **35.3** A square of 40 km in the Permian lets out 20 t/h (13 to 31), 0.8 % of the gas that it makes. Bars that take each instrument at its word hold 36 % of 96 made squares, ours 96 %. MethaneSAT reads less than all others foretell.
- **35.4** One version of the inversion says 580 Tg for 2019 (573 to 588), all 108 say 464 to 587, and the 65 that methyl chloroform allows say 570 (533 to 589), or 551 (526 to 576) without the versions that are sure of OH. Ranges of one version hold 55 % of hidden stations, those of all versions 71 %.
- **35.5** 90 % bars of satellite teams held the meter in 93 % of the cases in 2021 (84 % with a team that gave brackets) and in 62 % in 2022. Our own bars for Sentinel-2 hold all nine passes, but all nine middles are too low, and the bars are too long to be of use.

```bash
pixi run data-pull --recursive reports/ftm-capstones
pixi run dvc repro -s reports/ftm-capstones/dvc.yaml:fit_scene   # one stage; each takes some minutes at most, exam_year a quarter of an hour
cp reports/ftm-capstones/html/*/*.mjs ../plumax/docs/methane/figures/   # plumax holds a copy of each module
```
