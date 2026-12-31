# Aftershocks in space and time

The fits and figures of two pages of chapter 22 of the extremes series in pyrox: 22.3 "ETAS: when and where the next quakes come" (`docs/xtreme/xev_etas.md`) and 22.4 "Residuals in space and time" (`xev_space_residuals.md`).

The record is the catalogue of Central Italy of chapter 16 (`../xev-central-italy/data/quakes.csv`), with places: 1,019 quakes of magnitude 3 or more in a window of 75 by 110 km, from 15 August 2016 to 15 August 2017. Norcia gets the magnitude 6.5 of other catalogues in place of 6.1, as in chapter 18.

## What came out

Ranges are 90 %.

**22.3, ETAS.** Each model is fitted to the first 62 days (201 quakes) and scored on the ten months after them (818 quakes), with the rate updated after each quake. The gain is over a rate that is the same everywhere and always, in nats a quake.

| Model | When | Where | Total |
|---|--:|--:|--:|
| exponential in time, normal cloud, no magnitudes | 2.05 | 1.90 | 3.95 |
| and Omori's law | 2.47 | 2.16 | 4.63 |
| and a cloud with a long tail | 2.46 | 2.46 | 4.93 |
| and children by magnitude | 2.59 | 2.40 | 4.99 |
| and a cloud by magnitude: ETAS | 2.65 | 2.43 | 5.08 |
| a map of all quakes so far, for the where only | | 1.81 | |

- A quake has 0.84 children (0.79 to 0.90) within a year on average: 0.3 at magnitude 3, and 155 at 6.5.
- Forecasts of seven days without updates have the count in their range in 35 of 43 weeks. The ten likeliest of 330 cells catch 25 % of the quakes, those of the week before 24 %.
- They expect 16 weeks with a magnitude 4 or more, and 9 came. For magnitude 5 it is 2.4 and 3. The chance of a magnitude 5 within seven days was 3 % before Visso, 22 % on the day before Norcia and 93 % after it.
- Ten hours after Amatrice a fit gives 780 quakes or more for the next seven days, and one draw in six runs away (over 20,000), the numbers of the whole year 63 to 714, and 64 came.
- Half of the hidden quakes have a parent younger than six hours, and for 74 % the parent came after their week began.
- With the catalogue's magnitude for Norcia, a hidden quake loses 0.05 nats.

**22.4, residuals.** The nine quakes of magnitude 5 or more are given. The limits come from 200 made years of the model, each fitted again.

| χ² | round clouds | made years | long clouds | made years |
|---|--:|--:|--:|--:|
| map, 330 cells | 209 | 133 to 192 | 229 | 128 to 185 |
| map, 55 cells | 93 | 30 to 54 | 75 | 27 to 53 |
| year, 12 parts | 21 | 5 to 17 | 16 | 4 to 17 |
| direction from the parent, 12 parts | 44 | 3 to 11 | 6 | 3 to 11 |
| distance from the parent, 7 rings | 5 | 1 to 7 | 5 | 1 to 7 |

- The limit of the textbook for the fine map is 365, so it lets the round clouds pass.
- Clouds twice as long as wide, 16° west of north, gain 75 nats on the year and 0.04 nats a hidden quake. The map keeps a patch east of Visso that no model here explains.
- On made years with a known mistake the direction finds long clouds in 100 % of the years and the distance finds a missing tail in 100 %. The fine map finds them in 22 and 32 %. Quakes that are missing after the large ones are found in 25 % at most.

## Files

| File | What it is |
|---|---|
| `etas.py` | The quakes, the rate of each model, the fit, and made records |
| `past_map.py` | The rival for the where: a map of all quakes so far |
| `fit_etas.py` → `fits/etas.json` | 22.3: the five models, the ranges of the numbers, and the families |
| `fit_forecast.py` → `fits/forecast.json` | 22.3: seven days ahead, for 43 weeks and seven moments |
| `residuals.py` | Came minus expected, by cell, part of the year, direction and distance |
| `fit_residuals.py` → `fits/residuals.json` | 22.4: the residuals of two models and of their made years. Twenty minutes |
| `fit_residuals_study.py` → `fits/residuals_study.json` | 22.4: which view finds which mistake. Twenty minutes |
| `draw_*.py`, `*.js` → `html/` | The figures of each page |
| `check_etas.py` | The numbers by another way. Run by hand |

Run it from the root of the repository: `pixi run dvc repro reports/xev-italy-aftershocks/dvc.yaml`. The settings are in `configs/reports/xev-italy-aftershocks.yaml`.
