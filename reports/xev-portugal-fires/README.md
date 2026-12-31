# The forest fires of Portugal, on a map

The fits and figures of chapter 21 of the extremes series in pyrox: 21.1 "Thrown at random?" (`docs/xtreme/xev_randomness.md`), 21.2 "What the land says" (`xev_covariates.md`), 21.3 "A smooth surprise" (`xev_lgcp.md`) and 21.4 "Many fires, or big ones?" (`xev_burned.md`).

The record is that of the Portuguese forest service (ICNF), in the public-domain copy of Central de Dados: 45,382 forest fires of a hectare or more in the summers (June to September) of 2001 to 2015, with their place, alarm time and burned area. The land is 22,595 squares of 2 km, with people, trees, rough ground, height and crops in each.

## What came out

Ranges are 90 %, from whole squares of 50 km drawn again, unless we say otherwise.

**21.1, random or not.** In 2015 a fire has 28.3 others within 10 km. An even map gives 6.2, and a map of the 14 other summers 22.5, so 16 of the 22 neighbours too many are there because of the map. Pairs less than 1 km apart are 1.62 times as common as that map says. In made patterns without clumps, the test against an even map raises the alarm in 100 of 100 cases, and the one against the uneven map in 6.

**21.2, five features.** From the lowest tenth of the land to the highest, people make 13 times as many fires, and rough ground 6 times. Whole squares drawn again give ranges 6 to 12 times as long as the fit's own.

- On hidden summers the features gain 0.59 nats a fire over an even map, and the best map of past fires 0.90. The difference is 0.31 (0.07 to 0.46).
- In hidden squares of 50 and 100 km the map seems ahead, at 150 km the features, and none of the three is clear.

**21.3, a smooth field on top.** One summer, 1,747 fires, a mesh with 413 corners. The slope of people falls from 0.83 to 0.52 and that of rough ground from 0.87 to 0.37. Height and crops lose their sign.

- Over the features alone it gains 0.33 nats (0.14 to 0.49) on hidden fires, and 0.26 (-0.06 to 0.49) in hidden squares of 50 km. Over a smoothed map of the same fires it's a tie, 0.03 (-0.01 to 0.07).
- Of the 20 km squares with 2 or more fires expected, 85 of 94 are inside their range, and 82 of 126 with the features alone.
- INLA and NUTS agree on slopes and dials. INLA's log rate is 0.10 too high on average, mostly where fires are few.
- The range of the field doesn't settle on finer meshes: 73, 45, 31, 24, 23 and 16 km, with corners 20, 12, 8, 6, 5 and 4 km apart. Single crowded cells can do that. In made summers with a true range of 60 km, the same fit gives back 57 to 71 km on a mesh of 6 km if the field is all there is, and 22 to 37 km if some cells are crowded.
- With a number of its own for each cell (negative binomial counts) the range comes to rest at 46 km (33 to 65): 84, 60, 49 and 46 with corners 20, 12, 8 and 6 km apart, and 68 to 75 km on every mesh for the made summer. With each place counted once it's 38, 39 and 35 km on the three finest.
- On hidden fires the finer meshes score no better: 0.90, 0.91, 0.91, and 0.85 with corners 5 km apart.

**21.4, burned area.** 269 of the 45,382 fires carry half of the burned area. 30 % of the fires pass 10 ha where the fewest people live, and 8 % where the most do. The features gain 0.010 nats (0.005 to 0.019) on whether a fire passes 10 ha, and nothing sure on its size after that. One law for all summers has 6 of 15 sums inside its range, and a law for each summer 13.

## Files

| File | What it is |
|---|---|
| `fetch_fires.py` → `data/` | The fires, the squares with their features, and the border. Run by hand; DVC keeps the result |
| `fires.py` | The land in squares, maps of past fires, the features, and the log-linear fit |
| `fit_randomness.py` → `fits/randomness.json` | 21.1: K, L and g against an even map and the map of the other summers, and patterns with a known recipe. Eight minutes |
| `fit_covariates.py` → `fits/covariates.*` | 21.2: the rate from five features, scored on hidden summers and hidden squares against maps of past fires |
| `cox.py` | The mesh, and the log-Gaussian Cox process in pyrox-lgm |
| `fit_lgcp.py` → `fits/lgcp.*` | 21.3: the fit by INLA, to the whole summer and with half of the fires or a fifth of the land hidden. A quarter of an hour on four cores |
| `fit_lgcp_nuts.py` → `fits/lgcp_nuts.*` | 21.3: the same model by NUTS, on two meshes |
| `fit_lgcp_reach.py` → `fits/lgcp_reach.json` | 21.3: the range of the field on meshes with corners from 20 to 4 km apart, for the fires, for each place once, for half of the fires, and for made summers with a known range. An hour, and 12 GB of memory |
| `fit_lgcp_own.py` → `fits/lgcp_own.json` | 21.3: NUTS with a number of its own for each cell, on finer and finer meshes. An hour |
| `fit_marks.py` → `fits/marks.*` | 21.4: laws for the burned area, with and without the features |
| `maps.py`, `land.js` | What the figures share |
| `draw_*.py`, `*.js` → `html/` | The figures of each page |

Run it from the root of the repository: `pixi run dvc repro reports/xev-portugal-fires/dvc.yaml`. The settings are in `configs/reports/xev-portugal-fires.yaml`.
