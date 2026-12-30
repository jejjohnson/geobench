# The forest fires of Portugal, on a map

The fits and figures of chapter 21 of the extremes series in pyrox: 21.1 "Thrown at random?" (`docs/xtreme/xev_randomness.md`), 21.2 "What the land says" (`xev_covariates.md`), 21.3 "A smooth surprise" (`xev_lgcp.md`) and 21.4 "Many fires, or big ones?" (`xev_burned.md`).

The record is that of the Portuguese forest service (ICNF), in the public-domain copy of Central de Dados: 45,382 forest fires of a hectare or more in the summers (June to September) of 2001 to 2015, with their place, alarm time and burned area. The land is 22,595 squares of 2 km, with people, trees, rough ground, height and crops in each.

## What came out

Ranges are 90 %, from whole squares of 50 km drawn again.

OUTCOME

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
| `fit_marks.py` → `fits/marks.*` | 21.4: laws for the burned area, with and without the features |
| `maps.py`, `land.js` | What the figures share |
| `draw_*.py`, `*.js` → `html/` | The figures of each page |

Run it from the root of the repository: `pixi run dvc repro reports/xev-portugal-fires/dvc.yaml`. The settings are in `configs/reports/xev-portugal-fires.yaml`.
