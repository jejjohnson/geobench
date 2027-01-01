# Mass balance

The fits and figures of chapter 19 of the methane series in plumax (`docs/methane/`): how a map of gas becomes a leak in kg/h, and how wrong that can be.

| Page | Scripts | Bench in the browser |
|---|---|---|
| 19.1 What the mask costs (`ftm_mask_cost.md`) | `fit_mask.py`, `draw_mask_cost.py`, `mask_cost.js` | `methane-mask-cost` |
| 19.2 Mass over time (`ftm_mass_enhancement.md`) | `fit_mass.py`, `draw_mass_enhancement.py`, `mass_enhancement.js` | `methane-mass-enhancement` |
| 19.3 Lines across the plume (`ftm_flux_lines.md`) | `fit_lines.py`, `draw_flux_lines.py`, `flux_lines.js` | `methane-flux-lines` |
| 19.4 The effective wind (`ftm_effective_wind.md`) | `fit_wind.py`, `draw_effective_wind.py`, `effective_wind.js` | `methane-effective-wind` |
| 19.5 Cut, torn and shared plumes (`ftm_broken_plumes.md`) | `fit_cut.py`, `draw_broken_plumes.py`, `broken_plumes.js` | `methane-broken-plumes` |

## The truth, and the ground

`make_plumes.py` simulates 400 leaks, each in a world of its own (wind, depth of the mixed layer, strength of its eddies), and 24 in the world of the compressor station, with `geobench.worlds.referees.eddy_plume`: puffs of gas in eddies without divergence, under a wind that grows with height. The eddies are waves with random phases and not a solution of the equations of motion, so this stands in for a large-eddy simulation and doesn't replace one.

`make_desert.py` reads the Syrian scene of chapter 12 with the filter of chapter 13. The gas is added to that map through the curve that says what the filter reads of it, as if the filter had learned from ground without the plume.

The effective winds are fitted on every second of the 400 plumes and tested on the others. Both halves come from the same simulation, so the test checks the budget and not the simulation.

## What it says

| Length | Leak over truth, wind at 10 m | Its effective wind | Leak over truth, with that wind (8 of 10) | Cut at 1 km |
|---|---|---|---|---|
| square root of the area | 2.57 | 0.23 U10 + 0.52 | 1.01 (0.69 to 1.31) | 0.69 |
| longest way across | 0.89 | 0.92 U10 + 0.47 | 0.96 (0.81 to 1.28) | 0.91 |
| circle around the leak, 2.5 km at most | 0.97 | 0.90 U10 + 0.27 | 0.95 (0.79 to 1.33) | 0.96 |

| File | What it is |
|---|---|
| `fetch_wind.py` | Writes `data/wind.json`: ERA5 above the scene, from Google's open copy. Not a stage: `data.dvc` holds what it wrote. It needs `uv run --with numcodecs` |
| `balance.py` | The ground (`Ground`), the plumes (`Plumes`), the mask, the three lengths, the calibration |
| `mass.js` | What the figures share: a picture with lines over it, and points with a pointer |
| `fits/<name>.json` | Every number of a page |
| `html/<page>/<page>.mjs` | Every figure of a page in one module: what the page loads. Beside it, one HTML file a figure |

```bash
pixi run data-pull --recursive reports/ftm-mass-balance reports/ftm-matched-filter reports/ftm-full-light reports/ftm-learned-detectors/ground.dvc
pixi run dvc repro reports/ftm-mass-balance/dvc.yaml   # about four minutes on four cores
cp reports/ftm-mass-balance/html/*/*.mjs ../plumax/docs/methane/figures/   # plumax holds a copy of each module
```

Sources: Tanager-1 core imagery, © Planet Labs PBC, CC BY 4.0, cut and stored as the filter's reading here; the plumes, outlines, winds and rates that come with it, by Carbon Mapper; ERA5, by the Copernicus Climate Change Service; and the sources of `reports/ftm-full-light` for the light model.
