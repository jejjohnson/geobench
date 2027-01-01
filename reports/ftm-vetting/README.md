# Plume vetting

The fits and figures of chapter 18 of the methane series in plumax (`docs/methane/`): what a matched filter finds that isn't a plume, and the tests that tell.

| Page | Scripts | Ground | Bench in the browser |
|---|---|---|---|
| 18.1 What fools a filter (`ftm_fools.md`) | `fit_fools.py`, `draw_fools.py`, `fools.js` | Syria, Buenos Aires, Flevoland | `methane-fools` |
| 18.2 Seeds and a pool (`ftm_seeds.md`) | `fit_seeds.py`, `draw_seeds.py`, `seeds.js` | Syria | `methane-seeds` |
| 18.3 The absorption-shape test (`ftm_ratio.md`) | `fit_zoo.py`, `fit_ratio.py`, `draw_ratio.py`, `ratio.js` | the three scenes | `methane-ratio` |
| 18.4 The scene null (`ftm_null.md`) | `fit_zoo.py`, `fit_null.py`, `draw_null.py`, `null.js` | the three scenes | `methane-null` |
| 18.5 The shape of the outline (`ftm_shape.md`) | `masks.py`, `fit_shape.py`, `draw_shape.py`, `shape.js` | 13 scenes | `methane-shape` |
| 18.6 The wind (`ftm_wind.md`) | `fetch_wind.py`, `masks.py`, `fit_wind.py`, `draw_wind.py`, `wind.js` | Syria, Pakistan, Siberia | `methane-wind` |
| 18.7 The connected-area score (`ftm_area.md`) | `masks.py`, `fit_area.py`, `draw_area.py`, `area.js` | 23 scenes | `methane-area` |
| 18.8 A classifier (`ftm_forest.md`) | `masks.py`, `fit_forest.py`, `fit_trees.py`, `draw_forest.py`, `forest.js` | learned on 16 scenes, tested on 7 | `methane-forest` |
| 18.9 The decision (`ftm_decide.md`) | `fit_zoo.py`, `fit_decide.py`, `draw_decide.py`, `decide.js` | the three scenes | `methane-decide` |
| 18.10 A whole scene (`ftm_whole.md`) | `fit_null.py`, `fit_wind.py`, `fit_whole.py`, `draw_whole.py`, `whole.js` | Syria | `methane-whole` |

## Candidates

A candidate is five touching pixels above a line on the filter's map of chapter 13, and the line leaves 30 false finds in the clean ground of each scene. *False* means that it touches nothing that Carbon Mapper published; some of them may be gas. In the city nothing is published. The *known* gas is the surroundings of the landfill, found with a blurred map, and finds close to it are neither known nor false and are left out. Finds of our leaks that overlap a find of the scene without them are left out too. Leaks are the ragged ones of chapter 16, 186 to 1,190 kg/h in a wind of 3 m/s, and the filter is learned again with them in the light.

`plumax.vetting` is the reference for the spectral test. `candidates.py` has a faster version of the same steps, and `fit_zoo.py` checks on some candidates that it gives the same numbers as `vet_candidate`. To save time, both see averages of three neighbouring channels when they pair pixels. Page 18.10 compares that with `plumax.geo.PlumeVetting`: the misfits differ by less than 0.04. The reason is probably that the operator saw only a piece of the scene, so its box for the pool ends at the rim.

## What it says

- **Selection bias.** Copies of an outline in random places give a p-value of at most 5 % to 37 % (city), 33 % (fields) and 60 % (desert) of the false finds, since the filter chose those and nobody chose the copies. Places above 80 % of the line, which the filter nearly chose, give 13, 0 and 7 %.
- **The cut of 0.3** that EMIT uses passes no false find here and a third of the leaks.
- **The likelihood ratio** is worse than the ratio of the two misfits in the city and the fields. Two odd places make half to three quarters of the loss: their light fits badly with gas and without.
- **Shape and wind** say little about candidates of 5 to 50 pixels. The stretch says about as much about our leaks as the size does, and nothing about pieces of published plumes. The wind drops two thirds of the false finds and half of the real pieces in Syria. The gate's default numbers in `plumax.geo.PlumeShapeFilter` (at least 50 pixels, ratio at least 1) drop most published plumes; the paper that it follows drops ratios above 1.25 instead.
- **A forest** leans on one number, how unusual the ground is, and a straight line does nearly as well.

| File | What it is |
|---|---|
| `fetch_wind.py` | Reads the plumes' wind from Planet's open data into `wind.json`. Not a stage: `wind.json.dvc` holds what it wrote |
| `candidates.py` | A scene with all its channels (`Wide`), its filter and candidates (`Seen`), and the fast test |
| `masks.py` | The same candidates without their light, for the pages on outlines |
| `fits/zoo_<scene>.json`, `.npz` | Every candidate of a scene with its misfit, its ratio and those of 100 copies |
| `fits/features.csv` | The 21 numbers of each candidate for the forest |
| `fits/<name>.json` | Every number of a page |
| `html/<page>/<page>.mjs` | Every figure of a page in one module: what the page loads. Beside it, one HTML file a figure |

```bash
pixi run data-pull --recursive reports/ftm-vetting reports/ftm-learned-detectors reports/ftm-matched-filter reports/ftm-full-light reports/ftm-background
pixi run dvc repro reports/ftm-vetting/dvc.yaml   # about an hour on four cores
cp reports/ftm-vetting/html/*/*.mjs ../plumax/docs/methane/figures/   # plumax holds a copy of each module
```

Sources: Tanager-1 core imagery, © Planet Labs PBC, CC BY 4.0, cut in `reports/ftm-matched-filter` and `reports/ftm-learned-detectors`; the plumes, outlines and winds that come with it, by Carbon Mapper; spectra of surfaces from `reports/ftm-background`; and the sources of `reports/ftm-full-light` for the light model.
