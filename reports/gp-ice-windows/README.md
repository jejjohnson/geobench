# One small GP per window

The data, fits and figures of tutorial 9.6 of the GP series in pyrox (`docs/gp/gp_local.md`): how high the Arctic sea ice stands above the water, from three radar satellites, with one small Gaussian process per window of 200 km instead of one large one.

The readings are the radar freeboard of CryoSat-2, Sentinel-3A and Sentinel-3B in the winter of 2018 to 2019, published with Gregory et al. (2024) on [Zenodo](https://zenodo.org/records/13218449), as means over 5 km. The main map is 1 March 2019 with four days on both sides: 175,185 readings, and a table of 246 GB for the exact answer. A patch of 600 km with 13,027 readings is solved exactly, as the judge.

What came out:

- With the same settings everywhere, nine windows of 200 km are 0.56 cm off the exact map of the patch when they are cut, 0.18 cm when they borrow 50 km from their neighbours, and 0.15 cm when they also fade over the border. The exact bar is 0.88 cm. The nearest 30 readings of each pixel are 1.55 cm off, since the noise (7.2 cm) is larger than the ice's bumps (5.7 cm).
- Experts that all speak about every place: the product and both committees have bars below the exact one (0.75, 0.82 and 0.69 cm), nested kriging doesn't (0.91 cm).
- The whole Arctic, 293 windows with their own settings, takes a minute on four cores. Between two windows the typical step is 1.0 cm, one in twenty is above 5 cm, and the largest is 13 cm.
- **With noise that is new in every reading, no way beats a plain mean within 100 km** at a hidden satellite (15 runs, 62,142 readings; 26,018 more have too little around them): 5.13 cm for the mean on squares of 50 km, 5.11 to 5.25 cm for the windows and the committee. Readings of one pass share an error, and the model takes it for ice.
- With an error that a satellite shares over a day (6.8 cm over 10 km) the reach goes from 95 to 260 km and every way is ahead of the mean, by a little: 5.00 cm with own settings smoothed over the map (0.15 ± 0.05 better, 14 of 15 runs), 5.03 with own settings, 5.05 with one.
- Own settings are for the bars. With one setting, 89 % of the readings in thick ice are inside the 95 % bar and 97 % in thin ice; with own settings 95 % in both, and 0.09 nats per reading more.

`fits/hidden.npz` was made with NumPy 2.5.5 outside the pixi environment. One of its 15 runs, repeated inside (NumPy 2.5.4), gives the same predictions to 0.00003 cm.

| File | What it is |
|---|---|
| `data/nine_days.npz` | The published means for the nine days around 1 March 2019: place (km from the pole), day, freeboard in cm |
| `data/satellites.npz` | Five times nine days, winter 2018 to 2019, with the satellite of each reading. The published means mix the satellites, so these are made again from the raw readings, with the filter −0.35 to 0.65 m. For 1 March they hold 98.3 % of the published cells, and 99.95 % of those agree. Why the other 1.7 % are missing we don't know |
| `fits/patch.json`, `patch.npz` | The patch: the exact map, windows with 0 to 150 km borrowed, neighbours per pixel, five rules for experts, and the bar of the mean over the patch |
| `fits/arctic.json`, `arctic.npz` | 293 windows with their own settings, the maps with the borders cut and faded, and the steps between the windows |
| `fits/hidden.npz`, `scores.json` | What six ways predict for each hidden satellite, with two models of the error, and their scores |
| `html/<figure>.html` | One figure a file, that needs no network |
| `html/local.mjs` | Every figure in one module: what the tutorial's page loads |
| `windows.js` | The drawing code, without the numbers. The small tools and the styles are borrowed from four other reports, which `draw.py` names |
| `model.py` | The kernel, the score and its slopes, the exact answer, the fade |
| `patch.py`, `arctic.py`, `hide.py`, `score.py`, `draw.py` | The five stages |
| `check.py` | Compares `model.py` and `hide.py` with the dense formulas on a small example, and the two data files with each other; run it after a change there |
| `fetch_ice.py` | How `data/` was made, without an account. The raw file has 4.2 GB, and it only reads the parts it needs |

```bash
pixi run data-pull --recursive reports/gp-ice-windows
pixi run dvc repro reports/gp-ice-windows/dvc.yaml      # about 75 minutes on four cores, an hour of it the hidden satellites
```

The seconds in `patch.json` and `arctic.json` are those of the machine that ran them (four cores), so run these two stages with nothing else beside them.

pyrox holds a copy of the module. After a change here, copy it over:

```bash
cp reports/gp-ice-windows/html/local.mjs ../pyrox/docs/gp/figures/
```
