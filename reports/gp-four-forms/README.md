# One sea level, four forms

The data, fits and figures of the introduction to the GP tutorials in pyrox (`docs/gp/gp_start*.md`): one ten-day map of sea level on a ring of open ocean around Antarctica (57.477° S), worked out in the moment, precision, spectral and state-space forms. The forms' own pages are in [`gp-fully-bayesian/`](../gp-fully-bayesian/).

| File | What it is |
|---|---|
| `data/crossings.csv` | Where seven altimeters cross the ring in the ten days from 5 February 2024: day, longitude, height (cm). Jason-3 and Sentinel-6 give the 508 evenly spaced readings of the map, the other five satellites its test |
| `data/land.json` | Coastlines south of 22° S, Natural Earth 1:50m |
| `data/times.csv` | Seconds for one score in each form, by number of readings. A measurement on one machine, so it is saved and not a stage |
| `fits/` | `ring.npz`: the map from two satellites and from all seven, and the guess at the other five. `scores.csv`: the best settings and score of each kernel |
| `html/<figure>.html` | One figure a file, that needs no network. `ring-map.html` is the first figure once solved |
| `html/start.mjs` | Every figure in one module: what the tutorial's pages load |
| `start.js`, `start.css` | The drawing code and the styles, without the numbers |
| `fetch_data.py`, `time_forms.py` | How `data/` was made. The sea level is Copernicus Marine's `SEALEVEL_GLO_PHY_L3_MY_008_062`, public and without an account |

```bash
pixi run data-pull --recursive reports/gp-four-forms
pixi run dvc repro reports/gp-four-forms/dvc.yaml      # the fits and every figure, a few seconds
```

pyrox holds a copy of the module and the styles. After a change here, copy them over:

```bash
cp reports/gp-four-forms/html/start.mjs reports/gp-four-forms/start.css ../pyrox/docs/gp/figures/
```
