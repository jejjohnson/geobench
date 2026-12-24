# One posterior, three approximations

The data, fits and figures of the page that opens Part II of the GP tutorials in pyrox (`docs/gp/gp_approx*.md`): ten days of sea level from seven altimeters over a box of the Southern Ocean (1,000 × 800 km around 230.5° E, 57.477° S), once exactly and once with each of the three ways to approximate a Gaussian process: the solver, the model and the posterior.

| File | What it is |
|---|---|
| `data/tracks.csv` | 3,990 readings on 117 passes in the ten days from 5 February 2024: satellite, pass, day, place (km from the middle of the box) and height (cm). Every third reading of the store |
| `data/times.csv` | Seconds for one answer in each way, by number of readings. A measurement on one machine, so it is saved and not a stage |
| `fits/maps.npz` | The exact map, and how the map, the score and the distance to the truth change with the number of steps, neighbours and buoys |
| `fits/retuned.csv` | The best settings when the score is the approximate one, by number of buoys |
| `html/<figure>.html` | One figure a file, that needs no network |
| `html/approx.mjs` | Every figure in one module: what the tutorial's pages load |
| `approx.js` | The drawing code, without the numbers. The small tools and the styles are the introduction's, in [`gp-four-forms/`](../gp-four-forms/) |
| `fetch_tracks.py`, `time_ways.py` | How `data/` was made. The sea level is Copernicus Marine's `SEALEVEL_GLO_PHY_L3_MY_008_062`, public and without an account |

```bash
pixi run data-pull --recursive reports/gp-three-approximations
pixi run dvc repro reports/gp-three-approximations/dvc.yaml      # the fits (about three minutes) and every figure
```

pyrox holds a copy of the module. After a change here, copy it over:

```bash
cp reports/gp-three-approximations/html/approx.mjs ../pyrox/docs/gp/figures/
```
