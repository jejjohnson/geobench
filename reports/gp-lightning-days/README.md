# Lightning at the launch pads, and sites in the two fast forms

The data, fits and figures of tutorial 11.6 of the GP series in pyrox (`docs/gp/gp_fast_sites.md`): Gaussian sites for yes or no and for counts, with a sparse precision (INLA, `pyrox-lgm`) or a Kalman smoother (`pyrox-ssm`) as the regression step. The readings are the days with lightning around Cape Canaveral from 1987 to 2025, in cells of 0.3°. The cell of the launch pads is a long column of 14,245 days, of which 244 are missing in the archive. One month is a wide slice of 1,080 cells. The airfield beside the pads (KTTS) heard thunder or not, so it judges the missing days.

| Lightning at the pads | Hidden days, nats a day | Brier score |
|---|--:|--:|
| EP sites in the smoother | −0.421 | 0.135 |
| Laplace sites in the smoother | −0.426 | 0.136 |
| The season alone, logistic regression | −0.424 | 0.137 |
| Season and the nearest seen day on each side, logistic regression | −0.421 | 0.135 |

What came out:

- **Lightning comes to the pads on 78 days a year.** In 2020 the archive has 61 days, and 58 days are missing. The chain adds 18 ± 4 for them. The airfield heard thunder on 20 of the 56 that it reported.
- **The three forms are the same.** With the same sites, the dense matrix, the sparse precision and the smoother agree to 1e-9 or better. One round for 14,245 days takes 0.03 s in the smoother.
- **Full steps swing here too.** On two years of the chain full Newton steps never settle in the sparse form, half steps need 41 rounds to 1e-12. With EP on the whole record a step of 0.5 settles at both settings, and a full step at neither.
- **Laplace's evidence is up to 145 nats too high** on the whole record, against a particle filter. EP is 5 to 11 nats too low, about the same at all sizes that matter.
- **The grid over the settings** changes nothing with 14,001 days or 1,080 cells. With 144 cells in January, 110 of them without lightning, the lower limits come 0.1 closer. The skewed marginals (simplified Laplace) help more: the lower limits are off by 0.07 instead of 0.29, and the middle by less than 0.01 instead of 0.15.
- **Hidden squares of 200 by 180 km:** INLA −1.794 nats a cell, the five nearest cells −1.821 ± 0.015, and the nearest cells win in 3 of 12 months. One best setting is as good as the grid.
- **What the model gets wrong:** one storm crosses many cells, and the binomial doesn't know it. If the days are drawn again, the error bars of the map have to be twice as wide in August and almost three times in January.

| File | What it is |
|---|---|
| `data/` | The cells with lightning on each day, the thunder of the airfield and the coast, from `fetch_data.py`, which names the sources |
| `fits/days.json`, `days.npz` | The chain: settings, step sizes, the three forms, one year against exact draws, the missing days, the grid over the settings |
| `fits/exact.json` | The evidence along the size of the weather: Laplace, EP and a particle filter |
| `fits/maps.json`, `maps.npz` | August and January 2021: INLA with three kinds of marginals against exact draws, for all cells and for a small part |
| `fits/hide_record.json`, `hide_map.json` | Hidden blocks of ten days and hidden squares, with the settings fitted without them |
| `fits/breaks.json` | The map again, with the days of the month drawn again |
| `fits/cost.json` | Seconds for one round, on one core and compiled |
| `html/<figure>.html` | One figure a file, that needs no network |
| `html/fast_sites.mjs` | Every figure in one module: what the tutorial's page loads |
| `fast.js` | The drawing code, without the numbers. The small tools and the styles are from [`gp-four-forms/`](../gp-four-forms/), [`gp-many-functions/`](../gp-many-functions/), [`gp-two-coasts/`](../gp-two-coasts/), [`gp-ozone-hole/`](../gp-ozone-hole/) and [`gp-red-tide/`](../gp-red-tide/) |
| `model.py` | The record, the chain, the map and the exact sampler |
| `check.py` | The chain against its dense matrix, EP against an integral, the samplers and the scores |
| `pyproject.toml`, `uv.lock` | The environment of the fits |

```bash
pixi run data-pull --recursive reports/gp-lightning-days
pixi run dvc repro reports/gp-lightning-days/dvc.yaml      # the fits (about 75 minutes) and every figure
```

pyrox holds a copy of the module. After a change here, copy it over:

```bash
cp reports/gp-lightning-days/html/fast_sites.mjs ../pyrox/docs/gp/figures/
```
