# Plume inversion

The fits and figures of chapter 20 of the methane series in plumax (`docs/methane/`): a plume model fitted to the whole picture, what the picture can't tell, and how to get error bars that hold.

| Page | Scripts | Bench in the browser |
|---|---|---|
| 20.1 A plume that predicts the picture (`ftm_fit_plume.md`) | `fit_plumes.py`, `fit_picture.py`, `draw_fit_plume.py`, `fit_plume.js` | `methane-fit-plume` |
| 20.2 Leak or wind? (`ftm_rate_or_wind.md`) | `fit_tradeoff.py`, `draw_rate_or_wind.py`, `rate_or_wind.js` | `methane-rate-or-wind` |
| 20.3 Every leak that fits (`ftm_posterior.md`) | `sampling.py`, `fit_sample.py`, `draw_posterior.py`, `posterior.js` | `methane-posterior` |
| 20.4 One leak or two? (`ftm_two_leaks.md`) | `make_field.py`, `fit_two.py`, `draw_two_leaks.py`, `two_leaks.js` | `methane-two-leaks` |
| 20.5 Train once, answer at once (`ftm_amortised.md`) | `make_training.py`, `network.py`, `fit_networks.py`, `fit_amortised.py`, `draw_amortised.py`, `amortised.js` | `methane-amortised` |

## The truth, and the ground

Both come from `reports/ftm-mass-balance`: 400 simulated leaks in worlds of their own, 24 in the world of the compressor station, and the Syrian desert as the filter reads it. `make_training.py` simulates more plumes from the same kind of worlds for the networks, and `make_field.py` 240 in the world of the station for the pairs of 20.4.

The eddies are waves with random phases and not a solution of the equations of motion, so a simulated plume stands in for one from a large-eddy simulation and doesn't replace it.

The pictures that the networks learn from, and the chain, average the gas over 3 x 3 pixels before the filter reads it. The test pictures are read pixel by pixel and averaged after. The filter bends, so the order matters a little: on the test plumes it moves the networks' answers by 0.5 % at 1,500 kg/h and by 2.5 % at 15,000.

The plume of the fits is a chain of smooth puffs, straight or bent. It never saw the eddies. The effective wind and the plume's own error are learned on every second of the 400 plumes, and each score is on the others.

| File | What it is |
|---|---|
| `inversion.py` | The chain, the filter's reading of it, the ground's waves, and the fit from several starts |
| `winds.py` | The effective wind, the plume's own error, and the winds that we are told |
| `sampling.py` | The model of 20.3 for NUTS, with two kinds of noise |
| `network.py` | The network of 20.5 and the pictures that it learns from |
| `chain.js` | The chain again, for figures that move, and the plots that the pages share |
| `fits/<name>.json` | Every number of a page |
| `nets/<plumes>_<seed>.eqx` | The six trained networks |
| `html/<page>/<page>.mjs` | Every figure of a page in one module: what the page loads. Beside it, one HTML file a figure |

```bash
pixi run data-pull --recursive reports/ftm-plume-inversion reports/ftm-mass-balance reports/ftm-advanced-filters
pixi run dvc repro reports/ftm-plume-inversion/dvc.yaml   # about an hour and a half on four cores, most of it sampling, pairs and networks
cp reports/ftm-plume-inversion/html/*/*.mjs ../plumax/docs/methane/figures/   # plumax holds a copy of each module
```

Sources: Tanager-1 core imagery, © Planet Labs PBC, CC BY 4.0, cut and stored as the filter's reading in `reports/ftm-mass-balance`; the plumes, outlines, winds and rates that come with it, by Carbon Mapper.
