# From radiance to rate, in one model

The fits and figures of chapter 21 of the methane series in plumax (`docs/methane/`): a plume fitted to the light itself, a leak that changes, two satellites that are both a little wrong, and a fit without slopes.

| Page | Scripts | Bench in the browser |
|---|---|---|
| 21.1 The plume inside the light model (`ftm_one_fit.md`) | `sky.py`, `make_sky.py`, `make_fine.py`, `fit_ragged.py`, `fit_one_fit.py`, `draw_one_fit.py`, `one_fit.js` | `methane-one-fit` |
| 21.2 A leak that changes (`ftm_changing_leak.md`) | `window.py`, `make_pictures.py`, `make_runs.py`, `fit_changing.py`, `draw_changing_leak.py`, `changing_leak.js` | `methane-changing-leak` |
| 21.3 Two satellites, one rate (`ftm_two_satellites.md`) | `make_waits.py`, `fit_two_satellites.py`, `draw_two_satellites.py`, `two_satellites.js` | `methane-two-satellites` |
| 21.4 No slopes? Ask a crowd (`ftm_no_slopes.md`) | `fit_no_slopes.py`, `draw_no_slopes.py`, `no_slopes.js` | `methane-no-slopes` |

## The truth, and what stands in for it

- 21.1 has 96 torn plumes in pixels of 13 m, made like those of `reports/ftm-mass-balance`, and lets real light from the Syrian desert pass through them. The light model that makes the light also reads it, so the line list and the instrument are right unless a page says otherwise. Two planted mistakes change that.
- 21.2 has torn gas in 64 worlds of its own (`geobench.worlds.referees.eddy_pictures`, the gas before, in and after the burst apart). plumax's grid model never sees the eddies. Its wind of 3.5 m/s was picked by hand because gas rides faster than the 3 m/s at 10 m, and the clumps of the error and the length of the bars are learned on 32 worlds and judged on the other 32.
- 21.3 draws rates with noise and offsets. Only the cloud is done on pictures. The torn gas of its waiting times is one plume of 64 worlds, seen every minute.
- 21.4 takes the 200 test plumes of chapter 19, and its simulator hands out the 200 others. The same kind of eddies is on both sides, which a real case doesn't have. That it listens to three numbers was picked after seeing the scores on the test plumes.

The eddies are waves with random phases and not a solution of the equations of motion.

| File | What it is |
|---|---|
| `sky.py` | The scene as light, the light inside a pixel, and the fits of a plume to it in three ways |
| `window.py` | The times, the leak and plumax's grid model of 21.2 |
| `fits/<name>.json` | Every number of a page |
| `html/<page>/<page>.mjs` | Every figure of a page in one module: what the page loads. Beside it, one HTML file a figure |

```bash
pixi run data-pull --recursive reports/ftm-one-model reports/ftm-plume-inversion reports/ftm-mass-balance reports/ftm-advanced-filters reports/ftm-matched-filter reports/ftm-full-light
pixi run dvc repro reports/ftm-one-model/dvc.yaml   # about twenty minutes on four cores
cp reports/ftm-one-model/html/*/*.mjs ../plumax/docs/methane/figures/   # plumax holds a copy of each module
```

Sources: Tanager-1 core imagery, © Planet Labs PBC, CC BY 4.0, cut; the plumes, winds and rates that come with it, by Carbon Mapper; line data from HITRAN, through `reports/ftm-full-light`.
