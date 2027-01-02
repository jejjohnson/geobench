# Finite volumes and large eddies

The runs, fits and figures of chapter 6 of the methane series in plumax (`docs/methane/`): a plume on a grid, three recipes for the swirls inside a box, a large-eddy run, one leak through five models, and networks that copy a grid model.

| Page | Scripts | Bench in the browser |
|---|---|---|
| 6.1 The plume on a grid (`ftm_boxes.md`) | `fit_grid.py`, `draw_boxes.py`, `boxes.js` | `methane-boxes` |
| 6.2 What goes on inside a box (`ftm_closures.md`) | `fit_closures.py`, `fit_boxes.py`, `draw_closures.py`, `closures.js` | `methane-closures` |
| 6.3 A model that makes its own swirls (`ftm_large_eddies.md`) | `make_eddies.py`, `fit_eddies.py`, `draw_large_eddies.py`, `large_eddies.js` | `methane-large-eddies` |
| 6.4 One leak, five models (`ftm_five_models.md`) | `make_station.py`, `fit_models.py`, `draw_five_models.py`, `five_models.js` | `methane-five-models` |
| 6.5 Teach a network to carry the gas (`ftm_learned_transport.md`) | `transport.py`, `fit_emulator.py`, `draw_learned_transport.py`, `learned_transport.js` | `methane-learned-transport` |

`time_models.py` times all of them. Its seconds depend on the machine, so run it while nothing else does.

The data are Project Prairie Grass, the widths of 134 plumes over landfills and the waving ribbon, which `../ftm-gaussian-plume` holds, and plumax's particles over the meadow from `../ftm-particles`. Everything else is simulated here.

## The large-eddy model

`eddies.py` is about 250 lines of JAX: staggered cubes, winds that carry themselves and keep their energy, Smagorinsky's recipe with a damping by the layers, drag and heat at the ground by Monin and Obukhov, and a pressure from `spectraldiffx`, by Fourier to the sides and cube by cube upwards. The gas step never goes below zero. `make_eddies.py` runs the afternoon in cubes of 100, 50 and 25 m, each from the same hour on cubes of 100 m.

## What it says

- **6.1.** With plumax's own choice for the size of the source, the ground 500 m away has 4 % of the formula's gas in boxes of 100 m and 12 % in boxes of 50 m. With the leak in one box it has 94 and 110 %. The ball must be small against the *shortest* side of a box.
- **6.2.** Monin and Obukhov's recipe puts 90 % of the samplers of Prairie Grass within a factor of two without any fit, the letter's plume 85 %.
- **6.3.** Cubes of 25 m give the strength of the upward wind to 6 % from 350 to 850 m. At 1 km one picture is 155 m wide, real plumes over landfills are 195 m and the mean plume is 327 m.
- **6.4.** For the mean from above, the plume is 41 %, the particles 30 % and the grid 22 % off from the large eddies, and two large-eddy runs are 19 % off from each other. For one picture everything is 76 to 79 % off.
- **6.5.** Four networks copy a grid model in boxes four times larger. The one that was trained on gas alone has the best gas (14 % off, the same scheme on boxes 30 %) and the worst slopes (39 against 31 %), and it finds the rates of nine sites worst. Training on slopes too, or a network that can only move gas through walls, gives 19 %. In gusts twice as strong the networks can blow up and the old scheme doesn't. All four are slower than their teacher, which is a small flat grid, and for a footprint only the one by walls is a little faster than the teacher with checkpoints. (Errors are medians over 24 winds.)

| File | What it is |
|---|---|
| `grid.py` | What the scripts share: the settings, plumax's grid, widths, and how the numbers are saved |
| `eddies.py`, `make_eddies.py` | The large-eddy model and its runs: pictures (`fits/eddies_*.npz`) and the last state (`fits/moment_*.npz`) |
| `transport.py` | The model that the networks copy, on the fine grid and on boxes |
| `fits/<name>.json` | Every number of a page |
| `html/<page>/<page>.mjs` | Every figure of a page in one module: what the page loads. Beside it, one HTML file a figure |

```bash
pixi run data-pull --recursive reports/ftm-large-eddies
pixi run dvc repro reports/ftm-large-eddies/dvc.yaml   # about three hours on four cores, half of it the run with cubes of 25 m
cp reports/ftm-large-eddies/html/*/*.mjs ../plumax/docs/methane/figures/   # plumax holds a copy of each module
```
