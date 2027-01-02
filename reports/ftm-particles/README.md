# Turbulence and particles

The fits and figures of chapter 5 of the methane series in plumax (`docs/methane/`): how long a gust lasts for a bit of gas, how gusts change with height, and how many particles a concentration needs.

| Page | Scripts | Bench in the browser |
|---|---|---|
| 5.1 The memory of an eddy (`ftm_eddy_memory.md`) | `fit_memory.py`, `draw_eddy_memory.py`, `eddy_memory.js` | `methane-eddy-memory` |
| 5.2 Gusts that change with height (`ftm_gusts_by_height.md`) | `fit_mixed.py`, `fit_plain.py`, `draw_gusts_by_height.py`, `gusts_by_height.js` | `methane-gusts-by-height` |
| 5.3 How many particles? (`ftm_how_many_particles.md`) | `fit_count.py`, `draw_how_many_particles.py`, `how_many_particles.js` | `methane-how-many-particles` |

The data are Project Prairie Grass, which `../ftm-gaussian-plume` holds and reads (`grass.py`). 5.3 uses no data: its gusts are the same everywhere, so the exact answer is known.

## What it says

- The width of a plume over the vane's swing times the distance falls from 0.98 at 50 m to 0.60 at 800 m by day, and from 0.81 to 0.34 at night. With Taylor's law a gust lasts for 172 m by day (140 to 223, 90 %) and 47 m at night (37 to 60).

| Typical factor between said and measured width, on a release that was left out | By day | At night |
|---|---|---|
| vane, and a gust that lasts so many metres | 1.21 | 1.32 |
| vane × a power of the distance | 1.20 | 1.30 |
| vane, and a walk | 1.48 | 1.41 |
| Briggs' curves by the letter | 1.60 | 1.67 |

- plumax's `HannaTurbulence` passes the well-mixed test, and by day it says too little gas near the ground. Its memory up and down is 0.15 h / σ_w at every height, 137 s at 2 m on the sunny day of `fit_mixed.py`, where the mixing near the ground asks for 3 s.

| Gas at 1.5 m, said over measured, 63 releases | By day | At night |
|---|---|---|
| `HannaTurbulence` of plumax | 0.46, 37 % within a factor of two | 1.18, 92 % |
| with the memory as FLEXPART writes it, and its floor of 30 s | 0.57, 61 % | 0.45, 35 % |
| memory K / σ_w², Schmidt number 1 | 1.28, 84 % | 1.24, 90 % |
| the same, Schmidt number 0.64, which each half of the releases picks for the other | 0.88, 93 % | 0.97, 92 % |

- A nose at 1 km needs 22,000 particles for an error of 10 %, a pixel of 30 m 590 and a strip 3. The best wider box needs 1,100, and a bell of the same width does as well. Particles that are counted as puffs need 920, and give 0.7 % of the gas at 100 m, where they are born too late. The same random numbers in two runs save a factor of 41 for the change of a pixel at 1 km.

| File | What it is |
|---|---|
| `particles.py` | What the scripts share: the station, the plain's data, and how the numbers are saved |
| `recipes.py` | Three recipes for gusts that change with height, and the steps of a particle |
| `fits/<name>.json` | Every number of a page |
| `html/<page>/<page>.mjs` | Every figure of a page in one module: what the page loads. Beside it, one HTML file a figure |

```bash
pixi run data-pull --recursive reports/ftm-particles
pixi run dvc repro reports/ftm-particles/dvc.yaml   # about ten minutes
cp reports/ftm-particles/html/*/*.mjs ../plumax/docs/methane/figures/   # plumax holds a copy of each module
```
