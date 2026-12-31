# The full radiative-transfer model

The fits and figures of chapter 9 of the methane series in plumax (`docs/methane/`): the light from the Sun, through real air in layers, off the ground and into a satellite. Then what is left out when the air is one slab, when nothing scatters, and what a fast copy of the whole model costs. Each page has its own fit, its own script to draw and its own drawing code.

| Page | Scripts | Bench in the browser |
|---|---|---|
| 9.1 An atmosphere in layers (`ftm_layers.md`) | `fit_layers.py`, `draw_layers.py`, `layers.js` | `methane-layers` |
| 9.2 Sun to sensor (`ftm_sun_to_sensor.md`) | `fit_sun_to_sensor.py`, `draw_sun_to_sensor.py`, `sun_to_sensor.js` | `methane-sun-to-sensor` |
| 9.3 Layers against the slab (`ftm_slab_or_layers.md`) | `fit_slab_or_layers.py`, `draw_slab_or_layers.py`, `slab_or_layers.js` | `methane-slab-or-layers` |
| 9.4 Scattering and haze (`ftm_haze.md`) | `fit_haze.py`, `draw_haze.py`, `haze.js` | `methane-haze` |
| 9.5 Slopes and an emulator (`ftm_slopes.md`) | `fit_slopes.py`, `run_model.py`, `fit_emulator.py`, `draw_slopes.py`, `slopes.js` | `methane-slopes` |

## What it says

**9.1 An atmosphere in layers**

- **One slab at the ground** makes a band of 8.5 nm lose 12.5 % of its light. In 49 layers it loses 12.0 %. In a gap between the lines the slab is off by 52 %.
- **Five layers** of equal weight are right to 0.3 %.

**9.2 Sun to sensor**

- **A desert as a lamp.** On 82 clear Sentinel-2 passes of 2024, the light changes by 1.18 % (1.12 to 1.24) for each 1 % that the model expects. Without the water's absorption between its lines it is 2.09 %.

**9.3 Layers against the slab**

- **A slab at the ground** makes the air's own methane 6 to 14 % too dark, and reads a plume to 1 to 9 %. Two slabs, one for the air and one for the plume, read a plume of 1,000 ppm m to 1.5 %. The methane of the whole column comes out 10 to 15 % too low with the slab at the ground.

**9.4 Scattering and haze**

- **Desert dust over Madrid** fakes 21 ppb of methane over asphalt and 98 over a bright roof, and hides 105 over water.
- **Two streams** get the light that never touched the ground wrong by 69 %. Eight angles each way are right to 1 %.

**9.5 Slopes and an emulator**

- **A small network that learns the slopes too** needs a tenth of the runs: 30 with slopes read a plume as well as 300 without.

| File | What it is |
|---|---|
| `cut_tables.py`, `fetch_sun.py`, `fetch_city.py`, `fetch_lamp.py` | Write `data/`: the lines of five gases, the Sun, a piece of Madrid and the desert's passes. Not stages: `data.dvc` holds what they wrote. `cut_tables.py` reads the tables of `reports/ftm-spectroscopy/build_tables.py`, and MT_CKD's file and licence are copies of what `fetch_lines.py` there gets |
| `air.py` | The layers, the gases and the bands |
| `continuum.py` | The absorption of water between its lines, from the MT_CKD file in `data/`. It leaves out that MT_CKD also counts the low plinth under each line, an optical depth of 0.0001 near 2.3 µm (chapter 7) |
| `scatter.py` | Haze: photons one by one, and layers by adding and doubling |
| `emulator.py` | The network, and its loss on values and slopes |
| `check_light.py` | Five checks of the light against a finer grid, the published continuum and energy that must be kept. Not a stage |
| `figures.py` | What the figures of the pages share |
| `fits/<name>.json` | Every number of a page |
| `html/<page>/<page>.mjs` | Every figure of a page in one module: what the page loads. Beside it, one HTML file a figure |

```bash
pixi run data-pull --recursive reports/ftm-full-light
pixi run dvc repro reports/ftm-full-light/dvc.yaml
cp reports/ftm-full-light/html/*/*.mjs ../plumax/docs/methane/figures/   # plumax holds a copy of each module
```

Sources: HITRAN2024 (Gordon and others, 2026), which `radtrax` still labels 2020 in the names of its files, downloaded on 31 December 2026; the AFGL US standard atmosphere (Anderson and others, 1986); Kurucz's spectrum of the Sun and the noise of EMIT, as `isofit` 3.1.1 brings them (Apache 2.0); the water-vapour continuum MT_CKD 4.3 (Mlawer and others, 2012), © Atmospheric and Environmental Research, free for research, with its licence in `data/MT_CKD_LICENSE.md`; Sentinel-2, modified Copernicus data of 2024.
