# The background

The fits and figures of chapter 14 of the methane series in plumax (`docs/methane/`): what a scene would look like without the plume. To find gas you compare the picture with one that nobody took. Everything here runs on real light that Tanager-1 saw: farmland in Flevoland on two days, and the east of Buenos Aires. The plumes are made up and put in, so the right answer is known. Each page has its own fit, its own script to draw and its own drawing code.

| Page | Scripts | Bench in the browser |
|---|---|---|
| 14.1 Four answers (`ftm_four_backgrounds.md`) | `fit_four.py`, `draw_four_backgrounds.py`, `four_backgrounds.js` | `methane-four-backgrounds` |
| 14.2 The other bands (`ftm_other_bands.md`) | `gp.py`, `fit_bands.py`, `draw_other_bands.py`, `other_bands.js` | `methane-other-bands` |
| 14.3 Simulate it (`ftm_simulated_ground.md`) | `surfaces.py`, `fit_simulate.py`, `draw_simulated_ground.py`, `simulated_ground.js` | `methane-simulated-ground` |
| 14.4 Learn it (`ftm_learned_ground.md`) | `door.py`, `fit_learn.py`, `draw_learned_ground.py`, `learned_ground.js` | `methane-learned-ground` |
| 14.5 Simulate, then learn (`ftm_pretrain.md`) | `fit_pretrain.py`, `draw_pretrain.py`, `pretrain.js` | `methane-pretrain` |
| 14.6 The error in the gas (`ftm_error_into_gas.md`) | `fit_error.py`, `draw_error_into_gas.py`, `error_into_gas.js` | `methane-background-error` |

## What it says

- **14.1**: of four backgrounds for a leak of 3,000 kg/h, an autoencoder is closest to the truth (1.3 %) and finds 39 % of the gas. Forty patterns of the bands without methane and a straight line are off by 1.7 % and find 99 % of it.
- **14.2**: one best lookalike is off by 12 %, the mean of thirty by 9.9 %, the line by 1.7 %. A Gaussian process on top brings the false gas from 616 to 569 ppm m, most of it through an error bar for each pixel.
- **14.3**: a city computed from 2,671 measured surfaces is off by 7.1 % in methane's bands, by 3.6 % with each band's mean error learned over Dutch fields, and by 2.7 % with the city's own. Believing the light model more makes it worse: 19.5 % at a trust of 0.3 % of the light.
- **14.4**: the wider the autoencoder's door, the less is left of a plume: 34 % with 8 numbers, 5 % with 16. A flow that knows the kind of ground finds 28 % of the plumes of 1,500 ppm m with one false alarm in 1,000 pixels, the matched filter 2 %.
- **14.5**: learning on simulated pixels first adds nothing with 30 real pixels from all over the city. With 30 from one corner it cuts the miss from 8.2 to 3.2 %, as real fields from another country do, and to 2.5 % if they only correct the mean of each band.
- **14.6**: the false gas summed over a plume of 1,700 pixels is ± 40 kg. Pixels that err on their own would give ± 15 kg.

| File | What it is |
|---|---|
| `fetch_surfaces.py` | Writes `data/`: measured spectra of city surfaces, soils and plants. Not a stage: `data.dvc` holds what it wrote |
| `light.py`, `fit_light.py` | The light of a scene with and without a plume, from the model of `reports/ftm-full-light` |
| `ground.py` | A scene with its clean pixels, its bands with and without methane, and its hidden squares; the made-up plumes; the reader that turns a leftover into gas |
| `figures.py`, `ground.js` | What the figures of the pages share |
| `fits/<name>.json` | Every number of a page |
| `html/<page>/<page>.mjs` | Every figure of a page in one module: what the page loads. Beside it, one HTML file a figure |

```bash
pixi run data-pull --recursive reports/ftm-background reports/ftm-matched-filter reports/ftm-full-light
pixi run dvc repro reports/ftm-background/dvc.yaml
cp reports/ftm-background/html/*/*.mjs ../plumax/docs/methane/figures/   # plumax holds a copy of each module
```

Sources: Tanager-1 core imagery, © Planet Labs PBC, CC BY 4.0, as cut by `reports/ftm-matched-filter`; the spectra of Santa Barbara's streets and roofs (Herold and others, 2004) from isofit 3.1.1, and the soils, rocks and plants of EMIT's processing, both Apache 2.0; and the sources of `reports/ftm-full-light` for the light model.
