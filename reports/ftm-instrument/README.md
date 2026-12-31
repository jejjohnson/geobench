# The instrument

The fits and figures of chapter 10 of the methane series in plumax (`docs/methane/`): what a satellite makes of the light, from the colours to the picture to the choice of a satellite. Each page has its own fit, its own script to draw and its own drawing code.

| Page | Scripts | Bench in the browser |
|---|---|---|
| 10.1 Spectral response (`ftm_spectral_response.md`) | `fit_bands.py`, `draw_bands.py`, `spectral_response.js` | `methane-bands` |
| 10.2 Blur, pixels and noise (`ftm_blur_pixels_noise.md`) | `fit_picture.py`, `draw_picture.py`, `blur_pixels_noise.js` | `methane-camera` |
| 10.3 Who sees what (`ftm_who_sees_what.md`) | `fit_mappers.py`, `draw_mappers.py`, `who_sees_what.js` | `methane-satellites` |

## What it says

**10.1 Spectral response**

- **A plume of 190 ppb** takes 0.5 % of the light of Sentinel-2's band 12, 2.6 % of EMIT's best channel and 10 % of TROPOMI's.
- **Averaging the absorption before the light** makes the signal 1.3 to 1.5 times too strong, for small plumes too. Weighed with the light that the air lets through, the same average is right to about 1 %.

**10.2 Blur, pixels and noise**

- **Blur and pixels move the gas.** The best pixel falls from 1,687 to 309 ppb, worked out from the light, and the sum stays at 92 to 93 kg.
- **With the same telescope** the best pixel stands 10 times above the noise of the light with pixels of 10 m, 31 times with 60 m and 33 times with 200 m.
- **Half of the leaks are seen** at 28 kg/h if the whole plume is weighed, and at 164 kg/h if one looks for a bright pixel. GHGSat's own test releases say 95.

**10.3 Who sees what**

- **One rule**, the plume in one pixel against its noise, is set on GHGSat and gives the limit of eight other satellites within a typical factor of 1.6.

| File | What it is |
|---|---|
| `fetch_desert.py`, `fetch_lines.py` | Read an open Sentinel-2 picture and the lines of HITRAN and write `data/`. Not stages: `data.dvc` holds what they wrote. `fetch_lines.py <folder>` reads HITRAN's lines as HAPI downloads them |
| `satellites.py` | The numbers of the satellites from `configs/reports/ftm-instrument.yaml`, and the rule |
| `picture.py` | The plume, the desert and the camera |
| `bands.py` | The light through the air and a plume, and the response of each satellite's bands. Chapter 9 can use it |
| `panels.py` | What the figures of the pages share |
| `fits/<name>.json` | Every number of a page |
| `html/<page>/<page>.mjs` | Every figure of a page in one module: what the page loads. Beside it, one HTML file a figure |

```bash
pixi run data-pull --recursive reports/ftm-instrument data/raw/permian_looks
pixi run dvc repro reports/ftm-instrument/dvc.yaml
cp reports/ftm-instrument/html/*/*.mjs ../plumax/docs/methane/figures/   # plumax holds a copy of each module
```

Sources: HITRAN2020 (Gordon and others, 2022), downloaded on 31 December 2026; the AFGL US standard atmosphere; Sentinel-2, modified Copernicus data of 2024; the looks and plumes of Cusworth and others (2026, CC BY 4.0). Each satellite's numbers name their source in `configs/reports/ftm-instrument.yaml`.
