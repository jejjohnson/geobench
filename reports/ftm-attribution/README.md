# Whose methane is it?

The fits and figures of chapter 24 of the methane series in plumax (`docs/methane/`): particles that run backwards, and what they say about 182 real sites of the Permian Basin when a satellite sees gas.

| Page | Scripts | Bench in the browser |
|---|---|---|
| 24.1 Backwards from the pixel (`ftm_footprint.md`) | `air.py`, `make_footprints.py`, `make_leaks.py`, `fit_footprint.py`, `draw_footprint.py`, `footprint.js` | `methane-footprint` |
| 24.2 Which site, or none of them? (`ftm_which.md`) | `field.py`, `who.py`, `which.py`, `make_field.py`, `fit_trust.py`, `make_cases.py`, `fit_which.py`, `draw_which.py`, `which.js` | `methane-which-site` |
| 24.3 What stands there (`ftm_prior.md`) | `fit_prior.py`, `draw_prior.py`, `prior.js` | `methane-site-map` |
| 24.4 A plume with no site (`ftm_nobody.md`) | `fit_nobody.py`, `fetch_photos.py`, `draw_nobody.py`, `nobody.js` | `methane-no-site` |
| 24.5 Rates can't be negative (`ftm_positive.md`) | `positive.py`, `fit_positive.py`, `draw_positive.py`, `positive.js` | `methane-positive-rates` |
| 24.6 The wind is wrong (`ftm_winds.md`) | `fit_winds.py`, `draw_winds.py`, `winds.js` | `methane-many-winds` |
| 24.7 A footprint while you wait (`ftm_emulator.md`) | `fit_emulator.py`, `draw_emulator.py`, `emulator.js` | `methane-footprint-emulator` |

## The truth, and what stands in for it

- **Real:** the places and sizes of the sites, the plumes that tell how often each kind of site leaks, the angles between 452 plumes and the wind of a weather model, and the pictures of ten places without a site. What stands at those ten was judged by eye, by one reader.
- **Simulated:** the leaks. A torn plume comes from `geobench.worlds.referees.eddy_plume`, eddies made of waves with random phases and not a solution of the equations of motion. The footprints come from plumax's particles and know nothing of these eddies. So the torn pictures of 24.2, 24.3, 24.4 and 24.6 don't come from the model that reads them. Those of 24.5, the switches of 24.3, the smooth plumes of 24.6 and the 200 pictures of 24.7 do.
- **Chosen by hand:** the wind is off by 30° and 30 % in the pictures, and the ranking knows these two numbers. It also knows the noise, and that one leak in five of 24.2 is on no map. The two numbers of the detector in 24.4 are those of chapter 22's network on ground it never saw.
- **Learned on leaks of their own (`fit_trust.py`):** how much the ranking may trust a smooth plume. Its leaks use other torn plumes than the test pictures.
- The test pictures of 24.3 draw the leaking site with the chances of its kind, so there the map is right on purpose. Its chances are counted outside the square. The gain on real plumes is measured apart, on halves of the basin.

| File | What it is |
|---|---|
| `data/sites.csv` | Well pads, quarries and landfills of the basin on the open map, with the storage tanks on the pads (DVC). Only the pads are used. Chapter 22 cut it from Overture's release 2026-12-16.0: 104.2 to 103.2° W, 31.6 to 32.5° N |
| `data/photos.npz` | The ten pieces of Sentinel-2 pictures (DVC). `fetch_photos.py` cuts them from the open archive on AWS. It needs the network and rasterio, so it is no stage |
| `fits/cases.npz` | The pictures, and how well a leak at each place explains them |
| `fits/<name>.json` | Every number of a page |
| `html/<page>/<page>.mjs` | Every figure of a page in one module: what the page loads. Beside it, one HTML file a figure |

```bash
pixi run data-pull --recursive reports/ftm-attribution data/raw/permian_looks
pixi run dvc repro reports/ftm-attribution/dvc.yaml   # about half an hour on four cores
cp reports/ftm-attribution/html/*/*.mjs ../plumax/docs/methane/figures/   # plumax holds a copy of each module
```

Sources: sites © OpenStreetMap contributors, Overture Maps Foundation (release 2026-12-16.0), [ODbL](https://opendatacommons.org/licenses/odbl/); plumes, winds and rates by Carbon Mapper, from Cusworth and others (2026), [doi:10.5281/zenodo.17862304](https://doi.org/10.5281/zenodo.17862304), CC BY 4.0; pictures contain modified Copernicus Sentinel data 2024.
