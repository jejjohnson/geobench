# Methane from two bands of Sentinel-2

The fits and figures of chapter 11 of the methane series in plumax (`docs/methane/`): methane darkens band 12 and hardly touches band 11, so a picture divided by something with the same ground shows a leak. Each page has its own fit, its own script to draw and its own drawing code.

| Page | Scripts | Bench in the browser |
|---|---|---|
| 11.1 One pass, two bands (`ftm_two_bands.md`) | `fit_two_bands.py`, `draw_two_bands.py`, `two_bands.js` | `methane-two-bands` |
| 11.2 The reference day (`ftm_reference_day.md`) | `fit_reference_day.py`, `draw_reference_day.py`, `reference_day.js` | `methane-reference-day` |

## What it says

**11.1 One pass, two bands**

- **A real leak**, 20 November 2019 against 4 October. The empty desert scatters by 7,400 ppm m with two bands (MBSP), by 6,500 with two days (SBMP) and by 2,500 with both (MBMP): 46, 40 and 16 % of the air's own methane. Varon and others (2021) found 48, 49 and 21 %.
- **Leaks of a known size**, 60 tries. With both, 10 t/h comes back with 0.86 to 1.15 of its mass in two of three tries, and 1 t/h with 0.57 to 1.45. The leak is hidden with the same curve that finds it, so this tests the ground and not the spectroscopy.
- **The smear beside the plume** is there on 27 of 28 clear days to the end of the year, whatever the wind did. It is most likely changed ground.

**11.2 The reference day**

- **Days apart.** Over irrigated fields a pixel scatters by 41,000 ppm m within five days, and between 40 and 120 days a reference is worse than none (204,000). Around half a year it is a little better again (158,000). In the desert it goes from 2,400 to 3,100 in a year.
- **Leaks that are not there.** The best fit of a plume anywhere in the frame is 39 t/h over fields within five days, and 1.3 t/h in the desert, both in a wind of 3 m/s. With 26 September 2019 as the reference, when a small flame burned 1.1 km to the east, the desert fakes 12 t/h.
- **Gas in the reference.** With the same wind on both days, two thirds of the plume vanish. The median of ten days with the leak running keeps 89 % of it.

| File | What it is |
|---|---|
| `fetch_passes.py` | Writes `data/`: pieces of 4 by 4 km of every pass over the two places, from Google's open copy. Not a stage: `data.dvc` holds what it wrote |
| `gas.py` | What the pages share: the curve from gas to signal, a leak of our own and how it darkens the pixels. The air is that of `reports/ftm-full-light` |
| `figures.py`, `maps.js` | What the figures of the pages share |
| `fits/<name>.json`, `.npz` | Every number and every map of a page |
| `html/<page>/<page>.mjs` | Every figure of a page in one module: what the page loads. Beside it, one HTML file a figure |

```bash
pixi run data-pull --recursive reports/ftm-band-ratios
pixi run data-pull reports/ftm-full-light/data.dvc   # the lines of the gases
pixi run dvc repro reports/ftm-band-ratios/dvc.yaml
cp reports/ftm-band-ratios/html/*/*.mjs ../plumax/docs/methane/figures/   # plumax holds a copy of each module
```

Sources: modified Copernicus Sentinel data of 2019, 2020 and 2024. The place and the days of the leak are from Varon and others (2021), doi:10.5194/amt-14-2771-2021. The lines and the water continuum are those of `reports/ftm-full-light`.
