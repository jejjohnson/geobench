# The matched filter

The fits and figures of chapter 12 of the methane series in plumax (`docs/methane/`): how to find a plume of methane in the light of an imaging spectrometer when nobody knows what the ground under it looks like. Everything runs on a real scene, a desert in Syria with leaking oil wells that Tanager-1 saw on 4 October 2024. Each page has its own fit, its own script to draw and its own drawing code.

| Page | Scripts | Bench in the browser |
|---|---|---|
| 12.1 Derive it (`ftm_matched_filter.md`) | `fit_matched_filter.py`, `draw_matched_filter.py`, `matched_filter.js` | `methane-matched-filter` |
| 12.2 The target (`ftm_target.md`) | `fit_target.py`, `draw_target.py`, `target.js` | `methane-target` |
| 12.3 The covariance (`ftm_covariance.md`) | `fit_covariance.py`, `draw_covariance.py`, `covariance.js` | `methane-covariance` |
| 12.4 The smallest plume (`ftm_smallest_plume.md`) | `fit_smallest_plume.py`, `draw_smallest_plume.py`, `smallest_plume.js` | `methane-smallest-plume` |

## What it says

**12.1 Derive it**

- **One pixel of clean desert** reads 0 ± 5,830 ppm m of methane in the best single channel, ± 12,900 with methane's fingerprint as the weights, and ± 313 with the matched filter. The instrument makes 228 of the 313.

**12.2 The target**

- **The logarithm of the light** is the better thing to filter: ± 281 ppm m, and the same gas reads the same over dark and bright ground. With the light itself 1,000 ppm m read as 727 to 1,130.
- **A target that forgets the methane of the air** reads 38 % too little. Twice the water vapour changes 1 %.

**12.3 The covariance**

- **From 120 pixels** the filter has 1.35 times the least noise, as Reed, Mallett and Brennan's rule says. Ledoit and Wolf's shrinkage makes it 2.23, because it pulls forty times harder than is best here. Ten patterns with the instrument's noise as the floor give 1.12, and the instrument's noise added to the plain covariance 1.14.

**12.4 The smallest plume**

- **The bell curve fails in the tail**: 110 clean pixels lie above 4 noises where it expects 6.
- **Half of the leaks are found** at 246 kg/h in a wind of 3 m/s, if five touching pixels have to be above 3 noises. That rule has 12 false finds in 282 km², and finds 11 of the 12 published plumes.

| File | What it is |
|---|---|
| `cut_scenes.py` | Writes `scenes/`: four pieces of Tanager-1 scenes, with an estimate of the noise of each channel. Not a stage: `scenes.dvc` holds what it wrote |
| `scene.py` | Reads them: the desert, a city (Buenos Aires, with a landfill) and farmland (Flevoland) on two days. Chapters 11 to 16 share them |
| `target.py` | Methane's fingerprint in the channels of a scene, from the light model of `reports/ftm-full-light` |
| `ground.py` | The desert, its plumes, and the ground without them |
| `figures.py`, `maps.js` | What the figures of the pages share |
| `fits/<name>.json` | Every number of a page |
| `html/<page>/<page>.mjs` | Every figure of a page in one module: what the page loads. Beside it, one HTML file a figure |

```bash
pixi run data-pull --recursive reports/ftm-matched-filter reports/ftm-full-light
pixi run dvc repro reports/ftm-matched-filter/dvc.yaml
cp reports/ftm-matched-filter/html/*/*.mjs ../plumax/docs/methane/figures/   # plumax holds a copy of each module
```

Sources: Tanager-1 core imagery, © Planet Labs PBC, CC BY 4.0, cut and stored in whole numbers here; the plumes that come with it, by Carbon Mapper; and the sources of `reports/ftm-full-light` for the light model.
