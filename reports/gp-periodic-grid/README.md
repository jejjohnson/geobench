# A periodic grid: solve by FFT

The data, fits and figures of tutorial 5.1 of the GP series in pyrox (`docs/gp/gp_fft.md`): one pass of Sentinel-6 over the Pacific on 24 June 2022, from Kamchatka to Antarctica, with 2,608 readings in a row and none missing. If we close it into a ring, the FFT solves the Gaussian process with one division per wave. The settings are also fitted on all 697 stretches of June to August 2022 in which Sentinel-6 missed no reading for at least 1,000 seconds (921,609 readings).

| Settings (Matérn-3/2) | The pass | The summer |
|---|--:|--:|
| Size of the anomaly | 10.0 cm | 8.25 cm |
| Reach | 82 km | 90.8 km |
| Noise of a reading | 2.34 cm | 2.41 cm |
| Wavelength that is cut in half | 62 km | 76 km |

| Difference from another satellite at a crossing (root mean square) | Within 3 hours (3,195) | Within a day (27,160) |
|---|--:|--:|
| The raw reading | 3.72 cm | 4.00 cm |
| The archive's filter | 2.95 cm | 3.24 cm |
| The filter with first guesses (10 cm, 100 km, 2 cm) | 2.93 cm | 3.21 cm |
| The filter with the settings of the pass | 2.94 cm | 3.23 cm |
| The filter with the settings of the summer | 2.92 cm | 3.19 cm |

So three numbers give a filter as good as the archive's, and fitting them matters most for the error bars. Cutting every stretch in the middle shows what the ring gets wrong at an end: 2.5 cm in the first 30 km, 0.25 cm from 30 to 60 km, and 0.03 cm after that. With the ring as a preconditioner, conjugate gradients find the exact answer for two ends in 5 rounds, against 317 without it.

The model's noise is white and the real one is not: there is up to 26 % more power than expected between 30 and 60 km (the "hump" of low-resolution altimetry), and about a fifth less below 15 km. It also has 28 % too much power around 1,000 km and too little beyond 3,000 km.

| File | What it is |
|---|---|
| `data/runs.npz` | The 697 stretches, longest first: latitude, longitude, the raw height and the archive's smoothed one, cm. The first one is the pass of the page |
| `data/crossings.csv` | Where Sentinel-3A, Sentinel-3B, HY-2B, CryoSat-2 or Jason-3 crossed a stretch within a day: the place in the stretch, the hours between the two, and the other satellite's reading, cm |
| `fits/settings.csv` | The best settings of four kernels, on the pass and on the summer, and of the page's kernel with the exact score of a line, with one error bar |
| `fits/spectrum.csv` | The power by wavelength, on the pass and over the summer, and what the summer's settings expect |
| `fits/crossings.csv` | The misses at the crossings: root mean square, the median as if Gaussian, and what the model expects |
| `fits/ends.csv` | The ring and the exact solve of the halves against the whole stretch, by distance from the cut, and the most rounds of conjugate gradients |
| `fits/timing.csv` | Seconds for one score and for the exact best guess, with the FFT and dense, on the machine that ran it |
| `html/<figure>.html` | One figure a file, that needs no network |
| `html/fft.mjs` | Every figure in one module: what the tutorial's page loads |
| `fft.js` | The drawing code, without the numbers. The small tools and the styles are from [`gp-four-forms/`](../gp-four-forms/) and [`gp-many-functions/`](../gp-many-functions/) |
| `model.py` | The readings, the ring's solve and score, and the exact ones with two ends |
| `fetch_data.py` | How `data/` was made: Copernicus Marine (SEALEVEL_GLO_PHY_L3_MY_008_062), without an account |

```bash
pixi run data-pull --recursive reports/gp-periodic-grid
pixi run dvc repro reports/gp-periodic-grid/dvc.yaml      # the fits (a minute and a half) and every figure
```

pyrox holds a copy of the module. After a change here, copy it over:

```bash
cp reports/gp-periodic-grid/html/fft.mjs ../pyrox/docs/gp/figures/
```
