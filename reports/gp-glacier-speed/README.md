# The speed of a glacier through twelve years, from 211,752 readings

The data, fits and figures of tutorial 10.4 of the GP series in pyrox (`docs/gp/gp_whitened.md`): the speed of Sermeq Kujalleq (Jakobshavn Isbræ) in Greenland, every 500 m along 48 km of its centre line, from 4,214 pairs of Landsat and Sentinel-2 images (ITS_LIVE, version 2). The table of the exact GP has 359 GB. An SVGP with 2,700 inducing places on a grid sums everything up. For Gaussian noise its best summary is one linear regression in whitened weights, so it is one solve and no training.

**The glacier.** In 2018 and 2019 it was 27 ± 1 % slower at the front than in 2014 and 2015, 19 ± 1 % at 20 km inland and 8 ± 1 % at 48 km. The fastest day of the summer of 2021 came about a month later at 40 km than at the front.

**What whitening repairs.** Condition numbers with all readings, for finer and finer places:

| Places | Raw, to solve with | Raw, curvature of the bound | Whitened | Raw map in single precision |
|--:|--:|--:|--:|:--|
| 195 | 1.2e7 | 1.1e3 | 2.3e4 | works |
| 532 | 5.1e8 | 1.3e4 | 2.7e4 | no Cholesky factor |
| 2,700 | 3.1e11 | 3.3e6 | 2.7e4 | no Cholesky factor |

So whitening always helps the solve, but it only helps gradient steps when the places are close together: until fewer than 10 nats are missing, the mean needs 56 times fewer steps with 2,700 places, and six times more with 532.

**Against the exact GP**, on 100 pairs of 2021 (4,463 readings): 6.2 of 15,443 nats are missing with 2,700 places, and the map differs by 0.1 %.

**Hidden readings.** Typical error in % of the usual speed, and the share inside two error bars:

| | 45 hidden days in each of 11 years | A tenth of the pairs | Radar in the polar night |
|---|--:|--:|--:|
| Same month of the other years | 8.9 | 10.6 | 13.7 |
| Straight line between monthly means | 4.9 | 3.3 | 4.3 |
| Exact GP on 5,000 random readings | 3.9, 97 % | 3.5, 96 % | 4.8, 98 % |
| SVGP, 195 places | 5.0, 95 % | 3.9, 97 % | 5.6, 93 % |
| SVGP, 909 places | 5.3, 79 % | 3.4, 96 % | 5.4, 91 % |
| SVGP, 2,700 places | 3.9, 96 % | 3.2, 96 % | 4.6, 97 % |

The hidden readings help with nothing: the usual speeds, the search for false matches and the settings of the first two columns are redone without them. False matches among the hidden readings (146 of 46,663, and 56 of 21,287) are found with all readings and left out of the table. With them, the first column says 5.6 for the line, 4.8 for the exact GP and 4.7 for the SVGP (`with_false` in `fits/hidden.json`).

All readings are hardly better than 5,000 of them. The readings of one pair within 5 km share their error, so 211,752 readings are only 25,879 groups, and the settings are fitted on one reading of each group. If the bound sees all of them, it takes the noise for far too small: with 195 places, a small detail of 1.0 % and a factor of 0.40 on the provider's errors, instead of 3.1 % and 1.14.

Not in the model: a delay along the glacier, and the ocean. The radar (Sentinel-1) reads about 2 % less than the others near the front, which is taken out place by place.

| File | What it is |
|---|---|
| `data/speed.npz` | Every reading of the 97 places, with its pair of images, day, error and satellite, from `fetch_speed.py` |
| `data/mean_speed.npz` | The mean speed around the glacier, for the map |
| `data/times.csv` | Seconds and memory of the page's own code on all readings, from `in_page.py`. A measurement, run once |
| `fits/settings.json` | The settings with the highest bound on four grids of places, those of the exact GP on 3,000 readings, those from all readings of each group, and those without the hidden readings |
| `fits/explain.json` | The page's steps: condition numbers, single precision, gradient steps, and the bound against the exact GP |
| `fits/map.json`, `map.npz` | The map with its error bar, and the slow-down and the summer peak from 200 samples |
| `fits/hidden.json` | The hidden weeks, the hidden tenth of the pairs and the radar, by method |
| `html/<figure>.html` | One figure a file, that needs no network |
| `html/whitened.mjs` | Every figure in one module: what the tutorial's page loads |
| `glacier.js` | The drawing code, without the numbers. The small tools and the styles are from [`gp-four-forms/`](../gp-four-forms/), [`gp-many-functions/`](../gp-many-functions/) and [`gp-two-coasts/`](../gp-two-coasts/) |
| `model.py` | The kernel, the noise, the sums and the bound |
| `check.py` | All of these against dense algebra, on 400 readings |

```bash
pixi run data-pull --recursive reports/gp-glacier-speed
pixi run dvc repro reports/gp-glacier-speed/dvc.yaml      # about 10 minutes on four cores; `:draw` alone takes seconds
```

pyrox holds a copy of the module. After a change here, copy it over:

```bash
cp reports/gp-glacier-speed/html/whitened.mjs ../pyrox/docs/gp/figures/
```
