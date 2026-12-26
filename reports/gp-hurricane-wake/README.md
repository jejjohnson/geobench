# The cold wake of a hurricane, from 59 million pixels

The data, fits and figures of tutorial 10.2 of the GP series in pyrox (`docs/gp/gp_svgp.md`): the sea surface temperature of GOES-16 around Hurricane Lee, 25 nights of September 2023, 59,222,335 good pixels. The table of the exact GP has 28,000 TB, and even the bound with inducing places needs 26 minutes for one look at all of them. Here the bound is a sum over the readings, and a random thousand of them are enough for one step: 600 steps see 1 % of the pixels and take four minutes on four cores.

**On 15 September, 0.61 million km² were more than 1 °C colder than on the 7th** (0.57 to 0.65, within 400 km of the track). The largest cooling is 2.6 °C, about 80 km to the right of the track.

**59 million pixels are not 59 million opinions.** What a first map leaves over is correlated over 42 km, and 30 % of it is still there on the next night. If all pixels of a night in a square of 40 km count as one reading, 45,162 groups are left. A batch then takes a random group first, and a random pixel in it second.

| Twelve hidden holes of 250 km and three nights | Error, °C | Inside two bars |
|---|--:|--:|
| Straight line in time, in each square | 0.20 | |
| Exact GP on 5,000 readings | 0.21 | 99 % |
| Batches, every pixel its own error | 0.19 | 46 % |
| Batches, shared errors | 0.18 | 99.6 % |

The gain over the 5,000 readings is 0.029 °C (0.018 to 0.042, 95 % of the draws of whole holes), and over the straight line 0.008 °C (−0.021 to 0.045), so twelve holes don't settle that one. On clear nights the satellite's own pixels are closer to the six buoys (0.16 °C) than the map (0.19 °C). Every method found its settings and places again without the holes.

| File | What it is |
|---|---|
| `data/goes.npz` | 175 looks at the sea (°C, as (value − 10) · 100, 0 for none), with their time and the place of each pixel, from `fetch_wake.py` |
| `data/buoy_*.nc`, `data/track.csv`, `data/land.json` | Six NDBC buoys (NCEI), the track (IBTrACS v04r01) and the coast (Natural Earth) |
| `fits/shared.json` | How far the pixels share their error |
| `fits/fit.json`, `grouped*.npz`, `alone.npz` | The trained settings, places and summaries: 250, 500 and 1,000 places with shared errors, and 1,000 with an error for every pixel |
| `fits/explain.json` | The page's steps on 4,000 readings, against the exact GP |
| `fits/whole.json`, `whole.npz` | One pass over all readings, with the settings of `grouped.npz` |
| `fits/maps.npz`, `wake.json` | The map of every night, and the area of the wake |
| `fits/hidden.json` | The buoys and the twelve holes, by method |
| `html/<figure>.html` | One figure a file, that needs no network |
| `html/svgp.mjs` | Every figure in one module: what the tutorial's page loads |
| `wake.js` | The drawing code, without the numbers. The small tools and the styles are from [`gp-four-forms/`](../gp-four-forms/), [`gp-many-functions/`](../gp-many-functions/) and [`gp-two-coasts/`](../gp-two-coasts/) |
| `model.py` | The readings, the kernel, the summary and the training |

```bash
pixi run data-pull --recursive reports/gp-hurricane-wake
pixi run dvc repro reports/gp-hurricane-wake/dvc.yaml      # about 80 minutes on four cores; `:draw` alone takes seconds
```

pyrox holds a copy of the module. After a change here, copy it over:

```bash
cp reports/gp-hurricane-wake/html/svgp.mjs ../pyrox/docs/gp/figures/
```
