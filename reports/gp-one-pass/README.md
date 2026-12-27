# One pass over the Mozambique Channel, and the best settings against all of them

The data, fits and figures of tutorial 13.3 of the GP series in pyrox (`docs/gp/gp_ridge.md`): what one short record says about the size and the width of a Gaussian process, and what it costs to use only the best values. The readings are the sea level along one track of Sentinel-6 (Copernicus Marine, 1 Hz), visited every ten days in 2022 and 2023. Each of 65 visits is fitted alone, on 400 km, and forecasts the 290 km north of it. An average is scored as one Gaussian with its mean and variance.

| 2,666 hidden readings | Typical error | Inside, should be 95 % | Nats for a reading |
|---|--:|--:|--:|
| Highest evidence | 24.5 cm | 78 % | −5.09 |
| Best with prior, in cm and km | 22.3 cm | 77 % | −5.11 |
| Best with prior, in logarithms | 22.6 cm | 79 % | −4.85 |
| Average, our prior | 22.5 cm | 83 % | −4.63 |
| Average, wide prior | 24.7 cm | 86 % | −4.66 |
| Best settings of the 64 other visits | 21.6 cm | 91 % | −4.31 |

What came out:

- **The good settings of one pass form a ridge**: within two nats the width goes from 131 to 1,071 km and the size from 21 cm to 2.9 m. The highest points of the 65 visits go from 55 to 409 km.
- **Without a prior there is no average.** With a flat prior in cm and km the middle of the width is at 597, 1,271, 3,401 or 27,857 km, if one stops at 1,000, 3,000, 10,000 or 100,000 km.
- **The prior and the average each give about 0.2 nats for a reading**, and knowing the settings from the other visits another 0.3. No way reaches 95 %.
- **The 90 % ranges are honest for the size (61 of 65) and the width (62), and not for the noise (36)**, which really changes from visit to visit.

| File | What it is |
|---|---|
| `data/` | The visits and the coast, from `fetch_data.py`, which names the sources |
| `fits/passes.json`, `passes.npz` | Every visit on a grid of settings: best values, ranges, forecasts and their scores |
| `fits/one.json`, `one.npz` | One visit with NUTS, the slope of the ridge, and the flat prior |
| `html/<figure>.html` | One figure a file, that needs no network |
| `html/ridge.mjs` | Every figure in one module: what the tutorial's page loads |
| `ridge.js` | The drawing code, without the numbers. The small tools and the styles are from [`gp-four-forms/`](../gp-four-forms/), [`gp-many-functions/`](../gp-many-functions/), [`gp-two-coasts/`](../gp-two-coasts/), [`gp-ozone-hole/`](../gp-ozone-hole/) and [`gp-red-tide/`](../gp-red-tide/) |
| `model.py` | The visits, and the exact posterior on a grid |
| `check.py` | The grid against dense algebra, and NUTS against the grid |

```bash
pixi run data-pull --recursive reports/gp-one-pass
pixi run dvc repro reports/gp-one-pass/dvc.yaml      # the fits (about a minute) and every figure
```

The fits use the environment of [`gp-ships-and-drifters/`](../gp-ships-and-drifters/). pyrox holds a copy of the module. After a change here, copy it over:

```bash
cp reports/gp-one-pass/html/ridge.mjs ../pyrox/docs/gp/figures/
```
