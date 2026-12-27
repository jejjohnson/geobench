# How long the soil remembers the rain, and priors in three fast forms

The data, fits and figures of tutorial 13.2 of the GP series in pyrox (`docs/gp/gp_fast_priors.md`): priors on the settings of a Gaussian process, written with a sparse precision (a sample site), with two FFTs (the record from white noise) and with a filter (its likelihood as a factor). The readings are the daily soil moisture at Stillwater, Oklahoma, at five depths (U.S. Climate Reference Network): April to September 2013 for the fits, and the same months of 2014 to 2019 as the judge.

| 10 cm, 183 days, runs with a known noise | One gradient | Steps for a draw | Worst independent draws, of 1,200 | Work for an independent draw |
|---|--:|--:|--:|--:|
| Filter (`walk`), the record integrated out | 0.13 ms | 13 | 220 | 9 ms |
| Precision, the record as a parameter | 0.85 ms | 28 | 621 | 47 ms |
| FFT, the record from white noise | 0.09 ms | 577 | 62 | 1,022 ms |

A gradient is timed on one core, with the noise as a fourth setting. The FFT run had 3 divergences and an R-hat of 1.05 to 1.06, the other two are clean. In the leap year 2016 the season starts on 31 March.

What came out:

- **The three forms find the same settings**, and so does a grid with dense algebra: a memory of about ten days at 10 cm, and about a month from 20 cm down (90 %: 12 to 90 days).
- **The form decides what a gradient costs, the way decides how many of them a draw needs.** The cheapest gradient (FFT) was the worst choice, since the readings are precise.
- **A free noise breaks the sampler that holds the record**: four chains of 200 draws are worth three for the noise (R-hat 2.1), without a divergence. With the filter it is fine.
- **Judged by six later seasons**, ten days ahead: the model has the smallest error at 5, 10, 20 and 50 cm. At 20 cm only 88 % are inside of two standard deviations, and at 100 cm "it stays as it is" is better (2.9 against 3.4 %).

| File | What it is |
|---|---|
| `data/` | Rain and moisture, from `fetch_data.py`, which names the source |
| `fits/price.json` | The time of one gradient in each form, for longer and longer records |
| `fits/ways.json`, `ways.npz` | The three forms, the free noise, the five depths, and the forecasts |
| `html/<figure>.html` | One figure a file, that needs no network |
| `html/fast_priors.mjs` | Every figure in one module: what the tutorial's page loads |
| `memory.js` | The drawing code, without the numbers. The small tools and the styles are from [`gp-four-forms/`](../gp-four-forms/), [`gp-many-functions/`](../gp-many-functions/), [`gp-ozone-hole/`](../gp-ozone-hole/) and [`gp-red-tide/`](../gp-red-tide/) |
| `model.py` | The record, the model in its forms, and one run of NUTS |
| `check.py` | The scores and the settings against dense algebra and a grid |

```bash
pixi run data-pull --recursive reports/gp-soil-memory
pixi run dvc repro reports/gp-soil-memory/dvc.yaml      # the fits (about five minutes) and every figure
```

The fits use the environment of [`gp-ships-and-drifters/`](../gp-ships-and-drifters/). pyrox holds a copy of the module. After a change here, copy it over:

```bash
cp reports/gp-soil-memory/html/fast_priors.mjs ../pyrox/docs/gp/figures/
```
