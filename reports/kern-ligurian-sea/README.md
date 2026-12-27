# Eight base kernels, ten years at one place

The figures and numbers of tutorial 2.1 of kernellib's [kernel tutorials](https://jejjohnson.github.io/kernellib/kern-base/): the temperature near the surface at DYFAMED, a station 50 km off Nice, measured by a ship about once a month. Eight kernels fit the same 43 cruises (1998 to 2001) with ridge regression, and 54 later cruises (2002 to 2007) judge them. The station, its data and the four pictures in `recipe.js` serve the other pages of chapter 2 as well.

- **Between the cruises** the RBF, the Matérns and the rational quadratic are nearly equal: 1.48 to 1.61 °C when each cruise is guessed from the others.
- **After the last cruise** they know nothing: 3.0 to 4.5 °C, and the mean alone gives 3.18. The worst is the Matérn 5/2, whose best settings are 0.7 years and 20 °C. Longer settings are as good between the cruises and much worse after them.
- **The linear and the cubic kernel** fit nothing here: the best that leave-one-out finds is no trend, so they end at the mean.
- **The periodic kernel** is off by 1.20 °C over six years. Two waves a year are even better, 1.05.
- **The sea is rough.** The buoy at the same place, hour by hour and without its season, changes like a Matérn 1/2 with a length of 9 days, for lags from one day to one month.

| File | What it is |
|---|---|
| `data/` | The cruises, the buoy and the coast, from `fetch_data.py`, which names the sources |
| `fits/base.json` | The numbers of the page |
| `html/<figure>.html` | One figure a file, that needs no network |
| `html/base.mjs` | Every figure in one module: what the tutorial's page loads |
| `model.py` | The kernels and the ridge regression |
| `recipe.js` | The four pictures of a kernel: its curve, its matrix, three draws, one fit |
| `base.js` | The drawing code of this page. The tools it shares with the series are in [`kern-gulf-stream/`](../kern-gulf-stream/) |
| `check.py` | The kernels and the leave-one-out errors against other ways to compute them |

```bash
pixi run data-pull --recursive reports/kern-ligurian-sea
pixi run dvc repro reports/kern-ligurian-sea/dvc.yaml      # the numbers and every figure (seconds)
cp reports/kern-ligurian-sea/html/base.mjs ../kernellib/docs/kern/figures/
```
