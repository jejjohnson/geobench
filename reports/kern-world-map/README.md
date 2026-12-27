# The world map of the sea temperature, and kernels that are none

The figures and numbers of tutorial 3.1 of kernellib's [kernel tutorials](https://jejjohnson.github.io/kernellib/kern-valid/): is it valid? The data is for all pages of chapter 3: how much warmer or colder than normal the sea surface was in December, 2001 to 2020, on a grid of 2 degrees (NOAA's ERSST version 5).

We see 300 places, spread evenly over the sea, and guess the map. The noise is chosen on the Decembers of 2001 to 2010, and the errors are the mean of 2011 to 2020, in °C. The RBF along the surface at 8,000 km takes the largest noise that we allow, 0.3, to survive. The mean of the 300 places has an error of 0.63, and the nearest place 0.39.

| Kernel | Distance | 2,000 km | 5,000 km | 6,000 km | 8,000 km | 8,000 km, noise 0.01 | Smallest eigenvalue at 8,000 km |
|:--|:--|--:|--:|--:|--:|--:|--:|
| RBF | along the surface | 0.35 | 0.49 | 0.52 | 0.59 | **14.4** | −0.17 |
| RBF | through the Earth | 0.35 | 0.41 | 0.41 | 0.41 | 0.50 | 0 |
| Matérn 3/2 | along the surface | 0.29 | 0.30 | 0.31 | 0.40 | 0.40 | −0.006 |
| Matérn 3/2 | through the Earth | 0.29 | 0.30 | 0.30 | 0.30 | 0.34 | 0.00001 |
| Matérn 1/2 | along the surface | 0.31 | 0.31 | 0.31 | 0.31 | 0.31 | 0.007 |

| File | What it is |
|---|---|
| `data.dvc` | The 20 maps, 2001 to 2020. `fetch_data.py` made them |
| `fits/valid.json` | The numbers of the page |
| `html/<figure>.html` | One figure a file, that needs no network |
| `html/valid.mjs` | Every figure in one module: what the tutorial's page loads |
| `globe.py` | The maps, the 300 places, distances on the globe, and the weights of a kernel there |
| `world.js` | The map in the browser, for all pages of chapter 3 |
| `valid.js` | The drawing code of this page |
| `check.py` | Valid and invalid kernels against the theory |

```bash
pixi run data-pull --recursive reports/kern-world-map
pixi run dvc repro reports/kern-world-map/dvc.yaml      # the numbers (a minute) and every figure
cp reports/kern-world-map/html/valid.mjs ../kernellib/docs/kern/figures/
```
