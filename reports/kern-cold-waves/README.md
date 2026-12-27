# Cold waves between seven buoys

The figures and numbers of tutorial 3b.1 of kernellib's [kernel tutorials](https://jejjohnson.github.io/kernellib/kern-difference/): differences and distances. Cold waves travel to the west along 2° N in the Pacific. We read one line of NOAA's daily sea temperature at seven places, every third day, and guess the rest with a kernel of the distance and with a kernel of the difference.

The error on the 8,480 cells between the buoys that nobody read, from 280 readings:

| How the gaps are filled | Error |
|:--|--:|
| The mean of the readings | 1.34 °C |
| Straight lines between the buoys | 0.77 °C |
| RBF of the distance, settings of the best evidence | 0.77 °C |
| RBF of the distance, with the two lengths that are best for the hidden cells | 0.73 °C |
| Straight lines along the tilt | 0.57 °C |
| RBF of the difference, settings of the best evidence (0.45° a day to the west) | 0.51 °C |

The evidence of the distance is flat for every length in longitude below 2°, and the error goes from 0.8 to 1.2 °C there. `fit` takes the longest length that is less than 0.1 nats below the best.

| File | What it is |
|---|---|
| `data/line.npz` | The line: 120 days from 20 July 2010, 83 longitudes (`fetch_data.py`) |
| `fits/difference.json` | The numbers of the page |
| `html/<figure>.html` | One figure a file, that needs no network |
| `html/difference.mjs` | Every figure in one module: what the tutorial's page loads |
| `waves.py` | The buoys, the kernel and its evidence |
| `difference.js` | The drawing code |
| `check.py` | The kernel and the evidence against their definitions |

```bash
pixi run data-pull --recursive reports/kern-cold-waves
pixi run dvc repro reports/kern-cold-waves/dvc.yaml      # the numbers (about a minute on four cores) and every figure
cp reports/kern-cold-waves/html/difference.mjs ../kernellib/docs/kern/figures/
```
