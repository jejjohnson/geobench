# A map from the buoys of one hour

The figures and numbers of tutorial 5.4 of kernellib's [kernel tutorials](https://jejjohnson.github.io/kernellib/kern-smooth/): the sea temperature between drifting buoys, from an average of the neighbours, from a line through them, and from a solve. The data are the good buoy readings of [`kern-split-window/`](../kern-split-window/), cloudy places too: 15:00 UTC on the 15th of each month of 2021, 519 to 612 buoys in an hour, 6,883 together. The sea and land cells of the map come from [`kern-world-map/`](../kern-world-map/).

A fifth of the buoys is hidden at a time, and each hour uses the setting that is best in the eleven others:

| Error at hidden buoys, °C | RBF | Matérn 1/2 |
|:--|--:|--:|
| Nearest buoy | 1.33 | 1.33 |
| Average | 1.21 (200 km) | 1.16 (100 km) |
| Average, groups share a vote | 1.20 (300 km) | |
| Local line | 1.00 (300 km) | 0.95 (150 km) |
| Solve | 1.04 (1,000 km, ridge 0.01) | 0.91 (32,000 km, ridge 0.001) |

- **Edges.** Where the neighbours are all around, the average, the line and the solve (RBF) are the same, 0.7 °C. In the most one-sided fifth they have 1.97, 1.47 and 1.62 °C.
- **Shape.** With the RBF the solve loses against the line in 11 of 12 hours, with the Matérn kernel it wins in all 12. Its length is the longest one that we tried, but from 4,000 km on the error is 0.91 to 0.92 °C.
- **Distance.** The average with distances along the surface, where the RBF is not a valid kernel, has the same error, 1.21 °C.

| File | What it is |
|---|---|
| `fits/smooth.json` | The numbers of the page |
| `html/<figure>.html` | One figure a file, that needs no network |
| `html/smooth.mjs` | Every figure in one module: what the tutorial's page loads |
| `buoys.py` | The buoys, the three ways, and the test at hidden buoys |
| `smooth.js` | The drawing code. The tools it shares with the series are in [`kern-gulf-stream/`](../kern-gulf-stream/) |
| `check.py` | The three ways against slow versions of themselves |

```bash
pixi run data-pull --recursive reports/kern-buoy-map reports/kern-split-window reports/kern-world-map
pixi run dvc repro reports/kern-buoy-map/dvc.yaml      # the numbers (a minute and a half on four cores) and every figure
cp reports/kern-buoy-map/html/smooth.mjs ../kernellib/docs/kern/figures/
```
