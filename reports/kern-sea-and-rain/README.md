# What the sea and the rain share

The figures and numbers of tutorial 6.2 of kernellib's [kernel tutorials](https://jejjohnson.github.io/kernellib/kern-pair/): CCA and kernel CCA. The data are monthly maps of the tropical Pacific from 1979 to 2025: sea surface temperature (ERSST v5, 1,674 cells) and rain (GPCP v2.3, 1,088 cells), without the mean of each calendar month. We learn from 1979 to 2004, choose the settings on 2005 to 2011, and test on 2012 to 2025.

| Correlation in new years (5 to 95 %, whole years drawn again) | First pair | Second | Third |
|:--|--:|--:|--:|
| Whole maps, linear kernel | 0.91 (0.85 to 0.94) | 0.75 (0.64 to 0.83) | 0.37 (0.26 to 0.46) |
| Whole maps, RBF | 0.88 (0.75 to 0.92) | 0.75 (0.63 to 0.84) | 0.56 (0.31 to 0.71) |
| Niño 3.4 and the map of the rain, linear | 0.92 (0.85 to 0.95) | none | none |
| Niño 3.4 and the map of the rain, RBF | 0.92 (0.82 to 0.95) | 0.60 (0.45 to 0.74) | |

- **Without a penalty** the correlation on the learned months is 1.00, also with the rain of wrong years (20 shuffles).
- **With whole maps** the RBF brings no sure gain. The first two pairs show nearly the same maps. The third ones are different patterns, that of the RBF 0.19 better (-0.06 to 0.39), and the linear one partly follows the trend.
- **With one number for the sea** the linear kernel has one pair only. The RBF finds a second one, a bowl: the rain doesn't follow the sea in a straight line.
- The settings are chosen for the mean correlation of the first three pairs (maps) or two (one number). The penalty is a share of the largest eigenvalue of each side.

| File | What it is |
|---|---|
| `data/months.npz` | The maps, tracked with DVC. `fetch_data.py` got them from NOAA's CoastWatch and NCEI |
| `fits/pair.json` | The numbers of the page, and the settings |
| `html/<figure>.html` | One figure a file, that needs no network |
| `html/pair.mjs` | Every figure in one module: what the tutorial's page loads |
| `pair.py` | The maps, and kernel CCA from two kernel PCAs (the components are those of [`kern-moving-layer/`](../kern-moving-layer/)) |
| `pair.js` | The drawing code. The tools it shares with the series are in [`kern-gulf-stream/`](../kern-gulf-stream/) |
| `check.py` | Kernel CCA against the textbook, the penalised problem, and a parabola |

```bash
pixi run data-pull --recursive reports/kern-sea-and-rain
pixi run dvc repro reports/kern-sea-and-rain/dvc.yaml      # the numbers (half a minute on four cores) and every figure
cp reports/kern-sea-and-rain/html/pair.mjs ../kernellib/docs/kern/figures/
```
