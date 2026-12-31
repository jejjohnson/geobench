# Sea level maps that lost their dates

The figures and numbers of tutorial 6.3 of kernellib's [kernel tutorials](https://jejjohnson.github.io/kernellib/kern-order/): Laplacian eigenmaps, which are kernel PCA with a kernel built from neighbours. The data are NOAA's daily sea level maps of the western Gulf of Mexico (1,240 cells) while an eddy of the Loop Current crossed it, in 2019, 2020 and 2022. We take one map every five days, and look whether a method finds their order without the dates.

| Rank correlation with the dates | 2019 | 2020 | 2022 |
|:--|--:|--:|--:|
| PCA, first component | 0.83 | 0.63 | 0.87 |
| Kernel PCA with an RBF, the best of six lengths (chosen with the dates) | 0.83 | 0.63 | 0.87 |
| Graph of three neighbours, smoothest eigenvector | 1.00 | 1.00 | 1.00 |

| New maps, the days between: median error of the date, days | 2019 | 2020 | 2022 |
|:--|--:|--:|--:|
| Date of the closest old map | 1.5 | 2.0 | 2.0 |
| Mean of the neighbours | 0.8 | 0.6 | 0.9 |
| Locality-preserving projections, 10 components | 2.2 | 5.1 | 4.8 |
| Locality-preserving projections, 30 components | 2.8 | 3.9 | 3.5 |

- **Too few neighbours** and the graph falls into pieces. This also happens with a map for each day and three neighbours. **Too many** (15 to 20 of 50) and edges cut across the bend.
- **The season** is in the maps too: in 2020 the first component of PCA follows the mean level of the Gulf (0.95). Without the mean of each map the result is the same (PCA 0.84, 0.61, 0.86, and the graph 1.00).
- **With a map a month** and two neighbours the order depends on the first day: 0.48 to 1.00 in 2020, 0.80 in the middle.
- **The commute-time kernel**, the pseudo-inverse of the graph Laplacian, has as its largest component the smoothest eigenvector of L v = λ v (`fit.py` asserts it). The eigenmap solves L v = λ D v, so the two coordinates are not the same, but the order is as good.

| File | What it is |
|---|---|
| `data/gulf.npz` | The maps, tracked with DVC. `fetch_data.py` got them from NOAA's CoastWatch server |
| `fits/order.json` | The numbers of the page |
| `html/<figure>.html` | One figure a file, that needs no network |
| `html/order.mjs` | Every figure in one module: what the tutorial's page loads |
| `order.py` | The maps, the graph, eigenmaps and the linear projection (PCA is that of [`kern-moving-layer/`](../kern-moving-layer/)) |
| `order.js` | The drawing code. The tools it shares with the series are in [`kern-gulf-stream/`](../kern-gulf-stream/) |
| `check.py` | A chain and a spiral with known answers, and the eigenvalue problem |

```bash
pixi run data-pull --recursive reports/kern-lost-dates
pixi run dvc repro reports/kern-lost-dates/dvc.yaml      # the numbers and every figure, in seconds
cp reports/kern-lost-dates/html/order.mjs ../kernellib/docs/kern/figures/
```
