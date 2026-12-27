# The two dials of kernel ridge

The figures and numbers of tutorial 5.1 of kernellib's [kernel tutorials](https://jejjohnson.github.io/kernellib/kern-dials/): kernel ridge regression over 8 lengths and 10 ridges. The data are the pixels of [`kern-split-window/`](../kern-split-window/), GOES-16 with drifting buoys: a random 1,000 of the 3,568 for the map of the dials.

| Setting | Length | Ridge | Seen, °C | One pixel left out, °C | One day left out, °C | Free numbers |
|:--|--:|--:|--:|--:|--:|--:|
| Nearly no smoothing | 0.25 | 1e-6 | 0.00 | 3.04 | 3.33 | 1,000 |
| Best with one pixel left out | 4 | 1e-4 | 0.57 | 0.62 | 0.68 | 78 |
| Best with one day left out | 16 | 1e-3 | 0.63 | 0.64 | 0.65 | 14 |

- **Learn from below 50° of slant, guess above** (2,015 and 1,553 pixels): line 1.27 °C, RBF of length 2 5.05, RBF of length 16 1.24, line + RBF of length 2 1.39. The same edge pixels, guessed from the other days with their edges: 0.96, 0.95, 0.84, 0.85.
- **Learn from 50 to 2,000 pixels, guess all** (each day from the other days): the line goes from 0.80 to 0.77 °C, the RBF of length 16 from 0.74 to 0.67. It wins in all 30 draws, by 0.04 to 0.10 °C. Its setting was chosen on the same days.
- **The number of free numbers** counts the kernel part, without the mean. **It is not a score:** length 2 with ridge 10 has 12 of them and an error of 1.46 °C, length 16 with ridge 0.001 has 14 and 0.65 °C.

| File | What it is |
|---|---|
| `fits/dials.json` | The numbers of the page |
| `html/<figure>.html` | One figure a file, that needs no network |
| `html/dials.mjs` | Every figure in one module: what the tutorial's page loads |
| `ridge.py` | The fit, the days left out, and the leave-one-out errors of all ridges from one eigendecomposition |
| `dials.js` | The drawing code. The tools it shares with the series are in [`kern-gulf-stream/`](../kern-gulf-stream/) |
| `check.py` | The formulas against slow versions of themselves |

```bash
pixi run data-pull --recursive reports/kern-two-dials reports/kern-split-window
pixi run dvc repro reports/kern-two-dials/dvc.yaml      # the numbers (74 seconds on four cores) and every figure
cp reports/kern-two-dials/html/dials.mjs ../kernellib/docs/kern/figures/
```
