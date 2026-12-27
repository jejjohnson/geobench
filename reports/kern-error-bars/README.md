# The error bars of a Gaussian process

The figures and numbers of tutorial 5.2 of kernellib's [kernel tutorials](https://jejjohnson.github.io/kernellib/kern-bars/): the kernel ridge fit of [`kern-two-dials/`](../kern-two-dials/) with an error bar and a score, on the same pixels of GOES-16 with drifting buoys ([`kern-split-window/`](../kern-split-window/)).

- **The score** (log evidence, 1,000 pixels): RBF of length 8 −998 nats, line + RBF of length 2 −1,005, RBF of length 2 −1,053, line −1,150.
- **New days**, 3,568 pixels, each day from the known pixels of the others: error 0.69 °C, bar 0.63 °C, 79 % inside one bar, 96 % inside two. The bar is flat, but the typical error (1.48 times the median) goes from 0.4 °C in the middle of the picture to 0.67 °C at the edge, and everywhere a few errors are far outside.

| Learn from below 50° of slant, guess above | Error, °C | Bar, °C | Inside two bars | Error of the 80 % with the shortest bars, °C |
|:--|--:|--:|--:|--:|
| Straight line | 1.27 | 0.49 | 60 % | 1.23 |
| RBF, length 2 | 5.19 | 0.93 | 76 % | 1.50 |
| RBF, length 8 | 1.95 | 0.61 | 73 % | 0.98 |
| Line + RBF, length 2 | 1.25 | 0.60 | 69 % | 1.14 |

The distance to the mean of the known rows sorts the guesses as well as the bars: 1.13 °C for the RBF of length 2 with 80 % of them. The slant alone doesn't (4.68 °C).

| File | What it is |
|---|---|
| `fits/bars.json` | The numbers of the page |
| `html/<figure>.html` | One figure a file, that needs no network |
| `html/bars.mjs` | Every figure in one module: what the tutorial's page loads |
| `bars.py` | The guess, its variance, the size of the kernel and the evidence |
| `bars.js` | The drawing code. The tools it shares with the series are in [`kern-gulf-stream/`](../kern-gulf-stream/) |
| `check.py` | The formulas against slow versions of themselves |

```bash
pixi run data-pull --recursive reports/kern-error-bars reports/kern-split-window
pixi run dvc repro reports/kern-error-bars/dvc.yaml      # the numbers (22 seconds on four cores) and every figure
cp reports/kern-error-bars/html/bars.mjs ../kernellib/docs/kern/figures/
```
