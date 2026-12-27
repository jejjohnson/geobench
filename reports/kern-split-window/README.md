# Two routes to bend a line

The figures and numbers of tutorial 4.2 of kernellib's [kernel tutorials](https://jejjohnson.github.io/kernellib/kern-routes/): bend a linear method with new columns, or with another dot product. The sea temperature of 595 drifting buoys is guessed from three infrared channels of GOES-16 and the slant of its view: 3,568 clear pixels on twelve days of 2021. Each day is guessed from the other eleven, which also choose the ridge and the length.

| Method | Error, °C | Above 60° of slant (592 pixels), °C |
|:--|--:|--:|
| Not corrected | 6.23 | 7.05 |
| A tree | 1.00 | 1.27 |
| Straight line | 0.76 | 0.99 |
| Straight line, with 1/cos of the slant | 0.68 | 0.80 |
| Products of two, of three, of four | 0.68, 0.67, 0.71 | 0.76, 0.74, 0.90 |
| RBF | 0.67 | 0.76 |
| The agency's own temperature | 0.58 | 0.67 |

- **The two routes agree** to 1e-9 °C with products of three. 35 columns take 0.004 s, 3,568 rows take 1.9 s.
- **50 random waves** (100 columns) are as good as the RBF, 0.67 °C.
- **Turned columns:** the tree moves between 0.87 and 1.13 °C, the line and the products don't move.
- The agency's flag chose the pixels, together with its cloud mask, so its own temperature has an advantage.

| File | What it is |
|---|---|
| `data/` | The pixels with their buoys and one picture, from `fetch_data.py`, which names the sources |
| `fits/routes.json`, `fits/guesses.npz` | The numbers of the page, and the guesses of each method |
| `html/<figure>.html` | One figure a file, that needs no network |
| `html/routes.mjs` | Every figure in one module: what the tutorial's page loads |
| `model.py` | Which pixels count, the products, the kernels, the random waves and the tree |
| `geometry.py` | Where a place is in the picture, and how slanted the satellite looks at it |
| `routes.js` | The drawing code. The tools it shares with the series are in [`kern-gulf-stream/`](../kern-gulf-stream/) |
| `check.py` | The formulas against slow versions of themselves |

```bash
pixi run data-pull --recursive reports/kern-split-window
pixi run dvc repro reports/kern-split-window/dvc.yaml      # the numbers (four minutes on four cores) and every figure
cp reports/kern-split-window/html/routes.mjs ../kernellib/docs/kern/figures/
```
