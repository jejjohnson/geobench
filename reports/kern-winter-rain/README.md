# Two spaces, one answer

The figures and numbers of tutorial 4.1 of kernellib's [kernel tutorials](https://jejjohnson.github.io/kernellib/kern-spaces/): ridge regression with one weight for each column or one weight for each row. The rain of Florida from December to February is guessed from the map of the sea temperature in November: 76 winters (1950/51 to 2025/26) and 10,988 cells.

- **The two solves agree** to 4e-15, on a quarter of the cells.
- **Seconds:** 10.9 s with a weight for each of the 10,988 cells, 0.005 s with a weight for each of the 76 winters. With 6 columns and 10,000 rows it is the other way round, 0.0006 s against 8.3 s.
- **Each winter from the others:** 57 mm off with all cells, 58 mm with one number, how warm the middle of the Pacific is, and 76 mm with the mean. That is a tie between the map and the number. With the rain shuffled, the best of 1,000 tries is 62 mm.
- **Each winter from the ones before,** 1990/91 to 2025/26: 58, 60 and 80 mm.
- **The winter 2026/27,** which was not over when this was made: 351 mm from all cells, 383 mm from the middle of the Pacific. The mean is 228 mm.

| File | What it is |
|---|---|
| `data/` | The maps and the rain, from `fetch_data.py`, which names the sources |
| `fits/spaces.json`, `fits/maps.npz` | The numbers of the page, and the maps of the weights and of the patterns |
| `fits/clock.json` | Seconds in both spaces, on the machine that ran it |
| `html/<figure>.html` | One figure a file, that needs no network |
| `html/spaces.mjs` | Every figure in one module: what the tutorial's page loads |
| `model.py` | The two solves, the leave-one-out errors and the forecast |
| `spaces.js` | The drawing code. The tools it shares with the series are in [`kern-gulf-stream/`](../kern-gulf-stream/) |
| `check.py` | The formulas against slow versions of themselves |

```bash
pixi run data-pull --recursive reports/kern-winter-rain
pixi run dvc repro reports/kern-winter-rain/dvc.yaml      # the numbers (under a minute on four cores) and every figure
cp reports/kern-winter-rain/html/spaces.mjs ../kernellib/docs/kern/figures/
```
