# One kernel, read four ways

The figures and numbers of tutorial 1.1 of kernellib's [kernel tutorials](https://jejjohnson.github.io/kernellib/kern-readings/): a ship crosses the Gulf Stream and sends its water temperature every 37 km (about every two hours), and one curve through the 19 readings is computed with similarities, with features, with a covariance and with a penalty.

- **The same curve four times.** The largest difference along 667 km is 1e-14 °C between 19 similarities, 115 bumps, and 81 waves with a price. Learned from 100,000 simulated crossings it is about 0.01 °C.
- **Sooner than rounding error:** 39 bumps are 0.02 °C away, 20 wavelengths 0.001 °C.
- **Against the ship's record of every minute:** off by 0.58 °C, averaged over 37 places for the first reading. Straight lines between the readings: 0.56 °C. The nearest reading: 0.72 °C. The band of two standard deviations holds 90 % of the minutes.
- **The edge of the current** (20 °C) comes out at 438 km. The ship met it at 430 km. Within 60 km of it the error is 0.99 °C, elsewhere 0.43 °C.

| File | What it is |
|---|---|
| `data/` | The ship's record and the coast, from `fetch_data.py`, which names the sources |
| `fits/four.json` | How far apart the four ways are, and the test on every minute |
| `html/<figure>.html` | One figure a file, that needs no network |
| `html/readings.mjs` | Every figure in one module: what the tutorial's page loads |
| `model.py` | The readings and the four ways |
| `readings.js` | The drawing code of this page, without the numbers |
| `module.py`, `kern.js` | What puts a page's figures together, and the linear algebra they share: the other reports of the kernel series import both |
| `check.py` | The four ways against each other and against textbook formulas |

```bash
pixi run data-pull --recursive reports/kern-gulf-stream
pixi run dvc repro reports/kern-gulf-stream/dvc.yaml      # the numbers and every figure (seconds)
cp reports/kern-gulf-stream/html/readings.mjs ../kernellib/docs/kern/figures/
```
