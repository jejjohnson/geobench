# A buoy that is silent for a day and a half, and kernels made of frequencies

The figures and numbers of tutorial 2.5 of kernellib's [kernel tutorials](https://jejjohnson.github.io/kernellib/kern-spectrum/): put weight on frequencies, and get a kernel. The data is the hourly temperature of the sea surface from the buoy in [`kern-ligurian-sea/`](../kern-ligurian-sea/).

- **The spectrum in summer** falls slowly, about as 1/f^1.7, and has a sharp peak at one cycle per day, 17 times above the frequencies next to it.
- **The test:** 23 windows of ten days (summers of 2013 to 2015). We hide the 36 hours in the middle and fill them. The settings are learned on 32 windows of 2008 to 2012, with the evidence.

| Method | Error | Evidence of the 32 windows, nats |
|:--|--:|--:|
| RBF (a bump at zero) | 0.68 °C | 720 |
| straight line over the gap | 0.45 | |
| Matérn 1/2 (a long tail) | 0.44 | 1543 |
| straight line, plus the mean day of the other hours | 0.39 | |
| Matérn 1/2 + a peak at one day | 0.36 | 1764 |
| Matérn 1/2 + a peak at one day + a bump near 1.7 cycles per day | 0.36 | 1789 |
| Matérn 1/2 + a peak at one day with a favourite hour (not stationary) | 0.36 | 1803 |
| three RBF bumps | 0.35 | 1658 |

- **Random waves** come close to a Matérn 1/2 slowly: the largest error is 0.12 with 100 waves, and 0.013 with 10,000.

| File | What it is |
|---|---|
| `fits/spectrum.json` | The numbers of the page |
| `html/<figure>.html` | One figure a file, that needs no network |
| `html/spectrum.mjs` | Every figure in one module: what the tutorial's page loads |
| `spectrum.py` | The kernels and the windows |
| `spectrum.js` | The drawing code |
| `check.py` | The kernels against the integral of their weights |

```bash
pixi run data-pull --recursive reports/kern-buoy-gaps reports/kern-ligurian-sea
pixi run dvc repro reports/kern-buoy-gaps/dvc.yaml      # the numbers (half a minute) and every figure
cp reports/kern-buoy-gaps/html/spectrum.mjs ../kernellib/docs/kern/figures/
```
