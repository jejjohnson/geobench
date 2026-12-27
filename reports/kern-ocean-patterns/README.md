# How many patterns a kernel holds

The figures and numbers of tutorial 3.2 of kernellib's [kernel tutorials](https://jejjohnson.github.io/kernellib/kern-rank/): how much does it hold? We read the world maps of `../kern-world-map/` at up to 3,000 places, with a noise of 0.5 °C that we add ourselves, and count how many patterns of the kernel survive the noise: the sum of eigenvalue / (eigenvalue + noise variance), so a soft pattern counts for a part.

Length and size are chosen on the Decembers of 2001 to 2010. The errors are the mean of 2011 to 2020, in °C, and the count is for 2015, all with 3,000 readings.

| Kernel | Length, km | Size, °C | Patterns that it holds | Error | 300 largest patterns | Bumps at 300 places | 300 readings only |
|:--|--:|--:|--:|--:|--:|--:|--:|
| RBF | 1,000 | 0.5 | 260 | 0.222 | 0.231 | 0.248 | 0.412 |
| Matérn 3/2 | 2,000 | 0.8 | 350 | 0.218 | 0.231 | 0.256 | 0.413 |
| Matérn 1/2 | 5,000 | 1.2 | 909 | 0.221 | 0.233 | 0.276 | 0.412 |

| File | What it is |
|---|---|
| `fits/patterns.json`, `fits/maps.npz` | The numbers of the page, and the maps and patterns of 2015 |
| `html/<figure>.html` | One figure a file, that needs no network |
| `html/rank.mjs` | Every figure in one module: what the tutorial's page loads |
| `patterns.py` | The noisy readings, the count, and the fit with bumps at a few places |
| `rank.js` | The drawing code |
| `check.py` | The count against the identities that it has to fulfil |

```bash
pixi run data-pull --recursive reports/kern-world-map reports/kern-ocean-patterns
pixi run dvc repro reports/kern-ocean-patterns/dvc.yaml      # the numbers (two minutes on four cores) and every figure
cp reports/kern-ocean-patterns/html/rank.mjs ../kernellib/docs/kern/figures/
```
