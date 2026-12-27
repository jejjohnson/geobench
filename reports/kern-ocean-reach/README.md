# How to choose the length of a kernel

The figures and numbers of tutorial 3.3 of kernellib's [kernel tutorials](https://jejjohnson.github.io/kernellib/kern-reach/): how far does it reach? We read the world maps of `../kern-world-map/` with a noise of 0.5 °C (as in `../kern-ocean-patterns/`), choose the length in each of the ten Decembers from 2011 to 2020, and look at the error of the map.

The Matérn 3/2 with 1,000 readings, spread evenly or with 60 % of them in the North Atlantic. Lengths are the median of ten years in km, and errors are their mean in °C.

| Way to choose | Even: length | Even: error | Crowded: length | Crowded: error |
|:--|--:|--:|--:|--:|
| Median distance | 8,900 | 0.45 | 6,900 | 0.46 |
| Distance to the nearest 1 % | 1,100 | 0.30 | 440 | 0.45 |
| Silverman | 1,300 | 0.30 | 1,100 | 0.35 |
| Alignment with the readings | 1,200 | 0.30 | 720 | 0.39 |
| Leave one out | 1,200 | 0.30 | 1,400 | 0.35 |
| The best one for the true map | 1,400 | 0.30 | 1,400 | 0.35 |

| File | What it is |
|---|---|
| `fits/reach.json` | The numbers of the page |
| `html/<figure>.html` | One figure a file, that needs no network |
| `html/reach.mjs` | Every figure in one module: what the tutorial's page loads |
| `reach.py` | The rules, the scores, and the crowded places |
| `reach.js` | The drawing code |
| `check.py` | The scores against their definitions |

```bash
pixi run data-pull --recursive reports/kern-world-map reports/kern-ocean-reach
pixi run dvc repro reports/kern-ocean-reach/dvc.yaml      # the numbers (about five minutes on four cores) and every figure
cp reports/kern-ocean-reach/html/reach.mjs ../kernellib/docs/kern/figures/
```
