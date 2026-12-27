# The distance hidden in a kernel

The figures and numbers of tutorial 3b.3 of kernellib's [kernel tutorials](https://jejjohnson.github.io/kernellib/kern-hidden/): from distance to kernel and back. First we measure the distance that is hidden in twenty years of sea temperature on both sides of Panama, and draw a map with it. Then we test six distances (may they go into a kernel?) and repair the way by sea of `../kern-two-oceans/`.

The error of the map in °C, over 20 random sets of places and ten years. "Close" are the cells with a reading from the other ocean within 250 km.

| Distance | 50: everywhere | 50: close | 100: everywhere | 100: close | Smallest eigenvalue at 192 km, all 2,266 cells |
|:--|--:|--:|--:|--:|--:|
| By sea | 0.70 | 1.01 | 0.48 | 0.72 | −0.08 |
| Straight, between two new coordinates | 0.70 | 0.97 | 0.48 | 0.69 | above 0 |
| Straight, between three | 0.70 | 1.06 | 0.50 | 0.78 | above 0 |

The eigenvalue of the way by sea is from `../kern-two-oceans/fits/panama.json`.

| File | What it is |
|---|---|
| `data/twenty.npz` | 740 dates at 65 places (`fetch_data.py`) |
| `fits/hidden.json` | The numbers of the page |
| `html/<figure>.html` | One figure a file, that needs no network |
| `html/hidden.mjs` | Every figure in one module: what the tutorial's page loads |
| `hidden.py` | The hidden distance and classical scaling |
| `hidden.js` | The drawing code |
| `check.py` | Both against their definitions |

```bash
pixi run data-pull --recursive reports/kern-world-map reports/kern-two-oceans reports/kern-hidden-distance
pixi run dvc repro reports/kern-hidden-distance/dvc.yaml      # the numbers and every figure, less than a minute
cp reports/kern-hidden-distance/html/hidden.mjs ../kernellib/docs/kern/figures/
```
