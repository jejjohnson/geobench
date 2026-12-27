# Both sides of Panama

The figures and numbers of tutorial 3b.2 of kernellib's [kernel tutorials](https://jejjohnson.github.io/kernellib/kern-panama/): which distance? On the first of March the Pacific side of Panama is much colder than the Caribbean side. We read NOAA's daily sea temperature at 50 or 100 places, and guess the rest with one Matérn 3/2 and three distances.

The error at the cells that were not read, over 20 random sets of places and the ten years from 2011 to 2020, in °C. "Close" are the cells with a reading from the other ocean within 250 km.

| Distance | 50: everywhere | 50: close | 100: everywhere | 100: close |
|:--|--:|--:|--:|--:|
| Straight, over land | 0.70 | 1.20 | 0.46 | 0.67 |
| Straight, but zero between the oceans | 0.69 | 1.13 | 0.44 | 0.55 |
| By sea | 0.68 | 1.06 | 0.45 | 0.55 |

| File | What it is |
|---|---|
| `data/march.npz` | The ten maps (`fetch_data.py`) |
| `fits/panama.json` | The numbers of the page |
| `html/<figure>.html` | One figure a file, that needs no network |
| `html/panama.mjs` | Every figure in one module: what the tutorial's page loads |
| `oceans.py` | The distances, the network of the sea, and the fit |
| `panama.js`, `sheet.js` | The drawing code; `sheet.js` draws a table of colours with axes |
| `check.py` | The distances against values that we know |

```bash
pixi run data-pull --recursive reports/kern-world-map reports/kern-two-oceans
pixi run dvc repro reports/kern-two-oceans/dvc.yaml      # the numbers and every figure, less than a minute
cp reports/kern-two-oceans/html/panama.mjs ../kernellib/docs/kern/figures/
```
