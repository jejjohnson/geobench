# The warm layer of the Ligurian Sea, one RBF and five maps

The figures and numbers of tutorial 2.3 of kernellib's [kernel tutorials](https://jejjohnson.github.io/kernellib/kern-input/): what happens when we change the input and leave the kernel as it is. The data is the temperature of [`kern-ligurian-sea/`](../kern-ligurian-sea/), now as a function of time and depth.

The fits see 43 cruises (1998 to 2001) at 10, 20, 50, 100, 200 and 400 m. Two things are hidden: the same cruises at 30, 75, 150 and 300 m, and 54 later cruises.

| Map in front of the RBF | Evidence, nats | Hidden depths | Later cruises |
|:--|--:|--:|--:|
| one length for days and metres | −484 | 0.91 °C | 2.22 °C |
| a length for each column | −398 | 0.97 | 2.24 |
| depth in doublings | −378 | 0.40 | 2.25 |
| and time on a circle | −336 | 0.39 | 0.74 |
| and 28 days later with each doubling | −331 | 0.40 | 0.73 |
| and an amplitude that fades with depth | −97 | 0.38 | 0.73 |

Two simple rivals are as good: a straight line between the depths, if the depth is in doublings (0.41 °C; in metres 0.55), and two waves a year for each depth (0.74 °C for the later cruises).

| File | What it is |
|---|---|
| `fits/input.json` | The numbers of the page |
| `html/<figure>.html` | One figure a file, that needs no network |
| `html/input.mjs` | Every figure in one module: what the tutorial's page loads |
| `maps.py` | The five maps |
| `input.js` | The drawing code |
| `check.py` | The maps against slower ways to write the same kernels |

```bash
pixi run data-pull --recursive reports/kern-warm-layer reports/kern-season-weather reports/kern-ligurian-sea
pixi run dvc repro reports/kern-warm-layer/dvc.yaml      # the numbers (10 s) and every figure
cp reports/kern-warm-layer/html/input.mjs ../kernellib/docs/kern/figures/
```
