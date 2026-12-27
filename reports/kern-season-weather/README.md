# A season, and the weather on top

The figures and numbers of tutorial 2.2 of kernellib's [kernel tutorials](https://jejjohnson.github.io/kernellib/kern-combine/): kernels made from other kernels with a plus, a times and an amplitude, on the station of [`kern-ligurian-sea/`](../kern-ligurian-sea/), whose data it reads.

- **Plus:** season + weather. On the ship's monthly cruises the weather part changes little (later error 0.99 °C against 1.16). For daily forecasts of the buoy it matters: 0.40 °C one day ahead and 1.08 after a week, where the season alone has about 1.5. After three weeks both are the same.
- **Times:** a season that slowly changes guesses each cruise best from the others (1.06 °C), and is the worst later (2.26 °C), because it forgets the season itself.
- **Amplitude:** the cruises scatter by 0.2 °C around the season in February and by 2.1 in August. A weather part that follows this gains 15 nats of evidence, and the 90 % band of the winter shrinks from ± 2.1 to ± 0.6 °C. It holds 16 of 19 later winter cruises.
- **A slow trend** gets the smallest size that we allow: four years don't show one.

| File | What it is |
|---|---|
| `fits/combine.json` | The numbers of the page |
| `html/<figure>.html` | One figure a file, that needs no network |
| `html/combine.mjs` | Every figure in one module: what the tutorial's page loads |
| `combine.py` | The kernels and the Gaussian process |
| `combine.js` | The drawing code. The four pictures of a kernel are `recipe.js` of [`kern-ligurian-sea/`](../kern-ligurian-sea/) |
| `check.py` | The rules and the predictions against slower ways to compute them |

```bash
pixi run data-pull --recursive reports/kern-season-weather reports/kern-ligurian-sea
pixi run dvc repro reports/kern-season-weather/dvc.yaml      # the numbers and every figure (seconds)
cp reports/kern-season-weather/html/combine.mjs ../kernellib/docs/kern/figures/
```
