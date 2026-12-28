# Sunshine in an hour

The data, fits and figures of tutorial 16.2 of the GP series in pyrox (`docs/gp/gp_between.md`): what goes from the first layer of a deep Gaussian process to the second, random draws or fixed points, and what the training averages, the logs of the densities or the densities. The readings are the sunshine of 2024 every five minutes at four stations of NOAA's Climate Reference Network, divided by that of a clear sky. A model sees the last hour and says what comes one hour later. It learns from the even weeks of the year and is scored on the odd ones. The weeks change at night by the sun, not at midnight UTC, which is in the afternoon in Hawaii.

| Model | Averages | Log score | CRPS | 90 % ranges that hold |
|---|---|--:|--:|--:|
| one layer | logs | 0.07 | 0.128 | 89 % |
| two layers, 8 fixed points | logs | 0.07 | 0.128 | 89 % |
| two layers, 8 draws | logs | 0.07 | 0.128 | 89 % |
| one layer | densities | 0.15 | 0.122 | 91 % |
| two layers, 8 draws | densities | 0.44 | 0.120 | 91 % |
| two layers, 8 learned sigma points | densities | 0.39 | 0.119 | 89 % |
| the same with random waves in both layers | densities | 0.46 | 0.119 | 90 % |
| the 100 most similar hours | | 0.42 | 0.118 | 92 % |

What came out:

- **With the usual bound, the second layer adds nothing.** It averages the logs, so every way through the stack has to explain every reading, and all ways end up in one place.
- **The log of the average adds 0.37 nats an hour**, at all four stations. It is another model, not a better approximation: the error bars of the layers become noise.
- **Two learned points do as well as eight (0.40), two draws don't (0.25).** From eight ways on, draws are as good as points or better.
- **The 100 most similar hours are hard to beat.** They have the best CRPS, and a log score close to the best stacks.

| File | What it is |
|---|---|
| `data/sun.npz` | The clearness every five minutes, from `fetch_data.py`, which names the source. No login is needed |
| `fits/kinds.json`, `fits/numbers.json` | The scores of every fit: the models, and the numbers of ways and weights of the KL divergence |
| `fits/one.npz` | Three days in Boulder with the forecasts of four models, and the second layers |
| `html/<figure>.html` | One figure a file, that needs no network |
| `html/between.mjs` | Every figure in one module: what the tutorial's page loads |
| `between.js` | The drawing code, without the numbers. It sends the ways through the second layer in the browser |
| `model.py` | The cases, the models, the similar hours and the scores |
| `check.py` | The cases, the objectives and the scores against dense formulas and many draws |

```bash
pixi run data-pull --recursive reports/gp-next-hour
pixi run dvc repro reports/gp-next-hour/dvc.yaml      # 88 fits (about 10 minutes on four cores) and every figure
```

The environment is the one of `reports/gp-ice-edge/`. pyrox holds a copy of the module. After a change here, copy it over:

```bash
cp reports/gp-next-hour/html/between.mjs ../pyrox/docs/gp/figures/
```
