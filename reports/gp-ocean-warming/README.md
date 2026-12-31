# The summer at Ocean Station Papa, and a mean that is physics

The data, fits and figures of tutorial 12.1 of the GP series in pyrox (`docs/gp/gp_mean.md`): a trend with a flat prior next to a Gaussian process (universal kriging), and a physical model with a Gaussian process for what it gets wrong (Kennedy & O'Hagan). The readings are the daily temperature at 1 m at Ocean Station Papa (50° N, 145° W) in the summers of 2010 to 2019 and 2021. The buoy also measures everything that is needed for the heat that goes into the sea. The question is how deep the layer is that the sun warms: the same heat warms a thin layer more. More thermometers on the wire below judge the answer.

| Mean of the Gaussian process | log evidence, 11 summers | Depth, middle summer | A typical day is inside the interval | Hidden three weeks, nats a day |
|---|--:|--:|--:|--:|
| A level | 74.1 | | | −0.84 |
| A line in time | 151.5 | | | −0.68 |
| Heat over depth | 203.3 | 37 m | 0 of 11 | −0.57 |
| Heat over depth, and an unknown drift | 214.0 | 18 m | 11 of 11, 45 m wide | −0.51 |
| **Heat over depth, and the wind's work** | **310.2** | 16 m | 9 of 11, 7 m wide | **−0.16** |
| The wire | | 18 m | | |

What came out:

- **A better fit is not a right depth.** With a smooth misfit and no wind the model says 28 to 50 m, with intervals of 9 m, and is wrong in all eleven summers. Changes from one day to the next say 12 m. Slow and fast changes have different slopes, because the wind stirs the heat down.
- **A misfit that may not look like the physics makes it worse:** intervals of 0.5 m around the depth of the plain line. This number has a meaning, the depth over which the heat of the summer spreads, but it isn't the layer.
- **The wind is what was missing.** Its coefficient needs about a third of the energy that the wind gives to the sea. With the winds of another summer the evidence is 184 to 197, lower than without any wind.
- **Settings:** with 20 days and a trend, the 95 % interval of the slope holds the truth in 69 % with the profile likelihood, 86 % with the restricted one, and 42 % with a plain line.
- **Simple rivals win outside the data.** For 1 to 21 September the model with the wind is off by 0.84 °C, "as on the last day" by 0.41 °C. In the hidden weeks inside a summer the model wins, with 0.29 °C against 0.37 °C for a line between the nearest days.

| File | What it is |
|---|---|
| `data/` | The daily means of the buoy from 2007 to 2022, from `fetch_data.py`, which names the source |
| `fits/summers.json` | The five means, the trend with a flat prior, the size of the drift, slow and fast changes, and the judges |
| `fits/settings.json` | The profile and the restricted likelihood on made-up summers |
| `fits/hidden.json` | Three hidden weeks in each summer, and September, with the settings fitted without them |
| `fits/cost.json` | Seconds, on one core |
| `html/<figure>.html` | One figure a file, that needs no network |
| `html/mean.mjs` | Every figure in one module: what the tutorial's page loads |
| `mean.js` | The drawing code, without the numbers. The small tools and the styles are from [`gp-four-forms/`](../gp-four-forms/), [`gp-many-functions/`](../gp-many-functions/), [`gp-two-coasts/`](../gp-two-coasts/), [`gp-ozone-hole/`](../gp-ozone-hole/) and [`gp-red-tide/`](../gp-red-tide/) |
| `model.py` | The heat that goes in, the means and the Gaussian process |
| `check.py` | The evidence, the forecasts and the trend against dense algebra, and the fluxes against known numbers |
| `needs.txt` | The environment of the fits |

```bash
pixi run data-pull --recursive reports/gp-ocean-warming
pixi run dvc repro reports/gp-ocean-warming/dvc.yaml      # the fits (under five minutes) and every figure
```

pyrox holds a copy of the module. After a change here, copy it over:

```bash
cp reports/gp-ocean-warming/html/mean.mjs ../pyrox/docs/gp/figures/
```
