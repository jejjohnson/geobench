# One sea, measured by ships and by drifters, and three ways to write its model

The data, fits and figures of tutorial 13.1 of the GP series in pyrox (`docs/gp/gp_three_ways.md`): priors on the settings of a Gaussian process, and the same model with the function integrated out (marginal), as a parameter (centred) or from white noise (non-centred). The readings are the temperature of the water between Barcelona and Corsica from 1 August to 15 September 2012 (ICOADS): one ship a day, with a noise of 1.6 °C, or the mean of the drifting buoys, with 0.1 °C. NUTS samples the settings, four chains of 400 draws.

| | Leapfrog steps for a draw | Worst independent draws, of 1,600 | Divergences |
|---|--:|--:|--:|
| Ships, marginal | 6 | 836 | 0 |
| Ships, centred | 105 | 65 | 17 |
| Ships, non-centred | 30 | 558 | 3 |
| Drifters, marginal | 11 | 600 | 0 |
| Drifters, centred | 17 | 71 | 0 |
| Drifters, non-centred | 345 | 136 | 89 |

What came out:

- **The three ways find the same settings**, and so does a grid without any sampling: a size of 1 to 3 °C and a width of about five days from both thermometers.
- **Which way is cheap depends on the thermometer.** White noise is right for the ships and wrong for the drifters. With noise added to the drifters, the two change places at about 0.6 °C, a third of the size.
- **Integrating wins everywhere**, by a factor of 140 to 220 against the worse of the other two, per gradient. With noise added to the drifters it stays the best at all six levels (15 to 71 independent draws for 1,000 gradients).
- **Ships judged by the drifters:** 1.17 °C off with the average over the settings, 1.20 °C with the best ones, and only 39 and 37 of 46 days inside two standard deviations. A Student-t noise doesn't help (36), and the ships' errors are alike from one reading to the next (correlation 0.3).

| File | What it is |
|---|---|
| `data/` | The reports of ships and drifters and the coast, from `fetch_data.py`, which names the sources |
| `fits/ways.json`, `ways.npz` | The three ways on both records, two of them with heavy tails, their cost, and the curves of the sea |
| `fits/sweep.json` | The three ways with more and more noise |
| `html/<figure>.html` | One figure a file, that needs no network |
| `html/three_ways.mjs` | Every figure in one module: what the tutorial's page loads |
| `ways.js` | The drawing code, without the numbers. The small tools and the styles are from [`gp-four-forms/`](../gp-four-forms/), [`gp-many-functions/`](../gp-many-functions/), [`gp-two-coasts/`](../gp-two-coasts/), [`gp-ozone-hole/`](../gp-ozone-hole/) and [`gp-red-tide/`](../gp-red-tide/) |
| `model.py` | The two records, the model in its three ways, and one run of NUTS |
| `check.py` | The settings against a grid, and the evidence and the curve against dense algebra |
| `pyproject.toml`, `uv.lock` | The environment of the fits |

```bash
pixi run data-pull --recursive reports/gp-ships-and-drifters
pixi run dvc repro reports/gp-ships-and-drifters/dvc.yaml      # the fits (about nine minutes) and every figure
```

pyrox holds a copy of the module. After a change here, copy it over:

```bash
cp reports/gp-ships-and-drifters/html/three_ways.mjs ../pyrox/docs/gp/figures/
```
