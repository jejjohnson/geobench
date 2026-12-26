# The warm layer under the Arctic ice, as samples that are functions

The data, fits and figures of tutorial 10.7 of the GP series in pyrox (`docs/gp/gp_decoupled.md`): the temperature from 100 to 740 m under the sea ice in 2007 and 2008, from 27 ice-tethered profilers. That is 743,730 readings in 1,363 visits of four days (88,595 numbers), and the table of the exact GP has 63 GB for the visits alone. We want to know how much of the basin has a core, the warmest temperature of the profile, above 1 °C. The warmest value of a profile isn't linear in the profile, so means and error bars don't answer it. Samples do.

A sample is a sum of waves of its own (a draw from the prior), corrected at 2,000 inducing places. The other way uses 2,000 shared waves for everything.

**The best map and the samples agree on the area, and only the samples say how sure it is.** On 1 January 2008, 1,623 squares of 50 km (4.06 million km²), the median of 200 samples and 95 % of them in brackets. These samples are the smooth field, without the ripples that belong to one visit only:

| | Core above 1 °C, million km² | Core above 300 m, million km² | Mean core, °C |
|---|--:|--:|--:|
| Places plus own waves | 1.69 (1.48 to 1.86) | 1.16 (0.73 to 1.54) | 1.02 (0.95 to 1.11) |
| The same without the prior's part | 1.65 (1.47 to 1.78) | 1.16 (0.75 to 1.45) | 0.97 (0.93 to 1.04) |
| 2,000 shared waves | 1.77 (1.68 to 1.84) | 1.49 (1.38 to 1.58) | 1.21 (1.13 to 1.27) |
| The best map | 1.67 | 1.26 | 0.97 |

Every instrument hidden once, 1,363 visits. The miss is the mean distance from the real core, for samples from their median. Here the samples have the ripples of a visit, because the real profiles have them too. Without them only 42 % are in the range. The settings and the places are those of all visits, but the mean profile and its spread are taken without the hidden instrument:

| | Miss, °C | CRPS, °C | In the 90 % range | Miss beyond 200 km | In the range beyond 200 km |
|---|--:|--:|--:|--:|--:|
| Places plus own waves | 0.088 | 0.065 | 77 % | 0.095 | 71 % |
| The same without the prior's part | 0.087 | 0.065 | 77 % | 0.096 | 69 % |
| 2,000 shared waves | 0.110 | 0.085 | 83 % | 0.271 | 56 % |
| The nearest visit | 0.085 | | | 0.200 | |

So the ranges are too narrow for every way: they should hold 90 %. And within 50 km of another track the nearest visit is the better guess (0.041 against 0.061 °C). The depth of the core is worse on this model than from the nearest visit (39 against 24 m), because the layer moves up and down, and a sum of Gaussian fields doesn't.

A rougher kernel (Matérn-3/2) has a higher score on all four subsets that we tried, by 38 to 88. Its settings are far outside of the data (8.3 times the spread of the profiles, 2,365 km, 23 years) and those fits stopped after 30 steps. We kept Matérn-5/2, which needs fewer places, and didn't test the other one on hidden instruments.

Against the exact GP on 130 visits, the spread of the samples is 142 % of the exact one with 100 places and 100 % from 800 on. Shared waves stay at 72 % with 1,600. With all visits the bound still grows from 72,619 with 2,000 places to 83,693 with 3,000, but the area of the best map stays the same (1.67 million km²).

| File | What it is |
|---|---|
| `data/profiles.npz` | Place, day, instrument and temperature of 11,548 profiles, from `fetch_profiles.py` (World Ocean Database) |
| `data/basin.csv`, `data/land.json` | The squares of the deep basin (ETOPO1), and the coast (Natural Earth) |
| `fits/settings.json` | The settings: the median of eight exact fits on 160 random visits each, and four fits with a rougher kernel |
| `fits/explain.json` | Each way against the exact GP on 130 visits, and the best map of all visits with 500 to 3,000 places |
| `fits/hidden.json`, `hidden.npz` | The hidden instruments, by method and by the distance to the nearest other visit |
| `fits/region.json`, `region.npz` | The whole basin on 1 January 2008: samples, areas and times |
| `html/<figure>.html` | One figure a file, that needs no network |
| `html/decoupled.mjs` | Every figure in one module: what the tutorial's page loads |
| `warm.js` | The drawing code, without the numbers. The small tools and the styles are from [`gp-four-forms/`](../gp-four-forms/), [`gp-many-functions/`](../gp-many-functions/) and [`gp-two-coasts/`](../gp-two-coasts/) |
| `model.py` | The visits, the kernel, the summary at the places, and the samples |
| `check.py` | All of these against dense algebra, on a few visits |

```bash
pixi run data-pull --recursive reports/gp-warm-layer
pixi run dvc repro reports/gp-warm-layer/dvc.yaml      # about half an hour on four cores; `:draw` alone takes seconds
```

pyrox holds a copy of the module. After a change here, copy it over:

```bash
cp reports/gp-warm-layer/html/decoupled.mjs ../pyrox/docs/gp/figures/
```
