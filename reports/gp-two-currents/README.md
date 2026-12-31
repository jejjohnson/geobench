# Warm or cold at 400 m, and a network that chooses the inputs of a kernel

The data, fits and figures of tutorial 12.2 of the GP series in pyrox (`docs/gp/gp_deep_kernel.md`): a kernel on the outputs of a neural network (deep kernel learning), a Gaussian process on the last layer, and a network that may only change distances by a bounded factor. The readings are 7,403 temperatures at 400 dbar from 319 Argo floats off Argentina and Uruguay, 2010 to 2024, where the Brazil Current meets the Malvinas Current. The inputs are the place, the season, the year, the depth of the sea floor and the sea level from altimeters. 80 whole floats are hidden from all fits, and 40 more are only used for choices.

Middle of ten draws (three for 2,000 profiles), in nats per reading:

| Input of the kernel | 200 profiles: evidence | hidden floats | 2,000: evidence | hidden floats |
|---|--:|--:|--:|--:|
| Seven inputs, a length for each | −1.62 | **−1.64** | −1.56 | **−1.55** |
| Sea level, longitude and latitude | −1.63 | −1.65 | −1.60 | −1.59 |
| A network that changes distances by 10 % in each of three steps | −1.58 | −1.73 | −1.54 | −1.55 |
| A free network with 4,802 weights | **1.97** | −3,683 | **0.05** | −43 |

What came out:

- **The evidence always prefers the free network, and the hidden floats never do**, from 50 to 2,000 profiles. The noise shows it without hidden data: 0.01 °C, where the plain model finds 1.1 °C.
- **With 50 profiles the three inputs picked by hand are the best**, in 9 of 10 draws. From 500 on, all seven with their own lengths are better in every draw.
- **A limit on distances makes the network harmless, but not useful here.** With 10 % for each step it is as good as the plain model from 500 profiles on, above 20 % it overfits too.
- **Only ten free networks together, each one stopped early, come out ahead of the plain model, and only just**: −1.51 against −1.53 with all 4,647 profiles, with the same typical error of 1.12 °C. They are better for 35 of the 80 floats, and the 95 % interval of the difference (drawing the floats again) is −0.002 to 0.047. With 200 profiles they are ahead in three of three draws, with a larger error in two.
- **In a made-up sea with a sharp, crooked front** (`made.py`) the network has something to find. With 2,000 profiles the one with a limit of 30 % is a bit better than the plain model (−0.83 against −0.88 in two draws). With 200 it is worse, and the free one is far behind everywhere.

| File | What it is |
|---|---|
| `data/` | The profiles, four maps of the sea level, the sea floor and the coast, from `fetch_data.py`, which names the sources |
| `fits/grow.json` | 50 to 2,000 profiles, several draws, four kinds of input, and the dial of the limit |
| `fits/everything.json` | All profiles with 300 random waves, early stopping, a known noise, ten networks together, and a network that is trained before the Gaussian process |
| `fits/look.json` | Where the network puts the profiles, distances before and after, maps, and fits that only know the cold side |
| `fits/made.json` | The made-up sea |
| `fits/cost.json` | Seconds, on one core |
| `html/<figure>.html` | One figure a file, that needs no network |
| `html/deep_kernel.mjs` | Every figure in one module: what the tutorial's page loads |
| `deep_kernel.js` | The drawing code, without the numbers. The small tools and the styles are from [`gp-four-forms/`](../gp-four-forms/), [`gp-many-functions/`](../gp-many-functions/), [`gp-two-coasts/`](../gp-two-coasts/), [`gp-ozone-hole/`](../gp-ozone-hole/) and [`gp-red-tide/`](../gp-red-tide/) |
| `model.py` | The inputs, the networks, the evidence with its slope, and the forecasts |
| `jobs.py` | Many small fits at the same time |
| `check.py` | The evidence, slopes and forecasts against dense algebra, and the limit on distances |
| `needs.txt` | The environment of the fits |

```bash
pixi run data-pull --recursive reports/gp-two-currents
pixi run dvc repro reports/gp-two-currents/dvc.yaml      # every fit (about two hours on four cores) and every figure
```

pyrox holds a copy of the module. After a change here, copy it over:

```bash
cp reports/gp-two-currents/html/deep_kernel.mjs ../pyrox/docs/gp/figures/
```
