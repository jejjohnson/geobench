# Fulmars in January, and a Gaussian on the summit

The data, fits and figures of tutorial 11.3 of the GP series in pyrox (`docs/gp/gp_laplace.md`): Newton's method, Laplace's approximation and its relatives. In January 1984 observers on a research ship counted seabirds off New England on 358 transects of 15 minutes. The question is how many northern fulmars there were within 15 km of the track, and how far Laplace's answer is from the exact one. A second record, 372 sea temperatures from ships of the same month, has a likelihood whose curvature can be negative.

| Steps of Newton's method, 268 surveys | Never arrives | Median steps |
|---|--:|--:|
| Full | 55 | 6 |
| Half | 21 | 24 |
| A fifth | 8 | 65 |
| Full, with the mean (Fisher) curvature | 36 | 28 |
| Halved only when the step doesn't climb | 0 | 6 |

| Fulmars, cruise 8401 | Too high in f, no fulmar seen | Worst transect | Fulmars within 15 km of the track |
|---|--:|--:|--:|
| Exact (elliptical slice sampling) | | | 149,000 (67,000 to 507,000) |
| Laplace | 0.31 | 0.65 | 152,000 (69,000 to 521,000) |
| Posterior linearisation | −0.005 | 0.04 | 147,000 (67,000 to 498,000) |

What came out:

- **No fixed length of a step is safe** when the field is large, although every one of these hills has a single summit. Halving a step until it climbs always works, and one trial is a sum over the readings.
- **Laplace is too high where no bird was seen**, and right where birds were seen. Its error bars are 0.98 of the exact ones. A total hardly notices.
- **Posterior linearisation repairs this, but not always.** In 44 of the 268 surveys it settles far away from the exact answer, with a step of any length, because the mean curvature over a wide cavity is almost zero.
- **Hidden days**: Laplace gives a hidden transect −1.88 nats, one density for the whole cruise −2.04, and the ten nearest transects −2.12. Posterior linearisation is as good as Laplace where it works.
- **Ships' thermometers** with Student-t noise: 37 of 372 sites have a negative precision. Gauss-Newton climbs with full steps, but as the curvature of the summit it makes the error bars 10 % too small. Against 168 casts the map is off by 1.39 °C, and by 1.90 °C with Gaussian noise.
- **Cost** at 4,000 transects: 11 steps of Newton take 3.5 s. L-BFGS in whitened coordinates needs 92 slopes, 0.7 s with its one factorisation.

A transect without any bird of any kind is not in the archive; only its number is missing. For this cruise these are 13 of 380, and putting them back as empty ones doesn't change the total (148,000).

| File | What it is |
|---|---|
| `data/` | The transects, the sea temperatures, the coast and the places in the sea, from `fetch_data.py`, which names the sources |
| `fits/surveys.json` | Every survey: its settings, the steps of each rule, and three Gaussians against exact draws |
| `fits/maps.json`, `maps.npz` | The main cruise: paths, exact draws, evidence, the map and the total |
| `fits/ships.json`, `ships.npz` | The thermometers: three curvatures, exact draws, and the casts and buoys as judges |
| `fits/hidden.json` | Whole days hidden in five folds, with refitted settings |
| `fits/cost.json` | Seconds and steps for 250 to 4,000 transects |
| `html/<figure>.html` | One figure a file, that needs no network |
| `html/laplace.mjs` | Every figure in one module: what the tutorial's page loads |
| `laplace.js` | The drawing code, without the numbers. The small tools and the styles are from [`gp-four-forms/`](../gp-four-forms/), [`gp-many-functions/`](../gp-many-functions/), [`gp-two-coasts/`](../gp-two-coasts/), [`gp-ozone-hole/`](../gp-ozone-hole/) and [`gp-red-tide/`](../gp-red-tide/) |
| `model.py` | The readings, the prior, the two likelihoods, the ways to the mode, and the exact sampler |
| `check.py` | All of these against scipy, automatic derivatives and dense algebra, on 60 readings |
| `needs.txt` | The environment of the fits, which DVC builds with `uvx` |

```bash
pixi run data-pull --recursive reports/gp-winter-birds
pixi run dvc repro reports/gp-winter-birds/dvc.yaml      # the fits (about 45 minutes on four cores, 5 GB) and every figure
```

pyrox holds a copy of the module. After a change here, copy it over:

```bash
cp reports/gp-winter-birds/html/laplace.mjs ../pyrox/docs/gp/figures/
```
