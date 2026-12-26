# One bottle of a red tide, read in seven ways

The data, fits and figures of tutorial 11.1 of the GP series in pyrox (`docs/gp/gp_zoo.md`): which likelihood belongs to which kind of reading. In August 2018 a bloom of the alga *Karenia brevis* killed fish along the Gulf coast of Florida. NOAA's archive has 781 water bottles of that month, and the same bottle can be read as a count, as a value with a limit, as one of five categories, or as yes or no. The question is how much of the beach had at least 100,000 cells per litre on 13 August, when the governor declared an emergency, and how much the answer depends on the likelihood.

| Likelihood of a bottle | Hidden pieces: nats per bottle | Brier score, at least 100,000 | Beach on 13 August, km of 220 |
|---|--:|--:|--:|
| Ordered category | −1.16 | 0.140 | 115 (90 to 130) |
| Negative binomial | −1.18 | 0.148 | 125 (105 to 135) |
| Gaussian on log(count + 1) | −1.18 | 0.150 | |
| Censored | −1.19 | 0.143 | 110 (90 to 130) |
| Softmax | −1.19 | 0.140 | |
| Only yes or no | | 0.140 | 120 (100 to 135) |
| The ten nearest bottles, no GP | −1.27 | 0.156 | |
| Base rate | −1.55 | 0.247 | |
| Poisson | −18.8 | 0.449 | |

What came out:

- **A bottle scatters around a smooth map by a factor of 14** (one standard deviation, in the censored likelihood). Bottles from the same day less than 1 km apart already differ by a typical factor of 2.7, and 3 to 8 km apart by 5.6. A likelihood that doesn't know this fails: Poisson with the best settings is worse than the base rate, and its field gets the largest size that the search allows.
- **Once this scatter is in the model, the choice of the likelihood hardly matters for the forecast.** It decides which questions can be asked afterwards. A yes or no has no unit, so it can't answer another threshold.
- Softmax ignores that the categories are in order, which costs 46 nats of evidence.
- Laplace's approximation is within 5 km of an exact sampler for the length of the beach. The largest error of a single chance is 0.15.
- **Salinity**: two bottles on 28 August read 8.0 and 13.2 where the week before they had 31.2 and 32.5. Gaussian noise pulls the map there to 19.7, and Student-t noise leaves it at 29.8. On hidden pieces Student-t is 0.30 ± 0.13 nats per bottle better, with the same error of the map. It also throws away fresh water that is real.
- **Casts from 11 of 200 depths**: oxygen through a softplus is never negative, and closer at 21 of 24 stations, but only by 8 %. Density with a rising slope falls nowhere, where the plain GP falls at 31 of 69 stations.
- **Storms**: a Poisson likelihood with the width of the bin gives the same rate for bins of one day and of half a month. Monthly bins flatten the peak by 7 %.

| File | What it is |
|---|---|
| `data/` | The bottles, the casts, the storms, and the coast, from `fetch_data.py`, which names the sources |
| `fits/settings.json` | The best settings of each likelihood, and its evidence |
| `fits/hidden.json`, `hidden.npz` | Pieces of 40 km × one week, hidden in ten folds, with refitted settings |
| `fits/maps.json`, `maps.npz` | The maps, the beach on every day, and the exact sampler on 13 August |
| `fits/salinity.json` | Gaussian against Student-t noise |
| `fits/casts.json`, `casts.npz` | Oxygen and density with and without the sign |
| `fits/storms.json` | The rate of storm births from bins of four widths |
| `html/<figure>.html` | One figure a file, that needs no network |
| `html/zoo.mjs` | Every figure in one module: what the tutorial's page loads |
| `zoo.js` | The drawing code, without the numbers. The small tools and the styles are from [`gp-four-forms/`](../gp-four-forms/), [`gp-many-functions/`](../gp-many-functions/), [`gp-two-coasts/`](../gp-two-coasts/) and [`gp-ozone-hole/`](../gp-ozone-hole/) |
| `model.py`, `softmax.py` | The readings, the prior, the likelihoods, and Laplace's approximation |
| `check.py` | All of these against scipy and dense algebra, on 60 bottles |
| `needs.txt` | The environment of the fits, which DVC builds with `uvx` |

```bash
pixi run data-pull --recursive reports/gp-red-tide
pixi run dvc repro reports/gp-red-tide/dvc.yaml      # the fits (about an hour on four cores, 4 GB) and every figure
```

One bottle has exactly 10,000 cells per litre. We count it as "very low", as Florida's table does, and the archive calls it "low". This moves the evidence by 0.06 nats.

pyrox holds a copy of the module. After a change here, copy it over:

```bash
cp reports/gp-red-tide/html/zoo.mjs ../pyrox/docs/gp/figures/
```
