# A lost buoy

The data, fits and figures of tutorial 8.2 of the GP series in pyrox (`docs/gp/gp_samples.md`): a drifting buoy in the Tasman Sea sends its last message on 10 November 2023. Where is it up to 20 days later, if all we have is the height of the sea along the tracks of seven satellites? Each sample of the posterior is a function (random waves plus one weight for each reading), so a buoy can sail on it.

What came out:

- Settings of the Matérn-5/2 (`fits/settings.json`): 15.1 cm, 85 km, 6.4 days and a noise of 1.6 cm. In six parts of the box on their own, the size goes from 6 to 25 cm.
- An eighth satellite, Jason-3, is predicted to 3.6 cm with 93 % inside two error bars; near the coast it is 5.9 cm and 82 %.
- One of the 17 buoys leaves the box, and with it the readings, after 15 days. All distances are on a flat map.
- The samples have the mean and the spread of the exact posterior with any number of waves, as long as each has its own waves (`fits/exact.json`).
- With the slope of the sea alone, the clouds are far too narrow: the 90 % areas hold the real buoy in 55 % of 324 cases (17 buoys, 20 days). With a second random current (0.16 m/s and 0.8 days from all 17; each buoy is tested with the fit to the other 16) it is 90 %, but the areas are then 109,000 km² after ten days.
- As one place, the best map is the better guess in the median: 107 km from the real buoy after ten days, against 161 km for the middle of the cloud. In the mean it is worse from day 14 on, because of a few large misses. "It stays where it was" gives a median of 96 km, since half of the buoys go round in an eddy.
- 100 samples from 14,729 readings take 40 s with a factor (1.7 GB) and 245 s with conjugate gradients (`fits/cost.json`).

| File | What it is |
|---|---|
| `data/heights.csv` | Every reading of eight satellites in the box, day -5 to 25: `day`, `lon`, `lat`, `height_cm`, `satellite`, `pass`. `model.readings` takes the mean of three in a row |
| `data/buoys.csv` | The 17 buoys with a drogue that were in the box on day 0, every six hours from day -3 to 20. The buoy of the page is 6801911 |
| `fits/buoys.json` | For each buoy and day: the distances of every guess, and the `share` of the cloud that is denser than the real place (0.9 or less: it is in the 90 % area) |
| `fits/clouds.npz` | The places of each buoy on the best map and on 500 seas, once a day, km from 157.5° E, 34° S |
| `html/<figure>.html` | One figure a file, that needs no network |
| `html/samples.mjs` | Every figure in one module: what the tutorial's page loads |
| `lost.js` | The drawing code, without the numbers. The small tools and the styles are the introduction's, in [`gp-four-forms/`](../gp-four-forms/) |
| `model.py` | The kernel, the waves, the samples and the drift of a buoy |
| `check.py` | Compares `model.py` with other ways to compute the same; run it after a change there |
| `fetch_buoys.py` | How `data/` was made, from three public sources without an account |

```bash
pixi run data-pull --recursive reports/gp-lost-buoy
pixi run dvc repro reports/gp-lost-buoy/dvc.yaml      # the fits (about 40 minutes on four cores) and every figure
```

pyrox holds a copy of the module. After a change here, copy it over:

```bash
cp reports/gp-lost-buoy/html/samples.mjs ../pyrox/docs/gp/figures/
```
