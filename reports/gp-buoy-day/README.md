# Only the Sun of today

The data, fits and figures of tutorial 9.5 of the GP series in pyrox (`docs/gp/gp_harmonics.md`): NOAA's buoy 42001 in the Gulf of Mexico measured the water every ten minutes in 2023, and a Kalman filter with a state of 35 numbers separates the warming of each day from the slow sea below it. The two kernels that have no short state are changed a bit: the periodic one keeps J = 4 harmonics, and the RBF gets a spectrum of one over a polynomial with P = 4 terms (gaussx's `RBFSDE`).

The settings are fitted on all readings of the first half of the year. In the second half the model sees two looks a day, at 01:30 and 13:30 solar time as from a satellite, and predicts the hours between them.

| Second half of 2023, two looks a day | State | Hidden readings, °C | Warming 06:30 to 13:30, °C | 06:30 to 16:30, °C |
|---|--:|--:|--:|--:|
| Straight lines between the looks | – | 0.154 | 0.182 | 0.308 |
| Mean day of the first half, plus straight lines | – | 0.137 | 0.143 | 0.239 |
| The page's model | 35 | 0.135 | 0.138 | 0.232 |
| One harmonic | 17 | 0.136 | 0.138 | 0.229 |
| A Matérn-3/2 for the slow part | 33 | 0.135 | 0.138 | 0.232 |
| One day that forgets, no steady one | 25 | 0.133 | 0.122 | 0.208 |
| No day | 5 | 0.154 | 0.184 | 0.309 |
| The page's model without the first half | 35 | 0.152 | 0.174 | 0.288 |

Two looks half a day apart don't show when the water is warmest, and a stationary kernel doesn't know it either. So the first half of the year decides the result: the state carries the angle of the hands over. Without it the model is hardly better than a straight line, and the exact kernels with the dense formula give the same numbers (`dense` in `fits/hidden.csv`), so the short state is not the reason.

| What the cuts cost, in nats | 1 | 2 | 3 | 4 |
|---|--:|--:|--:|--:|
| Two weeks, J harmonics | 4.5 | 0.06 | 0.0001 | 0 |
| Two weeks, P numbers for the RBF | 1,060 | 1.2 | 0.22 | 0.05 |
| Two weeks, a Matérn with P numbers instead | 511 | 1.1 | 0.42 | – |

After its own fit, the Matérn-3/2 has a better score than the RBF, by 9 nats. In the fit with one harmonic the shape stops at its bound of 5: with only one cosine left, the shape and the sizes say nearly the same, so its error bars in `fits/settings.json` mean little.

| File | What it is |
|---|---|
| `data/buoy.csv` | Time (UTC), water temperature (°C) and wind (m/s) of the buoy, 2023 |
| `fits/settings.json` | The settings of each model, with the error bar of their logarithm and the score |
| `fits/nats.json` | Nats lost for each J and P, on two weeks (dense) and on half a year (the filter's score) |
| `fits/hidden.csv`, `days.csv`, `hidden.npz` | The test with two looks a day: one row a method, one row a day, and the curves |
| `fits/warming.csv` | The warming of each day of the year, given all readings, with its error bar and the wind |
| `fits/year.npz`, `timing.json` | The three parts in two weeks of June and the mean summer day, and the seconds for one year on the machine that ran it |
| `html/<figure>.html` | One figure a file, that needs no network |
| `html/harmonics.mjs` | Every figure in one module: what the tutorial's page loads |
| `buoy.js` | The drawing code, without the numbers. The small tools and the styles are from [`gp-four-forms/`](../gp-four-forms/) and [`gp-many-functions/`](../gp-many-functions/) |
| `model.py` | The water as a state, and the kernels that it stands for |
| `needs.txt` | The environment of every stage: gaussx and JAX, which the default one does not have |
| `fetch_data.py` | How `data/` was made: NOAA's CoastWatch server, without an account |

```bash
pixi run data-pull --recursive reports/gp-buoy-day
pixi run dvc repro reports/gp-buoy-day/dvc.yaml      # the fits (about 15 minutes on four cores) and every figure
```

pyrox holds a copy of the module. After a change here, copy it over:

```bash
cp reports/gp-buoy-day/html/harmonics.mjs ../pyrox/docs/gp/figures/
```
