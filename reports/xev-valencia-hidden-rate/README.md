# A rate that nobody sees

The fits and figures of chapter 17 of the extremes series in pyrox, "Latent intensities", on the wet days of València: 947 days with 10 mm or more from 1950 to 2024, as in `xev-valencia-rain-drivers`, whose data, season and Hawkes process this report uses.

## 17.1 A GP intensity in time (`docs/xtreme/xev_cox_process.md`)

The log-rate is a season plus a Gaussian process with an exponential kernel, and a day is wet if it has at least one event. All values of the hidden rate are added up on a grid, day after day, so the nine numbers of the model are drawn without a path.

What came out:

- **The hidden rate has a short memory, 1.6 days (1.4 to 1.8), and it's nearly a switch:** one standard deviation multiplies the rate by more than a hundred.
- **On 35 hidden years it's as good as rain that brings rain:** 151 nats over a constant rate, and the Hawkes process has 148. The season has 42, and the lows with the children 253.
- **A record of this length hardly tells the two apart.** With the most likely numbers the hidden rate wins by 3.3 nats. Of 40 made records of a hidden rate it wins 18, and of 40 of a Hawkes process 8, none by 3.3.
- **A day isn't a tiny step.** Fitted to a Poisson count for each day, and scored in the same way, the gain falls to 120 nats.
- **It finds a part of the lows without having seen them:** on the 5 % of the dry days with the highest hidden chance against the season, a low was near four times as often as on the others.

## 17.2 A Markov GP intensity (`docs/xtreme/xev_markov_intensity.md`)

The days with rain (1 mm or more) of each of 900 months, with a Poisson law whose log-rate is a season and two curves with exponential kernels, one with a prior memory of a month and one of five years. A Kalman filter with expectation propagation (`pyrox_ssm`) gives the likelihood.

What came out:

- **The months vary more than chance, and hardly a slow curve is in it.** The spreads are 0.41 (0.37 to 0.46) with a memory of 12 days, and 0.13 (0.05 to 0.23) with one of 3.4 years (1.5 to 9.0).
- **The slow curve doesn't help on hidden months:** 106 nats over a constant rate with both, 107 with the fast one alone or with noise that has no memory, 70 with the season.
- **Yearly counts that vary 2.3 times more than chance don't need a slow curve.** Records made from the fast curve alone vary 1.5 to 2.9 times more than chance.
- **On monthly counts the filter is as good as exact:** expectation propagation is 0.001 nats from a sum over a grid, Laplace 0.4. On wet and dry days with a spread of 4.5, expectation propagation is 21 nats off and Laplace 564.

| File | What it is |
|---|---|
| `hidden.py` | The model: the sum over the hidden rate, the posterior of its numbers, draws of the hidden rate, made records |
| `fit_cox.py` → `fits/cox.json` | The posteriors, the scores, what made records look like, the hidden rate of each day |
| `judge_cox.py` → `fits/cox_judged.json` | A hidden rate against a Hawkes process on 80 made records |
| `pages.py`, `hidden.js` | What the figures of the chapter share |
| `draw_cox.py`, `cox.js` → `html/cox/` | The figures. `cox.mjs` is what the page loads |
| `months.py` | The model of 17.2: the monthly counts, the filter, and the sum over a grid |
| `fit_kalman.py` → `fits/kalman.json` | The posteriors, the scores, the filter against the grid, what made records look like |
| `draw_kalman.py`, `markov_intensity.js` → `html/markov_intensity/` | The figures of 17.2 |
| `check_kalman.py` | The filter and the grid against a finer grid and against made paths |
| `check_cox.py` | The sum against a finer grid and against a million made paths, and the posterior against a Metropolis chain |

```bash
pixi run dvc repro reports/xev-valencia-hidden-rate/dvc.yaml
cp reports/xev-valencia-hidden-rate/html/*/*.mjs ../pyrox/docs/xtreme/figures/   # pyrox holds copies of the modules
```
