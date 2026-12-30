# A network that reads the quakes

The fits and figures of tutorial 17.5 of the extremes series in pyrox, "An intensity read from the history" (`docs/xtreme/xev_history.md`). The quakes, the seen days and the power law's kernel are those of chapter 16 (`../xev-central-italy`): 202 quakes of magnitude 3 or more in 62 days to learn from, and 836 in the 304 days after them to be scored on.

Every reader has a state that is updated at a quake, and a rate that follows from the state and the time since then, so pyrox-xtreme's `history_intensity_log_prob` gives the likelihood of all of them: the power law with or without magnitudes (its state is 66 fading sums), a recurrent network, and the power law times a network. The integral over a gap has 16 points that are even in the logarithm of the time.

What came out, in nats a quake over a constant rate on the hidden days:

| Reader | Gain |
|---|--:|
| power law, before any fit | 2.47 |
| power law | 2.48 |
| power law, magnitudes | 2.54 |
| network, before any fit, three runs | 1.4 to 1.6 |
| network, five runs | 0.23 to 0.85 |
| network, magnitudes | -7.2 to 0.4 |
| the same, stopped early | -1.8 to 1.3 |
| power law times network, stopped early | 1.9 to 2.3 |
| networks that have read 19,199 made quakes, and none of Italy | 2.28 to 2.37 |

- **202 quakes are too few for a network:** it gets worse than it was with random weights, and how much depends on those weights.
- **On made catalogues the middle one of three networks loses 0.18 nats a quake after 205 quakes, 0.075 after 972, 0.029 after 5,360 and 0.017 after 19,199.** The power law loses 0.056 before it has read any.
- **Made quakes are a good school:** networks that have read them come within 0.2 nats of the power law on Italy. Their numbers were chosen after chapter 16, not fitted here. Reading the 202 real quakes after that helps no network much and hurts one, 1.92 to 2.38.

| File | What it is |
|---|---|
| `readers.py` | The readers, their likelihood, how they are trained, and the made catalogues |
| `fit_history.py` → `fits/history.json` | The scores on Italy and on made catalogues, the rates through two shocks and after a single quake. About twenty minutes on four cores |
| `draw_history.py`, `history.js` → `html/history/` | The figures |
| `check_history.py` | The power law against the likelihood of 16.2, the integral against a fine sum, the number of made quakes |

Run it from the root of the repository: `pixi run dvc repro reports/xev-central-italy-history/dvc.yaml`. The settings are in `configs/reports/xev-central-italy-history.yaml`.
