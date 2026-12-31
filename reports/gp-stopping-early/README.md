# Stopping a solver early

The data, fits and figures of tutorial 8.6 of the GP series in pyrox (`docs/gp/gp_stopping.md`): a map of the waves in an Atlantic storm from nine satellites, a solver that has to stop before it is done, and an error bar that counts the missing work (Wenger et al., 2022).

The readings are the 24 hours before noon UTC in 40 to 62° N, 40 to 0° W, on 24 days that a rule chose and not the waves: the 16th of each month to fit the settings, the 2nd of the month after to test them. The last test day is 2 November 2023, storm Ciarán, with 9,826 readings.

What came out:

- One set of settings for the year, with size and noise as shares of the mean height of the day: 28 % of it, 199 km, 14.4 hours, noise 2.4 % (`fits/settings.json`).
- Conjugate gradients stopped after 40 steps is 0.66 m off the finished map of the storm, and its part of the bar says 1.09 m. After 200 steps it is 0.01 m off, and the bar still says 0.56 m. With single readings as directions the two stay within a factor of 1.6 of each other (0.60 and 0.87 m after 100, 0.44 and 0.42 m after 300, 0.41 and 0.27 m after 500, 0.13 and 0.13 m after 1,000). There is no preconditioner in these runs; 300 readings before the steps play its role.
- With a satellite hidden (104 cases on twelve days), 40 steps with the usual 95 % bar hold 82 % of its readings, and 97.5 % with the bar that counts the missing steps. That bar is 2.9 m wide, and the finished one 1.8 m.
- **Fewer readings, solved to the end, beat both early stops that we tested on hidden satellites.** Every second reading has the error of the finished answer (0.47 m), every 20th one 0.50 m, 300 readings and 10 steps 0.51 m, and 40 steps with all of them 0.63 m. On the storm map these take 1.4, 0.05, 1.6 and 1.9 s, and the finished answer 5 s. With more time than that, 300 readings and 60 steps get closer to the finished map (0.02 m after 2.6 s, against 0.04 m for every second reading). It is the same formula with single readings as directions, so its bar is honest too (95.5 %). The readings are 7 km apart and the waves change over 199 km, so most readings repeat their neighbour.

| File | What it is |
|---|---|
| `data/waves.npz` | One row a reading: the number of its day (`days`) and its satellite (`satellites`), hours before noon, latitude, longitude, wave height in m |
| `data/land.npz` | The height of the ground every half degree, to tell land from sea |
| `fits/settings.json` | The settings, and the score they reach on the twelve fitting days |
| `fits/storm.json` | The storm: after every step of three solvers, how far the guess is off, the bar and the seconds; the same with fewer readings |
| `fits/storm.npz` | The finished map and the maps after some of the steps, as shares of the mean height less one |
| `fits/hidden.csv`, `hidden.json` | Scores of every way on every hidden satellite, and their summary |
| `html/<figure>.html` | One figure a file, that needs no network |
| `html/stopping.mjs` | Every figure in one module: what the tutorial's page loads |
| `stopping.js` | The drawing code, without the numbers. The small tools and the styles are borrowed from [`gp-four-forms/`](../gp-four-forms/) and [`gp-many-functions/`](../gp-many-functions/) |
| `model.py` | The kernel, the score and its slopes, the exact answer, and the solver that can stop |
| `fit.py`, `storm.py`, `hide.py`, `draw.py` | The four stages |
| `check.py` | Compares `model.py` and `hide.py` with the dense formulas on a small example; run it after a change there |
| `fetch_waves.py` | How `data/` was made: Copernicus Marine and CoastWatch, without an account |

```bash
pixi run data-pull --recursive reports/gp-stopping-early
pixi run dvc repro reports/gp-stopping-early/dvc.yaml      # about 10 minutes on four cores
```

The seconds in `storm.json` are those of the machine that ran it (four cores), so run that stage with nothing else beside it.

pyrox holds a copy of the module. After a change here, copy it over:

```bash
cp reports/gp-stopping-early/html/stopping.mjs ../pyrox/docs/gp/figures/
```
