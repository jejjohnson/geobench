# A storm surge in a coarse and a fine simulator

The runs, fits and figures of tutorial 15.2 of the GP series in pyrox (`docs/gp/gp_mixed.md`): Gaussian processes that share something. The functions are the highest water level at 60 points on the coast of Texas and Louisiana, and their input is a hurricane: the place of its landfall, its pressure drop, its radius and its speed.

`surge.py` is a small simulator of our own: the depth-averaged equations without the advection of momentum, Holland's wind profile, the depths of ETOPO1. The coast is a wall, and there are no tides and no waves. So it is a toy for this method, and not a forecast. It runs on cells of 4 km (8.8 s for a storm, on one core) or 16 km (0.16 s). For one storm, cells of 2 km change the levels of the fine run by 3 cm (`line.py`).

**The same computing time in two ways**, judged on 56 new storms at 60 points. The second way gives up two fine runs for 108 coarse ones, which take as long. Up to 24 fine runs, the rows are means over two or three sets of runs.

| Time, in fine runs | Fine runs only | With 108 coarse runs | … and a coarse run of the new storm |
|--:|--:|--:|--:|
| 6 | 0.73 m | 0.15 m | 0.14 m |
| 12 | 0.38 m | 0.11 m | 0.09 m |
| 24 | 0.19 m | 0.09 m | 0.07 m |
| 48 | 0.11 m | 0.07 m | 0.06 m |

A coarse run by itself is wrong by 0.14 m.

**How many functions the 60 points need**, from the 48 fine runs:

| Latent functions | One kernel for all | A kernel for each |
|--:|--:|--:|
| 1 | 0.71 m | 0.71 m |
| 3 | 0.26 m | 0.26 m |
| 5 | 0.13 m | 0.13 m |
| 8 | 0.10 m | 0.14 m |
| 14 | 0.13 m | 0.14 m |
| 60 separate GPs | 0.11 m | |

**A gauge that has seen 8 of the 48 storms**, the mean over 11 gauges: 0.60 m alone, 0.19 m together with six neighbours that have seen all of them, 0.13 m if it had seen all of them itself. How the gauges go together, and their means, are taken from the 512 coarse runs.

What came out:

- **Coarse runs are worth it at every budget**, and most of all if there is little time. With the time of six fine runs, the error bars are too small in every way (76 to 83 % of the 90 % ranges hold).
- **A kernel for each latent function is worse than one for all** from six functions on. The last functions are small, and their kernels fit the 48 storms and nothing else.
- **The evidence does not say how many functions are enough.** It goes up to the last count that we tried, because the mixing matrix comes from the same runs. The held-out storms say eight.

| File | What it is |
|---|---|
| `data/etopo.nc` | The depths, from `fetch_data.py`, which names the source. No login is needed |
| `fits/storms.npz` | 48 + 56 fine runs and 616 coarse ones: the storms, and the highest level at the points |
| `fits/line.npz` | One storm at 32 and 52 places, its film in both simulators, and its levels with cells of 2 km |
| `fits/budget.json`, `fits/latent.json`, `fits/broken.json` | The three tables above |
| `fits/slice.json` | The settings for the figure of one point |
| `html/<figure>.html` | One figure a file, that needs no network |
| `html/mixed.mjs` | Every figure in one module: what the tutorial's page loads |
| `surge.js` | The drawing code, without the numbers |
| `model.py` | The GPs: one for each point, coarse and fine, a few latent functions, a broken gauge |
| `check.py` | The simulator at rest, and the GPs against pyrox's `LMCKernel` and `OILMMGPPrior` and against dense ones |

```bash
pixi run data-pull --recursive reports/gp-storm-surge
pixi run dvc repro reports/gp-storm-surge/dvc.yaml      # the runs (about six minutes), the fits (two) and every figure
```

The stages use the environment of [`gp-ships-and-drifters/`](../gp-ships-and-drifters/). pyrox holds a copy of the module. After a change here, copy it over:

```bash
cp reports/gp-storm-surge/html/mixed.mjs ../pyrox/docs/gp/figures/
```
