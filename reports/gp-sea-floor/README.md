# Where did the sea floor jump?

The runs, fits and figures of tutorial 18.1 of the GP series in pyrox (`docs/gp/gp_bayes_opt.md`): Bayesian optimisation and emulators. The function is a tsunami simulator, and its input is the source of the tsunami: a rectangle on the fault off Kamchatka, with its place, its length and its width. We look for the rectangle whose waves look most like what eight recorders on the sea floor measured after the earthquake of 29 July 2025.

`ocean.py` is a small simulator of our own: linear long waves on the sphere, with the depths of ETOPO1 on cells of 0.2°. `fault.py` gives the uplift of the sea floor (Okada, 1985), with the same slip on the whole rectangle. One run takes 0.28 s on one core, so that every rule can be tried twelve times. This is a toy for the method, and not a study of the earthquake.

A run is scored with the share of the first wave that it misses: the root mean square of the misfit, over that of the wave. The amount of slip, the zero of each recorder and a small delay (0 to 4 %) are fitted to each run without a new one.

**Twelve searches with each rule**, 48 runs each, of which the first eight are the same for all. The best run so far, in the median search, and the last one also in the worst search:

| Rule | 16 runs | 24 runs | 32 runs | 48 runs | 48, the worst |
|---|--:|--:|--:|--:|--:|
| Evenly spread | 53.4 % | 51.6 % | 51.6 % | 50.8 % | 58.9 % |
| Largest doubt | 56.7 % | 56.7 % | 56.2 % | 55.6 % | 65.6 % |
| Nelder and Mead | 44.7 % | 42.7 % | 40.2 % | 37.8 % | 44.2 % |
| Expected improvement | 43.6 % | 38.1 % | 37.4 % | 37.4 % | 44 % |
| Lower confidence bound | 42.6 % | 38.1 % | 37.5 % | 37.4 % | 44 % |
| Thompson, one draw | 45.8 % | 41.8 % | 37.6 % | 37.4 % | 44 % |
| Thompson, four runs side by side | 46.8 % | 42.0 % | 38.0 % | 37.5 % | 44 % |
| Expected improvement, waves emulated | 41.5 % | 39.5 % | 38.2 % | 37.7 % | 48.4 % |

**The emulator that each search leaves behind**, judged on 256 runs in the whole box and 128 runs around the best source: the RMS error, and how many of the 90 % ranges hold.

| Rule | Whole box | Ranges | Around the best | Ranges |
|---|--:|--:|--:|--:|
| Evenly spread | 0.044 | 90 % | 0.087 | 44 % |
| Largest doubt | 0.057 | 83 % | 0.162 | 14 % |
| Expected improvement | 0.058 | 95 % | 0.042 | 85 % |
| Lower confidence bound | 0.071 | 96 % | 0.043 | 88 % |
| Thompson, one draw | 0.066 | 94 % | 0.045 | 84 % |

What came out:

- **The best source** is 396 km long and 106 km wide, with its middle 239 km southwest of where the earthquake began, and 4.2 m of slip. It misses 37.4 % of the wave. Its magnitude is 8.5, and the published one is 8.8.
- **A rule that looks for the best finds it, and a rule that looks for doubt does not.** Expected improvement comes within one point of the best after 23 or 24 runs in the median search. One search in twelve ends in a second valley, at 44 %.
- **The first wave at nine recorders that no run has seen**, 4 to 9 hours away, comes at the right time to 4 minutes, but about 30 % too low.
- **Leaving out one recorder moves the source by 10 km or less.** That is not its error: every run has the same simplified fault and ocean.

| File | What it is |
|---|---|
| `data/etopo.nc`, `data/recorders.npz` | The depths and the 26 recorders, from `fetch_data.py`, which names the sources. No login is needed |
| `fits/race.npz` | Every run of every search: the source, the share that is missed, the slip and the delay |
| `fits/tables.npz` | Runs along a line, on a plane, in the whole box and around the best source |
| `fits/use.json` | The emulators judged, the source without each recorder, the forecast at the hidden ones |
| `fits/film.npz` | The film of the best run, and the uplift |
| `html/<figure>.html` | One figure a file, that needs no network |
| `html/bayes_opt.mjs` | Every figure in one module: what the tutorial's page loads |
| `floor.js` | The drawing code, without the numbers |
| `misfit.py` | A run against the recorders |
| `model.py` | The emulator, the rules, and the draws of whole functions |
| `search.py` | The eight searches |
| `check.py` | The uplift against Okada's table, the waves against the exact solution, the emulator against pyrox |

```bash
pixi run data-pull --recursive reports/gp-sea-floor
pixi run dvc repro reports/gp-sea-floor/dvc.yaml      # the runs and fits (about 12 minutes on four cores) and every figure
```

The stages use the environment of [`gp-ships-and-drifters/`](../gp-ships-and-drifters/). pyrox holds a copy of the module. After a change here, copy it over:

```bash
cp reports/gp-sea-floor/html/bayes_opt.mjs ../pyrox/docs/gp/figures/
```
