# Which Argo floats drift?

The data, fits and figures of tutorial 8.3 of the GP series in pyrox (`docs/gp/gp_caches.md`): what to compute once and keep, so that predictions with error bars are cheap at any place. The example is the salinity at 1,500 dbar in the Pacific, as the floats sent it, and the correction that an expert made later is the truth.

A float is *bad* if an expert took off more than 0.010, and *fine* if it was less than 0.003. Floats that the expert threw away are in neither group. Before anything else, a coarse check drops readings that are off by more than 0.1 from their twenty nearest neighbours.

What came out (settings from January 2020, test on nine other months, January and July of 2017 to 2021):

- **Every float needs its own offset in the model.** Without it the fit explains wrong sensors with the ocean: the reach drops from 797 to 250 km, the log-likelihood by 1,522, and we find 41 % of the bad floats instead of 51 %.
- **As an alarm the model only ties with a simple rule.** When the bar is set in each month so that 5 % of the fine floats are blamed, it finds 63 % of the bad ones, and the median of the twenty nearest floats finds 60 % (the difference is 2.8 ± 1.7 points, and it is better in 6 of 9 months). With the bar of January 2020, both find 60 or 61 %, and blame 4.6 % and 5.2 % of the fine ones.
- **The size of a drift is closer**: off by 6.5 instead of 7.1, in 0.001 (0.6 ± 0.2, better in 7 of 9 months). The ± come from drawing whole floats again, because most floats are in several months.
- **The error bars are right on average only.** The misses of fine floats, divided by their error bars, have a spread of 1.01. But it is 0.6 to 0.7 in the tropics and 1.4 between 20 and 40° N, because one size and one noise can't fit both.
- That needs the suspicious floats taken out first. With them in, the model finds 51 %, because the neighbours drift too.
- **400 Lanczos steps** give error bars that are typically 18 % too large on the map, and never too small. The alarm hardly notices (62 % instead of 63 %). The guarantee from the residual is worth nothing here: at most 2,458 too much, when 40 is right.
- **Random signs are the wrong tool here**: with 100 probes 39 % of the variances are negative. The spread of 100 Matheron misses is off by 7 %.
- Reading the leave-one-out error bars from the Lanczos cache makes them 20 times too large.

| File | What it is |
|---|---|
| `data/argo.npz` | The profiles of the ten months in our box that pass the coarse check: float, place, salinity at 1,500 dbar as `sent` and as `judged` later (0.001), whether an `expert` did it, and whether the salinity was `useless` |
| `data/sea.npz` | Where the sea is deeper than 1,500 m, every 2 and every quarter degree, and the land |
| `fits/settings.json` | The settings with and without the offsets |
| `fits/floats.csv`, `months.json` | What every way says about every float, and the scores in each month and on average |
| `fits/caches.json`, `caches.npz` | How good the caches are on January 2020, against the exact answer |
| `fits/times.json` | Seconds on one core for 188,209 error bars (for the misses without drawing the pretend oceans) |
| `html/<figure>.html` | One figure a file, that needs no network |
| `html/caches.mjs` | Every figure in one module: what the tutorial's page loads |
| `caches.js` | The drawing code, without the numbers. The small tools and the styles are the introduction's, in [`gp-four-forms/`](../gp-four-forms/), and a few more come from two other reports |
| `model.py` | The kernel, the score and its slopes, the fit and the Lanczos steps |
| `check.py` | Compares the formulas with the dense ones on a small example; run it after a change there |
| `fetch_argo.py` | How `data/` was made, from the Argo archive on S3, without an account |

```bash
pixi run data-pull --recursive reports/gp-prediction-caches
pixi run dvc repro reports/gp-prediction-caches/dvc.yaml      # the fits (about 8 minutes on four cores) and every figure
```

pyrox holds a copy of the module. After a change here, copy it over:

```bash
cp reports/gp-prediction-caches/html/caches.mjs ../pyrox/docs/gp/figures/
```
