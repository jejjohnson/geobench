# Which Argo floats drift?

The data, fits and figures of tutorial 8.3 of the GP series in pyrox (`docs/gp/gp_caches.md`): what to compute once and keep, so that predictions with error bars are cheap at any place. The example is the salinity at 1,500 dbar in the Pacific, as the floats sent it, and the correction that an expert made later is the truth.

What came out (settings from January 2020, test on nine other months, January and July of 2017 to 2021):

- **Every float needs its own offset in the model.** Without it the fit explains wrong sensors with the ocean: the reach drops from 797 to 250 km, the log-likelihood by 1,522, and we find 41 % of the bad floats instead of 51 %.
- **As an alarm the model only ties with a simple rule.** With 5 % of the fine floats blamed, it finds 63 % of the bad ones, and the median of the twenty nearest floats finds 60 % (the difference is 2.8 ± 1.4 points, better in 6 of 9 months). The size of a drift is closer: off by 6.5 instead of 7.1, in 0.001 (0.6 ± 0.1, better in 7 of 9 months), and its error bars are right (the misses of fine floats have a spread of 1.01).
- That needs the suspicious floats taken out first. With them in, the model finds 51 %, because the neighbours drift too.
- **400 Lanczos steps** give error bars that are typically 18 % too large on the map, and never too small. The alarm hardly notices (62 % instead of 63 %). The guarantee from the residual is worth nothing here: at most 2,458 too much, when 40 is right.
- **Random signs are the wrong tool here**: with 100 probes 39 % of the variances are negative. The spread of 100 Matheron misses is off by 7 %.
- Reading the leave-one-out error bars from the Lanczos cache makes them 20 times too large.

| File | What it is |
|---|---|
| `data/argo.npz` | Every profile of the ten months in our box: float, place, salinity at 1,500 dbar as `sent` and as `judged` later (0.001), whether an `expert` did it, and whether the salinity was `useless` |
| `data/sea.npz` | Where the sea is deeper than 1,500 m, every 2 and every quarter degree, and the land |
| `fits/settings.json` | The settings with and without the offsets |
| `fits/floats.csv`, `months.json` | What every way says about every float, and the scores in each month and on average |
| `fits/caches.json`, `caches.npz` | How good the caches are on January 2020, against the exact answer |
| `fits/times.json` | Seconds on one core for 188,209 error bars |
| `html/<figure>.html` | One figure a file, that needs no network |
| `html/caches.mjs` | Every figure in one module: what the tutorial's page loads |
| `caches.js` | The drawing code, without the numbers. The small tools and the styles are the introduction's, in [`gp-four-forms/`](../gp-four-forms/) |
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
