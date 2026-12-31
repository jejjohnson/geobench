# One hidden number for a whole temperature profile

The data, fits and figures of tutorial 14.2 of the GP series in pyrox (`docs/gp/gp_lvm.md`): a Gaussian process latent variable model, a regression whose inputs nobody measured. The observations are Argo's temperature profiles south of Australia (130 to 150° E, 44 to 62° S, 2010 to 2020), read off at twelve levels. We learn from 300 profiles, hide everything below 300 m in 300 profiles of other floats, and fill it in from the top.

| 300 profiles | Error below 300 m | 90 % ranges that hold | Factor that repairs them |
|---|--:|--:|--:|
| PCA, 1 component | 0.60 °C | 82 % | 1.3 |
| PCA, 6 components | 0.44 °C | 90 % | 1.0 |
| Point estimates, 1 number | 0.52 °C | 49 % | 36 |
| Bayesian, 1 number | 0.42 °C | 71 % | 2.1 |
| Bayesian, 5 numbers | 0.40 °C | 59 % | 3.0 |

The factor multiplies all error bars. It comes from 200 profiles of 40 floats that are in no fit and no test.

What came out:

- **One hidden number on a curve is as good as six principal components.**
- **The number is the position across the Antarctic Circumpolar Current.** Its rank correlation with the dynamic height, which no fit has seen, is 0.97.
- **Point estimates of the hidden numbers are far too sure of themselves**, and the Bayesian version still is: errors of neighbouring levels are alike, and the model counts them as independent.
- **Spare numbers are switched off.** Of five, one does nearly all the work with 30, 100 and 300 profiles.

| File | What it is |
|---|---|
| `data/` | The profiles and the land, from `fetch_data.py`, which names the sources. No login is needed |
| `fits/sweep.json` | Three ways, 1 to 6 hidden numbers, 30 to 300 profiles, with six draws of the smaller sets |
| `fits/one.json`, `one.npz` | The fits of the page with one and two hidden numbers, and one profile that is read from the top |
| `html/<figure>.html` | One figure a file, that needs no network |
| `html/lvm.mjs` | Every figure in one module: what the tutorial's page loads |
| `lvm.js` | The drawing code, without the numbers |
| `model.py` | PCA as a model, the point estimates, and the Bayesian bound |
| `check.py` | The averages of the kernel against random numbers, and the bound against an ordinary GP |

```bash
pixi run data-pull --recursive reports/gp-one-number
pixi run dvc repro reports/gp-one-number/dvc.yaml      # the fits (about five minutes) and every figure
```

The fits use the environment of [`gp-ships-and-drifters/`](../gp-ships-and-drifters/). pyrox holds a copy of the module. After a change here, copy it over:

```bash
cp reports/gp-one-number/html/lvm.mjs ../pyrox/docs/gp/figures/
```
