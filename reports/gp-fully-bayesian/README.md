# Fully Bayesian GPs in the four forms

The figures of four tutorial pages, and the fits behind them: [Moment](https://jejjohnson.github.io/geoknowledge/tutorials/gp/moment.html), [Precision](https://jejjohnson.github.io/geoknowledge/tutorials/gp/precision.html), [Spectral](https://jejjohnson.github.io/geoknowledge/tutorials/gp/spectral.html) and [State space](https://jejjohnson.github.io/geoknowledge/tutorials/gp/state-space.html). The other GP reports find one best kernel; here each kernel setting has a posterior, and a map averages over draws of the settings. Do not refit: read `fits/`.

The records and the best-kernel fits stay in `gp-*-toys/`, and the scripts read them there, so nothing is stored twice.

| File | What it is |
|---|---|
| `fits/<form>/` | The saved fits: draws of the kernel's settings by mean-field VI, full-rank VI, NUTS or INLA, the ML-II settings, and the maps and forecasts that a fit wrote |
| `data/` | What no other report has: monthly CO₂ at Mauna Loa, and Spain on an 8 km grid |
| `draw_<form>.py`, `figures.py` | The figures, drawn from the saved fits. A curve or a map that follows from saved settings is worked out here, not stored |
| `html/<form>/<figure>.html` | One figure a file, named after its place on the page, that needs no network |
| `viewer.js`, `figure.html`, `charts/<form>.js` | The page's own viewer, the page around one figure, and the small charts |
| `check_pages.py` | Compares the numbers inside a tutorial page with `html/` |
| `fit_scripts/<form>/` | The fits, as they were run, for the record: their paths are those of the machine that ran them. The Moment ones run code cut from the page's text (`snip/*.txt`), which is not here |

```bash
pixi run data-pull --recursive reports
pixi run dvc repro reports/gp-fully-bayesian/dvc.yaml            # every figure, a minute or two
pixi run dvc repro reports/gp-fully-bayesian/dvc.yaml:spectral   # one page
pixi run python reports/gp-fully-bayesian/check_pages.py moment.html   # a page saved from the site
```

The pages hold a copy of the numbers, and DVC does not write into them: when `check_pages.py` names a figure, the page needs the new one. Two differ today, `sp-data` and `sp-mean` on the Moment page, by up to 0.06 °C at one station (SPE00156270): the page was made before its dates were put right in `gp-likelihood-toys/targets.csv`.

`fits/state-space/pamplona-2017/` belongs to an earlier version of the State space page and no figure reads it.
