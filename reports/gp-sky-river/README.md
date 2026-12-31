# The water in an atmospheric river, from summaries of 238,599 satellite readings

The data, fits and figures of tutorial 10.3 of the GP series in pyrox (`docs/gp/gp_guides.md`): the water vapour over the North Pacific from 17 to 21 December 2010, from the microwave sounder AMSU-A on five satellites. The table of the exact GP has 455 GB. A sparse GP keeps a Gaussian over `M` inducing variables instead, and this report asks what that Gaussian should look like: a full table or one error bar each, in which coordinates it is fitted, how many inducing variables carry the mean and how many the error bars, and whether they are values at places or averages over boxes.

On a patch of 1,600 km and 36 hours with 9,799 readings, where the exact GP fits into memory (score −16,053 nats, error bar of the mean over the patch 0.033 kg/m²):

| 1,521 inducing variables | Nats below the exact score | Error bar of the mean over 1,600 km |
|---|--:|--:|
| Averages, full table | 347 | 0.033 |
| Averages, one error bar each | 714 | 0.018 |
| Averages, one error bar per whitened value | 3,073 | 0.276 |
| Places, full table | 502 | 0.035 |
| 144 averages for the error bars, 1,521 more for the mean | 3,138 | |

**With large boxes, the summary is only as good as the nearest reading.** With every pass hidden once, 2,641 averages of 300 km and 12 hours are off by 2.04 kg/m², and so is the nearest reading of another pass. On the patch the exact GP has 1.64 against 2.03, and 1,521 averages of 123 km and 4 hours have 1.66: the boxes are too large, not the model wrong.

**Copies in the archive.** A file of the archive starts before the last one ends, and 36,478 rows of these days are in two files. `fetch_vapour.py` takes every scan once and `check.py` tests it. With the copies, a hidden pass is not hidden, and the nearest reading looked best (1.65).

**The passes share an error** of about 0.30 kg/m², which is not in the model: the mean of a hidden pass is inside two error bars in 98 of 149 cases only.

The 6,933 readings that are missing because of rain are in the wettest places, so every total is a little low.

| File | What it is |
|---|---|
| `data/vapour.npz` | Latitude, longitude, hours, water vapour (kg/m², NaN where it rained too hard), satellite and orbit of each reading, from `fetch_vapour.py` |
| `data/land.json` | The coast (Natural Earth) |
| `fits/settings.json` | The settings: the mean of eight exact fits on 2,500 random readings each |
| `fits/patch.json`, `patch.npz` | Every family against the exact GP on the patch, and the settings that each would choose |
| `fits/passes.json` | The 15 passes over the patch hidden once: the exact GP, four sizes of the summary, the nearest reading |
| `fits/race.json` | The same family fitted in three coordinates with batches of 512 readings, and the time of one step, with pyrox-gp |
| `fits/whole.json`, `whole.npz` | All five days: the maps, the water off California, and 165 hidden passes by method |
| `html/<figure>.html` | One figure a file, that needs no network |
| `html/guides.mjs` | Every figure in one module: what the tutorial's page loads |
| `river.js` | The drawing code, without the numbers. The small tools and the styles are from [`gp-four-forms/`](../gp-four-forms/), [`gp-many-functions/`](../gp-many-functions/) and [`gp-two-coasts/`](../gp-two-coasts/) |
| `model.py` | The kernel, the inducing variables, and the families of the summary |
| `check.py` | All of these against dense algebra, on 600 readings |

```bash
pixi run data-pull --recursive reports/gp-sky-river
pixi run dvc repro reports/gp-sky-river/dvc.yaml      # about 30 minutes on four cores; `:draw` alone takes seconds
```

pyrox holds a copy of the module. After a change here, copy it over:

```bash
cp reports/gp-sky-river/html/guides.mjs ../pyrox/docs/gp/figures/
```
