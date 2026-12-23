# Precision-form GP toys: US stations and Gulf Stream temperature

The report is https://claude.ai/artifact/CeWtDSumNRgJbwdqEc1qrQ . Do not refit: read `fits/`.

| File | What it is |
|---|---|
| `data/` | The tables of readings, and `us_grid.npz`, a 10 km map of ground height, land and state borders |
| `build_us_stations.py`, `build_us_faults.py`, `fetch_pathfinder.py`, `build_sst.py`, `build_permian.py`, `build_us_grid.py` | The scripts that made `data/` from the archives |
| `fits/<case>.<split>.<fold>.npz` | One fit. Split `all` uses every reading (for maps); `blocks` hides whole squares, or what another day's clouds cover for the sea; `random` hides a fifth |
| `fits/<case>.<split>.predictions.csv.gz` | Held-out predictions of the GP, the 12-neighbour average and the training mean |
| `saved_fits.py` | Predicts anywhere from a saved fit, with numpy and scipy alone |
| `draw_maps.py`, `maps/` | The smooth maps, drawn from the saved fits as PNG; `maps/sst_student.png` is the cloudy pass, where the Student-t does not help |
| `draw_html.py`, `html/` | The same figures as interactive pages, one HTML file each, drawn from the saved fits: `pixi run dvc repro reports/gp-precision-toys/dvc.yaml` |
| `fit_toys.py`, `fit_student.py` | The fits. A fit whose file exists is read, not run; delete the file to redo it |

```python
from saved_fits import load, predict_latent
fit = load("fits/wet_bernoulli.all.0.npz")
mean, sd = predict_latent(fit, place)              # place (M, 2): east_km, north_km
fit = load("fits/hottest_gev.all.0.npz")
mean, sd = predict_latent(fit, place, height_km)   # the hottest reading also needs the height
```

| Case | Readings | Likelihood |
|---|---|---|
| `sst_gaussian` | Clearest pass, 25 May 2018, good pixels | Gaussian |
| `wet_bernoulli` | Wet or dry on 23 May 2017 | Bernoulli |
| `heavy_poisson`, `heavy_negbin` | Days with 50 mm or more in 2017 | Poisson, negative binomial |
| `hottest_gev`, `hottest_gaussian` | Hottest reading of 2017, a field plus a field times height | GEV, Gaussian |
| `hottest_onefield` | The same with one field and one line in height | Gaussian |
| `faults_student`, `faults_gaussian`, `faults_good_only` | Highs of 15 January 2017: all stations, all stations, without the 10 failed readings | Student-t, Gaussian, Gaussian |
| `sst_cloudy_student`, `sst_cloudy_gaussian` | 14 April 2018 with the cloudy pixels left in | Student-t, Gaussian |
| `sst_all_student`, `sst_all_gaussian`, `sst_good_only` | 14 April 2018: all pixels, all pixels, good pixels only | Student-t, Gaussian, Gaussian |
| `sources_poisson` | Methane sources in 5 km cells of the Permian basin; a poor example, kept as a warning | Poisson |

Each `.npz` holds the lattice (`corner_km`, `spacing_km`, `shape`), the kernel (`field.range_sigma`,
and `slope.range_sigma` when `slope_field` is true), the known mean (`mean_level`, `mean_slope` per km
of height), the likelihood settings (`lik.*`), the posterior (`latent_mean`, `latent_variance`,
`site_precision`), the training rows, `y` and `place_km`, the hidden rows with `test_mean` and
`test_variance`, and the seconds it took. Means and variances are of the linear predictor η.

Fitted with pyrox a17ed06 (pyrox-lgm 0.2.2) and jax 0.12.2, in 64-bit precision, with Laplace sites
and the best single kernel (empirical Bayes). No fit averages over kernels.
Ground height: Terrain Tiles on AWS (s3.amazonaws.com/elevation-tiles-prod).
