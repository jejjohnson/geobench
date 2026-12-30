# GP likelihood toys on 149 Spanish stations

The report is https://claude.ai/artifact/Xcxse1weNtafXnu4pxPzka . Do not refit: read `fits/`.

| File | What it is |
|---|---|
| `targets.csv`, `build_targets.py` | One row per station, and the script that made it |
| `fits/<case>.<split>.<fold>.npz` | One fit. Split `all` uses every station (for maps), `random` and `squares` hide a fifth |
| `fits/<case>.<split>.predictions.csv` | Held-out predictions of the GP, the 12-neighbour average and the training mean |
| `saved_fits.py` | Predicts anywhere from a saved fit, with numpy alone |
| `spain_grid.npz`, `build_grid.py` | Longitude, latitude, ground height and a mask of Spain on a 0.04 degree grid |
| `draw_maps.py`, `maps/`, `five_targets.png` | The smooth maps, drawn from the saved fits as PNG, and the readings of the five targets |
| `draw_html.py`, `html/` | The same figures as interactive pages, one HTML file each, drawn from the saved fits: `pixi run dvc repro reports/gp-likelihood-toys/dvc.yaml` |
| `try_likelihoods.py`, `try_student_t.py` | The fits. A fit whose file exists is read, not run; delete the file to redo it |

```python
from saved_fits import load, predict_latent

fit = load("fits/gev.all.0.npz")
mean, variance = predict_latent(
    fit, inputs
)  # (M, 3): east_km / 100, north_km / 100, height_m / 1000
```

Cases: gaussian, bernoulli, heavy_poisson, heavy_negbin, gev, gumbel, max_gaussian, poisson and
negbin (hot days), clean_gaussian, fault_gaussian, fault_student_ep, fault_student_pl, fault_student_laplace.

Each file holds the kernel (`variance`, `lengthscales`), the line in height (`mean_level`,
`mean_slope`), the likelihood settings (`scale`, `shape`, used only by the cases that have them),
the posterior (`weights`, `site_precision`, `latent_mean`, `latent_variance`), the training
`stations`, `inputs` and `y`, `log_evidence` and `converged`. Four Gumbel fits (all.0, random.0,
squares.0, squares.3) and two damped-Laplace Student-t fits (all.0, random.9) did not converge.

The `gaussian` fits and map were redone on 23 December 2026, after day and month were put right in some
dates of the record. That moves the mean high by at most 0.06 °C at one station, and every RMSE by less
than 0.002 °C. The other targets do not change. The Student-t cases keep the wrong date on purpose: the
reading at 8 March 2016 is that of 3 August.

Fitted with pyrox a17ed06 (pyrox-gp 0.4.2, pyrox-xtreme 0.0.5), numpyro 0.21.0, jax 0.10.2,
in 64-bit precision, with Laplace sites (or the method named) and the best single kernel (MAP).
Ground height: Terrain Tiles on AWS (s3.amazonaws.com/elevation-tiles-prod). Border: Natural Earth 1:50m.
`build_grid.py` expects `dem/ne.geojson` (ne_50m_admin_0_countries.geojson from the
nvkelso/natural-earth-vector repository) and `targets.csv` in the folder it runs from, and a `gp/` folder for its output.
