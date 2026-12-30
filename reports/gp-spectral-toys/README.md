# Real-data toys for the spectral form of the GP

The report is https://claude.ai/artifact/WHWBBD558na3iSXxFrA4ti . Do not refit: read `fits/`.

| File | What it is |
|---|---|
| `tracks.csv` | Jason-2 readings over the tropical Pacific, one row per 200 km of track: sea level, rain, and one unchecked reading |
| `storms.csv` | Births of tropical storms, 1980 to 2024, counted in one-degree cells of sea |
| `hottest_sea.csv` | The hottest day of each year, 2005 to 2024, at 448 places in the subtropical Atlantic |
| `download.sh`, `passes.txt`, `raw.sha256` | Fetches the raw files (330 MB); the satellite passes it keeps; checksums of what was used |
| `build_targets.py`, `land.npz` | Makes the three tables from the raw files; coastlines for the maps |
| `fits/<case>.<split>.<fold>.npz` | One fit. Split `all` uses every row (for maps), `random` and `blocks` hide a fifth |
| `fits/<case>.<split>.predictions.csv` | Held-out predictions of the GP, the 12 and 50 nearest neighbours and the training mean |
| `fits_by_size/<east>x<north>/` | The sea level fit again with fewer and with more basis functions |
| `fits_wider_box/` | Storm births (40 x 22 functions, half-widths 9.5 and 3.8) and hottest sea (23 x 17, 2.9 and 2.0) in a wider box |
| `saved_fits.py` | Predicts anywhere from a saved fit, with numpy (and scipy for the variance) |
| `fit_targets.py` | The fits. A saved result is read, not run; delete its files to redo it |
| `draw_maps.py`, `maps/` | The smooth maps, drawn from the saved fits as PNG |
| `draw_html.py`, `html/` | The same figures as interactive pages, one HTML file each, drawn from the saved fits: `pixi run dvc repro reports/gp-spectral-toys/dvc.yaml` |

```python
from saved_fits import load, predict_latent

fit = load("fits/sla_gaussian.all.0.npz")
mean, variance = predict_latent(
    fit, inputs
)  # (P, 2): x_1000km, y_1000km as in the table
```

Cases: sla_gaussian, sla_ten_days (one 10-day cycle, the poor choice), raw_gaussian, raw_student,
rain_bernoulli, births_poisson, births_negbin, hottest_gev, hottest_gumbel, hottest_gaussian.

`blocks` hides whole satellite passes, 10 degree squares (storms) or 5 degree squares in every year
(hottest sea). For the hottest sea the neighbours give their mean over the years plus what each year
added everywhere, which is the question the GP answers.

Each file holds the box (`sizes`, `half_widths`), the kernel (`variance`, `lengthscales` in 1000 km),
the likelihood settings (`scale`, `shape`, used only by the cases that have them: for raw_student the
shape is the degrees of freedom), `centre`, the whitened `weights`, `log_evidence`, `converged`,
`evaluations` and `seconds`. The `all` files also hold `precision_cholesky`, the factor of the
weights' precision, for the variance; the folds keep the variance in the predictions file instead.

Fitted with kernellib 0.0.24 at 85f1b94 (the commit geobench pins), jax 0.12.2, numpy 2.5.5,
scipy 1.18.1, Python 3.13, 64-bit, on 4 CPU cores. Every fit converged.

    uv venv env --python 3.13
    uv pip install --python env/bin/python scipy pandas matplotlib netCDF4 numcodecs \
        "kernellib @ git+https://github.com/jejjohnson/kernellib@85f1b946087606a6d2e0dafd5dffb2d8d623ccc9"
