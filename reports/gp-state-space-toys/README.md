# Real series for the state-space GP

The report is https://claude.ai/artifact/BWVjAxo9scurHg4tPDvpEz . Do not refit: read `fits/`.

| File | What it is |
|---|---|
| `series/<name>.csv`, `build_series.py` | One row per time step (`date`, `t`, `y`; an empty `y` was not measured), and the script that made them |
| `fits/<case>.<split>.<fold>.npz` | One fit. Split `all` hides nothing; the others hide what their name says |
| `fits/<case>.<split>.predictions.csv` | Hidden readings, the GP's prediction and log score, and the simple rivals |
| `saved_fits.py` | Predicts at any time from a saved fit, with numpy and scipy alone |
| `compare.py` | The log scores, the share inside the band and the wrong-date test, from the saved fits (seconds) |
| `draw_series.py`, `figures/` | The figures, drawn from the saved fits (seconds) |
| `draw_html.py`, `html/` | The same figures as interactive pages, one HTML file each, drawn from the saved fits: `pixi run dvc repro reports/gp-state-space-toys/dvc.yaml` |
| `try_series.py` | The fits. A fit whose file exists is read, not run; delete the file to redo it |
| `check_dates.py` | Shows that 69 Spanish stations have month and day swapped in some dates |

```python
from saved_fits import load, predict_latent

fit = load("fits/hottest.all.0.npz")
mean, variance = predict_latent(fit, times)  # sorted times, in the unit of fit["times"]
```

Cases: transport, co2, wet_day, hot_days, heavy_rain, hottest (GEV), hottest_gaussian, and on
`station_gap.csv`: gap_clean (wrong days removed), gap_gaussian (kernel fitted with them in),
gap_gaussian_fixed, gap_student_ep, gap_student_pl, gap_student_laplace (kernel of gap_clean).

Splits: `blocks1`, `blocks10`, `blocks30` hide a tenth of the measured days in blocks of that many
days, five draws. `random` hides a fifth of the years or months at a time, `decades` one decade
from the 1920s to the 2010s, `future` everything from 2010 (from 1990 for CO2).

Each file holds the state-space model (`F`, `H`, `P_inf`, `mean_level`), the likelihood settings
(`scale`, `shape`, NaN where the case has none), the settings as fitted (`setting_names`,
`search_vector`; natural logs, except `level` and `shape`), the sites (`site_value`,
`site_precision`; 0 = hidden or missing), the latent curve on the series' own steps (`latent_mean`,
`latent_variance`), `used`, `hidden`, `log_evidence`, `converged` and `seconds`. All 132 converged.
Times are in days, except years for co2, hot_days, heavy_rain and hottest.

Fitted with pyrox a17ed06 (pyrox-ssm 0.2.5, pyrox-gp 0.4.2, pyrox-xtreme 0.0.5), gaussx-infer
0.10.0, numpyro 0.21.0, jax 0.10.2, in 64-bit precision. Data: geobench 152f763, and statsmodels
for CO2.
