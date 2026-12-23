# Reports

One folder per report: its scripts and a README that says what each file is and links to the report. The tables, the saved fits and the maps are on Azure, and git holds their DVC pointers (`<name>.dvc`).

| Folder | Report |
|---|---|
| `gp-likelihood-toys/` | [Report](../docs/reports/gp_likelihood.md): GP likelihoods on 149 Spanish stations (moment form) |
| `gp-precision-toys/` | [Report](../docs/reports/gp_precision.md): US stations and Gulf Stream temperature (precision form) |
| `gp-spectral-toys/` | [Report](../docs/reports/gp_spectral.md): Sea level, rain, storm births and the hottest sea (spectral form) |
| `gp-state-space-toys/` | [Report](../docs/reports/gp_state_space.md): Real series with gaps (state-space form) |

```bash
pixi run data-pull reports/gp-spectral-toys/fits.dvc   # one folder of one report
pixi run data-pull --recursive reports                 # every report
```

The Spanish stations behind two of these reports have day and month swapped in some dates (January to June 2019 at 69 stations, and in 2016 at one). The data is kept as the archive published it; `gp-state-space-toys/check_dates.py` shows the fault.

After a change to a tracked folder: `pixi run dvc add <folder>`, `pixi run data-push <folder>.dvc`, and commit the `.dvc` file. The scripts are kept as they were run, so ruff skips this directory.
