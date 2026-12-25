# Equatorial waves

The data, fits and figures of tutorial 5.3 of the GP series in pyrox (`docs/gp/gp_spectral_grids.md`): 38 years of daily cloudiness around the equator (outgoing longwave radiation, the mean from 15° S to 15° N), 13,880 days in 120 boxes of 3°. The 1,665,600 readings are a sum of the Madden-Julian oscillation (MJO), Kelvin waves, Rossby waves, a slow part (El Niño) and red noise, and one FFT solves it.

What came out:

- The Kelvin waves go at 11.8 m/s. The MJO has 1 to 4 waves around the Earth and a period of 47 days.
- Each part earns its place: without the MJO the score is 793 lower, without the slow part 365, without the Kelvin or the Rossby waves more than 6,000. The best that one Kronecker product can do is 86,000 lower.
- With a too simple red noise (one memory for all widths), the "MJO" moves to a period of 900 days.
- Forecasts from 200 days between 2010 and 2024 (means over 5 days and 30° of longitude): the sum is better than the boxes of Wheeler and Kiladis (1999), than one product, and than the usual year, at 5, 10 and 20 days. The gain is small in W/m² (8.7 against 10.5 for the usual year at 5 days).
- On eight made-up fields with a known truth the sum is better for the MJO (2.98 against 3.49 W/m²) and a bit for the Kelvin waves, and worse for the Rossby waves (4.48 against 4.20). For the last two, neither way is better than saying nothing (4.0).

Two choices came from looking at a first set of made-up fields (0 to 7). The background is now the weaker one of east and west, since their mean kept half of the real waves in it. And the MJO's bump only goes to the east: with a tail to the west it also took what stands still, and its error was 4.8 W/m². The numbers above are from eight fields that we had not looked at.

| File | What it is |
|---|---|
| `data/olr.npz` | The radiation (W/m²), a row for each day from 1 January 1987 to 31 December 2024 and a column for each box |
| `fits/settings.json`, `cost.json` | The settings with the highest score, and what the fit cost on one core |
| `fits/parts.npz`, `bars.json` | Every part from December 2014 to June 2015, the same waves from the boxes, and the error bars |
| `fits/case.csv` | The place and day of March 2015 where the MJO is strongest |
| `fits/spread.csv` | The spread at each longitude, which the model takes to be the same |
| `fits/power.npz` | The power of the record over that of the model, by waves (-15 to 15) and bands of frequency |
| `fits/alternatives.csv` | The score of simpler sums |
| `fits/made_up.csv` | Eight fields with a known truth |
| `fits/hidden.csv`, `hidden.npz` | The forecasts from 200 days, and the one of 16 March 2015 |
| `html/<figure>.html` | One figure a file, that needs no network |
| `html/spectral-grids.mjs` | Every figure in one module: what the tutorial's page loads |
| `waves.js` | The drawing code, without the numbers. The small tools and the styles are the introduction's, in [`gp-four-forms/`](../gp-four-forms/) |
| `model.py` | The spectra, the score, the fit, the parts with their error bars, forecasts, and the boxes |
| `check.py` | Compares `model.py` with the dense covariance on a small grid; run it after a change there |
| `fetch_olr.py` | How `data/` was made, from NOAA's OLR CDR v2, without an account |

```bash
pixi run data-pull --recursive reports/gp-equatorial-waves
pixi run dvc repro reports/gp-equatorial-waves/dvc.yaml      # the fits (about 3 minutes on four cores) and every figure
```

pyrox holds a copy of the module. After a change here, copy it over:

```bash
cp reports/gp-equatorial-waves/html/spectral-grids.mjs ../pyrox/docs/gp/figures/
```
