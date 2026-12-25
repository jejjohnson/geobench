# A shipping lane from random rows

The data, fits and figures of tutorial 8.5 of the GP series in pyrox (`docs/gp/gp_sdd.md`): the nitrogen dioxide that ships leave over the Indian Ocean east of Sri Lanka, in 138,770 good pixels of Sentinel-5P from February 2023. The covariance of these readings would take 154 GB, so it is never stored. Stochastic dual descent (Lin et al. 2024) reads 512 random rows of it per step, conjugate gradients read all of them.

Two models: one field for the month, and the same plus a field for every day. The settings of both are fitted on 10,000 random pixels with the exact score. 7, 14, 21 and 28 February (23,414 pixels) are hidden.

What came out:

- Settings with a field for every day: the month's field has size 1.50 µmol/m² and reach 89 km, a day's field 2.46 µmol/m² and 136 km, the noise is 6.02 µmol/m². It is 426 nats better than one field for the month.
- The lane at 87° E, best guess and 95 % of 64 samples: middle at 5.71° N (5.65 to 5.76), 96 km wide at half its height (77 to 115), 5.4 µmol/m² above the air beside it (4.6 to 6.6).
- On 10,000 pixels the descent agrees with the factor: the map differs by less than 0.0001 µmol/m² after 30 passes, for an error bar of 0.71.
- On all pixels, with a field for every day, the distance from the final map after 1, 3, 5 and 10 passes is 0.20, 0.077, 0.040 and 0.009 µmol/m² for the descent, 2.94, 1.05, 0.48 and 0.084 for conjugate gradients prepared with 500 readings, 0.52, 0.10, 0.021 and less than 0.001 with 2,000 (ahead after the fourth pass), and 14, 35, 34 and 6.15 without preparation. One pass of the descent takes 14 s.
- With one field for the month the prepared conjugate gradients win: 0.005 after 3 passes, the descent 0.066. One smooth field is easy to prepare for, 25 fields are not. On 10,000 pixels with one field, they win at a reach of 88 km, are equal at 30 km and lose at 10 km (1.67 against 0.50 after 3 passes).
- Means in squares of 0.25° predict the hidden days as well as the map does (3.15 against 3.26 µmol/m²). What the model adds is the error bar and the answers about the lane.
- The hidden days: 74 % of their 20 km squares are inside the 95 % range with one field for the month, and 95 % with a field for every day.
- The step length `1/λ` with a momentum of 0.9 blows up with small batches. A correction comes back `1/(1 - 0.9)` times before its rows have their turn again, so the solver takes `1.5 (1 - 0.9)/λ`.

| File | What it is |
|---|---|
| `data/no2.npy` | 162,184 pixels: day of February, longitude, latitude, NO₂ in µmol/m² |
| `data/land.json` | The coasts of the little map (Natural Earth) |
| `fits/settings.json` | The settings with the highest score on 10,000 pixels, for both models |
| `fits/small.json` | The descent against the factor on 10,000 pixels, and other numbers of rows in a step |
| `fits/reach.json` | The same race on 10,000 pixels for a reach of 88, 30 and 10 km |
| `fits/more_days.json` | Conjugate gradients prepared with 2,000 readings |
| `fits/race_<model>.json`, `maps_<model>.npz` | The three methods on all pixels, pass by pass, and some of their maps |
| `fits/lane_<model>.npz` | The best map and 64 samples: on the grid, on 23 cuts across the lane, and at the squares of the hidden days |
| `fits/answers.json` | The lane at 23 longitudes, and the error bars on the hidden days |
| `html/<figure>.html` | One figure a file, that needs no network |
| `html/sdd.mjs` | Every figure in one module: what the tutorial's page loads |
| `lane.js` | The drawing code, without the numbers. The small tools and the styles are the introduction's, in [`gp-four-forms/`](../gp-four-forms/) |
| `model.py` | The two models, and an operator that computes their rows |
| `solve.py` | Everything that solves with all pixels |
| `needs.txt` | The environment of the fits, apart from the default one: gaussx and JAX |
| `fetch_no2.py` | How `data/` was made: a public bucket, without an account |

```bash
pixi run data-pull --recursive reports/gp-ship-lane
pixi run dvc repro reports/gp-ship-lane/dvc.yaml      # about two hours on four cores; `:draw` alone takes seconds
```

pyrox holds a copy of the module. After a change here, copy it over:

```bash
cp reports/gp-ship-lane/html/sdd.mjs ../pyrox/docs/gp/figures/
```
