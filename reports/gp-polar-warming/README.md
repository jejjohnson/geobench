# A summary made of waves

The data, fits and figures of tutorial 10.5 of the GP series in pyrox (`docs/gp/gp_harmonic_features.md`): the temperature 31 km above the ground while the polar vortex broke in January 2021, with a sparse Gaussian process whose summary is made of spherical harmonics (Dutordoir et al., 2020) times waves in time (Hensman et al., 2018) instead of inducing places.

The readings are 141,083 temperatures at 10 hPa, one from each radio occultation profile of eight missions, over the whole globe from 21 December 2020 to 14 January 2021. A check against the 20 closest neighbours removed 85 more. The full table of the kernel would have 159 GB, so the exact answer is only used on one day (3,767 profiles), on random parts of 4,000, and for each day alone.

What came out:

- One day, the same settings for all: 169 harmonics lose 720 nats, 169 evenly spread places 1,140, and 169 random readings 2,752. The harmonics lose least at each of the sizes from 36 to 625 (`fits/compare_day.json`).
- With few numbers the bound bends the reach: 7,850 km with 100 harmonics, where the exact fit has 2,180 km. The same harmonics as a prior, as in tutorial 9.4, have 3,076 km.
- North of 40° N, mixtures of harmonics that live in the cap (Slepian functions) need a quarter of the numbers for the same bound. Places that are chosen one by one are as good there (`fits/compare_north.json`).
- **With whole missions hidden, one setting for the globe doesn't fit the pole.** North of 50° N the error is 2.88 K with 8,381 harmonics × waves, with 86 % of the readings inside the 95 % bar, and 2.57 K and 94 % with 5,254 numbers for the cap and its own settings. The same cap with the settings of the globe has 2.76 K and 86 %, so the bars get better because of the settings. Each day alone with the exact kernel has 3.07 K and 84 %. On the whole globe the same three ways are close: 1.91 K for the large summary and 1.98 K for each day alone (`fits/hidden.json`).
- As a prior the same 8,381 waves have a slightly smaller error than as a summary (1.90 against 1.91 K on the globe, 2.73 against 2.88 K in the north).
- The cap north of 60° N warmed from 205.5 K on 23 December to 236.6 ± 1.7 K on 4 January (95 % bar), and was back at 217 K on 9 January (`fits/pole.json`).

Three things come from all missions, the hidden ones included: the settings, the check that removed the strange profiles, and for the summaries the mean that is taken off (the mean without the hidden mission gives the same error to four decimals, tried for two of the cases).

| File | What it is |
|---|---|
| `data/warming.npz` | One row a profile: the number of its `mission` (in `missions`), the `hour` since 21 December 2020 00:00 UTC, latitude, longitude, temperature at 10 hPa in `kelvin`, and whether the check found it `strange` |
| `data/land.json` | The coast for the maps |
| `fits/<way>.json` | The settings, the score and the seconds of each fit: `small` (1,573 numbers), `large` (8,381), both also as a prior (`_prior`), `thin` (exact, 4,000 random profiles), `north` (exact, 4,000 of those north of 40° N), `days` (exact, each day alone) |
| `fits/compare_day.json`, `.npz` | One day: the gap of harmonics and of four kinds of places, the fitted settings, and the maps |
| `fits/compare_line.json` | Waves in time for the 90 profiles near 80° N 90° E, with and without room at the ends |
| `fits/compare_north.json` | One day north of 40° N: all harmonics, mixtures for the cap, and places |
| `fits/hidden.json`, `hidden_waves.npz`, `hidden_others.npz` | Scores with missions hidden, and the prediction of every profile by every way |
| `fits/pole.json`, `pole.npz` | The map of every day with its error bar, and the mean of the cap north of 60° N |
| `html/<figure>.html` | One figure a file, that needs no network |
| `html/harmonic_features.mjs` | Every figure in one module: what the tutorial's page loads |
| `sphere.js` | The drawing code, without the numbers. The small tools and the styles are borrowed from [`gp-four-forms/`](../gp-four-forms/) and [`gp-many-functions/`](../gp-many-functions/) |
| `model.py` | The kernel, the summaries, the bound and its slopes |
| `fit.py`, `compare.py`, `hide.py`, `pole.py`, `draw.py` | The stages |
| `check.py` | Compares `model.py` with the dense formulas on a small example; run it after a change there |
| `fetch_warming.py` | How `data/` was made: UCAR's retrievals in the open radio occultation collection at AWS, without an account |

```bash
pixi run data-pull --recursive reports/gp-polar-warming
pixi run dvc repro reports/gp-polar-warming/dvc.yaml      # about 40 minutes on four cores, up to 6 GB
```

The seconds in `fits/<way>.json` are those of the machine that ran it (four cores), so run those stages with nothing else beside them.

pyrox holds a copy of the module. After a change here, copy it over:

```bash
cp reports/gp-polar-warming/html/harmonic_features.mjs ../pyrox/docs/gp/figures/
```
