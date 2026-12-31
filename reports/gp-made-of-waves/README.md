# A prior made of waves

The data, fits and figures of tutorial 9.4 of the GP series in pyrox (`docs/gp/gp_features.md`): one stormy week of air pressure over the North Pacific, with the kernel replaced by a sum of waves, drawn at random (random Fourier features, Rahimi and Recht, 2007) or fixed by a box (the Hilbert-space GP, Solin and Särkkä, 2020).

The readings are 34,265 hourly pressures from 453 ships and buoys in 22 to 60° N, 180 to 120° W, 20 to 27 October 2021. A buddy check removed 40 more. The full table of the kernel would have 9.4 GB, so nothing here builds it: the kernel that was meant is only used on one hour, on twelve hours, on every fourth and every second hour.

What came out:

- One hour (195 readings, two dimensions, first guesses for the settings): 256 fixed waves lose 3.6 nats and 4,096 random features 11. Twelve hours (2,188 readings, three dimensions): 2,420 waves, about the number of the published rule, lose 384 nats fixed and 406 random. The rule asks for a good kernel and not how exact the readings are (`fits/compare.json`).
- Cosine and sine, one cosine with a random phase, and waves at right angles (Yu et al., 2016) lose the same within the luck of the rolls.
- With too few waves the fit bends the settings: the noise is 1.10 hPa with 2,420 fixed waves, 0.87 with 8,704 and 0.68 with the kernel that was meant on every fourth hour.
- **With whole barometers hidden, each hour alone with the exact kernel beats every prior made of waves**: 1.40 hPa and 95 % of the readings inside the 95 % bar, against 1.69 hPa and 88 % with 8,704 fixed waves, 1.72 hPa with 2,420, 1.80 hPa with 2,420 random features, and 1.46 hPa with the exact space-time kernel on every fourth hour. An hour has only 180 readings, so there was nothing to save.
- One more unknown for each barometer, an offset for the whole week, raises the score of the 8,704 waves by 6,794 nats, but the error only falls to 1.63 hPa (`fits/offsets.json`).

Three things come from all barometers, the hidden ones included, for every way alike: the settings, the mean that is taken off, and the buddy check, so its 40 strange readings are never predicted.

The exact space-time kernel on every second hour, with the same settings, has 1.49 hPa and is not better than on every fourth. `hide` and `week` read the settings from the files that also hold the seconds, so a new run of `fit` makes them run again.

| File | What it is |
|---|---|
| `data/pressure.npz` | One row a reading: the number of its barometer (`stations`), its kind (5 ship, 6 moored buoy, 7 drifting buoy), the hour, latitude, longitude, pressure in hPa, and whether the buddy check found it `strange` |
| `data/land.json` | The coast for the maps |
| `fits/<way>.json` | The settings, the score and the seconds of each way: `fixed_small` (11 × 11 × 20 waves), `fixed_large` (16 × 16 × 34), `random` (2,420 features), `exact` (every fourth hour), `hours` (each hour alone) |
| `fits/compare.json` | What the waves lose on one hour and on twelve |
| `fits/hidden.json`, `hidden.npz` | Scores with barometers hidden, and the prediction of every reading by every way |
| `fits/offsets.json` | The same with one offset per barometer |
| `fits/week.npz` | The map of every fourth hour and its error bar |
| `html/<figure>.html` | One figure a file, that needs no network |
| `html/features.mjs` | Every figure in one module: what the tutorial's page loads |
| `waves.js` | The drawing code, without the numbers. The small tools and the styles are borrowed from [`gp-four-forms/`](../gp-four-forms/) and [`gp-many-functions/`](../gp-many-functions/) |
| `model.py` | The kernel, the two kinds of waves, their scores and slopes |
| `fit.py`, `compare.py`, `hide.py`, `offsets.py`, `week.py`, `draw.py` | The stages |
| `check.py` | Compares `model.py` with the dense formulas on a small example; run it after a change there |
| `fetch_pressure.py` | How `data/` was made: NOAA's Global Marine data set, without an account |

```bash
pixi run data-pull --recursive reports/gp-made-of-waves
pixi run dvc repro reports/gp-made-of-waves/dvc.yaml      # about 25 minutes on four cores, up to 6 GB
```

The seconds in `fits/<way>.json` are those of the machine that ran it (four cores), so run those stages with nothing else beside them.

pyrox holds a copy of the module. After a change here, copy it over:

```bash
cp reports/gp-made-of-waves/html/features.mjs ../pyrox/docs/gp/figures/
```
