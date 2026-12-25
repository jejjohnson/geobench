# Linear observations

The data, fits and figures of tutorial 3.2 of the GP tutorials in pyrox (`docs/gp/gp_linear.md`): the temperature of the sea next to the ice off Labrador in March 2024. A microwave pixel is an average over 50 km, the edge of the ice is a known value, and a front is a slope. The infrared of the same day saw the sea in detail through the holes in the clouds; it is hidden from every model and scores them, on eight days.

| Model of 21 March | Width of the sea | Error against the infrared | Inside two error bars |
|---|--:|--:|--:|
| 1. Pixels are points | 88 km | 0.95 °C | 34 % |
| 2. Pixels are averages | 61 km | 1.15 °C | 65 % |
| 3. And the edge of the ice | 73 km | 0.70 °C | 68 % |
| 4. And the errors as measured on other days | 228 km | 0.43 °C | 80 % |

The averages are the right description of a pixel: on each of the eight days, the blur of the infrared that looks most like the pixels is 40 to 50 km wide. But they did not lower the error. Neighbouring pixels share a part of theirs (0.30 °C over 31 km), which the model takes for a detail of the sea and makes larger. Once the model knows about it, most of that loss is gone and more of the infrared is inside the error bars than with points (0.87 against 0.84, the median of the eight days), but the error is not smaller than with points and the same measured errors (0.52 and 0.50 °C).

A sea that we made ourselves says when to expect more. With a width of 80 km, the averages win when each pixel has its own error (0.28 against 0.38 °C) and lose when the error is shared (0.51 against 0.43 °C), until the model knows about it (0.39 °C). With 40 km the footprint matters more, and the averages win with both errors.

| File | What it is |
|---|---|
| `data/pixels.csv.gz` | One microwave radiometer (AMSR2) on a quarter-degree grid, March 2024 |
| `data/infrared.csv.gz` | Several infrared radiometers on a tenth-degree grid, for the scores and for the errors of other days |
| `data/ice.csv.gz`, `edge.csv.gz` | OSI SAF's cells of land and ice, and the line of 15 % of ice |
| `fits/blur.csv` | How far the pixels are from the infrared, blurred with footprints of 5 to 100 km |
| `fits/shared.csv`, `shared_by_distance.csv` | The error that neighbours share and the temperature next to the ice, without the day that is scored |
| `fits/scores.csv` | Settings and scores of nine models on eight days |
| `fits/edge.csv` | The last model of 21 March, with the edge known less and less well |
| `fits/maps.npz`, `line.npz` | Temperature, error bar and slope of four models, on a map and on a line from the ice |
| `fits/twin.csv` | The sea that we made ourselves |
| `html/<figure>.html` | One figure a file, that needs no network |
| `html/linear.mjs` | Every figure in one module: what the tutorial's page loads |
| `linear.js` | The drawing code, without the numbers. The small tools and the styles are the introduction's, in [`gp-four-forms/`](../gp-four-forms/), the colours of a map are from [`gp-many-functions/`](../gp-many-functions/) |
| `model.py` | The readings, the footprint, the covariances, the solve and its slopes |
| `fetch_sst.py` | How `data/` was made: Copernicus Marine, without an account |

```bash
pixi run data-pull --recursive reports/gp-linear-observations
pixi run dvc repro reports/gp-linear-observations/dvc.yaml      # the fits (about 3 minutes on four cores) and every figure
```

pyrox holds a copy of the module. After a change here, copy it over:

```bash
cp reports/gp-linear-observations/html/linear.mjs ../pyrox/docs/gp/figures/
```
