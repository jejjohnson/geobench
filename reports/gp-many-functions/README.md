# Many functions, one covariance

The data, fits and figures of the page that opens Part IV of the GP tutorials in pyrox (`docs/gp/gp_many*.md`): the height, the current and the temperature of the sea in the Kuroshio, 5 to 14 February 2024, from 2,378 heights of seven satellites and 116 daily means of thirteen drifting buoys. Three ways to tie the functions are compared: the temperature shares the height's map, the current is the height's slope, and the temperature is an unknown curve of the height. NOAA's daily temperature map is hidden from these models and scores them.

| File | What it is |
|---|---|
| `data/heights.csv` | Sea level above the geoid along the tracks of seven satellites, five readings in one |
| `data/buoys.csv` | One mean a day of current and temperature for each buoy, and whether it still had its drogue |
| `data/temperature.csv` | NOAA's quarter-degree map of 10 February, for the scores |
| `fits/sea.json` | The settings of the height, from the heights alone |
| `fits/maps.npz`, `scores.csv` | The maps of all three functions for every choice of ties, with their error bars, scores and settings |
| `fits/left_out.csv` | Buoys predicted without their group. Some buoys travel in pairs, so a single one left out is no test |
| `fits/ratio.npz` | The temperature map for a row of fixed ratios to the height |
| `fits/one_satellite.csv`, `one_satellite.npz` | One satellite, with and without the currents of the buoys, its settings fitted without the other six |
| `fits/stack.npz`, `stack.csv`, `stack_left_out.csv` | The curve from height to temperature, with the height's error ignored, averaged or drawn |
| `fits/hidden_bend.csv` | A second layer that nobody measures, along eleven lines across the front, the one test that learns from a part of NOAA's map. It lost to one GP: 1.12 against 0.39 °C, with 29 % inside two error bars |
| `html/<figure>.html` | One figure a file, that needs no network |
| `html/many.mjs` | Every figure in one module: what the tutorial's pages load |
| `many.js` | The drawing code, without the numbers. The small tools and the styles are the introduction's, in [`gp-four-forms/`](../gp-four-forms/) |
| `model.py` | The readings, the covariances, and the two steps: the heights once, then the buoys |
| `fetch_sea.py` | How `data/` was made: Copernicus Marine's altimetry, NOAA's Global Drifter Program and NOAA's OISST, all without an account |

```bash
pixi run data-pull --recursive reports/gp-many-functions
pixi run dvc repro reports/gp-many-functions/dvc.yaml      # the fits (about 3 minutes on four cores) and every figure
```

pyrox holds a copy of the module. After a change here, copy it over:

```bash
cp reports/gp-many-functions/html/many.mjs ../pyrox/docs/gp/figures/
```
