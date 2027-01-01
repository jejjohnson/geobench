# Probability of detection

The data and figures of chapter 25 of the methane series in plumax (`docs/methane/`): the chance to see a leak of a given size, from releases with a meter on them and from leaks that we put into real pictures.

| Page | Scripts | Bench in the browser |
|---|---|---|
| 25.1 Detection curves (`ftm_detection_curve.md`) | `curves.py`, `fit_curves.py`, `draw_detection_curve.py`, `detection_curve.js` | `methane-detection-curve` |
| 25.2 Wind, ground and Sun (`ftm_conditions.md`) | `make_implants.py`, `fit_conditions.py`, `draw_conditions.py`, `conditions.js` | `methane-conditions` |
| 25.3 Releases and implants (`ftm_metered.md`) | `pictures.py`, `make_hidden.py`, `fit_metered.py`, `draw_metered.py`, `metered.js` | `methane-metered` |
| 25.4 Seen by at least one (`ftm_at_least_one.md`) | `fit_least.py`, `draw_at_least_one.py`, `at_least_one.js` | `methane-at-least-one` |

Every curve is fitted by `Curve` in `curves.py`: hits and misses, a shape, a half-point and a slope with priors, and conditions that move the half-point.

## The truth, and what stands in for it

- `data/` holds the rates on the meter and the answers of each operator, from two public repositories of Stanford's group (the commits are in `configs/reports/ftm-detection.yaml`). `fetch_releases.py` wrote it once; it isn't a stage.
- A pass of 2022 counts if the gas was steady and the operator reported on it. Insight M threw out 39 passes by its own quality flags, GHGSat one. Carbon Mapper threw out 31 whose rate it couldn't measure; those stay, since it says that it saw them.
- The rates of 2019 are of natural gas, counted as if it were all methane, so the half-point of Kairos is a little too high.
- `pictures.open` lists the days on which gas was flowing in the hour before Sentinel-2 came, from the meter's record by the second (`02_meter_data` of the repository). On eight of them nobody was asked about the picture, and they look like empty days in the table of the satellites. Five days in the time of the test have no record of the meter at that hour, and count as empty.
- The leaks that we put in are our own: torn plumes whose gas goes with the rate over the wind. That the wind's power comes out near 1 on them says that the detector doesn't spoil it, and nothing about nature.

| File | What it is |
|---|---|
| `data/releases.csv` | A row for each pass of an aircraft: the rate (kg/h), the wind (m/s), and whether it was seen, by each of the two sensors where there are two |
| `data/satellites.csv` | A row for each satellite pass and team: the rate, the wind, the answer, and why there is none |
| `data/winds.csv` | The wind in Casa Grande at 18:15 UTC on 24 days |
| `data/{casa_grande,ehrenberg}.{npz,json}` | Sentinel-2 over the two test sites: four bands, (day, band, row, column), and what is known of each day |
| `implants/{grounds,suns,hidden}.csv` | Our own leaks: 16 scenes of Tanager-1, three scenes under six Suns, and Sentinel-2 over the two sites |
| `fits/<name>.json` | Every number of a page |
| `html/<page>/<page>.mjs` | Every figure of a page in one module: what the page loads. Beside it, one HTML file a figure |

```bash
pixi run data-pull --recursive reports/ftm-detection reports/ftm-learned-detectors reports/ftm-matched-filter reports/ftm-full-light
pixi run dvc repro reports/ftm-detection/dvc.yaml
cp reports/ftm-detection/html/*/*.mjs ../plumax/docs/methane/figures/   # plumax holds a copy of each module
```

Sources: El Abbadi and others 2024 (CC BY 4.0), Sherwin and others 2021, 2023 and 2024, with their data in `sahar-elabbadi/SU-Controlled-Releases-2022` and `esherwin/SatelliteTesting` (MIT); modified Copernicus Sentinel data 2021 and 2022; Tanager-1 scenes © Planet Labs PBC (CC BY 4.0).
