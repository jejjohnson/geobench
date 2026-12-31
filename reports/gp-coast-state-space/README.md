# Waves up a coast

The data, fits and figures of tutorial 6.3 of the GP series in pyrox (`docs/gp/gp_coast.md`): 20 years of daily sea level at twelve NOAA tide gauges, San Diego to Neah Bay. The sea is a sum of three parts, one that travels north, one that stands still, and one that only a single gauge sees, and a Kalman filter steps through its 7,305 days.

What came out:

- The waves go north at 103.8 ± 1.0 km a day. A sea that stands still is 2,184 nats worse, and waves that may only go south prefer to stand still.
- A speed also gains on shuffled years (1,700 nats), because a narrow bump that crawls past a gauge imitates a smooth curve in time. But there it gains in both directions, so the difference between north and south is the control: 2,184 nats in the record, 62 in the shuffled one.
- Forecasts for 2019 to 2024 at the six northern gauges, 3 days ahead: 5.46 cm with travel, 5.69 without, 5.76 for each gauge on its own, 6.21 if today's value stays. The travel is better on all 12 days, by 3 to 5 %. The first two days share readings with the running means of the day of the forecast.
- At the six southern gauges each gauge on its own is better from day 5 on.
- The error bars are too small: two of them hold 84 % of the northern readings 3 days ahead, not 95 %.
- As a map it is no better than a straight line between the two neighbours (2.40 against 2.30 cm; 2.32 if everything stands still).
- A planted jump of 5 cm is found (gauge and week) in 75 % of 240 cases, one of 10 cm in 100 %; from the gauge alone in 4 % and 51 %.
- For the planted jumps the drift was fitted up to 2018, for the real record on all 20 years. Without a drift in the model, a slow drift at Crescent City looks like a jump worth 90 nats.
- In the real record most alarms are visits of a few days. One could be a jump: San Diego, 6 April 2018, 3.0 cm down and still there a year later. It is worth 10 nats, and searching 12 gauges on 7,305 days can give 11 by luck, so it is a suspicion only.

| File | What it is |
|---|---|
| `data/sea.npz` | Hourly sea level (`level_mm`, hours × 12 gauges, `missing` in the holes) from `start`, 25 December 2004, and ERA5's air pressure every 6 hours at the same places (`pressure_hpa`) |
| `fits/anomalies.csv`, `gauges.csv` | The daily anomalies in cm, and the spread and holes of each gauge |
| `fits/settings.json` | The settings with the highest score on 2005 to 2018, for every variant and control |
| `fits/forecast.csv`, `forecast.json` | The error and the coverage of each forecast 1 to 12 days ahead, and the range of the differences |
| `fits/forecasts.npz` | The forecasts themselves |
| `fits/hidden.csv` | Each gauge from the other eleven, for six years |
| `fits/planted.csv` | 2,160 searches for jumps that we planted ourselves |
| `fits/jumps.json`, `jumps.npz` | The search in the real record, and the example of the page |
| `html/<figure>.html` | One figure a file, that needs no network |
| `html/coast.mjs` | Every figure in one module: what the tutorial's page loads |
| `coast.js` | The drawing code, without the numbers. The small tools and the styles are the introduction's, in [`gp-four-forms/`](../gp-four-forms/) |
| `model.py` | The model, the filter, the slopes of the score, the smoother, forecasts, and the gain of a jump |
| `check.py` | Compares `model.py` with the dense covariance on a small example; run it after a change there |
| `fetch_sea.py` | How `data/` was made: CoastWatch's ERDDAP server and two public copies of ERA5, without an account |

```bash
pixi run data-pull --recursive reports/gp-coast-state-space
pixi run dvc repro reports/gp-coast-state-space/dvc.yaml      # the fits (about 20 minutes on four cores) and every figure
```

pyrox holds a copy of the module. After a change here, copy it over:

```bash
cp reports/gp-coast-state-space/html/coast.mjs ../pyrox/docs/gp/figures/
```
