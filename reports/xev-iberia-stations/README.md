# Many stations

The fits and figures of chapter 12 of the extremes series in pyrox (`docs/xtreme/`): many stations, alone and in a group. Each page has its own scripts to fit, script to draw and drawing code. The records are the monthly extremes of AEMET, cut by `fetch_stations.py`. The law's axis and shared drawing code come from [`xev-three-tails`](../xev-three-tails/README.md), and the map from [`xev-moving-heat`](../xev-moving-heat/README.md).

| Page | Scripts | Bench in the browser |
|---|---|---|
| 12.1 One station at a time, and the noise (`xev_one_by_one.md`) | `fit_one_by_one.py`, `draw_one_by_one.py`, `one_by_one.js` | `iberia-one-by-one` |
| 12.2 Pooling: a hierarchical GEV (`xev_pooling.md`) | `fit_pooling.py`, `fit_pooling_tests.py`, `fit_made_up.py`, `draw_pooling.py`, `pooling.js` | `iberia-pooling` |

The stations are those of mainland Spain and the Balearic Islands with at least 20 years between 1950 and 2025 that have all twelve months, no two closer than 12 km: 110 stations, 5,470 wettest days of the year.

## What it says

**12.1 One station at a time, and the noise**

- **The map of the shape is mostly luck.** Two halves of the years give two maps of it with a correlation of 0.13 (mean of 20 random splits), against 0.94 for the location, 0.55 for the scale over the location and 0.76 for the 100-year level.
- **The shapes scatter by 0.10** between the stations, as much as one station is unsure of its own. The most likely ones scatter by 0.102, and by 0.091 (0.081 to 0.102) in made-up networks where every station has the shape 0.1. Only 4 % of these networks scatter as much.
- **The noise goes into the 100-year level.** The upper end of its 90 % range is 1.75 times the lower one at a typical station, and 1.33 times if the shape is known.

**12.2 Pooling: a hierarchical GEV**

- **The stations differ a lot in the location, by 33 %, and hardly in the shape**: 0.11, give or take 0.06 (0.02 to 0.09). So pooling leaves the locations alone and pulls the shapes together. The upper end of the range of a typical 100-year level is 1.45 times the lower one, against 1.75 alone.
- **On hidden years** one group leads the stations alone by 2.6 nats in 100 years when each has 10 years, and by 1.2 with 30. One shape for all does as well. If the scale over the location is shared too (the index flood), it is worse than no pooling near the Mediterranean.
- **One group is too few.** Near the Mediterranean 13.7 % of the hidden years pass their 1-in-10 height (15 years of record). With two groups, the 29 stations within 60 km of one of 16 places on that coast and the 81 others, it is 10.9 %, and the lead on hidden years is larger at every length.
- **On made-up networks** from the group itself, the typical error of the 100-year level falls from 26 to 17 % with 15 years at each station, and from 18 to 12 % with the real lengths. Its 90 % ranges hold the truth in 90 to 94 % of the cases. With one shape for all they hold it in 77 to 86 %.
- **The densest point is in the wrong place.** The density of everything at once has no upper end as the spread of the shapes goes to zero. Sample, or integrate the stations out first.

| File | What it is |
|---|---|
| `fetch_stations.py` | Cuts AEMET's table to the stations and years of the chapter, into `data/` (needs the storage variables of `.env.example`) |
| `network.py` | The records, the law of a station and its priors, a fit of each station by itself without a chain, made-up networks and scores |
| `group.py` | The hierarchical model in NumPyro, sampled by NUTS |
| `laplace.py` | The same model with the stations integrated out by Laplace, for the evidence of a group |
| `sheets.py`, `network.js` | What the figures of both pages share |
| `fits/<name>.json` | Every number of a page |
| `html/<page>/<page>.mjs` | Every figure of a page in one module: what the page loads. Beside it, one HTML file a figure |

```bash
pixi run data-pull --recursive reports/xev-seville-hottest-day reports/xev-iberia-space-maxima reports/xev-iberia-stations
pixi run dvc repro reports/xev-iberia-stations/dvc.yaml
cp reports/xev-iberia-stations/html/*/*.mjs ../pyrox/docs/xtreme/figures/   # pyrox holds a copy of each module
```

Source of the records: AEMET.
